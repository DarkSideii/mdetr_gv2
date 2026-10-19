"""Exercise phase control, model interfaces, schedules, and checkpoint handling on CPU. Test
doubles replace pretrained components and compiled attention where needed.
"""
import inspect

import pytest
import torch
from torch import nn

from src.data.collate import NestedTensor
from src.engine.evaluator import CocoHBBAccumulator
from src.engine.optim import build_optimizer, build_scheduler
from src.engine.trainer import (
    _MetricAccumulator,
    _capture_base_trainability,
    _collect_batch_metrics,
    _reported_metrics,
    _set_phase_trainability,
    build_training_phase,
    build_training_phases,
)
from src.losses.criterion import LossScales, SetCriterion
from src.losses.matcher import HungarianMatcher
from src.models.fusion.visual_pan import VisualPAN
from src.models.text.frozen_clip_text import TextBatch
from src.postprocess import postprocess_open_vocabulary


class FakeBackbone(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.out_channels = [16, 32, 64]
        self.p3 = nn.Conv2d(3, 16, 3, stride=8, padding=1)
        self.p4 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.p5 = nn.Conv2d(32, 64, 3, stride=2, padding=1)

    def forward(self, images):
        p3 = self.p3(images)
        p4 = self.p4(p3)
        p5 = self.p5(p4)
        return [p3, p4, p5]


class FakeText(nn.Module):
    def __init__(self, _model_name, d_model, **kwargs):
        super().__init__()
        self.embedding = nn.Embedding(16, d_model)

    def forward(self, captions, device):
        batch = len(captions)
        input_ids = torch.arange(6, device=device).unsqueeze(0).repeat(batch, 1)
        token_features = self.embedding(input_ids)
        attention_mask = torch.ones(batch, 6, dtype=torch.bool, device=device)
        valid = torch.tensor(
            [[False, True, True, True, True, False]],
            dtype=torch.bool,
            device=device,
        ).repeat(batch, 1)
        offsets = torch.tensor(
            [[[0, 0], [0, 4], [5, 9], [10, 14], [15, 19], [0, 0]]],
            dtype=torch.int64,
            device=device,
        ).repeat(batch, 1, 1)
        return TextBatch(token_features, attention_mask, valid, offsets, input_ids)


class FakeDeformableAttention(nn.Module):
    def __init__(self, *, d_model, **kwargs):
        super().__init__()
        self.projection = nn.Linear(d_model, d_model)

    def forward(self, *, query, value, **kwargs):
        return self.projection(query + value.mean(dim=1, keepdim=True))


def _build_fake_model(monkeypatch, *, encoder_layers=3):
    import src.models.mdetr_gv2 as model_module
    import src.models.transformer.decoder as decoder_module
    import src.models.transformer.encoder as encoder_module

    monkeypatch.setattr(model_module, "CSPDarknetBackbone", FakeBackbone)
    monkeypatch.setattr(model_module, "FrozenCLIPTextEncoder", FakeText)
    monkeypatch.setattr(
        encoder_module,
        "RoPEKeyAwareMultiScaleDeformableAttention",
        FakeDeformableAttention,
    )
    monkeypatch.setattr(
        decoder_module,
        "RoPEKeyAwareMultiScaleDeformableAttention",
        FakeDeformableAttention,
    )

    model = model_module.MDETRGv2(
        backbone_name="fake",
        backbone_pretrained=False,
        clip_model_name="fake",
        clip_local_files_only=True,
        clip_frozen=True,
        d_model=32,
        num_heads=4,
        num_feature_levels=3,
        neck_blocks=1,
        encoder_layers=encoder_layers,
        decoder_layers=2,
        encoder_points=2,
        decoder_cross_points=2,
        dim_feedforward=64,
        dropout=0.0,
        position_mode="reference_rope",
        rope_base=100.0,
        rope_scale=8.0,
        max_queries=10,
        min_queries=3,
        query_threshold=0.0,
        per_token_seed=1,
    )
    return model_module, model


@pytest.mark.parametrize("encoder_layers", [3, 4, 6])
def test_encoder_pretraining_joint_training_and_metrics(monkeypatch, encoder_layers):
    torch.manual_seed(7)
    model_module, model = _build_fake_model(monkeypatch, encoder_layers=encoder_layers)
    assert list(inspect.signature(model_module.MDETRGv2.forward).parameters) == [
        "self",
        "samples",
        "captions",
        "encoder_only",
    ]
    assert list(inspect.signature(VisualPAN.forward).parameters) == ["self", "features"]
    assert isinstance(model.decoder.layers[0].self_attention, nn.MultiheadAttention)

    captions = ["ship near water", "van near road"]
    samples = NestedTensor(
        tensors=torch.randn(2, 3, 64, 64),
        mask=torch.zeros(2, 64, 64, dtype=torch.bool),
    )
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]),
            "phrase_spans": torch.tensor([[0, 4]]),
        },
        {
            "boxes": torch.tensor([[0.4, 0.4, 0.2, 0.2]]),
            "phrase_spans": torch.tensor([[0, 3]]),
        },
    ]
    criterion = SetCriterion(
        HungarianMatcher(image_size=64),
        image_size=64,
        token_negative_ratio=1.0,
    )

    # Phase 1 executes only the encoder side and produces no decoder gradient.
    encoder_outputs = model(samples, captions, encoder_only=True)
    assert "pred_boxes" not in encoder_outputs
    encoder_losses = criterion(
        encoder_outputs,
        targets,
        loss_scales=LossScales(encoder=1.0, decoder=0.0),
    )
    assert torch.isfinite(encoder_losses["loss_total"])
    assert encoder_losses["loss_decoder_total"].item() == 0.0
    assert len(encoder_outputs["encoder_grounding_aux"]) == encoder_layers - 1
    expected_encoder = (
        criterion.encoder_token_weight * encoder_losses["encoder_token"]
        + criterion.encoder_intermediate_token_weight * sum(
            encoder_losses[f"encoder_layer_{i}_token"] for i in range(encoder_layers - 1)
        )
        + criterion.encoder_objectness_weight * encoder_losses["encoder_objectness"]
        + criterion.encoder_l1_weight * encoder_losses["encoder_l1"]
        + criterion.encoder_gsiou_weight * encoder_losses["encoder_gsiou"]
    )
    torch.testing.assert_close(encoder_losses["loss_total"], expected_encoder)
    encoder_losses["loss_total"].backward()
    for layer in model.encoder.layers:
        grad = layer.grounding_fusion.visual_query.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert model.proposal_head.objectness.weight.grad is not None
    assert model.encoder.layers[0].grounding_fusion.visual_query.weight.grad is not None
    assert model.decoder.layers[0].self_attention.in_proj_weight.grad is None

    # Joint training executes the decoder and updates both sides.
    model.zero_grad(set_to_none=True)
    outputs = model(samples, captions)
    assert outputs["pred_boxes"].shape == (2, 10, 4)
    assert outputs["pred_token_logits"].shape == (2, 10, 7)
    assert outputs["encoder_outputs"]["pred_token_logits"].shape[:2] == (2, 84)
    assert len(outputs["encoder_grounding_aux"]) == encoder_layers - 1
    assert len(outputs["aux_outputs"]) == 1

    losses = criterion(
        outputs,
        targets,
        loss_scales=LossScales(encoder=0.5, decoder=1.0),
    )
    assert torch.isfinite(losses["loss_total"])
    expected_encoder = 0.5 * (
        criterion.encoder_token_weight * losses["encoder_token"]
        + criterion.encoder_intermediate_token_weight * sum(
            losses[f"encoder_layer_{i}_token"] for i in range(encoder_layers - 1)
        )
        + criterion.encoder_objectness_weight * losses["encoder_objectness"]
        + criterion.encoder_l1_weight * losses["encoder_l1"]
        + criterion.encoder_gsiou_weight * losses["encoder_gsiou"]
    )
    expected_decoder = (
        criterion.decoder_token_weight * losses["decoder_token"]
        + criterion.decoder_l1_weight * losses["decoder_l1"]
        + criterion.decoder_gsiou_weight * losses["decoder_gsiou"]
    )
    for i in range(len(outputs["aux_outputs"])):
        expected_decoder = expected_decoder + criterion.decoder_auxiliary_weight * (
            criterion.decoder_token_weight * losses[f"aux_{i}_token"]
            + criterion.decoder_l1_weight * losses[f"aux_{i}_l1"]
            + criterion.decoder_gsiou_weight * losses[f"aux_{i}_gsiou"]
        )
    torch.testing.assert_close(losses["loss_encoder_total"], expected_encoder)
    torch.testing.assert_close(losses["loss_decoder_total"], expected_decoder)
    torch.testing.assert_close(losses["loss_total"], expected_encoder + expected_decoder)
    losses["loss_total"].backward()
    assert model.encoder.layers[0].grounding_fusion.visual_query.weight.grad is not None
    assert model.decoder.layers[0].self_attention.in_proj_weight.grad is not None

    accumulator = _MetricAccumulator()
    _collect_batch_metrics(
        accumulator,
        outputs=outputs,
        targets=targets,
        criterion=criterion,
        topk_values=(3, 10),
        iou_threshold=0.0,
    )
    metrics = accumulator.means()
    for key in (
        "encoder_span_mass",
        "encoder_coarse_iou",
        "encoder_objectness_gap",
        "seed_grounded_recall@3",
        "seed_box_iou",
        "decoder_box_iou",
        "decoder_box_iou_gain",
        "seed_span_mass",
        "decoder_span_mass",
        "decoder_span_mass_gain",
        "decoder_grounded_recall",
    ):
        assert key in metrics

    predictions = postprocess_open_vocabulary(outputs, captions, image_size=64)
    assert len(predictions) == 2
    assert all(
        len(batch) == int(outputs["query_mask"][index].sum())
        for index, batch in enumerate(predictions)
    )


def test_phase_one_and_two_reports_are_high_level_only():
    config = {
        "training": {
            "phases": {
                "encoder_pretrain": {"epochs": 10},
                "decoder_handoff": {"epochs": 2},
            }
        }
    }
    raw = {
        "val_loss": 1.0,
        "val_encoder_token": 0.2,
        "encoder_span_mass": 0.7,
        "encoder_coarse_iou": 0.5,
        "encoder_objectness_gap": 0.3,
        "seed_grounded_recall@100": 0.4,
        "seed_grounded_recall@200": 0.5,
        "seed_grounded_recall@300": 0.6,
        "decoder_box_iou": 0.65,
        "decoder_box_iou_gain": 0.15,
        "decoder_span_mass_gain": 0.08,
        "decoder_grounded_recall": 0.58,
        "active_queries": 127.0,
    }

    phase1 = build_training_phase(config, "encoder_pretrain")
    assert set(_reported_metrics(raw, phase1, (100, 200, 300))) == {
        "val_loss",
        "encoder_span_mass",
        "encoder_coarse_iou",
        "seed_grounded_recall@100",
        "seed_grounded_recall@200",
        "seed_grounded_recall@300",
    }

    phase2 = build_training_phase(config, "decoder_handoff")
    assert set(_reported_metrics(raw, phase2, (100, 200, 300))) == {
        "val_loss",
        "decoder_box_iou",
        "decoder_box_iou_gain",
        "decoder_span_mass_gain",
        "decoder_grounded_recall",
    }


def test_coco_accumulator_collects_caption_mapped_predictions():
    caption = "a ship"
    offsets = torch.tensor([[0, 0], [0, 1], [2, 6], [0, 0]], dtype=torch.long)
    valid = torch.tensor([False, True, True, False])
    outputs = {
        "pred_token_logits": torch.tensor(
            [[[-5.0, -5.0, 8.0, -5.0, -5.0]]]
        ),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.5, 0.5]]]),
        "pred_objectness": torch.tensor([[8.0]]),
        "query_mask": torch.tensor([[True]]),
        "text_offsets": offsets.unsqueeze(0),
        "valid_token_mask": valid.unsqueeze(0),
    }
    targets = [
        {
            "image_id": torch.tensor(1),
            "file_name": "chip.png",
            "boxes_abs": torch.tensor([[16.0, 16.0, 48.0, 48.0]]),
            "labels": torch.tensor([0]),
            "difficulty": torch.tensor([0]),
        }
    ]
    accumulator = CocoHBBAccumulator(image_size=64, ontology_classes=("ship",))
    accumulator.update(outputs=outputs, targets=targets, captions=[caption])
    assert len(accumulator.ground_truth["annotations"]) == 1
    assert len(accumulator.predictions) == 1
    assert accumulator.predictions[0]["category_id"] == 1

def test_independent_training_phase_configuration():
    config = {
        "training": {
            "phases": {
                "encoder_pretrain": {"epochs": 10, "encoder_lr_scale": 1.0},
                "decoder_handoff": {
                    "epochs": 2,
                    "decoder_lr_scale": 1.0,
                    "auxiliary_start": 0.25,
                    "auxiliary_end": 1.0,
                },
                "joint": {
                    "epochs": 38,
                    "encoder_lr_scale": 0.25,
                    "decoder_lr_scale": 1.0,
                    "encoder_loss_scale": 0.5,
                    "coco_eval": True,
                },
                "localization": {
                    "epochs": 10,
                    "encoder_lr_scale": 0.10,
                    "decoder_lr_scale": 1.0,
                    "encoder_loss_scale": 0.25,
                    "coco_eval": True,
                },
            }
        }
    }
    phases = build_training_phases(config)
    assert [phase.name for phase in phases] == [
        "encoder_pretrain",
        "decoder_handoff",
        "joint",
        "localization",
    ]
    assert [phase.epochs for phase in phases] == [10, 2, 38, 10]
    assert not phases[0].run_decoder
    assert not phases[1].encoder_trainable and phases[1].decoder_trainable
    assert phases[2].encoder_lr_scale == 0.25
    assert phases[2].loss_scales.encoder == 0.5
    assert phases[2].coco_eval and phases[3].coco_eval

    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(2, 2)
            self.decoder = nn.Linear(2, 2)

    toy = ToyModel()
    base = _capture_base_trainability(toy)
    _set_phase_trainability(toy, phases[1], base)
    assert not toy.encoder.weight.requires_grad
    assert toy.decoder.weight.requires_grad

    optimizer = build_optimizer(
        toy,
        {
            "optimizer": {
                "lr_main": 1e-4,
                "lr_heads": 2e-4,
                "weight_decay": 0.0,
            }
        },
    )
    scheduler = build_scheduler(
        optimizer,
        total_steps=10,
        warmup_steps=0,
        min_lr_ratio=0.1,
    )
    scheduler.set_phase_scales(encoder=0.0, decoder=1.0)
    assert all(group["side"] == "decoder" for group in optimizer.param_groups)
    assert all(group["lr"] > 0.0 for group in optimizer.param_groups)


def test_phase_checkpoints_cannot_cross_holdout_protocols(tmp_path):
    import pytest
    from src.data.holdout import PROTOCOL, training_split_metadata
    from src.engine.trainer import _load_model_checkpoint

    model = nn.Linear(2, 2)
    criterion = nn.Linear(2, 2)
    metadata = {"protocol": PROTOCOL, "fingerprint": "split-a"}
    state = {"model": model.state_dict(), "criterion": criterion.state_dict()}
    path = tmp_path / "checkpoint.pt"
    torch.save(state, path)
    with pytest.raises(ValueError, match="predates"):
        _load_model_checkpoint(model, criterion, path, metadata)
    state["data_split"] = metadata
    torch.save(state, path)
    _load_model_checkpoint(model, criterion, path, metadata)
    with pytest.raises(ValueError, match="split differ"):
        _load_model_checkpoint(model, criterion, path, {**metadata, "fingerprint": "split-b"})
    from types import SimpleNamespace
    training = SimpleNamespace(role="train", split_metadata=metadata)
    validation = SimpleNamespace(role="val", split_metadata=metadata)
    assert training_split_metadata(training, validation) == metadata
    validation.role = "test"
    with pytest.raises(ValueError, match="source-grouped real train/holdout"):
        training_split_metadata(training, validation)


# Scheduler regressions are CPU-only and require no dataset/fixture files.
def _scheduler_test_optimizer():
    return torch.optim.AdamW(
        [
            {"params": [nn.Parameter(torch.ones(1))], "lr": 1e-4,
             "base_lr": 1e-4, "side": "encoder", "phase_scale": 1.0},
            {"params": [nn.Parameter(torch.ones(1))], "lr": 2e-4,
             "base_lr": 2e-4, "side": "decoder", "phase_scale": 1.0},
        ], weight_decay=0.0,
    )


def test_scheduler_default_cosine_keeps_original_curve_and_legacy_state():
    import math
    from copy import deepcopy
    from src.engine.optim import WarmupCosinePhaseScheduler

    optimizer = _scheduler_test_optimizer()
    scheduler = build_scheduler(optimizer, total_steps=20, warmup_steps=2, min_lr_ratio=0.01)
    assert type(scheduler) is WarmupCosinePhaseScheduler
    scheduler.set_phase_scales(encoder=0.25, decoder=0.0)
    for count in range(24):
        expected = ((count + 1) / 2 if count < 2 else
                    0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1, (count - 2) / 18))))
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4 * 0.25 * expected)
        assert optimizer.param_groups[1]["lr"] == 0.0
        optimizer.step()
        scheduler.step()
    legacy = deepcopy(scheduler.state_dict())
    legacy.pop("type")
    restored = build_scheduler(optimizer, total_steps=40, warmup_steps=4, min_lr_ratio=0.2)
    restored.load_state_dict(legacy)
    assert restored.total_steps == 20 and restored.warmup_steps == 2
    assert restored.min_lr_ratio == 0.01 and restored.step_count == 24
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4 * 0.25 * 0.01)


@pytest.mark.parametrize("steps_per_epoch", [1, 3, 91])
def test_scheduler_step_warmup_hold_and_exact_final_ten_epochs(steps_per_epoch):
    from src.engine.optim import WarmupStepPhaseScheduler

    optimizer = _scheduler_test_optimizer()
    scheduler = build_scheduler(
        optimizer, total_steps=100 * steps_per_epoch, warmup_steps=5 * steps_per_epoch,
        scheduler_type="step", steps_per_epoch=steps_per_epoch,
        step_drop_last_epochs=10, step_gamma=0.1,
    )
    assert isinstance(scheduler, WarmupStepPhaseScheduler)
    scheduler.set_phase_scales(encoder=0.25, decoder=0.0)
    scales = []
    for count in range(120 * steps_per_epoch):
        scale = (min(1.0, (count + 1) / (5 * steps_per_epoch))
                 if count < 90 * steps_per_epoch else 0.1)
        scales.append(optimizer.param_groups[0]["lr"] / (1e-4 * 0.25))
        assert scales[-1] == pytest.approx(scale)
        assert optimizer.param_groups[1]["lr"] == 0.0
        optimizer.step()
        scheduler.step()
    assert scales[90 * steps_per_epoch - 1] == pytest.approx(1.0)  # last update, epoch 90
    assert scales[90 * steps_per_epoch] == pytest.approx(0.1)    # first update, epoch 91
    assert scales[-1] == pytest.approx(0.1)  # No second drop, even after extending the run.


@pytest.mark.parametrize("kind", ["cosine", "step"])
@pytest.mark.parametrize("pause", [1, 10, 179, 180, 199, 205])
def test_scheduler_resume_preserves_lr_before_at_and_after_drop(tmp_path, kind, pause):
    optimizer = _scheduler_test_optimizer()
    kwargs = dict(total_steps=200, warmup_steps=10, scheduler_type=kind,
                  steps_per_epoch=2, step_drop_last_epochs=10, step_gamma=0.1)
    scheduler = build_scheduler(optimizer, **kwargs)
    scheduler.set_phase_scales(encoder=0.25, decoder=1.0)
    for _ in range(pause):
        optimizer.step()
        scheduler.step()
    path = tmp_path / "schedule.pt"
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    restored_optimizer = _scheduler_test_optimizer()
    # Deliberately different proposed horizon/gamma: a resume must retain the SAVED curve.
    restored = build_scheduler(
        restored_optimizer, total_steps=240, warmup_steps=12, scheduler_type=kind,
        steps_per_epoch=2, step_drop_last_epochs=5, step_gamma=0.2,
    )
    restored_optimizer.load_state_dict(state["optimizer"])
    restored.load_state_dict(state["scheduler"])
    assert restored.total_steps == 200 and restored.warmup_steps == 10
    for _ in range(pause, 230):
        assert [g["lr"] for g in optimizer.param_groups] == [g["lr"] for g in restored_optimizer.param_groups]
        optimizer.step()
        scheduler.step()
        restored_optimizer.step()
        restored.step()
    assert restored.state_dict() == scheduler.state_dict()


def test_scheduler_rejects_cross_type_resume_and_changed_update_count():
    optimizer = _scheduler_test_optimizer()
    cosine = build_scheduler(optimizer, total_steps=200, warmup_steps=10)
    step = build_scheduler(optimizer, total_steps=200, warmup_steps=10,
                           scheduler_type="step", steps_per_epoch=2)
    with pytest.raises(ValueError, match="non-cosine"):
        cosine.load_state_dict(step.state_dict())
    with pytest.raises(ValueError, match="non-step"):
        step.load_state_dict(cosine.state_dict())
    other_batching = build_scheduler(optimizer, total_steps=100, warmup_steps=5,
                                    scheduler_type="step", steps_per_epoch=1)
    with pytest.raises(ValueError, match="updates per epoch changed"):
        other_batching.load_state_dict(step.state_dict())


def test_scheduler_config_cli_defaults_and_invalid_settings():
    from copy import deepcopy
    from pathlib import Path
    from src.config import ConfigError, load_config, validate_config

    config = {"data": {"dataset_type": "dota", "image_size": 704}}
    validate_config(config)  # Old YAML without a scheduler/type still means cosine.
    for overrides in [
        {"type": "unknown"}, {"warmup_fraction": -0.1}, {"warmup_fraction": float("nan")},
        {"warmup_fraction": 1.0}, {"min_lr_ratio": 2.0}, {"step_gamma": 0.0},
        {"step_gamma": 1.0}, {"step_gamma": float("inf")}, {"step_gamma": True},
        {"step_drop_last_epochs": 0}, {"step_drop_last_epochs": 1.5},
        {"step_drop_last_epochs": True},
    ]:
        bad = deepcopy(config)
        bad["scheduler"] = overrides
        with pytest.raises(ConfigError, match="scheduler"):
            validate_config(bad)
    path = Path(__file__).resolve().parents[1] / "configs" / "generic_dota.yaml"
    actual = load_config(path, ["scheduler.type=step", "scheduler.step_drop_last_epochs=10",
                               "scheduler.step_gamma=0.1", "training.phases.encoder_pretrain.epochs=100"])
    assert actual["scheduler"]["type"] == "step"
    assert actual["training"]["phases"]["decoder_handoff"]["epochs"] == 30
    optimizer = _scheduler_test_optimizer()
    # The phase-specific length check happens at construction, not for unrelated phases.
    with pytest.raises(ValueError, match="selected phase"):
        build_scheduler(optimizer, total_steps=10, warmup_steps=1,
                        scheduler_type="step", steps_per_epoch=1, step_drop_last_epochs=10)
    with pytest.raises(ValueError, match="warmup"):
        build_scheduler(optimizer, total_steps=100, warmup_steps=95,
                        scheduler_type="step", steps_per_epoch=1, step_drop_last_epochs=10)


@pytest.mark.parametrize("kind", ["cosine", "step"])
def test_scheduler_in_real_trainer_accumulation_and_resume(tmp_path, monkeypatch, kind):
    """Real train() + AdamW + checkpoint path, with a tiny deterministic model/batch.

    Three microbatches at accumulation=2 make two updates per epoch, including
    the final partial accumulation. No dataset, CLIP, or MMCV is needed here.
    """
    import importlib
    from copy import deepcopy
    from types import SimpleNamespace
    from src.data.holdout import PROTOCOL
    trainer = importlib.import_module("src.engine.trainer")

    metadata = {"protocol": PROTOCOL, "fingerprint": "scheduler-only-test"}
    class Loader:
        def __init__(self, role):
            self.dataset = SimpleNamespace(role=role, split_metadata=metadata)
        def __len__(self):
            return 3
        def __iter__(self):
            for _ in range(3):
                yield torch.ones(1, 2), [], ["ship"]
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(2, 1)
            self.decoder = nn.Linear(1, 1)
        def forward(self, samples, captions, encoder_only=False):
            assert encoder_only
            return self.encoder(samples)
    class Criterion(nn.Module):
        def forward(self, outputs, targets, **kwargs):
            return {"loss_total": outputs.square().mean()}

    config = {
        "data": {"dataset_type": "dota", "image_size": 704},
        "optimizer": {"lr_main": 0.01, "weight_decay": 0.0},
        "scheduler": {"type": kind, "warmup_fraction": 0.25, "min_lr_ratio": 0.01,
                      "step_drop_last_epochs": 1, "step_gamma": 0.1},
        "training": {"device": "cpu", "precision": "fp32", "accumulation_steps": 2,
                     "gradient_clip_norm": 1.0, "print_every": 1000,
                     "phases": {"encoder_pretrain": {"epochs": 4}}},
    }
    monkeypatch.setattr(trainer, "validation_summary", lambda *a, **k: {
        "val_loss": 0.0, "encoder_span_mass": 0.5, "encoder_coarse_iou": 0.5,
        "seed_grounded_recall@300": 0.5,
    })
    traces = []
    original_builder = trainer.build_optimizer
    def record_optimizer(model, cfg):
        optimizer = original_builder(model, cfg)
        trace = []
        traces.append(trace)
        real_step = optimizer.step
        def recorded_step(*args, **kwargs):
            trace.append(optimizer.param_groups[0]["lr"])
            return real_step(*args, **kwargs)
        optimizer.step = recorded_step
        return optimizer
    monkeypatch.setattr(trainer, "build_optimizer", record_optimizer)
    def run(directory, resume=None):
        torch.manual_seed(12)
        trainer.train(model=Model(), criterion=Criterion(), train_loader=Loader("train"),
                      val_loader=Loader("val"), config=deepcopy(config),
                      output_dir=directory, phase_name="encoder_pretrain", resume=resume)

    run(tmp_path / "full")
    expected = torch.load(tmp_path / "full/encoder_pretrain/checkpoint_last.pt", weights_only=True)
    expected_lrs = traces[0]
    assert len(expected_lrs) == 8
    if kind == "step":
        assert expected_lrs == pytest.approx([0.005, 0.01, 0.01, 0.01, 0.01, 0.01, 0.001, 0.001])
        assert expected["scheduler"]["drop_step"] == 6

    class Interrupted(Exception):
        pass
    real_save = torch.save
    def stop_after_epoch_two(state, path, *args, **kwargs):
        real_save(state, path, *args, **kwargs)
        if str(path).endswith("checkpoint_last.pt") and state.get("phase_epoch") == 1:
            raise Interrupted
    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", stop_after_epoch_two)
        with pytest.raises(Interrupted):
            run(tmp_path / "resumed")
    resume_path = tmp_path / "resumed/encoder_pretrain/checkpoint_last.pt"
    if kind == "cosine":
        legacy = torch.load(resume_path, weights_only=True)
        legacy["scheduler"].pop("type")
        real_save(legacy, resume_path)  # The actual trainer must accept old cosine checkpoints.
    run(tmp_path / "resumed", resume=resume_path)
    actual = torch.load(resume_path, weights_only=True)
    assert traces[1] + traces[2] == expected_lrs
    assert actual["scheduler"] == expected["scheduler"]
    assert actual["global_step"] == expected["global_step"] == 8
    for key in expected["model"]:
        torch.testing.assert_close(actual["model"][key], expected["model"][key], rtol=0, atol=0)

    config["scheduler"]["type"] = "step" if kind == "cosine" else "cosine"
    with pytest.raises(ValueError, match="scheduler type"):
        run(tmp_path / "wrong_type", resume=resume_path)


def test_scheduler_step_without_warmup_drops_only_once_with_plain_optimizer():
    parameter = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scheduler = build_scheduler(
        optimizer, total_steps=6, warmup_steps=0, scheduler_type="step",
        steps_per_epoch=2, step_drop_last_epochs=1, step_gamma=0.1,
    )
    used_lrs = []
    for _ in range(10):
        used_lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert used_lrs == pytest.approx([0.1] * 4 + [0.01] * 6)


@pytest.mark.parametrize("cap", [5, 300, 500])
@pytest.mark.parametrize("per_token", [0, 1, 3])
def test_query_selection_retains_ranked_token_priority(cap, per_token):
    from src.models.queries.dynamic_queries import DynamicQuerySelector

    torch.manual_seed(31)
    scores = (torch.rand(351) * 10).round() / 10
    tokens = torch.randint(0, 11, (351,))
    valid = torch.rand(351) > 0.1
    indices = torch.nonzero(valid, as_tuple=False).flatten()
    ranked = indices[torch.argsort(scores[indices], descending=True)]
    expected = []
    if per_token:
        for token in dict.fromkeys(tokens[ranked].tolist()):
            expected.extend(ranked[tokens[ranked] == token][:per_token].tolist())
    expected = list(dict.fromkeys(expected + ranked.tolist()))[:cap]
    active = min(len(expected), cap, max(3, int((scores[ranked] >= 0.4).sum())))
    expected += [expected[-1]] * (cap - len(expected))
    selector = DynamicQuerySelector(max_queries=cap, min_queries=3,
                                    per_token_seed=per_token, score_threshold=0.4)
    actual, count = selector._select_one(scores, tokens, valid)
    assert actual.tolist() == expected
    assert count == active


def test_detection_recall_uses_global_budget_and_one_to_one_matching():
    from src.engine.evaluator import detection_recalls

    gt = {"annotations": [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
        {"image_id": 1, "category_id": 1, "bbox": [20, 20, 10, 10]},
        {"image_id": 1, "category_id": 2, "bbox": [40, 40, 10, 10], "ignore": 1},
    ]}
    predictions = [dict(image_id=1, category_id=1, bbox=[0, 0, 10, 10], score=1.)
                   for _ in range(100)]
    predictions.append(dict(image_id=1, category_id=1, bbox=[20, 20, 10, 10], score=0.5))
    actual = detection_recalls(gt, predictions)
    assert actual == {"detection_recall@100": 0.5,
                      "detection_recall@300": 1.0, "detection_recall@500": 1.0}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_diagnostic_phrase_export_matches_evaluator(dtype):
    from tools.diagnostic_testing import cache_score_mode, export_predictions, pack_stage

    caption = "a small vehicle"
    offsets = torch.tensor([[0, 0], [0, 1], [2, 7], [8, 15], [0, 0]])
    valid = torch.tensor([False, True, True, True, False])
    logits = torch.tensor([[-20, -4, 1.4, 1.1, -20, 0.9],
                           [-20, -4, 0.4, 0.2, -20, 1.8]], dtype=dtype)
    boxes = torch.tensor([[0.5, 0.5, 0.25, 0.25], [0.2, 0.2, 0.1, 0.1]], dtype=dtype)
    target = {"image_id": torch.tensor(8), "file_name": "chip.png",
              "boxes_abs": torch.tensor([[24., 24., 40., 40.]]),
              "labels": torch.tensor([0]), "difficulty": torch.tensor([0]),
              "phrase_spans": torch.tensor([[2, 15]])}
    stage = pack_stage(boxes, logits, torch.tensor([-3., 3.], dtype=dtype),
                       offsets, valid, caption, target, ("small vehicle",), 64,
                       torch.arange(2))
    acc = CocoHBBAccumulator(image_size=64, ontology_classes=("small vehicle",))
    acc.update(outputs={"pred_boxes": boxes[None], "pred_token_logits": logits[None],
                        "query_mask": torch.tensor([[True, True]]),
                        "text_offsets": offsets[None], "valid_token_mask": valid[None]},
               targets=[target], captions=[caption])
    exported = export_predictions([{"image_id": 8, "stages": {"decoder": stage}}],
                                  mode="phrase")
    assert exported == acc.predictions
    assert cache_score_mode({}) == "product"
    assert cache_score_mode({"scoring": "phrase"}) == "phrase"
    assert stage["phrase"][0] > stage["phrase"][1]
