"""Small CPU smoke tests for the current MDETR-Gv2 training interfaces.

Run from the repository root:
    python -m pytest tests/test_model_smoke.py -v

The assembled-model check uses the real visual PAN, encoder/decoder logic,
grounding, query selection, losses and postprocessing, but replaces the
pretrained backbone, CLIP text path and deformable-attention operator with
small test doubles. It requires no dataset or checkpoint downloads and does
not verify the real MMCV CUDA kernel or CLIP tokenizer.

All replacements are scoped to the test by pytest's monkeypatch fixture.
No training files, checkpoints or configurations are modified.
"""

import inspect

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


def _build_fake_model(monkeypatch):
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
        encoder_layers=3,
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


def test_encoder_pretraining_joint_training_and_metrics(monkeypatch):
    model_module, model = _build_fake_model(monkeypatch)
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
    encoder_losses["loss_total"].backward()
    assert model.proposal_head.objectness.weight.grad is not None
    assert model.encoder.layers[0].grounding_fusion.visual_query.weight.grad is not None
    assert model.decoder.layers[0].self_attention.in_proj_weight.grad is None

    # Joint training executes the decoder and updates both sides.
    model.zero_grad(set_to_none=True)
    outputs = model(samples, captions)
    assert outputs["pred_boxes"].shape == (2, 10, 4)
    assert outputs["pred_token_logits"].shape == (2, 10, 7)
    assert outputs["encoder_outputs"]["pred_token_logits"].shape[:2] == (2, 84)
    assert len(outputs["encoder_grounding_aux"]) == 2
    assert len(outputs["aux_outputs"]) == 1

    losses = criterion(
        outputs,
        targets,
        loss_scales=LossScales(encoder=0.5, decoder=1.0),
    )
    assert torch.isfinite(losses["loss_total"])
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
    with pytest.raises(ValueError, match="not the test directory"):
        training_split_metadata(training, validation)
