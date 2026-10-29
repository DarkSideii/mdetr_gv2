"""Two-phase plan and optional fine-tuning; exercise the real trainer on tiny CPU models."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from conftest import ROOT, source_module


@pytest.fixture(scope="module")
def plan():
    config = source_module("src/config.py", tag="plan_config")
    scales = source_module("src/losses/criterion.py", tag="plan_scales").LossScales
    optim = source_module("src/engine/optim.py", {"get": config.get}, tag="plan_optim")

    def check_split(checkpoint, expected):
        if checkpoint.get("data_split") != expected:
            raise ValueError("Checkpoint and current train/validation split differ.")

    trainer = source_module("src/engine/trainer.py", {
        "get": config.get, "LossScales": scales,
        "build_optimizer": optim.build_optimizer, "build_scheduler": optim.build_scheduler,
        "WarmupStepPhaseScheduler": optim.WarmupStepPhaseScheduler,
        "check_checkpoint_split": check_split,
        "training_split_metadata": lambda train, val: train.split_metadata,
        "move_targets_to_device": lambda targets, device: targets,
        "get_ontology": lambda name: SimpleNamespace(classes=("ship",)),
    }, tag="plan_trainer")
    return SimpleNamespace(config=config, trainer=trainer, optim=optim)


def minimal_config():
    return {"data": {"dataset_type": "dota", "image_size": 704}}


def test_two_core_phases_and_explicit_optional_stage(plan):
    t = plan.trainer
    assert t.PHASE_NAMES == ("encoder_pretrain", "joint", "localization")
    assert [p.name for p in t.build_training_phases({})] == ["encoder_pretrain", "joint"]
    assert [p.name for p in t.build_training_phases({}, include_optional=True)] == list(t.PHASE_NAMES)
    assert [t._previous_phase_name(p) for p in t.PHASE_NAMES] == [None, "encoder_pretrain", "joint"]
    with pytest.raises(ValueError, match="Unknown phase"):
        t.build_training_phase({}, "decoder_handoff")
    assert not hasattr(t, "_phase_loss_scales")


@pytest.mark.parametrize("name,epochs,number,aux", [
    ("encoder_pretrain", 200, 1, 0.), ("joint", 100, 2, 1.), ("localization", 10, 3, .5),
])
def test_phase_defaults_and_fixed_weights(plan, name, epochs, number, aux):
    phase = plan.trainer.build_training_phase({}, name)
    assert phase.epochs == epochs and phase.label.startswith(f"Phase {number} -")
    assert phase.encoder_trainable
    assert phase.decoder_trainable == (name != "encoder_pretrain")
    assert phase.loss_scales.auxiliary == aux
    assert not hasattr(phase, "auxiliary_start") and not hasattr(phase, "auxiliary_end")
    if name == "joint":
        assert phase.encoder_lr_scale == .25 and phase.decoder_lr_scale == 1.
        assert phase.loss_scales.encoder == .5 and phase.loss_scales.decoder == 1.
        assert phase.loss_scales.decoder_token == phase.loss_scales.decoder_l1 == phase.loss_scales.decoder_gsiou == 1.
        assert phase.coco_eval


@pytest.mark.parametrize("template", ["generic_dota.yaml", "generic_fair1m.yaml"])
def test_templates_follow_plan_and_detection_coefficients(plan, template):
    config = plan.config.load_config(ROOT / "configs" / template)
    assert config["scheduler"]["type"] == "step"
    assert config["scheduler"]["warmup_fraction"] == 0.
    assert "step_drop_last_epochs" not in config["scheduler"]
    assert "decoder_handoff" not in config["training"]["phases"]
    weights = config["loss"]["weights"]
    assert [weights[f"decoder_{key}"] for key in ("token", "l1", "gsiou", "auxiliary")] == [1., 5., 2., 1.]
    assert config["loss"]["matcher"] == {"token": 1., "l1": 5., "gsiou": 2.}
    assert config["loss"]["no_object_weight"] == .1
    assert not config["data"].get("synthetic")


@pytest.mark.parametrize("key,value", [
    ("training.phases.decoder_handoff", {}),
    ("training.phases.joint.auxiliary_start", .25),
    ("training.phases.joint.auxiliary_end", 1.),
    ("training.phases.localization.auxiliary_start", 1.),
    ("training.phases.joint.epochs", True),
    ("training.phases.joint.epochs", 2.5),
    ("training.phases.joint.encoder_lr_scale", float("nan")),
    ("training.phases.joint.auxiliary_scale", float("inf")),
])
def test_obsolete_and_invalid_settings_rejected(plan, key, value):
    config = minimal_config()
    plan.config._set_nested(config, key, value)
    with pytest.raises(plan.config.ConfigError):
        plan.config.validate_config(config)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2, 2)
        self.decoder = nn.Linear(2, 1)
        self.text = nn.Module()
        self.text.clip = nn.Linear(2, 2)
        self.text.clip.requires_grad_(False)

    def forward(self, samples, captions, encoder_only=False):
        features = self.encoder(samples)
        return features if encoder_only else self.decoder(features)


class TinyCriterion(nn.Module):
    def __init__(self):
        super().__init__()
        self.observed_scales = []

    def forward(self, output, targets, *, loss_scales):
        self.observed_scales.append(loss_scales)
        return {"loss_total": (output - 2.).square().mean()}


class TinyLoader:
    def __init__(self, role):
        self.dataset = SimpleNamespace(role=role, split_metadata={"fingerprint": "same-split"})

    def __len__(self):
        return 3

    def __iter__(self):
        for _ in range(3):
            yield torch.ones(1, 2), [], ["ship"]


def save_source(root, phase="encoder_pretrain"):
    torch.manual_seed(8)
    model = TinyModel()
    path = root / phase / "checkpoint_best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "criterion": {}, "phase": phase,
                "data_split": {"fingerprint": "same-split"},
                "config": {"training": {"phases": {"decoder_handoff": {"epochs": 30}}}}}, path)
    return path, deepcopy(model.state_dict())


def train_kwargs(root, phase="joint", **extra):
    config = minimal_config()
    config["training"] = {"device": "cpu", "precision": "fp32", "accumulation_steps": 2,
                          "print_every": 9999}
    return dict(model=TinyModel(), criterion=TinyCriterion(), train_loader=TinyLoader("train"),
                val_loader=TinyLoader("val"), config=config, output_dir=root, phase_name=phase, **extra)


@pytest.mark.parametrize("phase,drop_epoch", [("encoder_pretrain", 181), ("joint", 91), ("localization", 10)])
def test_trainer_resolves_default_lr_drop(plan, tmp_path, monkeypatch, phase, drop_epoch):
    previous = plan.trainer._previous_phase_name(phase)
    if previous:
        save_source(tmp_path, previous)
    class StopAfterScheduler(Exception):
        pass
    def capture(optimizer, **settings):
        scheduler = plan.optim.build_scheduler(optimizer, **settings)
        assert settings["scheduler_type"] == "step" and settings["warmup_steps"] == 0
        assert scheduler.drop_step // scheduler.steps_per_epoch + 1 == drop_epoch
        assert scheduler.gamma == .1
        raise StopAfterScheduler
    monkeypatch.setattr(plan.trainer, "build_scheduler", capture)
    with pytest.raises(StopAfterScheduler):
        plan.trainer.train(**train_kwargs(tmp_path, phase))


def test_joint_updates_both_sides_and_resumes_without_ramp(plan, tmp_path, monkeypatch):
    source, initial = save_source(tmp_path)
    preserved = source.read_bytes()
    args = train_kwargs(tmp_path)
    args["config"]["training"]["phases"] = {"joint": {"epochs": 3}}
    monkeypatch.setattr(plan.trainer, "validation_summary", lambda *a, **k: {"val_loss": 1., "AP": .2, "AP75": .1})
    real_save = torch.save
    class Pause(Exception):
        pass
    def stop_after_first(state, path, *a, **k):
        real_save(state, path, *a, **k)
        if str(path).endswith("checkpoint_best.pt") and state["phase_epoch"] == 0:
            raise Pause
    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", stop_after_first)
        with pytest.raises(Pause):
            plan.trainer.train(**args)
    last = tmp_path / "joint/checkpoint_last.pt"
    resume = train_kwargs(tmp_path, resume=last)
    resume["config"] = deepcopy(args["config"])
    plan.trainer.train(**resume)
    saved = torch.load(last, map_location="cpu", weights_only=True)
    assert source.read_bytes() == preserved
    assert saved["phase"] == "joint" and saved["global_step"] == 6
    assert saved["scheduler"]["drop_step"] == 4 and saved["scheduler"]["step_count"] == 6
    assert saved["primary_metric"] == {"name": "AP", "value": .2}
    assert (tmp_path / "joint/checkpoint_best.pt").exists()
    assert not (tmp_path / "decoder_handoff").exists()
    assert not (tmp_path / "localization").exists()
    for side in ("encoder", "decoder"):
        assert not torch.equal(initial[f"{side}.weight"], saved["model"][f"{side}.weight"])
    torch.testing.assert_close(initial["text.clip.weight"], saved["model"]["text.clip.weight"], rtol=0, atol=0)
    observed = args["criterion"].observed_scales + resume["criterion"].observed_scales
    assert len(observed) == 9 and all(s.encoder == .5 and s.auxiliary == 1. for s in observed)
    groups = saved["optimizer"]["param_groups"]
    assert {g["side"] for g in groups} == {"encoder", "decoder"}
    assert all(g["phase_scale"] == (.25 if g["side"] == "encoder" else 1.) for g in groups)


def test_phase_selection_metrics(plan):
    metrics = {"val_loss": .9, "AP": .2, "AP75": .1}
    expected = [("negative_val_loss", -.9), ("AP", .2), ("AP75", .1)]
    for name, result in zip(plan.trainer.PHASE_NAMES, expected):
        phase = plan.trainer.build_training_phase({}, name)
        assert plan.trainer._primary_metric(metrics, phase) == result
