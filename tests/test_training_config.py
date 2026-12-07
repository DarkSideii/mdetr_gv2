# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Verify generic configuration and phase learning-rate schedules."""
from pathlib import Path

import pytest
import torch

CONFIGS = tuple(sorted((Path(__file__).resolve().parents[1] / "configs").glob("generic_*.yaml")))


@pytest.mark.parametrize("config_path", CONFIGS, ids=lambda path: path.stem)
def test_generic_templates_build_current_losses_and_two_phases(config_path):
    from src.build import build_criterion
    from src.config import load_config
    from src.engine.trainer import PHASE_NAMES, build_training_phases

    config = load_config(config_path)
    criterion = build_criterion(config)
    for name, weight in config["loss"]["weights"].items():
        assert getattr(criterion, name + "_weight") == weight
    assert criterion.matcher.weights.phrase == config["loss"]["matcher"]["phrase"]
    assert criterion.focal_alpha == criterion.matcher.focal_alpha == config["loss"]["focal"]["alpha"]
    assert criterion.focal_gamma == criterion.matcher.focal_gamma == config["loss"]["focal"]["gamma"]
    assert criterion.matcher.weights.giou == config["loss"]["matcher"]["giou"]
    assert PHASE_NAMES == ("encoder_pretrain", "joint")
    first, joint = build_training_phases(config)
    assert [first.name, joint.name] == ["encoder_pretrain", "joint"]
    assert first.encoder_trainable and not first.decoder_trainable and not first.run_decoder
    assert first.loss_scales.encoder == 1 and first.loss_scales.decoder == 0
    assert joint.encoder_trainable and joint.decoder_trainable and joint.run_decoder and joint.coco_eval
    for phase in (first, joint):
        assert phase.epochs == config["training"]["phases"][phase.name]["epochs"]


def _scheduler(kind, *, epochs=50, tail=5, warmup=0):
    from src.engine.optim import build_scheduler

    optimizer = torch.optim.SGD([
        {"params": [torch.nn.Parameter(torch.ones(1))], "lr": 0.01,
         "base_lr": 0.01, "side": "encoder"},
        {"params": [torch.nn.Parameter(torch.ones(1))], "lr": 0.02,
         "base_lr": 0.02, "side": "decoder"},
    ])
    scheduler = build_scheduler(optimizer, total_steps=epochs * 3, warmup_steps=warmup,
                                scheduler_type=kind, steps_per_epoch=3,
                                step_drop_last_epochs=tail, step_gamma=0.1)
    scheduler.set_phase_scales(encoder=0.25, decoder=1)
    return optimizer, scheduler


@pytest.mark.parametrize("warmup", [0, 3])
def test_constant_scheduler_and_resume_keep_per_group_learning_rates(warmup):
    optimizer, scheduler = _scheduler("constant", warmup=warmup)
    for update in range(160):
        factor = min(1, (update + 1) / warmup) if warmup else 1
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
            [0.0025 * factor, 0.02 * factor])
        scheduler.step()
    restored_optimizer, restored = _scheduler("constant", warmup=warmup)
    restored.load_state_dict(scheduler.state_dict())
    assert restored.step_count == scheduler.step_count
    assert [group["lr"] for group in restored_optimizer.param_groups] == pytest.approx([0.0025, 0.02])
    restored.step()
    assert [group["lr"] for group in restored_optimizer.param_groups] == pytest.approx([0.0025, 0.02])


@pytest.mark.parametrize("epochs,tail", [(50, 5), (200, 20), (7, 2)])
def test_step_scheduler_drops_once_at_first_update_of_tail_epochs(epochs, tail):
    optimizer, scheduler = _scheduler("step", epochs=epochs, tail=tail)
    drop = (epochs - tail) * 3
    for update in range(epochs * 3 + 6):
        factor = 1 if update < drop else 0.1
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
            [0.0025 * factor, 0.02 * factor])
        scheduler.step()
    restored_optimizer, restored = _scheduler("step", epochs=epochs + 10, tail=tail)
    restored.load_state_dict(scheduler.state_dict())
    assert restored.drop_step == drop
    restored.step()
    assert [group["lr"] for group in restored_optimizer.param_groups] == pytest.approx([0.00025, 0.002])


def test_cli_overrides_control_queries_schedule_and_fixed_split(tmp_path):
    from src.config import load_config
    from src.engine.trainer import build_training_phase

    manifest = tmp_path / "fixed_split.json"
    config = load_config(CONFIGS[0], [
        "model.num_queries=17", "training.phases.joint.epochs=11", "scheduler.type=constant",
        f"data.holdout.manifest_path={manifest}", "data.synthetic.root=null",
        "data.synthetic.oversample_root=null",
    ])
    assert config["model"]["num_queries"] == 17
    assert build_training_phase(config, "joint").epochs == 11
    assert config["scheduler"]["type"] == "constant"
    assert config["data"]["holdout"]["manifest_path"] == str(manifest)
    assert config["data"]["synthetic"]["root"] is None
    assert config["data"]["synthetic"]["oversample_root"] is None


@pytest.mark.parametrize("override", [
    "model.unknown_option={}", "loss.unknown_option=1", "loss.unknown_section={}",
    "loss.matcher.unknown_cost=2.0", "loss.weights.unknown_weight=2.0",
    "training.phases.joint.unknown_scale=1.0", "training.phases.unknown_phase={}",
])
def test_unsupported_component_settings_are_rejected(override):
    from src.config import ConfigError, load_config

    with pytest.raises(ConfigError, match="Unsupported .* keys"):
        load_config(CONFIGS[0], [override])


@pytest.mark.parametrize("builder", ["model", "criterion", "phase"])
def test_direct_builders_validate_component_settings_before_loading_weights(builder):
    from src.build import build_criterion, build_model
    from src.config import ConfigError
    from src.engine.trainer import build_training_phase

    config = {"model": {"unknown_option": {}}}
    with pytest.raises(ConfigError, match="Unsupported model keys"):
        if builder == "model":
            build_model(config)
        elif builder == "criterion":
            build_criterion(config)
        else:
            build_training_phase(config, "joint")


def test_unsupported_training_phase_is_rejected():
    from src.config import load_config
    from src.engine.trainer import build_training_phase

    config = load_config(CONFIGS[0])
    with pytest.raises(ValueError, match="Unknown phase"):
        build_training_phase(config, "unknown_phase")


def test_focal_and_scheduler_gamma_remain_independent_configuration_parameters():
    from src.build import build_criterion
    from src.config import load_config

    config = load_config(CONFIGS[0], ["loss.focal.gamma=1.5", "scheduler.step_gamma=0.3"])
    criterion = build_criterion(config)
    assert criterion.focal_gamma == criterion.matcher.focal_gamma == 1.5
    assert config["scheduler"]["step_gamma"] == 0.3
