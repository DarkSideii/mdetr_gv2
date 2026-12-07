# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Build parameter-specific AdamW groups and phase-aware learning-rate schedules. Restore saved
schedule state without restarting its learning-rate curve.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import torch
from torch import nn

from ..config import get


def _no_weight_decay(name: str, parameter: nn.Parameter) -> bool:
    lowered = name.casefold()
    return (
        parameter.ndim < 2
        or lowered.endswith(".bias")
        or "norm" in lowered
        or "level_embed" in lowered
    )


def _parameter_side(name: str) -> str:
    return "decoder" if name.casefold().startswith("decoder.") else "encoder"


def _parameter_component(name: str) -> str:
    lowered = name.casefold()
    if "sampling_offsets" in lowered or "attention_weights" in lowered:
        return "deformable_projections"
    if lowered.startswith("backbone."):
        return "backbone"
    if lowered.startswith("text.clip."):
        return "text_encoder"
    if lowered.startswith("text.projection") or lowered.startswith("text.norm"):
        return "text_projection"
    if lowered.startswith("decoder."):
        return "decoder"
    if lowered.startswith("encoder."):
        return "encoder"
    if lowered.startswith("span_predictor."):
        return "span"
    if lowered.startswith("pan_neck.") or lowered == "region_text_logit_scale":
        return "neck"
    return "main"


def _lr_for_parameter(name: str, config: dict[str, Any]) -> float:
    lowered = name.casefold()
    if "sampling_offsets" in lowered or "attention_weights" in lowered:
        return float(get(config, "optimizer.lr_deformable_projections", 5e-5))
    if lowered.startswith("backbone."):
        return float(get(config, "optimizer.lr_backbone", 1e-5))
    if lowered.startswith("text.clip."):
        return float(get(config, "optimizer.lr_text_encoder", 1e-6))
    if lowered.startswith("text.projection") or lowered.startswith("text.norm"):
        return float(get(config, "optimizer.lr_text_projection", 5e-5))
    if "box_heads" in lowered or "phrase_heads" in lowered or lowered.startswith("span_predictor."):
        return float(get(config, "optimizer.lr_heads", 2e-4))
    return float(get(config, "optimizer.lr_main", 1e-4))


def build_optimizer(model: nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    groups: dict[tuple[str, str, float, float], list[nn.Parameter]] = defaultdict(list)
    weight_decay = float(get(config, "optimizer.weight_decay", 1e-4))

    # Build every parameter that is trainable in the configured model. The
    # trainer may temporarily freeze a whole side during a later phase; those
    # parameters remain in the optimizer so they can be unfrozen without
    # rebuilding optimizer state.
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lr = _lr_for_parameter(name, config)
        decay = 0.0 if _no_weight_decay(name, parameter) else weight_decay
        side = _parameter_side(name)
        component = _parameter_component(name)
        groups[(side, component, lr, decay)].append(parameter)

    parameter_groups = []
    for (side, component, lr, decay), parameters in sorted(groups.items()):
        parameter_groups.append(
            {
                "params": parameters,
                "lr": lr,
                "base_lr": lr,
                "phase_scale": 1.0,
                "side": side,
                "component": component,
                "weight_decay": decay,
            }
        )

    return torch.optim.AdamW(
        parameter_groups,
        betas=tuple(get(config, "optimizer.betas", [0.9, 0.999])),
        eps=float(get(config, "optimizer.eps", 1e-8)),
    )


class WarmupCosinePhaseScheduler:
    """Warmup/cosine scheduler with independent encoder/decoder phase scales."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_steps: int,
        warmup_steps: int,
        min_lr_ratio: float,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be positive.")
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative.")
        if not 0 <= min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be between 0 and 1.")
        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_lr_ratio = float(min_lr_ratio)
        self.step_count = 0
        self.refresh()

    def _global_scale(self) -> float:
        if self.warmup_steps > 0 and self.step_count < self.warmup_steps:
            return max(1e-8, float(self.step_count + 1) / self.warmup_steps)
        progress = (self.step_count - self.warmup_steps) / max(
            1,
            self.total_steps - self.warmup_steps,
        )
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def refresh(self) -> None:
        global_scale = self._global_scale()
        for group in self.optimizer.param_groups:
            base_lr = float(group.get("base_lr", group["lr"]))
            phase_scale = float(group.get("phase_scale", 1.0))
            group["lr"] = base_lr * global_scale * phase_scale

    def set_phase_scales(self, *, encoder: float, decoder: float) -> None:
        if encoder < 0 or decoder < 0:
            raise ValueError("Phase learning-rate scales must be non-negative.")
        for group in self.optimizer.param_groups:
            side = str(group.get("side", "encoder"))
            group["phase_scale"] = decoder if side == "decoder" else encoder
        self.refresh()

    def step(self) -> None:
        self.step_count += 1
        self.refresh()

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": "cosine",
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "step_count": self.step_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        # Restore cosine scheduling when the saved scheduler type is unspecified.
        if state.get("type", "cosine") != "cosine":
            raise ValueError("Cannot load a non-cosine state into the cosine scheduler.")
        self.total_steps = int(state.get("total_steps", self.total_steps))
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        self.min_lr_ratio = float(state.get("min_lr_ratio", self.min_lr_ratio))
        self.step_count = int(state.get("step_count", 0))
        self.refresh()


class ConstantPhaseScheduler(WarmupCosinePhaseScheduler):
    """Keep the learning rate constant after optional warmup."""

    def __init__(self, optimizer: torch.optim.Optimizer, *, total_steps: int, warmup_steps: int) -> None:
        super().__init__(optimizer, total_steps=total_steps, warmup_steps=warmup_steps, min_lr_ratio=1.0)

    def state_dict(self) -> dict[str, Any]:
        return {"type": "constant", "total_steps": self.total_steps,
                "warmup_steps": self.warmup_steps, "step_count": self.step_count}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("type") != "constant":
            raise ValueError("Cannot load a non-constant state into the constant scheduler.")
        total, warmup, count = state["total_steps"], state["warmup_steps"], state["step_count"]
        if (any(type(value) is not int for value in (total, warmup, count))
                or total <= 0 or warmup < 0 or count < 0):
            raise ValueError("Invalid constant scheduler state.")
        self.total_steps, self.warmup_steps, self.step_count = total, warmup, count
        self.refresh()


def _validate_step_schedule(
    total_steps: int, warmup_steps: int, drop_step: int,
    steps_per_epoch: int, gamma: float,
) -> None:
    for name, value in (
        ("total_steps", total_steps), ("warmup_steps", warmup_steps),
        ("drop_step", drop_step), ("steps_per_epoch", steps_per_epoch),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")
    if total_steps <= 0 or steps_per_epoch <= 0 or total_steps % steps_per_epoch:
        raise ValueError("Step scheduling requires a whole positive number of epochs.")
    if not 0 < drop_step < total_steps or drop_step % steps_per_epoch:
        raise ValueError("The LR drop must be on an epoch boundary inside the planned run.")
    if not 0 <= warmup_steps <= drop_step:
        raise ValueError("Step-scheduler warmup must finish no later than the LR drop.")
    if (
        isinstance(gamma, bool) or not isinstance(gamma, (int, float))
        or not math.isfinite(gamma) or not 0 < gamma < 1
    ):
        raise ValueError("step_gamma must be finite and strictly between 0 and 1.")


class WarmupStepPhaseScheduler(WarmupCosinePhaseScheduler):
    """Linear warmup, constant LR, then one drop for the final configured epochs.

    Reuses only the existing scheduler's update/phase-scale bookkeeping. The
    curve is not cosine. step_count counts completed optimizer-update boundaries;
    refresh() sets the LR for the NEXT update, including the epoch after the drop.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_steps: int,
        warmup_steps: int,
        drop_step: int,
        steps_per_epoch: int,
        gamma: float,
    ) -> None:
        _validate_step_schedule(total_steps, warmup_steps, drop_step, steps_per_epoch, gamma)
        self.drop_step = drop_step
        self.steps_per_epoch = steps_per_epoch
        self.gamma = float(gamma)
        # build_optimizer() supplies base_lr; also support a plain torch optimizer.
        for group in optimizer.param_groups:
            group.setdefault("base_lr", group["lr"])
        super().__init__(
            optimizer, total_steps=total_steps, warmup_steps=warmup_steps,
            min_lr_ratio=self.gamma,
        )

    def _global_scale(self) -> float:
        if self.warmup_steps > 0 and self.step_count < self.warmup_steps:
            return max(1e-8, float(self.step_count + 1) / self.warmup_steps)
        return self.gamma if self.step_count >= self.drop_step else 1.0

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": "step",
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "step_count": self.step_count,
            "drop_step": self.drop_step,
            "steps_per_epoch": self.steps_per_epoch,
            "gamma": self.gamma,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("type", "cosine") != "step":
            raise ValueError("Cannot load a non-step state into the step scheduler.")
        if state["steps_per_epoch"] != self.steps_per_epoch:
            raise ValueError(
                "Optimizer updates per epoch changed since the step checkpoint. "
                "Resume with the original data/batch/accumulation settings."
            )
        _validate_step_schedule(
            state["total_steps"], state["warmup_steps"], state["drop_step"],
            state["steps_per_epoch"], state["gamma"],
        )
        count = state["step_count"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("Saved scheduler step_count must be a non-negative integer.")
        self.total_steps = state["total_steps"]
        self.warmup_steps = state["warmup_steps"]
        self.drop_step = state["drop_step"]
        self.gamma = float(state["gamma"])
        self.min_lr_ratio = self.gamma
        self.step_count = count
        # Preserve the saved drop point, even if the requested total epochs grew.
        # A continuation never restarts warmup, raises LR, or adds a second drop.
        self.refresh()


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
    scheduler_type: str = "cosine",
    steps_per_epoch: int | None = None,
    step_drop_last_epochs: int = 10,
    step_gamma: float = 0.1,
) -> WarmupCosinePhaseScheduler:
    scheduler_type = str(scheduler_type).casefold()
    if scheduler_type == "cosine":
        return WarmupCosinePhaseScheduler(
            optimizer,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        )
    if scheduler_type == "constant":
        return ConstantPhaseScheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)
    if scheduler_type != "step":
        raise ValueError("scheduler.type must be 'constant', 'cosine' or 'step'.")
    if (
        isinstance(steps_per_epoch, bool) or not isinstance(steps_per_epoch, int)
        or steps_per_epoch <= 0
    ):
        raise ValueError("Step scheduling requires positive steps_per_epoch.")
    if (
        isinstance(step_drop_last_epochs, bool)
        or not isinstance(step_drop_last_epochs, int) or step_drop_last_epochs <= 0
        or step_drop_last_epochs * steps_per_epoch >= total_steps
    ):
        raise ValueError(
            "scheduler.step_drop_last_epochs must be a positive integer smaller "
            "than the selected phase's epoch count."
        )
    return WarmupStepPhaseScheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        drop_step=total_steps - step_drop_last_epochs * steps_per_epoch,
        steps_per_epoch=steps_per_epoch,
        gamma=step_gamma,
    )
