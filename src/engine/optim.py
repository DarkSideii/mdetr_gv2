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
        parameter.ndim == 1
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
    if lowered.startswith("proposal_head."):
        return "encoder_heads"
    if lowered.startswith("decoder."):
        return "decoder"
    if lowered.startswith("encoder."):
        return "encoder"
    if lowered.startswith("fusion."):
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
    if lowered.startswith("proposal_head.") or "box_heads" in lowered:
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
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "step_count": self.step_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.total_steps = int(state.get("total_steps", self.total_steps))
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        self.min_lr_ratio = float(state.get("min_lr_ratio", self.min_lr_ratio))
        self.step_count = int(state.get("step_count", 0))
        self.refresh()


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> WarmupCosinePhaseScheduler:
    return WarmupCosinePhaseScheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
    )
