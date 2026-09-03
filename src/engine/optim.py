from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import torch
from torch import nn

from mdetr_gv2.config import get


def _no_weight_decay(name: str, parameter: nn.Parameter) -> bool:
    lowered = name.casefold()
    return (
        parameter.ndim == 1
        or lowered.endswith(".bias")
        or "norm" in lowered
        or "level_embed" in lowered
    )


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
    if any(
        token in lowered
        for token in (
            "soft_token_head",
            "proposal_head",
            "query_selector",
            "box_heads",
        )
    ):
        return float(get(config, "optimizer.lr_heads", 2e-4))
    return float(get(config, "optimizer.lr_main", 1e-4))


def build_optimizer(model: nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    groups: dict[tuple[float, float], list[nn.Parameter]] = defaultdict(list)
    weight_decay = float(get(config, "optimizer.weight_decay", 1e-4))

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lr = _lr_for_parameter(name, config)
        decay = 0.0 if _no_weight_decay(name, parameter) else weight_decay
        groups[(lr, decay)].append(parameter)

    parameter_groups = [
        {"params": parameters, "lr": lr, "weight_decay": decay}
        for (lr, decay), parameters in sorted(groups.items())
    ]
    return torch.optim.AdamW(
        parameter_groups,
        betas=tuple(get(config, "optimizer.betas", [0.9, 0.999])),
        eps=float(get(config, "optimizer.eps", 1e-8)),
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")

    def scale(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-8, float(step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
