# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Seed random generators, move target tensors, and count parameters. Share these utilities across
training and evaluation.
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_targets_to_device(
    targets: list[dict[str, Any]],
    device: torch.device,
) -> list[dict[str, Any]]:
    moved: list[dict[str, Any]] = []
    for target in targets:
        output: dict[str, Any] = {}
        for key, value in target.items():
            output[key] = value.to(device) if torch.is_tensor(value) else value
        moved.append(output)
    return moved


def trainable_parameter_count(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable
