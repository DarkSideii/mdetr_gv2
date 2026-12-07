# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Position attention queries using 2D reference coordinates."""
from __future__ import annotations

import math

import torch
from torch import nn


class SineReferenceEmbedding(nn.Module):
    def __init__(self, d_model: int, temperature: float = 10_000.0) -> None:
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError("2D sine encoding requires d_model divisible by 4.")
        self.d_model = d_model
        self.temperature = float(temperature)
        self.projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        axis_features = self.d_model // 2
        dim_t = torch.arange(axis_features, dtype=xy.dtype, device=xy.device)
        dim_t = self.temperature ** (
            2 * torch.div(dim_t, 2, rounding_mode="floor") / axis_features
        )
        scaled = xy * (2 * math.pi)
        x = scaled[..., 0:1] / dim_t
        y = scaled[..., 1:2] / dim_t
        x = torch.stack((x[..., 0::2].sin(), x[..., 1::2].cos()), dim=-1).flatten(-2)
        y = torch.stack((y[..., 0::2].sin(), y[..., 1::2].cos()), dim=-1).flatten(-2)
        return self.projection(torch.cat((x, y), dim=-1))


class ReferencePositionAdapter(nn.Module):
    """Add projected positions from normalized reference coordinates."""

    def __init__(
        self,
        d_model: int,
    ) -> None:
        super().__init__()
        self.sine = SineReferenceEmbedding(d_model)

    def forward(self, content: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if reference.shape[-1] != 2:
            raise ValueError("Reference coordinates must be xy.")
        return content + self.sine(reference.clamp(0.0, 1.0))
