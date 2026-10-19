"""Condition attention queries on reference coordinates and box sizes. Support reference RoPE and
the additive sine-position alternative.
"""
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
    """Prepare query content before deformable attention.

    In ``reference_rope`` mode, Q/K rotary transforms are applied inside the
    key-aware deformable operator where both query and sampled-key coordinates
    are available. This adapter only adds box-size conditioning for 4D decoder
    references. ``sine_2d`` retains the conventional additive encoding.
    """

    def __init__(
        self,
        d_model: int,
        *,
        mode: str = "reference_rope",
        rope_base: float = 100.0,
        rope_scale: float = 88.0,
    ) -> None:
        super().__init__()
        self.mode = mode
        # Stored here for configuration introspection; the actual RoPE module is
        # constructed by the attention operator.
        self.rope_base = float(rope_base)
        self.rope_scale = float(rope_scale)
        if mode == "reference_rope":
            self.sine = None
        elif mode == "sine_2d":
            self.sine = SineReferenceEmbedding(d_model)
        else:
            raise ValueError(f"Unknown position mode: {mode}")

        self.size_projection = nn.Sequential(
            nn.Linear(2, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.size_projection[-1].weight)
        nn.init.zeros_(self.size_projection[-1].bias)

    def forward(self, content: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if reference.shape[-1] not in {2, 4}:
            raise ValueError("Reference coordinates must be xy or cxcywh.")
        xy = reference[..., :2].clamp(0.0, 1.0)
        positioned = content if self.mode == "reference_rope" else content + self.sine(xy)
        if reference.shape[-1] == 4:
            positioned = positioned + self.size_projection(
                reference[..., 2:].clamp(0.0, 1.0)
            )
        return positioned
