from __future__ import annotations

import math

import torch
from torch import nn


def _rotate_pairs(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    even = x[..., 0::2]
    odd = x[..., 1::2]
    cos = angles.cos()
    sin = angles.sin()
    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class AxialReferenceRoPE2D(nn.Module):
    """
    Axial 2D RoPE applied from normalized reference coordinates.

    This follows the published 2D axial RoPE construction used in vision models.
    It is applied before the official deformable-attention operator, so no custom
    attention kernel is introduced.
    """

    def __init__(self, d_model: int, base: float = 10_000.0, coordinate_scale: float = 2 * math.pi):
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError("2D RoPE requires d_model divisible by 4.")
        axis_dim = d_model // 2
        inv_freq = 1.0 / (
            base ** (torch.arange(0, axis_dim, 2, dtype=torch.float32) / axis_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.axis_dim = axis_dim
        self.coordinate_scale = float(coordinate_scale)

    def forward(self, x: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        if x.shape[:-1] != xy.shape[:-1] or xy.shape[-1] != 2:
            raise ValueError("x must be [B,N,C] and xy must be [B,N,2].")
        x_axis, y_axis = x.split(self.axis_dim, dim=-1)
        angles_x = xy[..., 0:1] * self.coordinate_scale * self.inv_freq
        angles_y = xy[..., 1:2] * self.coordinate_scale * self.inv_freq
        return torch.cat((_rotate_pairs(x_axis, angles_x), _rotate_pairs(y_axis, angles_y)), dim=-1)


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
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / axis_features)
        scaled = xy * (2 * math.pi)
        x = scaled[..., 0:1] / dim_t
        y = scaled[..., 1:2] / dim_t
        x = torch.stack((x[..., 0::2].sin(), x[..., 1::2].cos()), dim=-1).flatten(-2)
        y = torch.stack((y[..., 0::2].sin(), y[..., 1::2].cos()), dim=-1).flatten(-2)
        return self.projection(torch.cat((x, y), dim=-1))


class ReferencePositionAdapter(nn.Module):
    """Shared positional path for encoder tokens and dynamic decoder boxes."""

    def __init__(
        self,
        d_model: int,
        *,
        mode: str = "reference_rope",
        rope_base: float = 10_000.0,
        rope_scale: float = 2 * math.pi,
    ) -> None:
        super().__init__()
        self.mode = mode
        if mode == "reference_rope":
            self.rope = AxialReferenceRoPE2D(d_model, rope_base, rope_scale)
            self.sine = None
        elif mode == "sine_2d":
            self.rope = None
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
        if self.mode == "reference_rope":
            positioned = self.rope(content, xy)
        else:
            positioned = content + self.sine(xy)
        if reference.shape[-1] == 4:
            positioned = positioned + self.size_projection(reference[..., 2:].clamp(0.0, 1.0))
        return positioned
