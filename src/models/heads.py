"""Prediction MLPs and dense encoder box supervision."""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        dimensions = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(
            nn.Linear(dimensions[index], dimensions[index + 1])
            for index in range(num_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index + 1 < len(self.layers):
                x = torch.relu(x)
        return x


class EncoderBoxHead(nn.Module):
    """Coarse boxes for encoder matching; not decoder query initialization."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.box = MLP(d_model, d_model, 4, 3)
        nn.init.zeros_(self.box.layers[-1].weight)
        nn.init.zeros_(self.box.layers[-1].bias)

    def forward(self, memory: torch.Tensor, base_coordinates: torch.Tensor) -> torch.Tensor:
        raw = self.box(memory)
        xy = base_coordinates.clamp(1e-5, 1 - 1e-5)
        centers = torch.sigmoid(torch.log(xy / (1 - xy)) + raw[..., :2])
        return torch.cat((centers, raw[..., 2:].sigmoid()), dim=-1)
