"""Build prediction MLPs and the dense encoder proposal head. Predict objectness and coarse
reference boxes from encoder memory.
"""
from __future__ import annotations

import math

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


class EncoderProposalHead(nn.Module):
    """Dense foreground confidence and coarse HBB prediction."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.objectness = nn.Linear(d_model, 1)
        foreground_prior = 0.01
        nn.init.constant_(
            self.objectness.bias,
            math.log(foreground_prior / (1.0 - foreground_prior)),
        )
        self.box = MLP(d_model, d_model, 4, 3)
        nn.init.zeros_(self.box.layers[-1].weight)
        nn.init.zeros_(self.box.layers[-1].bias)

    @staticmethod
    def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        x = x.clamp(min=eps, max=1 - eps)
        return torch.log(x / (1 - x))

    def forward(
        self,
        memory: torch.Tensor,
        base_coordinates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.box(memory)
        centers = torch.sigmoid(self.inverse_sigmoid(base_coordinates) + raw[..., :2])
        sizes = torch.sigmoid(raw[..., 2:])
        return self.objectness(memory).squeeze(-1), torch.cat((centers, sizes), dim=-1)
