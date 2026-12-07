# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Decoder box regression and region-text similarity heads."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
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


class TextSimilarityHead(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.projection = nn.Linear(d_model, d_model)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.bias = nn.Parameter(torch.tensor(-math.log(99.0)))

    def forward(
        self, queries: torch.Tensor, phrases: torch.Tensor, phrase_mask: torch.Tensor,
    ) -> torch.Tensor:
        regions = F.normalize(self.projection(queries).float(), dim=-1, eps=1e-6)
        phrases = F.normalize(phrases.float(), dim=-1, eps=1e-6)
        scale = self.logit_scale.clamp(max=math.log(100.0)).exp()
        logits = scale * (regions @ phrases.transpose(1, 2)) + self.bias
        return logits.masked_fill(~phrase_mask[:, None, :], 0.0)
