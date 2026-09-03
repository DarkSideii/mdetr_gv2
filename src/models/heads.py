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


class SoftTokenHead(nn.Module):
    """Encoder phrase-token distribution plus a learned no-object slot."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.visual = nn.Linear(d_model, d_model)
        self.text = nn.Linear(d_model, d_model)
        self.no_object = nn.Linear(d_model, 1)

    def forward(self, memory: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:
        visual = torch.nn.functional.normalize(self.visual(memory), dim=-1)
        text = torch.nn.functional.normalize(self.text(text_tokens), dim=-1)
        token_logits = torch.einsum("bsc,btc->bst", visual, text) * math.sqrt(memory.shape[-1])
        return torch.cat((token_logits, self.no_object(memory)), dim=-1)


class EncoderProposalHead(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.objectness = nn.Linear(d_model, 1)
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
