"""The original MDETR-G query convention: learned positions, zero target content.

Spatial points are derived by the decoder's ref_point_head. There is no learned
content table, 4D anchor table, class vocabulary, or encoder proposal selection.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class LearnedQueryBatch:
    content: torch.Tensor
    query_pos: torch.Tensor
    query_mask: torch.Tensor


class LearnedQueryInitializer(nn.Module):
    """Configurable learned query-position embeddings, shared across images."""

    def __init__(self, d_model: int, num_queries: int = 100) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError("d_model must be positive.")
        if isinstance(num_queries, bool) or not isinstance(num_queries, int) or num_queries < 1:
            raise ValueError("num_queries must be a positive integer.")
        self.num_queries = num_queries
        self.query_pos = nn.Embedding(self.num_queries, d_model)

    def forward(self, memory: torch.Tensor) -> LearnedQueryBatch:
        if memory.ndim != 3 or memory.shape[-1] != self.query_pos.embedding_dim:
            raise ValueError("memory must have shape [B,N,d_model].")
        if memory.device != self.query_pos.weight.device:
            raise ValueError("Query parameters and encoder memory must be on the same device.")
        positions = self.query_pos.weight.to(dtype=memory.dtype).unsqueeze(0)
        positions = positions.expand(memory.shape[0], -1, -1)
        active = torch.ones(positions.shape[:2], dtype=torch.bool, device=memory.device)
        return LearnedQueryBatch(torch.zeros_like(positions), positions, active)
