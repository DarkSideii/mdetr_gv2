"""Image-independent content and reference boxes for 100 open-vocabulary queries.

Only initialization changes. The shared deformable decoder still refines boxes
and predicts full caption-token distributions; there is no class vocabulary here.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class LearnedQueryBatch:
    content: torch.Tensor
    reference_boxes: torch.Tensor
    query_mask: torch.Tensor


class LearnedQueryInitializer(nn.Module):
    """Exactly 100 trainable content vectors and normalized cxcywh references.

    References are stored as unconstrained logits and bounded with sigmoid.
    Their initial centers are uniform in [0.05, 0.95], with width/height 0.1.
    All 100 queries are active. No proposal scores or caption/class lists are
    consulted. References are not detached here: the first decoder layer and
    its auxiliary loss must be able to train the initial boxes.
    """

    num_queries = 100

    def __init__(self, d_model: int) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError("d_model must be positive.")
        self.content = nn.Embedding(self.num_queries, d_model)
        self.reference_logits = nn.Embedding(self.num_queries, 4)
        with torch.no_grad():
            boxes = torch.full((self.num_queries, 4), 0.1)
            boxes[:, :2].uniform_(0.05, 0.95)
            self.reference_logits.weight.copy_(torch.logit(boxes))

    def forward(self, memory: torch.Tensor) -> LearnedQueryBatch:
        if memory.ndim != 3 or memory.shape[-1] != self.content.embedding_dim:
            raise ValueError("memory must have shape [B,N,d_model].")
        if memory.device != self.content.weight.device:
            raise ValueError("Query parameters and encoder memory must be on the same device.")
        batch = memory.shape[0]
        content = self.content.weight.to(dtype=memory.dtype).unsqueeze(0).expand(batch, -1, -1)
        boxes = self.reference_logits.weight.sigmoid().to(dtype=memory.dtype)
        boxes = boxes.unsqueeze(0).expand(batch, -1, -1)
        active = torch.ones(batch, self.num_queries, dtype=torch.bool, device=memory.device)
        return LearnedQueryBatch(content, boxes, active)
