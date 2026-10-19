"""Select image-dependent decoder seeds from dense encoder proposals. Preserve token diversity,
score-based active counts, and padded-query masks without NMS.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class DynamicQueryBatch:
    content: torch.Tensor
    reference_boxes: torch.Tensor
    encoder_token_logits: torch.Tensor
    objectness_logits: torch.Tensor
    grounding_confidence: torch.Tensor
    seed_scores: torch.Tensor
    indices: torch.Tensor
    query_mask: torch.Tensor


class DynamicQuerySelector(nn.Module):
    """Image/caption-conditioned encoder seeds; no class vocabulary or NMS."""

    def __init__(self, *, max_queries: int = 500, min_queries: int = 50,
                 score_threshold: float = 0.05, per_token_seed: int = 1) -> None:
        super().__init__()
        if not 1 <= min_queries <= max_queries:
            raise ValueError("Require 1 <= min_queries <= max_queries.")
        self.max_queries, self.min_queries = max_queries, min_queries
        self.score_threshold = float(score_threshold)
        self.per_token_seed = max(0, int(per_token_seed))

    @staticmethod
    def _gather(source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return source.gather(1, indices.unsqueeze(-1).expand(*indices.shape, source.shape[-1]))

    def _select_one(self, score: torch.Tensor, token_id: torch.Tensor,
                    candidate_mask: torch.Tensor) -> tuple[torch.Tensor, int]:
        valid = torch.nonzero(candidate_mask, as_tuple=False).flatten()
        if not valid.numel():
            raise ValueError("No valid encoder candidates are available.")
        ranked = valid[torch.argsort(score[valid], descending=True)]
        chosen: list[int] = []
        seen: set[int] = set()
        ranked_indices = ranked.tolist()
        if self.per_token_seed:
            token_groups: dict[int, list[int]] = {}
            for index, token in zip(ranked_indices, token_id[ranked].tolist()):
                group = token_groups.setdefault(token, [])
                if len(group) < self.per_token_seed:
                    group.append(index)
            for group in token_groups.values():
                for index in group:
                    if index not in seen:
                        chosen.append(index)
                        seen.add(index)
                    if len(chosen) >= self.max_queries:
                        break
                if len(chosen) >= self.max_queries:
                    break
        for index in ranked_indices:
            if len(chosen) >= self.max_queries:
                break
            if index not in seen:
                chosen.append(index)
                seen.add(index)
        above_threshold = int((score[ranked] >= self.score_threshold).sum().item())
        count = min(len(chosen), self.max_queries, max(self.min_queries, above_threshold))
        chosen.extend([chosen[-1]] * (self.max_queries - len(chosen)))
        return torch.tensor(chosen, device=score.device, dtype=torch.long), count

    def forward(self, *, memory: torch.Tensor, proposal_boxes: torch.Tensor,
                token_logits: torch.Tensor, objectness_logits: torch.Tensor,
                memory_padding_mask: torch.Tensor, valid_token_mask: torch.Tensor) -> DynamicQueryBatch:
        text_length = valid_token_mask.shape[1]
        masked = token_logits[..., :text_length].masked_fill(
            ~valid_token_mask[:, None, :], torch.finfo(token_logits.dtype).min,
        )
        probability = torch.cat((masked, token_logits[..., -1:]), -1).softmax(-1)
        confidence, token_id = probability[..., :text_length].max(-1)
        scores = (objectness_logits.sigmoid() * confidence).masked_fill(memory_padding_mask, -1.0)
        selected, counts = [], []
        for b in range(memory.shape[0]):
            indices, count = self._select_one(scores[b], token_id[b], ~memory_padding_mask[b])
            selected.append(indices)
            counts.append(count)
        indices = torch.stack(selected)
        query_mask = (torch.arange(self.max_queries, device=memory.device)[None, :]
                      < torch.tensor(counts, device=memory.device)[:, None])
        return DynamicQueryBatch(
            content=self._gather(memory, indices), reference_boxes=self._gather(proposal_boxes, indices),
            encoder_token_logits=self._gather(token_logits, indices),
            objectness_logits=objectness_logits.gather(1, indices),
            grounding_confidence=confidence.gather(1, indices), seed_scores=scores.gather(1, indices),
            indices=indices, query_mask=query_mask,
        )
