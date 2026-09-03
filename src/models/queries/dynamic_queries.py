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
    """Create padded decoder queries from open-vocabulary dense encoder candidates."""

    def __init__(
        self,
        *,
        max_queries: int = 300,
        min_queries: int = 50,
        score_threshold: float = 0.05,
        per_token_seed: int = 1,
    ) -> None:
        super().__init__()
        if not 1 <= min_queries <= max_queries:
            raise ValueError("Require 1 <= min_queries <= max_queries.")
        self.max_queries = max_queries
        self.min_queries = min_queries
        self.score_threshold = float(score_threshold)
        self.per_token_seed = max(0, int(per_token_seed))

    @staticmethod
    def _gather(source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        expansion = indices.unsqueeze(-1).expand(*indices.shape, source.shape[-1])
        return source.gather(1, expansion)

    def _select_one(
        self,
        score: torch.Tensor,
        token_id: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        valid_indices = torch.nonzero(candidate_mask, as_tuple=False).flatten()
        if valid_indices.numel() == 0:
            raise ValueError("No valid encoder candidates are available.")

        ranked = valid_indices[torch.argsort(score[valid_indices], descending=True)]
        chosen: list[int] = []
        chosen_set: set[int] = set()

        if self.per_token_seed:
            ordered_tokens = token_id[ranked].tolist()
            for token in dict.fromkeys(ordered_tokens):
                token_ranked = ranked[token_id[ranked] == token]
                for index in token_ranked[: self.per_token_seed].tolist():
                    if index not in chosen_set:
                        chosen.append(index)
                        chosen_set.add(index)
                    if len(chosen) >= self.max_queries:
                        break
                if len(chosen) >= self.max_queries:
                    break

        for index in ranked.tolist():
            if index not in chosen_set:
                chosen.append(index)
                chosen_set.add(index)
            if len(chosen) >= self.max_queries:
                break

        above_threshold = int((score[ranked] >= self.score_threshold).sum().item())
        count = min(self.max_queries, max(self.min_queries, above_threshold))
        count = min(count, len(chosen))
        chosen = chosen[: self.max_queries]

        if len(chosen) < self.max_queries:
            chosen.extend([chosen[-1]] * (self.max_queries - len(chosen)))
        return torch.tensor(chosen, device=score.device, dtype=torch.long), count

    def forward(
        self,
        *,
        memory: torch.Tensor,
        proposal_boxes: torch.Tensor,
        token_logits: torch.Tensor,
        objectness_logits: torch.Tensor,
        memory_padding_mask: torch.Tensor,
        valid_token_mask: torch.Tensor,
    ) -> DynamicQueryBatch:
        batch, _, _ = memory.shape
        text_length = valid_token_mask.shape[1]
        masked_token_logits = token_logits[..., :text_length].masked_fill(
            ~valid_token_mask[:, None, :],
            torch.finfo(token_logits.dtype).min,
        )
        full_logits = torch.cat((masked_token_logits, token_logits[..., -1:]), dim=-1)
        full_probability = full_logits.softmax(dim=-1)
        grounding_confidence, token_id = full_probability[..., :text_length].max(dim=-1)
        score = objectness_logits.sigmoid() * grounding_confidence
        score = score.masked_fill(memory_padding_mask, -1.0)

        all_indices: list[torch.Tensor] = []
        counts: list[int] = []
        for batch_index in range(batch):
            indices, count = self._select_one(
                score[batch_index],
                token_id[batch_index],
                ~memory_padding_mask[batch_index],
            )
            all_indices.append(indices)
            counts.append(count)

        indices = torch.stack(all_indices, dim=0)
        ranks = torch.arange(self.max_queries, device=memory.device).unsqueeze(0)
        query_mask = ranks < torch.tensor(counts, device=memory.device).unsqueeze(1)

        return DynamicQueryBatch(
            content=self._gather(memory, indices),
            reference_boxes=self._gather(proposal_boxes, indices),
            encoder_token_logits=self._gather(token_logits, indices),
            objectness_logits=objectness_logits.gather(1, indices),
            grounding_confidence=grounding_confidence.gather(1, indices),
            seed_scores=score.gather(1, indices),
            indices=indices,
            query_mask=query_mask,
        )
