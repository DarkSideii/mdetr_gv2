"""Convert ground-truth character spans to valid caption-token masks. Reject spans that disappear
during tokenization or truncation.
"""
from __future__ import annotations

from typing import Any

import torch


def char_spans_to_token_mask(
    spans: torch.Tensor,
    offsets: torch.Tensor,
    valid_token_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Map N character spans to N x T CLIP token masks.

    A token is positive when its non-empty character interval overlaps a phrase interval.
    """
    if spans.ndim != 2 or spans.shape[-1] != 2:
        raise ValueError("spans must have shape [N, 2].")
    if offsets.ndim != 2 or offsets.shape[-1] != 2:
        raise ValueError("offsets must have shape [T, 2].")

    starts = offsets[:, 0].unsqueeze(0)
    ends = offsets[:, 1].unsqueeze(0)
    span_starts = spans[:, 0].unsqueeze(1)
    span_ends = spans[:, 1].unsqueeze(1)

    overlap = (ends > span_starts) & (starts < span_ends)
    overlap &= (ends > starts)
    overlap &= valid_token_mask.unsqueeze(0)

    missing = ~overlap.any(dim=1)
    if missing.any():
        bad = spans[missing].tolist()
        raise ValueError(f"Phrase spans did not map to any CLIP BPE token: {bad}")
    return overlap


def build_batch_token_targets(
    targets: list[dict[str, Any]],
    offsets: torch.Tensor,
    valid_token_mask: torch.Tensor,
) -> list[torch.Tensor]:
    if offsets.shape[0] != len(targets):
        raise ValueError("Text batch and target batch have different sizes.")
    output: list[torch.Tensor] = []
    for batch_index, target in enumerate(targets):
        output.append(
            char_spans_to_token_mask(
                target["phrase_spans"].to(offsets.device),
                offsets[batch_index],
                valid_token_mask[batch_index],
            )
        )
    return output
