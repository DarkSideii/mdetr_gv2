# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Build caption-span targets, decode BIO predictions, and pool selected tokens."""
from __future__ import annotations

import math
from typing import Any

import torch


def char_spans_to_token_mask(
    spans: torch.Tensor,
    offsets: torch.Tensor,
    valid_token_mask: torch.Tensor,
) -> torch.Tensor:
    """Map complete character spans to contiguous valid CLIP token masks."""
    if spans.ndim != 2 or spans.shape[-1] != 2:
        raise ValueError("spans must have shape [N, 2].")
    if offsets.ndim != 2 or offsets.shape[-1] != 2:
        raise ValueError("offsets must have shape [T, 2].")
    if valid_token_mask.shape != offsets.shape[:1]:
        raise ValueError("valid_token_mask must have shape [T].")
    if spans.is_floating_point() or spans.dtype == torch.bool:
        raise ValueError("Character spans must contain integer offsets.")
    spans = spans.to(device=offsets.device)
    if ((spans[:, 0] < 0) | (spans[:, 1] <= spans[:, 0])).any():
        raise ValueError("Character spans must have nonnegative starts and positive lengths.")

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
    if spans.shape[0]:
        first = overlap.long().argmax(-1)
        end = overlap.shape[1] - overlap.flip(-1).long().argmax(-1)
        incomplete = (offsets[first, 0] > spans[:, 0]) | (offsets[end - 1, 1] < spans[:, 1])
        if incomplete.any():
            raise ValueError(f"Phrase spans were truncated: {spans[incomplete].tolist()}")
        positions = torch.arange(offsets.shape[0], device=offsets.device)
        contiguous = (positions[None] >= first[:, None]) & (positions[None] < end[:, None])
        if not torch.equal(overlap, contiguous):
            raise ValueError("Phrase spans must map to contiguous valid caption tokens.")
    return overlap


def build_batch_token_targets(
    targets: list[dict[str, Any]],
    offsets: torch.Tensor,
    valid_token_mask: torch.Tensor,
) -> list[torch.Tensor]:
    if offsets.ndim != 3 or offsets.shape[-1] != 2:
        raise ValueError("offsets must have shape [B, T, 2].")
    if valid_token_mask.shape != offsets.shape[:2]:
        raise ValueError("valid_token_mask must have shape [B, T].")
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


def build_span_targets(
    targets: list[dict[str, Any]], offsets: torch.Tensor, valid_token_mask: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Return BIO labels and object-aligned, end-exclusive token spans."""
    masks = build_batch_token_targets(targets, offsets, valid_token_mask)
    labels = torch.zeros_like(valid_token_mask, dtype=torch.long).masked_fill(~valid_token_mask, -100)
    object_spans = []
    for batch_index, mask in enumerate(masks):
        if not mask.shape[0]:
            object_spans.append(offsets.new_empty((0, 2)))
            continue
        starts = mask.long().argmax(-1)
        ends = mask.shape[1] - mask.flip(-1).long().argmax(-1)
        spans = torch.stack((starts, ends), -1)
        object_spans.append(spans)
        unique = torch.unique(spans, dim=0, sorted=True)
        if len(unique) != len(torch.unique(targets[batch_index]["phrase_spans"], dim=0)):
            raise ValueError("Distinct character spans cannot share the same token span.")
        previous_end = 0
        for start, end in unique.tolist():
            if start < previous_end:
                raise ValueError("Overlapping object phrases cannot be represented by BIO tags.")
            labels[batch_index, start] = 1
            labels[batch_index, start + 1:end] = 2
            previous_end = end
    return labels, object_spans


@torch.no_grad()
def decode_spans(logits: torch.Tensor, valid_token_mask: torch.Tensor) -> list[torch.Tensor]:
    """Decode BIO tags; an inside tag after a gap starts a new phrase."""
    if logits.ndim != 3 or logits.shape[-1] != 3 or valid_token_mask.shape != logits.shape[:2]:
        raise ValueError("Expected BIO logits [B, T, 3] and valid_token_mask [B, T].")
    tags = logits.argmax(-1).masked_fill(~valid_token_mask, 0).cpu().tolist()
    decoded = []
    for row in tags:
        spans, start = [], None
        for index, tag in enumerate([*row, 0]):
            if tag != 2 and start is not None:
                spans.append((start, index))
                start = None
            if tag and start is None:
                start = index
        decoded.append(torch.tensor(spans, dtype=torch.long, device=logits.device).reshape(-1, 2))
    return decoded


@torch.no_grad()
def decode_candidate_spans(
    logits: torch.Tensor, valid_token_mask: torch.Tensor, *,
    max_candidate_spans: int, min_span_confidence: float,
) -> list[torch.Tensor]:
    """Select nonoverlapping BIO spans by their joint boundary-aware probability."""
    if logits.ndim != 3 or logits.shape[-1] != 3 or valid_token_mask.shape != logits.shape[:2]:
        raise ValueError("Expected BIO logits [B, T, 3] and valid_token_mask [B, T].")
    if valid_token_mask.dtype != torch.bool:
        raise ValueError("valid_token_mask must be boolean.")
    if (isinstance(max_candidate_spans, bool) or not isinstance(max_candidate_spans, int)
            or max_candidate_spans < 1):
        raise ValueError("max_candidate_spans must be a positive integer.")
    if not math.isfinite(min_span_confidence) or not 0 <= min_span_confidence <= 1:
        raise ValueError("min_span_confidence must be in [0, 1].")
    if not torch.isfinite(logits[valid_token_mask]).all():
        raise FloatingPointError("Non-finite caption-span logits.")

    batch, tokens = valid_token_mask.shape
    if not tokens:
        return [torch.empty((0, 2), dtype=torch.long, device=logits.device) for _ in range(batch)]
    probabilities = logits.float().masked_fill(~valid_token_mask[..., None], 0.0).softmax(-1)
    tiny = torch.finfo(probabilities.dtype).tiny
    log_probabilities = probabilities.clamp_min(tiny).log()
    zero = probabilities.new_zeros((batch, 1))
    positions = torch.arange(tokens, device=logits.device)
    interior = log_probabilities[:, None, :, 2].expand(-1, tokens, -1)
    interior = interior.masked_fill(positions[None, :] <= positions[:, None], 0.0).cumsum(-1)
    stop = probabilities[..., :2].sum(-1).clamp(tiny, 1.0).log().masked_fill(~valid_token_mask, 0.0)
    stop = torch.cat((stop, zero), dim=-1)
    # P(B at start) * product P(I inside) * P(not-I after the span).
    scores = log_probabilities[..., 1, None] + interior + stop[:, None, 1:]
    lengths = positions[None, :] - positions[:, None] + 1
    valid_prefix = torch.cat((valid_token_mask.new_zeros((batch, 1), dtype=torch.long),
                              valid_token_mask.long().cumsum(-1)), dim=-1)
    valid = ((lengths > 0)
             & (valid_prefix[:, None, 1:] - valid_prefix[:, :-1, None] == lengths))
    threshold = math.log(min_span_confidence) if min_span_confidence > 0 else -math.inf
    decoded = []
    for row, allowed in zip(scores, valid):
        candidates = torch.nonzero(allowed & (row >= threshold), as_tuple=False)
        order = row[candidates[:, 0], candidates[:, 1]].argsort(descending=True, stable=True)
        selected = []
        for start, last in candidates[order].cpu().tolist():
            end = last + 1
            if any(start < previous_end and previous_start < end
                   for previous_start, previous_end in selected):
                continue
            selected.append((start, end))
            if len(selected) == max_candidate_spans:
                break
        decoded.append(
            torch.tensor(selected, dtype=torch.long, device=logits.device).reshape(-1, 2)
        )
    return decoded


def match_candidate_spans(
    candidate_spans: list[torch.Tensor], object_spans: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Map each annotated object span to an exact candidate index, or -1 if absent."""
    if len(candidate_spans) != len(object_spans):
        raise ValueError("Candidate and object spans must have the same batch size.")
    indices = []
    for candidates, objects in zip(candidate_spans, object_spans):
        if any(spans.ndim != 2 or spans.shape[-1] != 2
               or spans.is_floating_point() or spans.dtype == torch.bool
               for spans in (candidates, objects)):
            raise ValueError("Candidate and object spans must be integer tensors [N, 2].")
        matched = torch.full((len(objects),), -1, dtype=torch.long, device=objects.device)
        if len(candidates) and len(objects):
            same = (objects[:, None] == candidates.to(objects.device)[None]).all(-1)
            matched = same.long().argmax(-1).masked_fill(~same.any(-1), -1)
        indices.append(matched)
    return indices


def pool_spans(
    text_features: torch.Tensor, spans: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean-pool only selected token ranges, padding the variable phrase count."""
    if text_features.ndim != 3 or len(spans) != text_features.shape[0]:
        raise ValueError("Expected text features [B, T, D] and one span tensor per caption.")
    batch, tokens, _ = text_features.shape
    count = max(1, max((len(value) for value in spans), default=0))
    ranges = torch.zeros((batch, count, 2), device=text_features.device, dtype=torch.long)
    valid = torch.zeros((batch, count), device=text_features.device, dtype=torch.bool)
    for index, selected in enumerate(spans):
        if selected.ndim != 2 or selected.shape[-1] != 2:
            raise ValueError("Token spans must have shape [P, 2].")
        if selected.is_floating_point() or selected.dtype == torch.bool:
            raise ValueError("Token spans must contain integer indices.")
        if ((selected[:, 0] < 0) | (selected[:, 1] > tokens)
                | (selected[:, 1] <= selected[:, 0])).any():
            raise ValueError("Token spans must be nonempty and within the caption.")
        ranges[index, :len(selected)] = selected.to(text_features.device)
        valid[index, :len(selected)] = True
    positions = torch.arange(tokens, device=text_features.device)
    selected = ((positions >= ranges[..., :1]) & (positions < ranges[..., 1:])) & valid.unsqueeze(-1)
    weights = selected.to(text_features.dtype)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
    return torch.bmm(weights, text_features), valid
