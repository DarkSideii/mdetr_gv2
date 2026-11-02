"""Associate decoded boxes with spatial caption-token predictions from the PAN."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .losses.box_ops import box_cxcywh_to_xyxy, normalized_cxcywh_to_absolute_xyxy


@torch.no_grad()
def box_token_probabilities(outputs: dict[str, Any]) -> torch.Tensor:
    """Pool a 3x3 interior grid per box across the fused pyramid, excluding padding."""
    pan = outputs["pan_outputs"]
    logits = pan["pred_token_logits"].float()
    valid = outputs["valid_token_mask"]
    logits = torch.cat((logits[..., :-1].masked_fill(~valid[:, None, :], -torch.inf),
                        logits[..., -1:]), dim=-1)
    probabilities = logits.softmax(-1) * pan["query_mask"].unsqueeze(-1)
    boxes = box_cxcywh_to_xyxy(outputs["pred_boxes"].float()).clamp(0.0, 1.0)
    axis = (torch.arange(3, device=boxes.device, dtype=boxes.dtype) + 0.5) / 3
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    offsets = torch.stack((x, y), -1).reshape(1, 1, 9, 2)
    points = boxes[:, :, None, :2] + offsets * (boxes[:, :, None, 2:] - boxes[:, :, None, :2])
    pooled = probabilities.new_zeros((*boxes.shape[:2], probabilities.shape[-1]))
    start = 0
    for level, (height, width) in enumerate(pan["feature_shapes"]):
        size = height * width
        level_probabilities = probabilities[:, start:start + size].transpose(1, 2).reshape(
            probabilities.shape[0], probabilities.shape[-1], height, width,
        )
        grid = points * pan["valid_ratios"][:, None, level:level + 1, :] * 2 - 1
        sampled = F.grid_sample(level_probabilities, grid, align_corners=False)
        pooled += sampled.sum(-1).transpose(1, 2)
        start += size
    total = pooled.sum(-1, keepdim=True)
    pooled = pooled / total.clamp_min(1e-12)
    pooled[..., -1] += (total.squeeze(-1) == 0).to(pooled.dtype)
    return pooled


@torch.no_grad()
def postprocess_open_vocabulary(
    outputs: dict[str, Any],
    captions: list[str],
    *,
    image_size: int = 704,
    score_threshold: float = 0.0,
) -> list[list[dict[str, Any]]]:
    """Combine class-agnostic objectness with box-aligned PAN token probabilities."""
    if len(captions) != outputs["pred_boxes"].shape[0]:
        raise ValueError("Caption batch does not match model outputs.")

    probabilities = box_token_probabilities(outputs)
    objectness = outputs["pred_objectness_logits"].float().sigmoid()
    valid_token_mask = outputs["valid_token_mask"]
    offsets = outputs["text_offsets"]
    query_mask = outputs["query_mask"]
    boxes = normalized_cxcywh_to_absolute_xyxy(outputs["pred_boxes"], image_size)
    boxes = boxes.clamp(0, image_size - 1)

    batch_predictions: list[list[dict[str, Any]]] = []
    for batch_index, caption in enumerate(captions):
        valid_tokens = valid_token_mask[batch_index]
        token_probability = probabilities[batch_index, :, :-1].masked_fill(
            ~valid_tokens[None, :],
            0.0,
        )
        grounding_confidence, top_token = token_probability.max(dim=-1)
        scores = objectness[batch_index] * grounding_confidence

        predictions: list[dict[str, Any]] = []
        active_queries = torch.nonzero(query_mask[batch_index], as_tuple=False).flatten()
        valid_indices = torch.nonzero(valid_tokens, as_tuple=False).flatten().tolist()
        token_offsets = offsets[batch_index].tolist()
        for query_index in active_queries.tolist():
            score = float(scores[query_index].item())
            if score < score_threshold:
                continue

            token_index = int(top_token[query_index].item())
            start, end = token_offsets[token_index]
            token_entries = [
                {
                    "token_index": int(index),
                    "character_span": tuple(int(value) for value in token_offsets[index]),
                    "score": float(token_probability[query_index, index].item()),
                }
                for index in valid_indices
            ]
            predictions.append(
                {
                    "query_index": query_index,
                    "box_xyxy": [float(value) for value in boxes[batch_index, query_index].tolist()],
                    "score": score,
                    "grounding_confidence": float(grounding_confidence[query_index].item()),
                    "no_object_probability": float(1.0 - objectness[batch_index, query_index].item()),
                    "top_token_index": token_index,
                    "top_character_span": (int(start), int(end)),
                    "top_token_text": caption[int(start):int(end)],
                    "token_scores": token_entries,
                }
            )

        predictions.sort(key=lambda item: item["score"], reverse=True)
        batch_predictions.append(predictions)
    return batch_predictions
