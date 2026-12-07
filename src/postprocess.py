# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Convert phrase-scored decoder predictions into image-space detections."""
from __future__ import annotations

from typing import Any

import torch

from .losses.box_ops import normalized_cxcywh_to_absolute_xyxy


@torch.no_grad()
def postprocess_detections(
    outputs: dict[str, Any],
    *,
    image_size: int,
    score_threshold: float = 0.0,
) -> list[list[dict[str, Any]]]:
    """Keep one detection per query, scored by its best valid phrase."""
    logits = outputs["pred_phrase_logits"]
    phrase_mask = outputs["phrase_mask"]
    query_mask = outputs["query_mask"]
    if (logits.ndim != 3 or logits.shape[:2] != query_mask.shape
            or phrase_mask.shape != (logits.shape[0], logits.shape[2])
            or outputs["pred_boxes"].shape != (*query_mask.shape, 4)):
        raise ValueError("Boxes, phrase logits, and masks have incompatible dimensions.")
    if not logits.shape[-1]:
        return [[] for _ in range(logits.shape[0])]
    probabilities = logits.float().sigmoid().masked_fill(~phrase_mask[:, None, :], -1.0)
    scores, phrase_indices = probabilities.max(-1)
    boxes = normalized_cxcywh_to_absolute_xyxy(outputs["pred_boxes"], image_size)
    boxes = boxes.clamp(0, image_size - 1)

    batch_predictions: list[list[dict[str, Any]]] = []
    for batch_index in range(boxes.shape[0]):
        if not phrase_mask[batch_index].any():
            batch_predictions.append([])
            continue
        active = torch.nonzero(query_mask[batch_index] & (scores[batch_index] >= score_threshold),
                               as_tuple=False).flatten()
        active = active[scores[batch_index, active].argsort(descending=True, stable=True)]
        batch_predictions.append([
            {"query_index": query_index, "box_xyxy": box, "score": score,
             "phrase_index": phrase_index}
            for query_index, box, score, phrase_index in zip(
                active.tolist(), boxes[batch_index, active].tolist(), scores[batch_index, active].tolist(),
                phrase_indices[batch_index, active].tolist(),
            )
        ])
    return batch_predictions
