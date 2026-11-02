"""Convert class-agnostic decoder predictions into scored image-space boxes."""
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
    """Rank active queries by objectness without class or phrase assignment."""
    scores = outputs["pred_objectness_logits"].float().sigmoid()
    query_mask = outputs["query_mask"]
    if scores.shape != query_mask.shape or outputs["pred_boxes"].shape != (*query_mask.shape, 4):
        raise ValueError("Boxes, objectness, and query masks must share batch/query dimensions.")
    boxes = normalized_cxcywh_to_absolute_xyxy(outputs["pred_boxes"], image_size)
    boxes = boxes.clamp(0, image_size - 1)

    batch_predictions: list[list[dict[str, Any]]] = []
    for batch_index in range(boxes.shape[0]):
        active = torch.nonzero(query_mask[batch_index] & (scores[batch_index] >= score_threshold),
                               as_tuple=False).flatten()
        active = active[scores[batch_index, active].argsort(descending=True, stable=True)]
        batch_predictions.append([
            {"query_index": query_index, "box_xyxy": box, "score": score}
            for query_index, box, score in zip(
                active.tolist(), boxes[batch_index, active].tolist(), scores[batch_index, active].tolist(),
            )
        ])
    return batch_predictions
