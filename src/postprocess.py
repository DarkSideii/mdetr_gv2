"""Decode open-vocabulary predictions using decoder token confidence.
Encoder objectness is retained for dynamic-query diagnostics only; learned queries
have no encoder seed objectness and return None for this diagnostic field.
"""
from __future__ import annotations

from typing import Any

import torch

from .losses.box_ops import normalized_cxcywh_to_absolute_xyxy


@torch.no_grad()
def postprocess_open_vocabulary(
    outputs: dict[str, Any],
    captions: list[str],
    *,
    image_size: int = 704,
    score_threshold: float = 0.0,
) -> list[list[dict[str, Any]]]:
    """Decode model outputs without targets, class IDs, or known phrase masks.

    The detector's grounding output remains a soft distribution over caption
    token positions. Each returned prediction includes its full valid-token
    score vector plus the highest-scoring token and character offset.
    """
    if len(captions) != outputs["pred_boxes"].shape[0]:
        raise ValueError("Caption batch does not match model outputs.")

    probabilities = outputs["pred_token_logits"].softmax(dim=-1)
    valid_token_mask = outputs["valid_token_mask"]
    offsets = outputs["text_offsets"]
    query_mask = outputs["query_mask"]
    objectness = (outputs["pred_objectness"].sigmoid()
                  if "pred_objectness" in outputs else None)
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
        scores = grounding_confidence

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
                    "objectness": (float(objectness[batch_index, query_index].item())
                                   if objectness is not None else None),
                    "grounding_confidence": float(grounding_confidence[query_index].item()),
                    "no_object_probability": float(probabilities[batch_index, query_index, -1].item()),
                    "top_token_index": token_index,
                    "top_character_span": (int(start), int(end)),
                    "top_token_text": caption[int(start):int(end)],
                    "token_scores": token_entries,
                }
            )

        predictions.sort(key=lambda item: item["score"], reverse=True)
        batch_predictions.append(predictions)
    return batch_predictions
