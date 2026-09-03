from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import nn
from torch.utils.data import DataLoader

from mdetr_gv2.data.phrase_token_targets import build_batch_token_targets
from mdetr_gv2.losses.box_ops import normalized_cxcywh_to_absolute_xyxy
from mdetr_gv2.utils import move_targets_to_device


def _class_token_masks(
    target: dict[str, Any],
    object_token_masks: torch.Tensor,
) -> dict[int, torch.Tensor]:
    combined: dict[int, torch.Tensor] = {}
    for object_index, class_id in enumerate(target["labels"].tolist()):
        mask = object_token_masks[object_index]
        combined[class_id] = combined.get(class_id, torch.zeros_like(mask)) | mask
    return combined


@torch.no_grad()
def evaluate(
    *,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    image_size: int,
    ontology_classes: tuple[str, ...],
    precision: str = "bf16",
) -> dict[str, float]:
    model.eval()
    ground_truth: dict[str, Any] = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": index + 1, "name": name}
            for index, name in enumerate(ontology_classes)
        ],
    }
    predictions: list[dict[str, Any]] = []
    annotation_id = 1

    for samples, targets, captions in loader:
        samples = samples.to(device)
        device_targets = move_targets_to_device(targets, device)
        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda" and precision == "bf16"
            else nullcontext()
        )
        with autocast:
            outputs = model(samples, captions)

        token_targets = build_batch_token_targets(
            device_targets,
            outputs["text_offsets"],
            outputs["valid_token_mask"],
        )
        probabilities = outputs["pred_token_logits"].softmax(dim=-1)
        abs_boxes = normalized_cxcywh_to_absolute_xyxy(outputs["pred_boxes"], image_size)
        abs_boxes = abs_boxes.clamp(0, image_size - 1)

        for batch_index, target in enumerate(device_targets):
            image_id = int(target["image_id"].item())
            ground_truth["images"].append(
                {
                    "id": image_id,
                    "file_name": target["file_name"],
                    "width": image_size,
                    "height": image_size,
                }
            )
            for box, class_id, difficulty in zip(
                target["boxes_abs"].cpu().tolist(),
                target["labels"].cpu().tolist(),
                target["difficulty"].cpu().tolist(),
            ):
                x0, y0, x1, y1 = box
                ground_truth["annotations"].append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": class_id + 1,
                        "bbox": [x0, y0, x1 - x0, y1 - y0],
                        "area": max(0.0, x1 - x0) * max(0.0, y1 - y0),
                        "iscrowd": 0,
                        "ignore": int(difficulty > 1),
                    }
                )
                annotation_id += 1

            class_masks = _class_token_masks(target, token_targets[batch_index])
            valid_queries = torch.nonzero(outputs["query_mask"][batch_index], as_tuple=False).flatten()
            for query_index in valid_queries.tolist():
                best_class = None
                best_phrase_score = -1.0
                for class_id, mask in class_masks.items():
                    phrase_score = float(
                        probabilities[batch_index, query_index, :-1][mask].sum().item()
                    )
                    if phrase_score > best_phrase_score:
                        best_phrase_score = phrase_score
                        best_class = class_id
                if best_class is None:
                    continue
                score = best_phrase_score * float(
                    outputs["pred_objectness"][batch_index, query_index].sigmoid().item()
                )
                x0, y0, x1, y1 = abs_boxes[batch_index, query_index].cpu().tolist()
                predictions.append(
                    {
                        "image_id": image_id,
                        "category_id": int(best_class) + 1,
                        "bbox": [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)],
                        "score": float(max(0.0, min(1.0, score))),
                    }
                )

    coco_gt = COCO()
    coco_gt.dataset = ground_truth
    coco_gt.createIndex()
    if not predictions:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "APS": 0.0, "APM": 0.0, "APL": 0.0}
    coco_dt = coco_gt.loadRes(predictions)
    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.stats
    return {
        "AP": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "APS": float(stats[3]),
        "APM": float(stats[4]),
        "APL": float(stats[5]),
    }
