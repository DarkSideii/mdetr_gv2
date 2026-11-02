"""Caption-phrase COCO evaluation and confidence-ranked one-to-one recall."""
from __future__ import annotations

import io
from collections import defaultdict
from contextlib import nullcontext, redirect_stdout
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..data.captions import find_phrase_spans
from ..data.phrase_token_targets import char_spans_to_token_mask
from ..losses.box_ops import normalized_cxcywh_to_absolute_xyxy
from ..postprocess import box_token_probabilities
from ..utils import move_targets_to_device

_COCO_KEYS = ("AP", "AP50", "AP75", "APS", "APM", "APL")


def build_caption_class_token_masks(
    caption: str, ontology_classes: Sequence[str], offsets: torch.Tensor,
    valid_token_mask: torch.Tensor,
) -> dict[int, torch.Tensor]:
    masks = {}
    for class_id, phrase in enumerate(ontology_classes):
        spans = find_phrase_spans(caption, phrase)
        if spans:
            span_tensor = torch.tensor(spans, dtype=torch.int64, device=offsets.device)
            masks[class_id] = char_spans_to_token_mask(span_tensor, offsets, valid_token_mask).any(0)
    return masks


def detection_recalls(
    ground_truth: dict[str, Any], predictions: list[dict[str, Any]],
    *, iou_threshold: float = 0.5, max_detections: int = 100,
) -> dict[str, float]:
    """Top-query-count, class-aware one-to-one recall; not COCO AR."""
    if isinstance(max_detections, bool) or not isinstance(max_detections, int) or max_detections < 1:
        raise ValueError("max_detections must be a positive integer.")
    gt_by_image, pred_by_image = defaultdict(list), defaultdict(list)
    for gt in ground_truth["annotations"]:
        if not gt.get("iscrowd", 0) and not gt.get("ignore", 0):
            gt_by_image[gt["image_id"]].append(gt)
    for prediction in predictions:
        pred_by_image[prediction["image_id"]].append(prediction)
    hits = total = 0
    for image_id, truth in gt_by_image.items():
        total += len(truth)
        boxes = np.array([item["bbox"] for item in truth], dtype=np.float64)
        boxes[:, 2:] += boxes[:, :2]
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        labels = np.array([item["category_id"] for item in truth])
        used = np.zeros(len(truth), dtype=bool)
        ranked = sorted(pred_by_image[image_id], key=lambda item: -item["score"])[:max_detections]
        for prediction in ranked:
            x, y, w, h = prediction["bbox"]
            wh = np.maximum(0.0, np.minimum(boxes[:, 2:], [x + w, y + h])
                            - np.maximum(boxes[:, :2], [x, y]))
            intersection = wh[:, 0] * wh[:, 1]
            overlap = intersection / np.maximum(area + max(0.0, w) * max(0.0, h) - intersection, 1e-12)
            eligible = (~used) & (labels == prediction["category_id"]) & (overlap >= iou_threshold)
            if eligible.any():
                used[int(np.where(eligible, overlap, -1.0).argmax())] = True
                hits += 1
    return {f"detection_recall@{max_detections}": hits / total if total else 0.0}


class CocoHBBAccumulator:
    """Map token predictions to categories only for evaluation, outside the model."""

    def __init__(
        self, *, image_size: int, ontology_classes: Sequence[str], iou_threshold: float = 0.5,
    ) -> None:
        self.image_size = int(image_size)
        self.ontology_classes = tuple(ontology_classes)
        self.iou_threshold = float(iou_threshold)
        if not 0 < self.iou_threshold <= 1:
            raise ValueError("Recall IoU threshold must be in (0, 1].")
        self.ground_truth: dict[str, Any] = {
            "images": [], "annotations": [], "categories": [
                {"id": index + 1, "name": name} for index, name in enumerate(self.ontology_classes)
            ],
        }
        self.predictions: list[dict[str, Any]] = []
        self.annotation_id = 1
        self.num_queries: int | None = None

    def update(
        self, *, outputs: dict[str, Any], targets: list[dict[str, Any]], captions: list[str],
        token_probabilities: torch.Tensor | None = None,
    ) -> None:
        required = ("pan_outputs", "pred_objectness_logits", "pred_boxes", "query_mask",
                    "text_offsets", "valid_token_mask")
        if not all(key in outputs for key in required):
            raise ValueError("COCO evaluation requires full decoder outputs.")
        num_queries = int(outputs["query_mask"].shape[1])
        if self.num_queries is not None and self.num_queries != num_queries:
            raise ValueError("Decoder query count changed during evaluation.")
        self.num_queries = num_queries
        probabilities = (box_token_probabilities(outputs) if token_probabilities is None
                         else token_probabilities)
        objectness = outputs["pred_objectness_logits"].float().sigmoid()
        abs_boxes = normalized_cxcywh_to_absolute_xyxy(outputs["pred_boxes"], self.image_size)
        abs_boxes = abs_boxes.clamp(0, self.image_size - 1)
        for b, target in enumerate(targets):
            image_id = int(target["image_id"].item())
            self.ground_truth["images"].append({
                "id": image_id, "file_name": target["file_name"],
                "width": self.image_size, "height": self.image_size,
            })
            for box, class_id, difficulty in zip(
                target["boxes_abs"].detach().cpu().tolist(),
                target["labels"].detach().cpu().tolist(),
                target["difficulty"].detach().cpu().tolist(),
            ):
                x0, y0, x1, y1 = box
                width, height = max(0.0, x1 - x0), max(0.0, y1 - y0)
                self.ground_truth["annotations"].append({
                    "id": self.annotation_id, "image_id": image_id, "category_id": int(class_id) + 1,
                    "bbox": [x0, y0, width, height], "area": width * height,
                    "iscrowd": 0, "ignore": int(difficulty > 1),
                })
                self.annotation_id += 1
            masks = build_caption_class_token_masks(
                captions[b], self.ontology_classes, outputs["text_offsets"][b], outputs["valid_token_mask"][b],
            )
            if not masks:
                continue
            class_ids = list(masks)
            active = torch.nonzero(outputs["query_mask"][b], as_tuple=False).flatten()
            active_probabilities = probabilities[b, active, :-1]
            phrase_scores = torch.stack([
                active_probabilities[:, mask].sum(-1) for mask in masks.values()
            ], -1)
            scores, best_classes = phrase_scores.max(-1)
            scores = scores * objectness[b, active]
            selected_boxes = abs_boxes[b, active].detach().cpu().tolist()
            for box, score, class_index in zip(selected_boxes, scores.tolist(), best_classes.tolist()):
                x0, y0, x1, y1 = box
                self.predictions.append({
                    "image_id": image_id, "category_id": class_ids[class_index] + 1,
                    "bbox": [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)],
                    "score": float(max(0.0, min(1.0, score))),
                })

    def compute(self, *, silent: bool = False) -> dict[str, float]:
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError as exc:
            raise ImportError("Install pycocotools to run COCO HBB evaluation.") from exc
        if self.num_queries is None:
            raise ValueError("No decoder outputs were collected for evaluation.")
        recalls = detection_recalls(
            self.ground_truth, self.predictions, iou_threshold=self.iou_threshold,
            max_detections=self.num_queries,
        )
        if not self.ground_truth["annotations"] or not self.predictions:
            return {**dict.fromkeys(_COCO_KEYS, 0.0), **recalls}
        with redirect_stdout(io.StringIO()) if silent else nullcontext():
            coco_gt = COCO()
            coco_gt.dataset = self.ground_truth
            coco_gt.createIndex()
            coco_dt = coco_gt.loadRes(self.predictions)
            evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        return {**{key: float(evaluator.stats[i]) for i, key in enumerate(_COCO_KEYS)}, **recalls}


@torch.no_grad()
def evaluate(
    *, model: nn.Module, loader: DataLoader, device: torch.device, image_size: int,
    ontology_classes: tuple[str, ...], precision: str = "bf16", iou_threshold: float = 0.5,
) -> dict[str, float]:
    model.eval()
    accumulator = CocoHBBAccumulator(image_size=image_size, ontology_classes=ontology_classes,
                                    iou_threshold=iou_threshold)
    for samples, targets, captions in loader:
        samples = samples.to(device)
        targets = move_targets_to_device(targets, device)
        if device.type != "cuda" or precision == "fp32":
            autocast = nullcontext()
        elif precision in {"bf16", "fp16"}:
            autocast = torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
        else:
            raise ValueError(f"Unknown precision: {precision}")
        with autocast:
            outputs = model(samples, captions)
        accumulator.update(outputs=outputs, targets=targets, captions=captions)
    return accumulator.compute()
