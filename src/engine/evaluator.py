from __future__ import annotations

import io
from contextlib import nullcontext, redirect_stdout
from typing import Any, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..data.captions import find_phrase_spans
from ..data.phrase_token_targets import char_spans_to_token_mask
from ..losses.box_ops import normalized_cxcywh_to_absolute_xyxy
from ..utils import move_targets_to_device


_COCO_KEYS = ("AP", "AP50", "AP75", "APS", "APM", "APL")


def build_caption_class_token_masks(
    caption: str,
    ontology_classes: Sequence[str],
    offsets: torch.Tensor,
    valid_token_mask: torch.Tensor,
) -> dict[int, torch.Tensor]:
    """Build evaluation-only category masks from caption text and the ontology."""
    masks: dict[int, torch.Tensor] = {}
    for class_id, phrase in enumerate(ontology_classes):
        spans = find_phrase_spans(caption, phrase)
        if not spans:
            continue
        span_tensor = torch.tensor(spans, dtype=torch.int64, device=offsets.device)
        token_masks = char_spans_to_token_mask(span_tensor, offsets, valid_token_mask)
        masks[class_id] = token_masks.any(dim=0)
    return masks


class CocoHBBAccumulator:
    """Collect one validation pass and compute the standard COCO HBB metrics."""

    def __init__(self, *, image_size: int, ontology_classes: Sequence[str]) -> None:
        self.image_size = int(image_size)
        self.ontology_classes = tuple(ontology_classes)
        self.ground_truth: dict[str, Any] = {
            "images": [],
            "annotations": [],
            "categories": [
                {"id": index + 1, "name": name}
                for index, name in enumerate(self.ontology_classes)
            ],
        }
        self.predictions: list[dict[str, Any]] = []
        self.annotation_id = 1

    def update(
        self,
        *,
        outputs: dict[str, Any],
        targets: list[dict[str, Any]],
        captions: list[str],
    ) -> None:
        required = (
            "pred_token_logits",
            "pred_boxes",
            "pred_objectness",
            "query_mask",
            "text_offsets",
            "valid_token_mask",
        )
        if not all(key in outputs for key in required):
            raise ValueError("COCO evaluation requires full decoder outputs.")

        probabilities = outputs["pred_token_logits"].softmax(dim=-1)
        abs_boxes = normalized_cxcywh_to_absolute_xyxy(
            outputs["pred_boxes"], self.image_size
        ).clamp(0, self.image_size - 1)

        for batch_index, target in enumerate(targets):
            image_id = int(target["image_id"].item())
            self.ground_truth["images"].append(
                {
                    "id": image_id,
                    "file_name": target["file_name"],
                    "width": self.image_size,
                    "height": self.image_size,
                }
            )

            for box, class_id, difficulty in zip(
                target["boxes_abs"].detach().cpu().tolist(),
                target["labels"].detach().cpu().tolist(),
                target["difficulty"].detach().cpu().tolist(),
            ):
                x0, y0, x1, y1 = box
                width = max(0.0, x1 - x0)
                height = max(0.0, y1 - y0)
                self.ground_truth["annotations"].append(
                    {
                        "id": self.annotation_id,
                        "image_id": image_id,
                        "category_id": int(class_id) + 1,
                        "bbox": [x0, y0, width, height],
                        "area": width * height,
                        "iscrowd": 0,
                        "ignore": int(difficulty > 1),
                    }
                )
                self.annotation_id += 1

            class_masks = build_caption_class_token_masks(
                captions[batch_index],
                self.ontology_classes,
                outputs["text_offsets"][batch_index],
                outputs["valid_token_mask"][batch_index],
            )
            active_queries = torch.nonzero(
                outputs["query_mask"][batch_index], as_tuple=False
            ).flatten()
            for query_index in active_queries.tolist():
                best_class: int | None = None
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
                    outputs["pred_objectness"][batch_index, query_index]
                    .sigmoid()
                    .item()
                )
                x0, y0, x1, y1 = abs_boxes[batch_index, query_index].detach().cpu().tolist()
                self.predictions.append(
                    {
                        "image_id": image_id,
                        "category_id": best_class + 1,
                        "bbox": [
                            x0,
                            y0,
                            max(0.0, x1 - x0),
                            max(0.0, y1 - y0),
                        ],
                        "score": float(max(0.0, min(1.0, score))),
                    }
                )

    def compute(self, *, silent: bool = False) -> dict[str, float]:
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError as exc:
            raise ImportError("Install pycocotools to run COCO HBB evaluation.") from exc

        if not self.ground_truth["annotations"] or not self.predictions:
            return {key: 0.0 for key in _COCO_KEYS}

        stream = io.StringIO()
        context = redirect_stdout(stream) if silent else nullcontext()
        with context:
            coco_gt = COCO()
            coco_gt.dataset = self.ground_truth
            coco_gt.createIndex()
            coco_dt = coco_gt.loadRes(self.predictions)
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
    accumulator = CocoHBBAccumulator(
        image_size=image_size,
        ontology_classes=ontology_classes,
    )
    for samples, targets, captions in loader:
        samples = samples.to(device)
        device_targets = move_targets_to_device(targets, device)
        if device.type != "cuda" or precision == "fp32":
            autocast = nullcontext()
        elif precision == "bf16":
            autocast = torch.autocast("cuda", dtype=torch.bfloat16)
        elif precision == "fp16":
            autocast = torch.autocast("cuda", dtype=torch.float16)
        else:
            raise ValueError(f"Unknown precision: {precision}")
        with autocast:
            outputs = model(samples, captions)
        accumulator.update(outputs=outputs, targets=device_targets, captions=captions)
    return accumulator.compute(silent=False)
