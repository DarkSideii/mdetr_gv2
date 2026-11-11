"""One-to-one matching for decoder boxes and caption-phrase scores."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from ..data.phrase_token_targets import build_span_targets, match_candidate_spans
from .box_ops import normalized_cxcywh_to_absolute_xyxy
from .gsiou import pairwise_gsiou


@dataclass(frozen=True)
class MatchWeights:
    phrase: float = 1.0
    l1: float = 5.0
    gsiou: float = 2.0


class HungarianMatcher(nn.Module):
    def __init__(
        self,
        *,
        image_size: int = 704,
        phrase_cost: float = 1.0,
        l1_cost: float = 5.0,
        gsiou_cost: float = 2.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        gsiou_gamma: float = -3.0,
        gsiou_kappa: float = 16.0,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.weights = MatchWeights(phrase_cost, l1_cost, gsiou_cost)
        if not 0 <= focal_alpha <= 1 or not math.isfinite(focal_gamma) or focal_gamma < 0:
            raise ValueError("Focal alpha must be in [0, 1] and gamma finite and non-negative.")
        self.focal_alpha, self.focal_gamma = float(focal_alpha), float(focal_gamma)
        self.gamma = gsiou_gamma
        self.kappa = gsiou_kappa

    @torch.no_grad()
    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: list[dict],
        *,
        phrase_targets: list[torch.Tensor] | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        pred_boxes = outputs["pred_boxes"].float()
        pred_logits = outputs["pred_phrase_logits"].float()
        query_mask = outputs["query_mask"]
        phrase_mask = outputs["phrase_mask"]
        if (pred_logits.ndim != 3 or pred_boxes.shape != (*query_mask.shape, 4)
                or pred_logits.shape[:2] != query_mask.shape
                or phrase_mask.shape != (pred_logits.shape[0], pred_logits.shape[2])):
            raise ValueError("Boxes, phrase scores, and masks have incompatible dimensions.")
        if phrase_targets is None:
            _, object_spans = build_span_targets(
                targets, outputs["text_offsets"], outputs["valid_token_mask"],
            )
            phrase_targets = match_candidate_spans(outputs["candidate_spans"], object_spans)
        if len(targets) != len(pred_boxes) or len(phrase_targets) != len(targets):
            raise ValueError("Target and prediction batch sizes must match.")
        matches: list[tuple[torch.Tensor, torch.Tensor]] = []

        for batch_index, target in enumerate(targets):
            valid_query_indices = torch.nonzero(query_mask[batch_index], as_tuple=False).flatten()
            target_boxes = target["boxes"].to(pred_boxes.device).float()
            num_targets = target_boxes.shape[0]
            phrase_ids = phrase_targets[batch_index].to(pred_boxes.device)
            if phrase_ids.shape != (num_targets,):
                raise ValueError("Every target box must have a candidate index or -1.")
            if num_targets == 0 or valid_query_indices.numel() == 0:
                empty = torch.empty((0,), dtype=torch.int64, device=pred_boxes.device)
                matches.append((empty, empty))
                continue

            boxes = pred_boxes[batch_index, valid_query_indices]
            logits = pred_logits[batch_index, valid_query_indices]
            phrase_cost = boxes.new_zeros((len(boxes), num_targets))
            available = phrase_ids >= 0
            if available.any():
                selected = phrase_ids[available]
                if ((selected >= logits.shape[-1]).any()
                        or not phrase_mask[batch_index, selected].all()):
                    raise ValueError("Target phrase indices must refer to valid candidates.")
                probability = logits.sigmoid()
                positive = (self.focal_alpha * (1 - probability).pow(self.focal_gamma)
                            * F.softplus(-logits))
                negative = ((1 - self.focal_alpha) * probability.pow(self.focal_gamma)
                            * F.softplus(logits))
                phrase_cost[:, available] = (positive - negative)[:, selected]
            l1_cost = torch.cdist(boxes, target_boxes, p=1)

            abs_boxes = normalized_cxcywh_to_absolute_xyxy(boxes, self.image_size)
            abs_targets = normalized_cxcywh_to_absolute_xyxy(target_boxes, self.image_size)
            gsiou_cost = -pairwise_gsiou(
                abs_boxes,
                abs_targets,
                gamma=self.gamma,
                kappa=self.kappa,
            )

            total = (
                self.weights.phrase * phrase_cost
                + self.weights.l1 * l1_cost
                + self.weights.gsiou * gsiou_cost
            )
            source, destination = linear_sum_assignment(total.cpu())
            source_indices = valid_query_indices[
                torch.as_tensor(source, dtype=torch.int64, device=pred_boxes.device)
            ]
            target_indices = torch.as_tensor(
                destination,
                dtype=torch.int64,
                device=pred_boxes.device,
            )
            matches.append((source_indices, target_indices))
        return matches
