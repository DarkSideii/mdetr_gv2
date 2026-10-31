"""Assign predictions to targets with one-to-one Hungarian matching. Combine token, L1, and scale-
adaptive IoU costs without objectness.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from .box_ops import normalized_cxcywh_to_absolute_xyxy
from .gsiou import pairwise_gsiou


@dataclass(frozen=True)
class MatchWeights:
    token: float = 1.0
    l1: float = 5.0
    gsiou: float = 2.0


class HungarianMatcher(nn.Module):
    def __init__(
        self,
        *,
        image_size: int = 704,
        token_cost: float = 1.0,
        l1_cost: float = 5.0,
        gsiou_cost: float = 2.0,
        gsiou_gamma: float = -3.0,
        gsiou_kappa: float = 16.0,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.weights = MatchWeights(token_cost, l1_cost, gsiou_cost)
        self.gamma = gsiou_gamma
        self.kappa = gsiou_kappa

    @torch.no_grad()
    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: list[dict],
        token_targets: list[torch.Tensor],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        pred_boxes = outputs["pred_boxes"]
        pred_logits = outputs["pred_token_logits"]
        query_mask = outputs["query_mask"]
        matches: list[tuple[torch.Tensor, torch.Tensor]] = []

        for batch_index, target in enumerate(targets):
            valid_query_indices = torch.nonzero(query_mask[batch_index], as_tuple=False).flatten()
            target_boxes = target["boxes"].to(pred_boxes.device)
            num_targets = target_boxes.shape[0]
            if num_targets == 0 or valid_query_indices.numel() == 0:
                empty = torch.empty((0,), dtype=torch.int64, device=pred_boxes.device)
                matches.append((empty, empty))
                continue

            boxes = pred_boxes[batch_index, valid_query_indices]
            logits = pred_logits[batch_index, valid_query_indices]
            positive_masks = token_targets[batch_index].to(logits.device, logits.dtype)

            probabilities = logits.softmax(dim=-1)[..., : positive_masks.shape[-1]]
            token_cost = -torch.einsum("qt,nt->qn", probabilities, positive_masks)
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
                self.weights.token * token_cost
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


@torch.no_grad()
def match_encoder_tokens(
    outputs: dict[str, torch.Tensor], targets: list[dict], token_targets: list[torch.Tensor],
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Match phrases to spatial features and exclude object regions from negatives."""
    logits, mask = outputs["pred_token_logits"], outputs["query_mask"]
    coordinates = outputs["spatial_coordinates"]
    matches = []
    background_mask = torch.zeros_like(mask)
    for batch_index, phrases in enumerate(token_targets):
        active = torch.nonzero(mask[batch_index], as_tuple=False).flatten()
        if not phrases.shape[0] or not active.numel():
            empty = torch.empty(0, dtype=torch.long, device=logits.device)
            matches.append((empty, empty))
            background_mask[batch_index, active] = True
            continue
        points = coordinates[batch_index, active].float()
        boxes = targets[batch_index]["boxes"].to(device=points.device, dtype=points.dtype)
        half_size = boxes[:, 2:] / 2
        overflow = ((points[:, None, :] - boxes[None, :, :2]).abs() - half_size).clamp_min(0)
        inside = (overflow == 0).all(-1)
        background_mask[batch_index, active] = ~inside.any(-1)
        missing = ~inside.any(0)
        if missing.any():
            nearest = overflow[:, missing].square().sum(-1).argmin(0)
            background_mask[batch_index, active[nearest]] = False
        probabilities = logits[batch_index, active].float().softmax(-1)[..., :phrases.shape[-1]]
        token_cost = -probabilities @ phrases.to(probabilities.device, dtype=probabilities.dtype).T
        spatial_cost = 2.0 * (~inside).float() + overflow.sum(-1) / boxes[:, 2:].sum(-1).clamp_min(1e-6)
        cost = token_cost + spatial_cost
        source, target = linear_sum_assignment(cost.cpu().numpy())
        matches.append((active[torch.as_tensor(source, device=active.device)],
                        torch.as_tensor(target, device=active.device)))
    return matches, background_mask
