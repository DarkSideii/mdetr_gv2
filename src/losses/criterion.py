from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from mdetr_gv2.data.phrase_token_targets import build_batch_token_targets

from .box_ops import normalized_cxcywh_to_absolute_xyxy
from .gsiou import aligned_gsiou_loss
from .matcher import HungarianMatcher


def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> torch.Tensor:
    probability = inputs.sigmoid()
    ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = probability * targets + (1 - probability) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    return loss.mean()


class SetCriterion(nn.Module):
    def __init__(
        self,
        matcher: HungarianMatcher,
        *,
        image_size: int = 704,
        token_weight: float = 1.0,
        objectness_weight: float = 1.0,
        l1_weight: float = 5.0,
        gsiou_weight: float = 2.0,
        no_object_weight: float = 0.1,
        encoder_weight: float = 1.0,
        auxiliary_weight: float = 1.0,
        gsiou_gamma: float = -3.0,
        gsiou_kappa: float = 16.0,
    ) -> None:
        super().__init__()
        self.matcher = matcher
        self.image_size = image_size
        self.token_weight = token_weight
        self.objectness_weight = objectness_weight
        self.l1_weight = l1_weight
        self.gsiou_weight = gsiou_weight
        self.no_object_weight = no_object_weight
        self.encoder_weight = encoder_weight
        self.auxiliary_weight = auxiliary_weight
        self.gamma = gsiou_gamma
        self.kappa = gsiou_kappa

    def _token_loss(
        self,
        outputs: dict[str, torch.Tensor],
        token_targets: list[torch.Tensor],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        logits = outputs["pred_token_logits"]
        query_mask = outputs["query_mask"]
        log_probability = logits.log_softmax(dim=-1)
        no_object_index = logits.shape[-1] - 1
        losses: list[torch.Tensor] = []

        for batch_index, (source_indices, target_indices) in enumerate(indices):
            valid = torch.nonzero(query_mask[batch_index], as_tuple=False).flatten()
            matched_lookup = {
                int(source): int(target)
                for source, target in zip(source_indices.tolist(), target_indices.tolist())
            }
            for query_index in valid.tolist():
                if query_index in matched_lookup:
                    mask = token_targets[batch_index][matched_lookup[query_index]].to(
                        logits.device
                    )
                    losses.append(-torch.logsumexp(log_probability[batch_index, query_index, :-1][mask], dim=0))
                else:
                    losses.append(
                        -self.no_object_weight
                        * log_probability[batch_index, query_index, no_object_index]
                    )
        if not losses:
            return logits.sum() * 0.0
        return torch.stack(losses).mean()

    def _box_losses(
        self,
        outputs: dict[str, torch.Tensor],
        targets: list[dict[str, Any]],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_list: list[torch.Tensor] = []
        target_list: list[torch.Tensor] = []
        for batch_index, (source_indices, target_indices) in enumerate(indices):
            if source_indices.numel() == 0:
                continue
            pred_list.append(outputs["pred_boxes"][batch_index, source_indices])
            target_list.append(targets[batch_index]["boxes"].to(outputs["pred_boxes"].device)[target_indices])

        if not pred_list:
            zero = outputs["pred_boxes"].sum() * 0.0
            return zero, zero

        predictions = torch.cat(pred_list, dim=0)
        ground_truth = torch.cat(target_list, dim=0)
        l1 = F.l1_loss(predictions, ground_truth, reduction="none").sum(dim=-1).mean()

        abs_predictions = normalized_cxcywh_to_absolute_xyxy(predictions, self.image_size)
        abs_ground_truth = normalized_cxcywh_to_absolute_xyxy(ground_truth, self.image_size)
        gsiou = aligned_gsiou_loss(
            abs_predictions,
            abs_ground_truth,
            gamma=self.gamma,
            kappa=self.kappa,
        ).mean()
        return l1, gsiou

    def _compute_set_losses(
        self,
        outputs: dict[str, torch.Tensor],
        targets: list[dict[str, Any]],
        token_targets: list[torch.Tensor],
        prefix: str,
        *,
        include_token_loss: bool,
    ) -> tuple[dict[str, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
        # Token probabilities always participate in matching, but only encoder
        # seed logits receive the soft-token loss. Decoder layers refine boxes.
        indices = self.matcher(outputs, targets, token_targets)
        l1, gsiou = self._box_losses(outputs, targets, indices)
        losses = {
            f"{prefix}l1": l1,
            f"{prefix}gsiou": gsiou,
        }
        if include_token_loss:
            losses[f"{prefix}token"] = self._token_loss(outputs, token_targets, indices)
        return losses, indices

    def forward(
        self,
        outputs: dict[str, Any],
        targets: list[dict[str, Any]],
        *,
        auxiliary_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        token_targets = build_batch_token_targets(
            targets,
            outputs["text_offsets"],
            outputs["valid_token_mask"],
        )
        losses, _ = self._compute_set_losses(
            outputs,
            targets,
            token_targets,
            prefix="decoder_",
            include_token_loss=False,
        )

        encoder = outputs["encoder_outputs"]
        encoder_losses, encoder_indices = self._compute_set_losses(
            encoder,
            targets,
            token_targets,
            prefix="encoder_",
            include_token_loss=True,
        )
        losses.update(encoder_losses)

        objectness_target = torch.zeros_like(encoder["pred_objectness"])
        for batch_index, (source_indices, _) in enumerate(encoder_indices):
            objectness_target[batch_index, source_indices] = 1.0
        objectness_loss = sigmoid_focal_loss(
            encoder["pred_objectness"][encoder["query_mask"]],
            objectness_target[encoder["query_mask"]],
        )
        losses["encoder_objectness"] = objectness_loss

        for index, auxiliary in enumerate(outputs.get("aux_outputs", [])):
            auxiliary_losses, _ = self._compute_set_losses(
                auxiliary,
                targets,
                token_targets,
                prefix=f"aux_{index}_",
                include_token_loss=False,
            )
            losses.update(auxiliary_losses)

        total = (
            self.l1_weight * losses["decoder_l1"]
            + self.gsiou_weight * losses["decoder_gsiou"]
            + self.encoder_weight
            * (
                self.token_weight * losses["encoder_token"]
                + self.l1_weight * losses["encoder_l1"]
                + self.gsiou_weight * losses["encoder_gsiou"]
                + self.objectness_weight * losses["encoder_objectness"]
            )
        )
        for index in range(len(outputs.get("aux_outputs", []))):
            total = total + auxiliary_scale * self.auxiliary_weight * (
                self.l1_weight * losses[f"aux_{index}_l1"]
                + self.gsiou_weight * losses[f"aux_{index}_gsiou"]
            )
        losses["loss_total"] = total
        return losses
