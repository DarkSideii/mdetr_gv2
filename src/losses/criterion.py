from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from ..data.phrase_token_targets import build_batch_token_targets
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


@dataclass(frozen=True)
class LossScales:
    """Phase-level multipliers applied on top of the base loss weights."""

    encoder: float = 1.0
    decoder: float = 1.0
    decoder_token: float = 1.0
    decoder_l1: float = 1.0
    decoder_gsiou: float = 1.0
    auxiliary: float = 1.0

    @classmethod
    def from_mapping(cls, values: Mapping[str, float] | None) -> "LossScales":
        if values is None:
            return cls()
        known = {field: float(values.get(field, getattr(cls(), field))) for field in cls.__dataclass_fields__}
        if any(value < 0 for value in known.values()):
            raise ValueError("Loss scales must be non-negative.")
        return cls(**known)


class SetCriterion(nn.Module):
    def __init__(
        self,
        matcher: HungarianMatcher,
        *,
        image_size: int = 704,
        encoder_token_weight: float = 2.0,
        encoder_intermediate_token_total_weight: float = 1.0,
        encoder_objectness_weight: float = 1.0,
        encoder_l1_weight: float = 2.5,
        encoder_gsiou_weight: float = 1.0,
        decoder_token_weight: float = 1.0,
        decoder_l1_weight: float = 5.0,
        decoder_gsiou_weight: float = 2.0,
        decoder_auxiliary_weight: float = 1.0,
        no_object_weight: float = 0.1,
        token_negative_ratio: float = 3.0,
        gsiou_gamma: float = -3.0,
        gsiou_kappa: float = 16.0,
    ) -> None:
        super().__init__()
        if token_negative_ratio < 0:
            raise ValueError("token_negative_ratio must be non-negative.")
        for name, value in (
            ("encoder_token_weight", encoder_token_weight),
            ("encoder_intermediate_token_total_weight", encoder_intermediate_token_total_weight),
            ("encoder_objectness_weight", encoder_objectness_weight),
            ("encoder_l1_weight", encoder_l1_weight),
            ("encoder_gsiou_weight", encoder_gsiou_weight),
            ("decoder_token_weight", decoder_token_weight),
            ("decoder_l1_weight", decoder_l1_weight),
            ("decoder_gsiou_weight", decoder_gsiou_weight),
            ("decoder_auxiliary_weight", decoder_auxiliary_weight),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")

        self.matcher = matcher
        self.image_size = image_size
        self.encoder_token_weight = float(encoder_token_weight)
        self.encoder_intermediate_token_total_weight = float(
            encoder_intermediate_token_total_weight
        )
        self.encoder_objectness_weight = float(encoder_objectness_weight)
        self.encoder_l1_weight = float(encoder_l1_weight)
        self.encoder_gsiou_weight = float(encoder_gsiou_weight)
        self.decoder_token_weight = float(decoder_token_weight)
        self.decoder_l1_weight = float(decoder_l1_weight)
        self.decoder_gsiou_weight = float(decoder_gsiou_weight)
        self.decoder_auxiliary_weight = float(decoder_auxiliary_weight)
        self.no_object_weight = float(no_object_weight)
        self.token_negative_ratio = float(token_negative_ratio)
        self.gamma = float(gsiou_gamma)
        self.kappa = float(gsiou_kappa)

    def _token_loss(
        self,
        outputs: dict[str, torch.Tensor],
        token_targets: list[torch.Tensor],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Span-aware token loss for matched positives and hard no-object negatives."""
        logits = outputs["pred_token_logits"]
        query_mask = outputs["query_mask"]
        log_probability = logits.log_softmax(dim=-1)
        no_object_index = logits.shape[-1] - 1
        losses: list[torch.Tensor] = []

        for batch_index, (source_indices, target_indices) in enumerate(indices):
            if source_indices.numel() > 0:
                positive_log_probability = log_probability[
                    batch_index,
                    source_indices,
                    :-1,
                ]
                positive_masks = token_targets[batch_index][target_indices].to(
                    device=logits.device,
                    dtype=torch.bool,
                )
                masked = positive_log_probability.masked_fill(
                    ~positive_masks,
                    torch.finfo(positive_log_probability.dtype).min,
                )
                losses.append(-torch.logsumexp(masked, dim=-1))

            unmatched_mask = query_mask[batch_index].clone()
            unmatched_mask[source_indices] = False
            unmatched = torch.nonzero(unmatched_mask, as_tuple=False).flatten()
            if unmatched.numel() == 0 or self.token_negative_ratio == 0:
                continue

            positive_count = max(1, int(source_indices.numel()))
            negative_count = min(
                unmatched.numel(),
                int(math.ceil(self.token_negative_ratio * positive_count)),
            )
            negative_loss = -log_probability[
                batch_index,
                unmatched,
                no_object_index,
            ]
            hard = negative_loss.topk(negative_count, largest=True).indices
            losses.append(self.no_object_weight * negative_loss[hard])

        if not losses:
            return logits.sum() * 0.0
        return torch.cat([loss.reshape(-1) for loss in losses]).mean()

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
            target_list.append(
                targets[batch_index]["boxes"].to(outputs["pred_boxes"].device)[
                    target_indices
                ]
            )

        if not pred_list:
            zero = outputs["pred_boxes"].sum() * 0.0
            return zero, zero

        predictions = torch.cat(pred_list, dim=0)
        ground_truth = torch.cat(target_list, dim=0)
        l1 = F.l1_loss(predictions, ground_truth, reduction="none").sum(dim=-1).mean()

        abs_predictions = normalized_cxcywh_to_absolute_xyxy(
            predictions,
            self.image_size,
        )
        abs_ground_truth = normalized_cxcywh_to_absolute_xyxy(
            ground_truth,
            self.image_size,
        )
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
        indices = self.matcher(outputs, targets, token_targets)
        l1, gsiou = self._box_losses(outputs, targets, indices)
        losses = {
            f"{prefix}l1": l1,
            f"{prefix}gsiou": gsiou,
        }
        if include_token_loss:
            losses[f"{prefix}token"] = self._token_loss(
                outputs,
                token_targets,
                indices,
            )
        return losses, indices

    def _objectness_loss(
        self,
        encoder: dict[str, torch.Tensor],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        target = torch.zeros_like(encoder["pred_objectness"])
        positive_count = 0
        for batch_index, (source_indices, _) in enumerate(indices):
            target[batch_index, source_indices] = 1.0
            positive_count += int(source_indices.numel())

        valid = encoder["query_mask"]
        if not valid.any():
            return encoder["pred_objectness"].sum() * 0.0
        return sigmoid_focal_loss(
            encoder["pred_objectness"][valid],
            target[valid],
            reduction="sum",
        ) / max(1, positive_count)

    @staticmethod
    def _zero(outputs: dict[str, Any]) -> torch.Tensor:
        return outputs["encoder_outputs"]["pred_boxes"].sum() * 0.0

    def forward(
        self,
        outputs: dict[str, Any],
        targets: list[dict[str, Any]],
        *,
        loss_scales: LossScales | Mapping[str, float] | None = None,
        auxiliary_scale: float | None = None,
        return_matches: bool = False,
    ) -> dict[str, Any]:
        scales = (
            loss_scales
            if isinstance(loss_scales, LossScales)
            else LossScales.from_mapping(loss_scales)
        )
        if auxiliary_scale is not None:
            if auxiliary_scale < 0:
                raise ValueError("auxiliary_scale must be non-negative.")
            scales = replace(scales, auxiliary=scales.auxiliary * auxiliary_scale)
        if scales.encoder == 0 and scales.decoder == 0:
            raise ValueError("At least one of encoder or decoder loss scales must be positive.")

        token_targets = build_batch_token_targets(
            targets,
            outputs["text_offsets"],
            outputs["valid_token_mask"],
        )
        losses: dict[str, Any] = {}
        matches: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        zero = self._zero(outputs)
        encoder_total = zero
        decoder_total = zero

        if scales.encoder > 0:
            # Dense encoder matching uses grounding + box geometry only.
            # Objectness is supervised after matching and before dynamic top-k.
            encoder = outputs["encoder_outputs"]
            encoder_losses, encoder_indices = self._compute_set_losses(
                encoder,
                targets,
                token_targets,
                prefix="encoder_",
                include_token_loss=True,
            )
            losses.update(encoder_losses)
            matches["encoder"] = encoder_indices
            losses["encoder_objectness"] = self._objectness_loss(
                encoder,
                encoder_indices,
            )

            intermediate = outputs.get("encoder_grounding_aux", [])
            for index, layer_output in enumerate(intermediate):
                losses[f"encoder_layer_{index}_token"] = self._token_loss(
                    layer_output,
                    token_targets,
                    encoder_indices,
                )

            # The configured intermediate-token weight is a fixed total budget,
            # divided across however many non-final encoder layers exist.
            intermediate_total = zero
            if intermediate:
                per_layer_weight = (
                    self.encoder_intermediate_token_total_weight / len(intermediate)
                )
                for index in range(len(intermediate)):
                    intermediate_total = intermediate_total + per_layer_weight * losses[
                        f"encoder_layer_{index}_token"
                    ]

            encoder_total = scales.encoder * (
                self.encoder_token_weight * losses["encoder_token"]
                + intermediate_total
                + self.encoder_objectness_weight * losses["encoder_objectness"]
                + self.encoder_l1_weight * losses["encoder_l1"]
                + self.encoder_gsiou_weight * losses["encoder_gsiou"]
            )

        has_decoder = all(
            key in outputs for key in ("pred_boxes", "pred_token_logits", "query_mask")
        )
        if scales.decoder > 0:
            if not has_decoder:
                raise ValueError("Decoder losses were requested from encoder-only outputs.")

            decoder_losses, decoder_indices = self._compute_set_losses(
                outputs,
                targets,
                token_targets,
                prefix="decoder_",
                include_token_loss=True,
            )
            losses.update(decoder_losses)
            matches["decoder"] = decoder_indices
            decoder_total = scales.decoder * (
                scales.decoder_token
                * self.decoder_token_weight
                * losses["decoder_token"]
                + scales.decoder_l1
                * self.decoder_l1_weight
                * losses["decoder_l1"]
                + scales.decoder_gsiou
                * self.decoder_gsiou_weight
                * losses["decoder_gsiou"]
            )

            for index, auxiliary in enumerate(outputs.get("aux_outputs", [])):
                auxiliary_losses, _ = self._compute_set_losses(
                    auxiliary,
                    targets,
                    token_targets,
                    prefix=f"aux_{index}_",
                    include_token_loss=True,
                )
                losses.update(auxiliary_losses)
                decoder_total = decoder_total + (
                    scales.decoder
                    * scales.auxiliary
                    * self.decoder_auxiliary_weight
                    * (
                        scales.decoder_token
                        * self.decoder_token_weight
                        * losses[f"aux_{index}_token"]
                        + scales.decoder_l1
                        * self.decoder_l1_weight
                        * losses[f"aux_{index}_l1"]
                        + scales.decoder_gsiou
                        * self.decoder_gsiou_weight
                        * losses[f"aux_{index}_gsiou"]
                    )
                )

        losses["loss_encoder_total"] = encoder_total
        losses["loss_decoder_total"] = decoder_total
        losses["loss_total"] = encoder_total + decoder_total
        if return_matches:
            losses["_matches"] = matches
        return losses
