"""Compute matched grounding and box losses for encoder and decoder outputs. Mine encoder hard
negatives and supervise every unmatched active decoder query.
"""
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
    inputs: torch.Tensor, targets: torch.Tensor, *, alpha: float = 0.25,
    gamma: float = 2.0, reduction: str = "mean",
) -> torch.Tensor:
    probability = inputs.sigmoid()
    ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = probability * targets + (1 - probability) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        loss = (alpha * targets + (1 - alpha) * (1 - targets)) * loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    return loss.mean()


@dataclass(frozen=True)
class LossScales:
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
        known = {field: float(values.get(field, getattr(cls(), field)))
                 for field in cls.__dataclass_fields__}
        if any(not math.isfinite(v) or v < 0 for v in known.values()):
            raise ValueError("Loss scales must be finite and non-negative.")
        return cls(**known)


class SetCriterion(nn.Module):
    def __init__(
        self, matcher: HungarianMatcher, *, image_size: int = 704,
        encoder_token_weight: float = 2.0, encoder_intermediate_token_weight: float = 0.5,
        encoder_objectness_weight: float = 2.0, encoder_l1_weight: float = 2.5,
        encoder_gsiou_weight: float = 1.0, decoder_token_weight: float = 1.0,
        decoder_l1_weight: float = 5.0, decoder_gsiou_weight: float = 2.0,
        decoder_auxiliary_weight: float = 1.0, no_object_weight: float = 0.1,
        token_negative_ratio: float = 3.0, gsiou_gamma: float = -3.0,
        gsiou_kappa: float = 16.0, encoder_objectness_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.matcher, self.image_size = matcher, image_size
        self.encoder_objectness_enabled = bool(encoder_objectness_enabled)
        weights = {
            "encoder_token_weight": encoder_token_weight,
            "encoder_intermediate_token_weight": encoder_intermediate_token_weight,
            "encoder_objectness_weight": encoder_objectness_weight,
            "encoder_l1_weight": encoder_l1_weight, "encoder_gsiou_weight": encoder_gsiou_weight,
            "decoder_token_weight": decoder_token_weight, "decoder_l1_weight": decoder_l1_weight,
            "decoder_gsiou_weight": decoder_gsiou_weight,
            "decoder_auxiliary_weight": decoder_auxiliary_weight,
            "no_object_weight": no_object_weight, "token_negative_ratio": token_negative_ratio,
        }
        for name, value in weights.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
            setattr(self, name, float(value))
        self.gamma, self.kappa = float(gsiou_gamma), float(gsiou_kappa)

    def _token_loss(
        self, outputs: dict[str, torch.Tensor], token_targets: list[torch.Tensor],
        indices: list[tuple[torch.Tensor, torch.Tensor]], *, decoder: bool = False,
    ) -> torch.Tensor:
        """Encoder: hard negatives. Decoder: all unmatched active queries, weighted mean."""
        logits, query_mask = outputs["pred_token_logits"], outputs["query_mask"]
        log_probability = logits.float().log_softmax(dim=-1)
        losses: list[torch.Tensor] = []
        denominator = 0.0
        for batch_index, (source, target) in enumerate(indices):
            if source.numel():
                masks = token_targets[batch_index][target].to(logits.device, dtype=torch.bool)
                positive = log_probability[batch_index, source, :-1].masked_fill(~masks, -torch.inf)
                losses.append(-torch.logsumexp(positive, dim=-1))
                denominator += source.numel()
            unmatched_mask = query_mask[batch_index].clone()
            unmatched_mask[source] = False
            unmatched = torch.nonzero(unmatched_mask, as_tuple=False).flatten()
            if not unmatched.numel():
                continue
            negative = -log_probability[batch_index, unmatched, -1]
            if decoder:
                denominator += self.no_object_weight * unmatched.numel()
            else:
                count = min(unmatched.numel(), math.ceil(self.token_negative_ratio * max(1, source.numel())))
                if not count:
                    continue
                negative = negative.topk(count).values
            losses.append(self.no_object_weight * negative)
        if not losses:
            return logits[..., -1].float().sum() * 0.0
        combined = torch.cat(losses)
        if not decoder:
            return combined.mean()
        return combined.sum() / denominator if denominator else combined.sum() * 0.0

    def _box_losses(
        self, outputs: dict[str, torch.Tensor], targets: list[dict[str, Any]],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        predictions, truth = [], []
        for batch_index, (source, destination) in enumerate(indices):
            if source.numel():
                predictions.append(outputs["pred_boxes"][batch_index, source])
                truth.append(targets[batch_index]["boxes"].to(outputs["pred_boxes"].device)[destination])
        if not predictions:
            zero = outputs["pred_boxes"].sum() * 0.0
            return zero, zero
        predictions, truth = torch.cat(predictions), torch.cat(truth)
        l1 = F.l1_loss(predictions, truth, reduction="none").sum(-1).mean()
        gsiou = aligned_gsiou_loss(
            normalized_cxcywh_to_absolute_xyxy(predictions, self.image_size),
            normalized_cxcywh_to_absolute_xyxy(truth, self.image_size),
            gamma=self.gamma, kappa=self.kappa,
        ).mean()
        return l1, gsiou

    def _compute_set_losses(
        self, outputs: dict[str, torch.Tensor], targets: list[dict[str, Any]],
        token_targets: list[torch.Tensor], prefix: str, *,
        decoder: bool = False,
    ) -> tuple[dict[str, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
        indices = self.matcher(outputs, targets, token_targets)
        l1, gsiou = self._box_losses(outputs, targets, indices)
        losses = {f"{prefix}l1": l1, f"{prefix}gsiou": gsiou}
        losses[f"{prefix}token"] = self._token_loss(outputs, token_targets, indices, decoder=decoder)
        return losses, indices

    def _objectness_loss(
        self, encoder: dict[str, torch.Tensor],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        target = torch.zeros_like(encoder["pred_objectness"])
        positive_count = 0
        for batch_index, (source, _) in enumerate(indices):
            target[batch_index, source] = 1.0
            positive_count += source.numel()
        valid = encoder["query_mask"]
        if not valid.any():
            return encoder["pred_objectness"].sum() * 0.0
        return sigmoid_focal_loss(encoder["pred_objectness"][valid], target[valid], reduction="sum") / max(1, positive_count)

    @staticmethod
    def _zero(outputs: dict[str, Any]) -> torch.Tensor:
        return outputs["encoder_outputs"]["pred_boxes"].sum() * 0.0

    def forward(
        self, outputs: dict[str, Any], targets: list[dict[str, Any]], *,
        loss_scales: LossScales | Mapping[str, float] | None = None,
        auxiliary_scale: float | None = None, return_matches: bool = False,
    ) -> dict[str, Any]:
        scales = loss_scales if isinstance(loss_scales, LossScales) else LossScales.from_mapping(loss_scales)
        if auxiliary_scale is not None:
            if auxiliary_scale < 0 or not math.isfinite(auxiliary_scale):
                raise ValueError("auxiliary_scale must be finite and non-negative.")
            scales = replace(scales, auxiliary=scales.auxiliary * auxiliary_scale)
        if scales.encoder == 0 and scales.decoder == 0:
            raise ValueError("At least one of encoder or decoder loss scales must be positive.")
        token_targets = build_batch_token_targets(targets, outputs["text_offsets"], outputs["valid_token_mask"])
        losses: dict[str, Any] = {}
        matches = {}
        encoder_total = decoder_total = self._zero(outputs)
        if scales.encoder > 0:
            encoder = outputs["encoder_outputs"]
            encoder_losses, indices = self._compute_set_losses(
                encoder, targets, token_targets, "encoder_",
            )
            losses.update(encoder_losses)
            matches["encoder"] = indices
            if self.encoder_objectness_enabled:
                losses["encoder_objectness"] = self._objectness_loss(encoder, indices)
            intermediate_total = self._zero(outputs)
            for index, layer_output in enumerate(outputs.get("encoder_grounding_aux", [])):
                key = f"encoder_layer_{index}_token"
                losses[key] = self._token_loss(layer_output, token_targets, indices)
                intermediate_total = intermediate_total + self.encoder_intermediate_token_weight * losses[key]
            encoder_total = scales.encoder * (
                self.encoder_token_weight * losses["encoder_token"] + intermediate_total
                + self.encoder_objectness_weight * losses.get("encoder_objectness", 0.0)
                + self.encoder_l1_weight * losses["encoder_l1"]
                + self.encoder_gsiou_weight * losses["encoder_gsiou"]
            )
        if scales.decoder > 0:
            if not all(k in outputs for k in ("pred_boxes", "pred_token_logits", "query_mask")):
                raise ValueError("Decoder losses were requested from encoder-only outputs.")
            decoder_losses, indices = self._compute_set_losses(
                outputs, targets, token_targets, "decoder_", decoder=True,
            )
            losses.update(decoder_losses)
            matches["decoder"] = indices
            decoder_total = scales.decoder * (
                scales.decoder_token * self.decoder_token_weight * losses["decoder_token"]
                + scales.decoder_l1 * self.decoder_l1_weight * losses["decoder_l1"]
                + scales.decoder_gsiou * self.decoder_gsiou_weight * losses["decoder_gsiou"]
            )
            for index, auxiliary in enumerate(outputs.get("aux_outputs", [])):
                prefix = f"aux_{index}_"
                auxiliary_losses, _ = self._compute_set_losses(
                    auxiliary, targets, token_targets, prefix, decoder=True,
                )
                losses.update(auxiliary_losses)
                decoder_total = decoder_total + scales.decoder * scales.auxiliary * self.decoder_auxiliary_weight * (
                    scales.decoder_token * self.decoder_token_weight * losses[prefix + "token"]
                    + scales.decoder_l1 * self.decoder_l1_weight * losses[prefix + "l1"]
                    + scales.decoder_gsiou * self.decoder_gsiou_weight * losses[prefix + "gsiou"]
                )
        losses.update(loss_encoder_total=encoder_total, loss_decoder_total=decoder_total,
                      loss_total=encoder_total + decoder_total)
        if return_matches:
            losses["_matches"] = matches
        return losses
