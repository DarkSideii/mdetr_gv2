"""Spatial token supervision for the encoder/PAN and box/objectness decoder losses."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from ..data.phrase_token_targets import build_batch_token_targets
from .box_ops import normalized_cxcywh_to_absolute_xyxy
from .gsiou import aligned_gsiou_loss
from .matcher import HungarianMatcher, match_encoder_tokens


@dataclass(frozen=True)
class LossScales:
    encoder: float = 1.0
    decoder: float = 1.0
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
        decoder_objectness_weight: float = 1.0, decoder_l1_weight: float = 5.0,
        decoder_gsiou_weight: float = 2.0, decoder_auxiliary_weight: float = 1.0,
        no_object_weight: float = 0.1, token_negative_ratio: float = 3.0,
        gsiou_gamma: float = -3.0, gsiou_kappa: float = 16.0,
    ) -> None:
        super().__init__()
        self.matcher, self.image_size = matcher, image_size
        weights = {
            "encoder_token_weight": encoder_token_weight,
            "encoder_intermediate_token_weight": encoder_intermediate_token_weight,
            "decoder_objectness_weight": decoder_objectness_weight, "decoder_l1_weight": decoder_l1_weight,
            "decoder_gsiou_weight": decoder_gsiou_weight,
            "decoder_auxiliary_weight": decoder_auxiliary_weight,
            "no_object_weight": no_object_weight,
            "token_negative_ratio": token_negative_ratio,
        }
        for name, value in weights.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
            setattr(self, name, float(value))
        self.gamma, self.kappa = float(gsiou_gamma), float(gsiou_kappa)

    def _token_loss(
        self, outputs: dict[str, torch.Tensor], token_targets: list[torch.Tensor],
        indices: list[tuple[torch.Tensor, torch.Tensor]], *,
        background_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Supervise matched phrases and hard negatives outside annotated regions."""
        logits, query_mask = outputs["pred_token_logits"], outputs["query_mask"]
        log_probability = logits.float().log_softmax(dim=-1)
        losses: list[torch.Tensor] = []
        for batch_index, (source, target) in enumerate(indices):
            if source.numel():
                masks = token_targets[batch_index][target].to(logits.device, dtype=torch.bool)
                positive = log_probability[batch_index, source, :-1].masked_fill(~masks, -torch.inf)
                losses.append(-torch.logsumexp(positive, dim=-1))
            unmatched_mask = (query_mask if background_mask is None else background_mask)[batch_index].clone()
            unmatched_mask[source] = False
            unmatched = torch.nonzero(unmatched_mask, as_tuple=False).flatten()
            if not unmatched.numel():
                continue
            negative = -log_probability[batch_index, unmatched, -1]
            count = min(unmatched.numel(), math.ceil(self.token_negative_ratio * max(1, source.numel())))
            if not count:
                continue
            negative = negative.topk(count).values
            losses.append(self.no_object_weight * negative)
        if not losses:
            return logits[..., -1].float().sum() * 0.0
        return torch.cat(losses).mean()

    def _objectness_loss(
        self, outputs: dict[str, torch.Tensor],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        logits = outputs["pred_objectness_logits"].float()
        labels = torch.zeros_like(logits)
        for batch_index, (source, _) in enumerate(indices):
            labels[batch_index, source] = 1.0
        weights = torch.where(labels.bool(), 1.0, self.no_object_weight) * outputs["query_mask"]
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        return (loss * weights).sum() / weights.sum().clamp_min(1e-6)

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
        prefix: str,
    ) -> tuple[dict[str, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
        indices = self.matcher(outputs, targets)
        l1, gsiou = self._box_losses(outputs, targets, indices)
        losses = {f"{prefix}l1": l1, f"{prefix}gsiou": gsiou}
        losses[f"{prefix}objectness"] = self._objectness_loss(outputs, indices)
        return losses, indices

    def forward(
        self, outputs: dict[str, Any], targets: list[dict[str, Any]], *,
        loss_scales: LossScales | Mapping[str, float] | None = None,
        return_matches: bool = False,
    ) -> dict[str, Any]:
        scales = loss_scales if isinstance(loss_scales, LossScales) else LossScales.from_mapping(loss_scales)
        if scales.encoder == 0 and scales.decoder == 0:
            raise ValueError("At least one of encoder or decoder loss scales must be positive.")
        token_targets = build_batch_token_targets(targets, outputs["text_offsets"], outputs["valid_token_mask"])
        losses: dict[str, Any] = {}
        matches = {}
        zero = outputs["encoder_outputs"]["pred_token_logits"][..., -1].float().sum() * 0.0
        encoder_total = decoder_total = zero
        if scales.encoder > 0:
            encoder = outputs["encoder_outputs"]
            indices, background_mask = match_encoder_tokens(encoder, targets, token_targets)
            losses["encoder_token"] = self._token_loss(
                encoder, token_targets, indices, background_mask=background_mask,
            )
            matches["encoder"] = indices
            pan = outputs["pan_outputs"]
            pan_indices, pan_background = match_encoder_tokens(pan, targets, token_targets)
            losses["pan_token"] = self._token_loss(
                pan, token_targets, pan_indices, background_mask=pan_background,
            )
            matches["pan"] = pan_indices
            intermediate_total = zero
            for index, auxiliary in enumerate(outputs["encoder_grounding_aux"]):
                key = f"encoder_layer_{index}_token"
                losses[key] = self._token_loss(
                    auxiliary, token_targets, indices, background_mask=background_mask,
                )
                intermediate_total = intermediate_total + losses[key]
            losses["encoder_intermediate_token"] = intermediate_total
            encoder_total = scales.encoder * (
                self.encoder_token_weight * (losses["encoder_token"] + losses["pan_token"]) / 2
                + self.encoder_intermediate_token_weight * intermediate_total
            )
        if scales.decoder > 0:
            if "pred_boxes" not in outputs:
                raise ValueError("Decoder losses were requested from encoder-only outputs.")
            decoder_losses, indices = self._compute_set_losses(outputs, targets, "decoder_")
            losses.update(decoder_losses)
            matches["decoder"] = indices
            decoder_total = scales.decoder * (
                self.decoder_objectness_weight * losses["decoder_objectness"]
                + scales.decoder_l1 * self.decoder_l1_weight * losses["decoder_l1"]
                + scales.decoder_gsiou * self.decoder_gsiou_weight * losses["decoder_gsiou"]
            )
            for index, auxiliary in enumerate(outputs.get("aux_outputs", [])):
                prefix = f"aux_{index}_"
                auxiliary_losses, _ = self._compute_set_losses(auxiliary, targets, prefix)
                losses.update(auxiliary_losses)
                decoder_total = decoder_total + scales.decoder * scales.auxiliary * self.decoder_auxiliary_weight * (
                    self.decoder_objectness_weight * losses[prefix + "objectness"]
                    + scales.decoder_l1 * self.decoder_l1_weight * losses[prefix + "l1"]
                    + scales.decoder_gsiou * self.decoder_gsiou_weight * losses[prefix + "gsiou"]
                )
        losses.update(loss_encoder_total=encoder_total, loss_decoder_total=decoder_total,
                      loss_total=encoder_total + decoder_total)
        if return_matches:
            losses["_matches"] = matches
        return losses
