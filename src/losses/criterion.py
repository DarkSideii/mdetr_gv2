"""Caption-span and PAN region-text supervision with class-agnostic decoder losses."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import roi_align

from ..data.phrase_token_targets import build_span_targets, pool_spans
from .box_ops import box_cxcywh_to_xyxy, normalized_cxcywh_to_absolute_xyxy
from .gsiou import aligned_gsiou_loss
from .matcher import HungarianMatcher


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
        encoder_span_weight: float = 1.0, pan_region_text_weight: float = 1.0,
        decoder_objectness_weight: float = 1.0, decoder_l1_weight: float = 5.0,
        decoder_gsiou_weight: float = 2.0, decoder_auxiliary_weight: float = 1.0,
        no_object_weight: float = 0.1,
        gsiou_gamma: float = -3.0, gsiou_kappa: float = 16.0,
    ) -> None:
        super().__init__()
        self.matcher, self.image_size = matcher, image_size
        weights = {
            "encoder_span_weight": encoder_span_weight,
            "pan_region_text_weight": pan_region_text_weight,
            "decoder_objectness_weight": decoder_objectness_weight, "decoder_l1_weight": decoder_l1_weight,
            "decoder_gsiou_weight": decoder_gsiou_weight,
            "decoder_auxiliary_weight": decoder_auxiliary_weight,
            "no_object_weight": no_object_weight,
        }
        for name, value in weights.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
            setattr(self, name, float(value))
        self.gamma, self.kappa = float(gsiou_gamma), float(gsiou_kappa)

    @staticmethod
    def _span_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        active = labels != -100
        if not active.any():
            return logits.float().sum() * 0.0
        return F.cross_entropy(logits[active].float(), labels[active])

    @staticmethod
    def _region_text_loss(outputs, targets, object_spans):
        """Align pooled GT regions with phrase embeddings; repeated phrases are positives."""
        features = outputs["pan_outputs"]["features"]
        valid_ratios = outputs["pan_outputs"]["valid_ratios"]
        text = outputs["text_features"]
        counts = [len(target["boxes"]) for target in targets]
        if len(features) != valid_ratios.shape[1] or valid_ratios.shape != (len(targets), len(features), 2):
            raise ValueError("PAN feature levels and valid ratios do not match the target batch.")
        if any(count != len(spans) for count, spans in zip(counts, object_spans)):
            raise ValueError("Every ground-truth box must have one phrase span.")
        if any(target.get("class_names") is not None and len(target["class_names"]) != count
               for target, count in zip(targets, counts)):
            raise ValueError("Annotation names must align with ground-truth boxes.")
        if not sum(counts):
            zero = text.float().sum() * 0.0 + outputs["region_text_scale"] * 0.0
            for feature in features:
                zero = zero + feature.float().sum() * 0.0
            return zero, {"correct": 0, "count": 0}

        batch_indices = torch.repeat_interleave(
            torch.arange(len(targets), device=text.device), torch.tensor(counts, device=text.device),
            output_size=sum(counts),
        )
        boxes = torch.cat([box_cxcywh_to_xyxy(target["boxes"].to(text.device).float())
                           for target in targets])
        regions = []
        for level, feature in enumerate(features):
            height, width = feature.shape[-2:]
            scale = valid_ratios[:, level].float() * boxes.new_tensor([width, height])
            scaled = boxes * scale[batch_indices].repeat(1, 2)
            rois = torch.cat((batch_indices[:, None].float(), scaled), dim=1)
            regions.append(roi_align(feature.float(), rois, output_size=1, aligned=True).flatten(1))
        regions = F.normalize(torch.stack(regions).mean(0), dim=-1, eps=1e-6)

        unique_spans, region_names, phrase_names = [], [], []
        for target, spans in zip(targets, object_spans):
            # Annotation names keep singular/plural aliases from becoming negatives.
            names = target.get("class_names")
            if names is None:
                names = [target["caption"][start:end]
                         for start, end in target["phrase_spans"].detach().cpu().tolist()]
            names = [" ".join(name.casefold().replace("-", " ").replace("_", " ").split()) for name in names]
            indices = {}
            for index, span in enumerate(spans.detach().cpu().tolist()):
                previous = indices.setdefault(tuple(span), index)
                if names[previous] != names[index]:
                    raise ValueError("One caption span has conflicting annotation names.")
            selected = list(indices.values())
            unique_spans.append(spans[selected])
            region_names.extend(names)
            phrase_names.extend(names[index] for index in selected)
        phrase_features, phrase_mask = pool_spans(text, unique_spans)
        phrases = F.normalize(phrase_features[phrase_mask].float(), dim=-1, eps=1e-6)
        identities = {name: index for index, name in enumerate(dict.fromkeys(phrase_names))}
        region_ids = torch.tensor([identities[name] for name in region_names], device=text.device)
        phrase_ids = torch.tensor([identities[name] for name in phrase_names], device=text.device)
        positive = region_ids[:, None] == phrase_ids[None, :]
        logits = outputs["region_text_scale"].float() * (regions @ phrases.T)
        losses = F.binary_cross_entropy_with_logits(logits, positive.float(), reduction="none")
        positives = (losses * positive).sum(-1) / positive.sum(-1)
        negative = ~positive
        negatives = (losses * negative).sum(-1) / negative.sum(-1).clamp_min(1)
        loss = ((positives + negatives) / (1 + negative.any(-1).float())).mean()
        correct = positive.gather(1, logits.detach().argmax(-1, keepdim=True)).sum()
        return loss, {"correct": correct, "count": len(regions)}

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
        losses: dict[str, Any] = {}
        matches = {}
        zero = outputs["span_logits"].float().sum() * 0.0
        encoder_total = decoder_total = zero
        if scales.encoder > 0:
            labels, object_spans = build_span_targets(targets, outputs["text_offsets"], outputs["valid_token_mask"])
            losses["encoder_span"] = self._span_loss(outputs["span_logits"], labels)
            losses["pan_region_text"], region_metrics = self._region_text_loss(outputs, targets, object_spans)
            encoder_total = scales.encoder * (
                self.encoder_span_weight * losses["encoder_span"]
                + self.pan_region_text_weight * losses["pan_region_text"]
            )
            if return_matches:
                losses["_region_text"] = region_metrics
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
