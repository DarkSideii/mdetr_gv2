from __future__ import annotations

import csv
import math
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import get
from ..data.ontologies import get_ontology
from ..data.holdout import check_checkpoint_split, training_split_metadata
from ..data.phrase_token_targets import build_batch_token_targets
from ..losses.box_ops import box_cxcywh_to_xyxy, box_iou
from ..losses.criterion import LossScales, SetCriterion
from ..utils import move_targets_to_device
from .evaluator import CocoHBBAccumulator
from .optim import (
    WarmupCosinePhaseScheduler, WarmupStepPhaseScheduler, build_optimizer, build_scheduler,
)


PHASE_NAMES = (
    "encoder_pretrain",
    "decoder_handoff",
    "joint",
    "localization",
)

_PHASE_LABELS = {
    "encoder_pretrain": "Phase 1 - Encoder pretraining",
    "decoder_handoff": "Phase 2 - Decoder handoff",
    "joint": "Phase 3 - Joint training",
    "localization": "Phase 4 - Localization fine-tuning",
}


@dataclass(frozen=True)
class TrainingPhase:
    name: str
    epochs: int
    run_decoder: bool
    encoder_trainable: bool
    decoder_trainable: bool
    encoder_lr_scale: float
    decoder_lr_scale: float
    loss_scales: LossScales
    auxiliary_start: float = 1.0
    auxiliary_end: float = 1.0
    coco_eval: bool = False

    @property
    def label(self) -> str:
        return _PHASE_LABELS[self.name]


class _MetricAccumulator:
    def __init__(self) -> None:
        self.sums: dict[str, float] = defaultdict(float)
        self.counts: dict[str, float] = defaultdict(float)

    def add(self, name: str, value: float | torch.Tensor, count: int | float = 1) -> None:
        if count <= 0:
            return
        numeric = float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
        self.sums[name] += numeric
        self.counts[name] += float(count)

    def add_sum(self, name: str, total: torch.Tensor | float, count: int) -> None:
        self.add(name, total, count)

    def means(self) -> dict[str, float]:
        result = {
            name: self.sums[name] / self.counts[name]
            for name in self.sums
            if self.counts[name] > 0
        }
        if (
            "encoder_objectness_positive" in result
            and "encoder_objectness_negative" in result
        ):
            result["encoder_objectness_gap"] = (
                result["encoder_objectness_positive"]
                - result["encoder_objectness_negative"]
            )
        return result


def _phase_mapping(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = get(config, f"training.phases.{name}", {})
    return value if isinstance(value, dict) else {}


def build_training_phase(config: dict[str, Any], name: str) -> TrainingPhase:
    """Build one independently runnable training phase from YAML."""
    if name not in PHASE_NAMES:
        raise ValueError(f"Unknown phase '{name}'. Choose from: {', '.join(PHASE_NAMES)}")

    values = _phase_mapping(config, name)

    phase_epoch_defaults = {
        "encoder_pretrain": 200,
        "decoder_handoff": 2,
        "joint": 38,
        "localization": 10,
    }
    epochs = int(values.get("epochs", phase_epoch_defaults[name]))
    if epochs < 1:
        raise ValueError(f"training.phases.{name}.epochs must be positive.")

    if name == "encoder_pretrain":
        return TrainingPhase(
            name=name,
            epochs=epochs,
            run_decoder=False,
            encoder_trainable=True,
            decoder_trainable=False,
            encoder_lr_scale=float(values.get("encoder_lr_scale", 1.0)),
            decoder_lr_scale=0.0,
            loss_scales=LossScales(encoder=1.0, decoder=0.0, auxiliary=0.0),
            coco_eval=False,
        )
    if name == "decoder_handoff":
        return TrainingPhase(
            name=name,
            epochs=epochs,
            run_decoder=True,
            encoder_trainable=False,
            decoder_trainable=True,
            encoder_lr_scale=0.0,
            decoder_lr_scale=float(values.get("decoder_lr_scale", 1.0)),
            loss_scales=LossScales(encoder=0.0, decoder=1.0),
            auxiliary_start=float(values.get("auxiliary_start", 0.25)),
            auxiliary_end=float(values.get("auxiliary_end", 1.0)),
            coco_eval=False,
        )
    if name == "joint":
        return TrainingPhase(
            name=name,
            epochs=epochs,
            run_decoder=True,
            encoder_trainable=True,
            decoder_trainable=True,
            encoder_lr_scale=float(values.get("encoder_lr_scale", 0.25)),
            decoder_lr_scale=float(values.get("decoder_lr_scale", 1.0)),
            loss_scales=LossScales(
                encoder=float(values.get("encoder_loss_scale", 0.5)),
                decoder=1.0,
                auxiliary=float(values.get("auxiliary_scale", 1.0)),
            ),
            coco_eval=bool(values.get("coco_eval", True)),
        )
    return TrainingPhase(
        name=name,
        epochs=epochs,
        run_decoder=True,
        encoder_trainable=True,
        decoder_trainable=True,
        encoder_lr_scale=float(values.get("encoder_lr_scale", 0.10)),
        decoder_lr_scale=float(values.get("decoder_lr_scale", 1.0)),
        loss_scales=LossScales(
            encoder=float(values.get("encoder_loss_scale", 0.25)),
            decoder=1.0,
            decoder_token=float(values.get("decoder_token_scale", 0.5)),
            decoder_l1=float(values.get("decoder_l1_scale", 1.0)),
            decoder_gsiou=float(values.get("decoder_gsiou_scale", 1.0)),
            auxiliary=float(values.get("auxiliary_scale", 0.5)),
        ),
        coco_eval=bool(values.get("coco_eval", True)),
    )


def build_training_phases(config: dict[str, Any]) -> list[TrainingPhase]:
    return [build_training_phase(config, name) for name in PHASE_NAMES]


def _previous_phase_name(name: str) -> str | None:
    index = PHASE_NAMES.index(name)
    return PHASE_NAMES[index - 1] if index > 0 else None


def _phase_loss_scales(phase: TrainingPhase, epoch: int) -> LossScales:
    if phase.epochs <= 1:
        auxiliary = phase.auxiliary_end
    else:
        progress = epoch / (phase.epochs - 1)
        auxiliary = phase.auxiliary_start + progress * (
            phase.auxiliary_end - phase.auxiliary_start
        )
    return replace(
        phase.loss_scales,
        auxiliary=phase.loss_scales.auxiliary * auxiliary,
    )


def _autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    if precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    raise ValueError(f"Unknown precision: {precision}")


def _parameter_side(name: str) -> str:
    return "decoder" if name.casefold().startswith("decoder.") else "encoder"


def _capture_base_trainability(model: nn.Module) -> dict[str, bool]:
    return {name: parameter.requires_grad for name, parameter in model.named_parameters()}


def _set_phase_trainability(
    model: nn.Module,
    phase: TrainingPhase,
    base_trainability: dict[str, bool],
) -> None:
    for name, parameter in model.named_parameters():
        enabled = (
            phase.decoder_trainable
            if _parameter_side(name) == "decoder"
            else phase.encoder_trainable
        )
        parameter.requires_grad_(base_trainability.get(name, False) and enabled)

    encoder_modules = (
        getattr(model, "backbone", None),
        getattr(model, "text", None),
        getattr(model, "fusion", None),
        getattr(model, "encoder", None),
        getattr(model, "proposal_head", None),
    )
    for module in encoder_modules:
        if module is not None:
            module.train(phase.encoder_trainable)
    decoder = getattr(model, "decoder", None)
    if decoder is not None:
        decoder.train(phase.decoder_trainable)


def _token_probabilities(
    logits: torch.Tensor,
    valid_token_mask: torch.Tensor,
) -> torch.Tensor:
    token_length = valid_token_mask.shape[-1]
    token_logits = logits[..., :token_length].masked_fill(
        ~valid_token_mask[:, None, :],
        torch.finfo(logits.dtype).min,
    )
    full_logits = torch.cat((token_logits, logits[..., -1:]), dim=-1)
    return full_logits.softmax(dim=-1)[..., :token_length]


def _matched_span_values(
    probabilities: torch.Tensor,
    token_targets: list[torch.Tensor],
    batch_index: int,
    source_indices: torch.Tensor,
    target_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_masks = token_targets[batch_index][target_indices].to(
        probabilities.device,
        dtype=torch.bool,
    )
    selected = probabilities[batch_index, source_indices]
    span_mass = (selected * target_masks.to(selected.dtype)).sum(dim=-1)
    top_token = selected.argmax(dim=-1)
    top_token_hit = target_masks.gather(1, top_token.unsqueeze(1)).squeeze(1)
    return span_mass, top_token_hit


def _aligned_box_iou(
    predicted_cxcywh: torch.Tensor,
    target_cxcywh: torch.Tensor,
) -> torch.Tensor:
    pairwise, _ = box_iou(
        box_cxcywh_to_xyxy(predicted_cxcywh),
        box_cxcywh_to_xyxy(target_cxcywh),
    )
    return pairwise.diagonal()


def _add_encoder_metrics(
    accumulator: _MetricAccumulator,
    *,
    outputs: dict[str, torch.Tensor],
    targets: list[dict[str, Any]],
    token_targets: list[torch.Tensor],
    valid_token_mask: torch.Tensor,
    indices: list[tuple[torch.Tensor, torch.Tensor]],
) -> None:
    probabilities = _token_probabilities(
        outputs["pred_token_logits"],
        valid_token_mask,
    )
    for batch_index, (source_indices, target_indices) in enumerate(indices):
        if source_indices.numel() == 0:
            continue
        span_mass, _ = _matched_span_values(
            probabilities,
            token_targets,
            batch_index,
            source_indices,
            target_indices,
        )
        accumulator.add_sum("encoder_span_mass", span_mass.sum(), int(span_mass.numel()))

        predicted_boxes = outputs["pred_boxes"][batch_index, source_indices]
        target_boxes = targets[batch_index]["boxes"].to(predicted_boxes.device)[
            target_indices
        ]
        aligned = _aligned_box_iou(predicted_boxes, target_boxes)
        accumulator.add_sum(
            "encoder_coarse_iou",
            aligned.sum(),
            int(aligned.numel()),
        )


def _add_objectness_metrics(
    accumulator: _MetricAccumulator,
    encoder: dict[str, torch.Tensor],
    indices: list[tuple[torch.Tensor, torch.Tensor]],
) -> None:
    probabilities = encoder["pred_objectness"].sigmoid()
    for batch_index, (source_indices, _) in enumerate(indices):
        valid = encoder["query_mask"][batch_index]
        positive = torch.zeros_like(valid)
        positive[source_indices] = True
        positive &= valid
        negative = valid & ~positive
        if positive.any():
            accumulator.add_sum(
                "encoder_objectness_positive",
                probabilities[batch_index][positive].sum(),
                int(positive.sum().item()),
            )
        if negative.any():
            accumulator.add_sum(
                "encoder_objectness_negative",
                probabilities[batch_index][negative].sum(),
                int(negative.sum().item()),
            )


def _grounding_scores(
    outputs: dict[str, torch.Tensor],
    valid_token_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities = _token_probabilities(
        outputs["pred_token_logits"],
        valid_token_mask,
    )
    return probabilities.max(dim=-1)


def _add_seed_recalls(
    accumulator: _MetricAccumulator,
    *,
    encoder: dict[str, torch.Tensor],
    targets: list[dict[str, Any]],
    token_targets: list[torch.Tensor],
    valid_token_mask: torch.Tensor,
    topk_values: tuple[int, ...],
    iou_threshold: float,
) -> None:
    grounding_confidence, token_id = _grounding_scores(encoder, valid_token_mask)
    ranking_score = encoder["pred_objectness"].sigmoid() * grounding_confidence

    for batch_index, target in enumerate(targets):
        target_count = int(target["boxes"].shape[0])
        if target_count == 0:
            continue
        valid_indices = torch.nonzero(
            encoder["query_mask"][batch_index],
            as_tuple=False,
        ).flatten()
        if valid_indices.numel() == 0:
            for topk in topk_values:
                accumulator.add_sum(
                    f"seed_grounded_recall@{topk}",
                    0.0,
                    target_count,
                )
            continue

        ranked = valid_indices[
            torch.argsort(ranking_score[batch_index, valid_indices], descending=True)
        ]
        target_boxes = box_cxcywh_to_xyxy(target["boxes"].to(ranking_score.device))
        target_masks = token_targets[batch_index].to(
            ranking_score.device,
            dtype=torch.bool,
        )

        for topk in topk_values:
            selected = ranked[: min(topk, ranked.numel())]
            predicted_boxes = box_cxcywh_to_xyxy(
                encoder["pred_boxes"][batch_index, selected]
            )
            iou, _ = box_iou(predicted_boxes, target_boxes)
            selected_token_ids = token_id[batch_index, selected]
            token_hit = target_masks[:, selected_token_ids].transpose(0, 1)
            grounded_found = ((iou >= iou_threshold) & token_hit).any(dim=0)
            accumulator.add_sum(
                f"seed_grounded_recall@{topk}",
                grounded_found.float().sum(),
                target_count,
            )


def _add_decoder_improvement_metrics(
    accumulator: _MetricAccumulator,
    *,
    outputs: dict[str, Any],
    targets: list[dict[str, Any]],
    token_targets: list[torch.Tensor],
    valid_token_mask: torch.Tensor,
    decoder_indices: list[tuple[torch.Tensor, torch.Tensor]],
) -> None:
    final_probabilities = _token_probabilities(
        outputs["pred_token_logits"],
        valid_token_mask,
    )
    seed_probabilities = _token_probabilities(
        outputs["selected_encoder_token_logits"],
        valid_token_mask,
    )
    encoder_boxes = outputs["encoder_outputs"]["pred_boxes"]

    for batch_index, (source_indices, target_indices) in enumerate(decoder_indices):
        if source_indices.numel() == 0:
            continue

        seed_mass, _ = _matched_span_values(
            seed_probabilities,
            token_targets,
            batch_index,
            source_indices,
            target_indices,
        )
        final_mass, _ = _matched_span_values(
            final_probabilities,
            token_targets,
            batch_index,
            source_indices,
            target_indices,
        )

        selected_dense_indices = outputs["selected_encoder_indices"][
            batch_index,
            source_indices,
        ]
        seed_boxes = encoder_boxes[batch_index, selected_dense_indices]
        final_boxes = outputs["pred_boxes"][batch_index, source_indices]
        target_boxes = targets[batch_index]["boxes"].to(final_boxes.device)[
            target_indices
        ]
        seed_iou = _aligned_box_iou(seed_boxes, target_boxes)
        final_iou = _aligned_box_iou(final_boxes, target_boxes)

        count = int(final_iou.numel())
        accumulator.add_sum("seed_box_iou", seed_iou.sum(), count)
        accumulator.add_sum("decoder_box_iou", final_iou.sum(), count)
        accumulator.add_sum("decoder_box_iou_gain", (final_iou - seed_iou).sum(), count)
        accumulator.add_sum("seed_span_mass", seed_mass.sum(), count)
        accumulator.add_sum("decoder_span_mass", final_mass.sum(), count)
        accumulator.add_sum(
            "decoder_span_mass_gain",
            (final_mass - seed_mass).sum(),
            count,
        )


def _add_decoder_recalls(
    accumulator: _MetricAccumulator,
    *,
    outputs: dict[str, Any],
    targets: list[dict[str, Any]],
    token_targets: list[torch.Tensor],
    valid_token_mask: torch.Tensor,
    iou_threshold: float,
) -> None:
    _, token_id = _grounding_scores(outputs, valid_token_mask)
    for batch_index, target in enumerate(targets):
        target_count = int(target["boxes"].shape[0])
        if target_count == 0:
            continue
        active = torch.nonzero(outputs["query_mask"][batch_index], as_tuple=False).flatten()
        if active.numel() == 0:
            accumulator.add_sum("decoder_box_recall", 0.0, target_count)
            accumulator.add_sum("decoder_grounded_recall", 0.0, target_count)
            continue

        predicted_boxes = box_cxcywh_to_xyxy(outputs["pred_boxes"][batch_index, active])
        target_boxes = box_cxcywh_to_xyxy(target["boxes"].to(predicted_boxes.device))
        iou, _ = box_iou(predicted_boxes, target_boxes)
        target_masks = token_targets[batch_index].to(predicted_boxes.device, dtype=torch.bool)
        active_token_ids = token_id[batch_index, active]
        token_hit = target_masks[:, active_token_ids].transpose(0, 1)
        box_found = (iou >= iou_threshold).any(dim=0)
        grounded_found = ((iou >= iou_threshold) & token_hit).any(dim=0)
        accumulator.add_sum(
            "decoder_box_recall",
            box_found.float().sum(),
            target_count,
        )
        accumulator.add_sum(
            "decoder_grounded_recall",
            grounded_found.float().sum(),
            target_count,
        )


def _collect_batch_metrics(
    accumulator: _MetricAccumulator,
    *,
    outputs: dict[str, Any],
    targets: list[dict[str, Any]],
    criterion: SetCriterion,
    topk_values: tuple[int, ...],
    iou_threshold: float,
    phase: TrainingPhase | None = None,
    matches: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] | None = None,
) -> None:
    phase_name = phase.name if phase is not None else "joint"
    token_targets = build_batch_token_targets(
        targets,
        outputs["text_offsets"],
        outputs["valid_token_mask"],
    )
    encoder = outputs["encoder_outputs"]
    encoder_indices: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    if phase_name in {"encoder_pretrain", "joint", "localization"}:
        encoder_indices = (
            matches["encoder"]
            if matches is not None and "encoder" in matches
            else criterion.matcher(encoder, targets, token_targets)
        )
        _add_encoder_metrics(
            accumulator,
            outputs=encoder,
            targets=targets,
            token_targets=token_targets,
            valid_token_mask=outputs["valid_token_mask"],
            indices=encoder_indices,
        )

        # Phase 1 needs only the final top-K grounded recall. Joint/localization
        # retain the configured K values for deeper diagnosis.
        phase_topk = (
            (max(topk_values),)
            if phase_name == "encoder_pretrain"
            else topk_values
        )
        _add_seed_recalls(
            accumulator,
            encoder=encoder,
            targets=targets,
            token_targets=token_targets,
            valid_token_mask=outputs["valid_token_mask"],
            topk_values=phase_topk,
            iou_threshold=iou_threshold,
        )

    # Detailed foreground/background separation is useful during joint tuning,
    # but it is intentionally not part of the short Phase 1/2 reports.
    if phase_name in {"joint", "localization"}:
        assert encoder_indices is not None
        _add_objectness_metrics(accumulator, encoder, encoder_indices)

    if all(key in outputs for key in ("pred_boxes", "pred_token_logits", "query_mask")):
        decoder_indices = (
            matches["decoder"]
            if matches is not None and "decoder" in matches
            else criterion.matcher(outputs, targets, token_targets)
        )
        _add_decoder_improvement_metrics(
            accumulator,
            outputs=outputs,
            targets=targets,
            token_targets=token_targets,
            valid_token_mask=outputs["valid_token_mask"],
            decoder_indices=decoder_indices,
        )
        _add_decoder_recalls(
            accumulator,
            outputs=outputs,
            targets=targets,
            token_targets=token_targets,
            valid_token_mask=outputs["valid_token_mask"],
            iou_threshold=iou_threshold,
        )


def _add_loss_metrics(
    accumulator: _MetricAccumulator,
    losses: dict[str, Any],
) -> None:
    for name, value in losses.items():
        if name.startswith("_") or not torch.is_tensor(value) or value.numel() != 1:
            continue
        accumulator.add(f"val_{name}", value)


@torch.no_grad()
def validation_summary(
    model: nn.Module,
    criterion: SetCriterion,
    loader: DataLoader,
    device: torch.device,
    precision: str,
    phase: TrainingPhase,
    loss_scales: LossScales,
    *,
    topk_values: tuple[int, ...],
    iou_threshold: float,
    image_size: int,
    ontology_classes: tuple[str, ...],
) -> dict[str, float]:
    model.eval()
    accumulator = _MetricAccumulator()
    coco = (
        CocoHBBAccumulator(
            image_size=image_size,
            ontology_classes=ontology_classes,
        )
        if phase.coco_eval
        else None
    )

    for samples, targets, captions in loader:
        samples = samples.to(device)
        targets = move_targets_to_device(targets, device)
        with _autocast_context(device, precision):
            outputs = model(samples, captions, encoder_only=not phase.run_decoder)
            losses = criterion(
                outputs,
                targets,
                loss_scales=loss_scales,
                return_matches=True,
            )

        _add_loss_metrics(accumulator, losses)
        _collect_batch_metrics(
            accumulator,
            outputs=outputs,
            targets=targets,
            criterion=criterion,
            topk_values=topk_values,
            iou_threshold=iou_threshold,
            phase=phase,
            matches=losses.get("_matches"),
        )
        if coco is not None:
            coco.update(outputs=outputs, targets=targets, captions=captions)

    metrics = accumulator.means()
    metrics["val_loss"] = metrics.get("val_loss_total", 0.0)
    if coco is not None:
        metrics.update(coco.compute(silent=True))
    return metrics


def _metric_line(
    label: str,
    metrics: dict[str, float],
    keys: list[str],
) -> str | None:
    values = [f"{key}={metrics[key]:.4f}" for key in keys if key in metrics]
    return f"{label}: {' '.join(values)}" if values else None


def _phase_metric_lines(
    metrics: dict[str, float],
    phase: TrainingPhase,
    topk_values: tuple[int, ...],
) -> list[str]:
    seed_grounded_keys = [f"seed_grounded_recall@{value}" for value in topk_values]

    if phase.name == "encoder_pretrain":
        groups = [
            (
                "encoder",
                [
                    "encoder_span_mass",
                    "encoder_coarse_iou",
                    f"seed_grounded_recall@{max(topk_values)}",
                ],
            ),
        ]
    elif phase.name == "decoder_handoff":
        groups = [
            (
                "decoder",
                [
                    "decoder_box_iou",
                    "decoder_box_iou_gain",
                    "decoder_span_mass_gain",
                    "decoder_grounded_recall",
                ],
            ),
        ]
    elif phase.name == "joint":
        groups = [
            (
                "losses",
                [
                    "val_encoder_token",
                    "val_encoder_objectness",
                    "val_encoder_l1",
                    "val_encoder_gsiou",
                    "val_decoder_token",
                    "val_decoder_l1",
                    "val_decoder_gsiou",
                ],
            ),
            (
                "encoder safeguards",
                [
                    "encoder_span_mass",
                    "encoder_coarse_iou",
                    "encoder_objectness_gap",
                    *seed_grounded_keys,
                ],
            ),
            (
                "decoder",
                [
                    "seed_box_iou",
                    "decoder_box_iou",
                    "decoder_box_iou_gain",
                    "seed_span_mass",
                    "decoder_span_mass",
                    "decoder_span_mass_gain",
                    "decoder_grounded_recall",
                ],
            ),
            ("COCO HBB", ["AP", "AP50", "AP75", "APS", "APM", "APL"]),
        ]
    else:
        groups = [
            (
                "localization losses",
                ["val_decoder_l1", "val_decoder_gsiou"],
            ),
            (
                "localization",
                [
                    "seed_box_iou",
                    "decoder_box_iou",
                    "decoder_box_iou_gain",
                    "decoder_box_recall",
                ],
            ),
            ("COCO HBB", ["AP", "AP50", "AP75", "APS", "APM", "APL"]),
            (
                "grounding safeguards",
                [f"seed_grounded_recall@{max(topk_values)}", "decoder_span_mass"],
            ),
        ]

    return [
        line
        for label, keys in groups
        if (line := _metric_line(label, metrics, keys)) is not None
    ]


def _reported_metrics(
    metrics: dict[str, float],
    phase: TrainingPhase,
    topk_values: tuple[int, ...],
) -> dict[str, float]:
    """Return only the per-epoch metrics intended for the phase report/CSV."""
    if phase.name == "encoder_pretrain":
        keys = [
            "val_loss",
            "encoder_span_mass",
            "encoder_coarse_iou",
            f"seed_grounded_recall@{max(topk_values)}",
        ]
    elif phase.name == "decoder_handoff":
        keys = [
            "val_loss",
            "decoder_box_iou",
            "decoder_box_iou_gain",
            "decoder_span_mass_gain",
            "decoder_grounded_recall",
        ]
    else:
        return dict(metrics)
    return {key: metrics[key] for key in keys if key in metrics}


def _primary_metric(
    metrics: dict[str, float],
    phase: TrainingPhase,
    topk_values: tuple[int, ...],
) -> tuple[str, float]:
    if phase.name == "encoder_pretrain":
        key = f"seed_grounded_recall@{max(topk_values)}"
    elif phase.name == "decoder_handoff":
        key = "decoder_grounded_recall"
    elif phase.name == "joint":
        key = "AP"
    else:
        key = "AP75"
    if key in metrics:
        return key, metrics[key]
    return "negative_val_loss", -metrics["val_loss"]


def _write_metrics_csv(path: Path, row: dict[str, Any]) -> None:
    old_rows: list[dict[str, str]] = []
    fieldnames: list[str] = []
    if path.is_file():
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            old_rows = list(reader)

    for key in row:
        if key not in fieldnames:
            fieldnames.append(key)
    if not fieldnames:
        fieldnames = list(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(old_rows)
        writer.writerow(row)


def _load_model_checkpoint(
    model: nn.Module,
    criterion: SetCriterion,
    checkpoint_path: Path,
    expected_data_split: dict[str, Any],
) -> dict[str, Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    check_checkpoint_split(checkpoint, expected_data_split)
    model.load_state_dict(checkpoint["model"], strict=True)
    criterion.load_state_dict(checkpoint.get("criterion", {}), strict=False)
    return checkpoint


def train(
    *,
    model: nn.Module,
    criterion: SetCriterion,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict[str, Any],
    output_dir: str | Path,
    phase_name: str,
    resume: str | Path | None = None,
    init_checkpoint: str | Path | None = None,
) -> None:
    """Train one phase with its own epochs, scheduler, checkpoints, and metrics."""
    data_split = training_split_metadata(train_loader.dataset, val_loader.dataset)
    phase = build_training_phase(config, phase_name)
    output_root = Path(output_dir).expanduser().resolve()
    phase_output = output_root / phase.name
    if not resume and (phase_output / "checkpoint_last.pt").exists():
        raise ValueError(
            f"{phase_output} already contains a run. Use --resume with a compatible "
            "holdout checkpoint, or use a NEW --output-dir to restart Phase 1."
        )
    phase_output.mkdir(parents=True, exist_ok=True)

    if resume and init_checkpoint:
        raise ValueError("Use either resume or init_checkpoint, not both.")

    device = torch.device(get(config, "training.device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    model.to(device)
    criterion.to(device)

    base_trainability = _capture_base_trainability(model)
    start_epoch = 0
    global_step = 0
    best_value = float("-inf")
    initialization_source: str | None = None

    resume_checkpoint: dict[str, Any] | None = None
    if resume:
        resume_path = Path(resume).expanduser().resolve()
        resume_checkpoint = _load_model_checkpoint(model, criterion, resume_path, data_split)
        checkpoint_phase = str(resume_checkpoint.get("phase", ""))
        if checkpoint_phase and checkpoint_phase != phase.name:
            raise ValueError(
                f"Resume checkpoint belongs to phase '{checkpoint_phase}', not '{phase.name}'."
            )
        start_epoch = int(resume_checkpoint.get("phase_epoch", -1)) + 1
        global_step = int(resume_checkpoint.get("global_step", 0))
        best_value = float(resume_checkpoint.get("best_value", float("-inf")))
        initialization_source = str(resume_path)
    else:
        resolved_init: Path | None = None
        if init_checkpoint:
            resolved_init = Path(init_checkpoint).expanduser().resolve()
        else:
            previous = _previous_phase_name(phase.name)
            if previous is not None:
                resolved_init = output_root / previous / "checkpoint_best.pt"
        if resolved_init is not None:
            _load_model_checkpoint(model, criterion, resolved_init, data_split)
            initialization_source = str(resolved_init)

    model.train()
    criterion.train()
    _set_phase_trainability(model, phase, base_trainability)

    optimizer = build_optimizer(model, config)
    accumulation = int(get(config, "training.accumulation_steps", 1))
    updates_per_epoch = max(1, math.ceil(len(train_loader) / accumulation))
    total_steps = phase.epochs * updates_per_epoch
    warmup_fraction = float(get(config, "scheduler.warmup_fraction", 0.05))
    scheduler_type = str(get(config, "scheduler.type", "cosine")).casefold()
    if resume_checkpoint is not None:
        saved_type = resume_checkpoint["scheduler"].get("type", "cosine")
        if scheduler_type != saved_type:
            raise ValueError(
                f"Cannot resume a {saved_type} checkpoint with scheduler.type={scheduler_type}. "
                "Use the saved scheduler type to resume, or start a separate experiment."
            )
    scheduler: WarmupCosinePhaseScheduler = build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=round(total_steps * warmup_fraction),
        min_lr_ratio=float(get(config, "scheduler.min_lr_ratio", 0.01)),
        scheduler_type=scheduler_type,
        steps_per_epoch=updates_per_epoch,
        step_drop_last_epochs=get(config, "scheduler.step_drop_last_epochs", 10),
        step_gamma=float(get(config, "scheduler.step_gamma", 0.1)),
    )
    scheduler.set_phase_scales(
        encoder=phase.encoder_lr_scale,
        decoder=phase.decoder_lr_scale,
    )

    precision = str(get(config, "training.precision", "bf16")).casefold()
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and precision == "fp16",
    )
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        scheduler.load_state_dict(resume_checkpoint["scheduler"])
        if scaler.is_enabled() and resume_checkpoint.get("scaler"):
            scaler.load_state_dict(resume_checkpoint["scaler"])

    if start_epoch >= phase.epochs:
        raise ValueError(
            f"Phase {phase.name} already completed {start_epoch}/{phase.epochs} epochs."
        )

    clip_norm = float(get(config, "training.gradient_clip_norm", 0.1))
    print_every = int(get(config, "training.print_every", 20))
    topk_values = tuple(
        int(value)
        for value in get(config, "training.metrics.seed_topk", [100, 200, 300])
    )
    iou_threshold = float(get(config, "training.metrics.iou_threshold", 0.5))
    image_size = int(get(config, "data.image_size", 704))
    ontology = get_ontology(str(get(config, "data.dataset_type")))

    print(f"\n{phase.label}")
    print(f"epochs: {phase.epochs}")
    print(f"output: {phase_output}")
    if isinstance(scheduler, WarmupStepPhaseScheduler):
        print(
            f"scheduler: step | warmup_updates={scheduler.warmup_steps} | "
            f"LR x{scheduler.gamma:g} from epoch "
            f"{scheduler.drop_step // scheduler.steps_per_epoch + 1} (one drop)"
        )
    else:
        print(
            f"scheduler: cosine | warmup_updates={scheduler.warmup_steps} | "
            f"min_lr_ratio={scheduler.min_lr_ratio:g}"
        )
    if resume_checkpoint is not None:
        print(
            f"scheduler restored at update {scheduler.step_count}; "
            "saved schedule retained (no LR restart)."
        )
    if initialization_source:
        print(f"initialized from: {initialization_source}")
    print(
        f"decoder={'on' if phase.run_decoder else 'off'} "
        f"encoder_trainable={phase.encoder_trainable} "
        f"decoder_trainable={phase.decoder_trainable} "
        f"coco_eval={phase.coco_eval}"
    )

    metrics_path = phase_output / "metrics.csv"
    if resume is None and metrics_path.exists():
        metrics_path.unlink()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, phase.epochs):
        loss_scales = _phase_loss_scales(phase, epoch)
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)

        model.train()
        criterion.train()
        _set_phase_trainability(model, phase, base_trainability)

        epoch_start = time.time()
        running_loss = 0.0
        for batch_index, (samples, targets, captions) in enumerate(train_loader):
            samples = samples.to(device)
            targets = move_targets_to_device(targets, device)

            with _autocast_context(device, precision):
                outputs = model(
                    samples,
                    captions,
                    encoder_only=not phase.run_decoder,
                )
                losses = criterion(outputs, targets, loss_scales=loss_scales)
                loss = losses["loss_total"] / accumulation

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            should_step = (
                (batch_index + 1) % accumulation == 0
                or batch_index + 1 == len(train_loader)
            )
            if should_step:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                trainable_parameters = [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ]
                torch.nn.utils.clip_grad_norm_(trainable_parameters, clip_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            running_loss += float(losses["loss_total"].detach().cpu())
            if (batch_index + 1) % print_every == 0:
                print(
                    f"{phase.label} | Epoch {epoch + 1}/{phase.epochs} | "
                    f"Batch {batch_index + 1}/{len(train_loader)} | "
                    f"loss={running_loss / (batch_index + 1):.4f}"
                )

        metrics = validation_summary(
            model,
            criterion,
            val_loader,
            device,
            precision,
            phase,
            loss_scales,
            topk_values=topk_values,
            iou_threshold=iou_threshold,
            image_size=image_size,
            ontology_classes=ontology.classes,
        )
        elapsed = time.time() - epoch_start
        train_mean = running_loss / max(1, len(train_loader))
        primary_name, primary_value = _primary_metric(metrics, phase, topk_values)
        reported_metrics = _reported_metrics(metrics, phase, topk_values)

        print(
            f"\n{phase.label} | Epoch {epoch + 1}/{phase.epochs} | "
            f"train_loss={train_mean:.4f} val_loss={metrics['val_loss']:.4f} "
            f"seconds={elapsed:.1f}"
        )
        for line in _phase_metric_lines(metrics, phase, topk_values):
            print(line)

        row: dict[str, Any] = {
            "phase": phase.name,
            "epoch": epoch + 1,
            "phase_epochs": phase.epochs,
            "train_loss": train_mean,
            "seconds": elapsed,
            "primary_metric": primary_name,
            "primary_value": primary_value,
            **reported_metrics,
        }
        _write_metrics_csv(metrics_path, row)

        improved = primary_value > best_value
        if improved:
            best_value = primary_value

        checkpoint = {
            "data_split": data_split,
            "phase": phase.name,
            "phase_epoch": epoch,
            "phase_epochs": phase.epochs,
            "global_step": global_step,
            "model": model.state_dict(),
            "criterion": criterion.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "best_value": best_value,
            "validation_metrics": reported_metrics,
            "primary_metric": {"name": primary_name, "value": primary_value},
            "initialization_source": initialization_source,
            "config": config,
        }
        torch.save(checkpoint, phase_output / "checkpoint_last.pt")
        if improved:
            best_path = phase_output / "checkpoint_best.pt"
            torch.save(checkpoint, best_path)
            print(f"new best: {primary_name}={primary_value:.4f} -> {best_path}")
