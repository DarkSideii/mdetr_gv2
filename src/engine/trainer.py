"""Encoder pretraining, joint detection training, and optional localization fine-tuning."""
from __future__ import annotations

import csv
import math
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import get
from ..data.holdout import check_checkpoint_split, training_split_metadata
from ..data.ontologies import get_ontology
from ..data.phrase_token_targets import build_batch_token_targets
from ..losses.box_ops import box_cxcywh_to_xyxy, box_iou
from ..losses.criterion import LossScales, SetCriterion
from ..losses.matcher import match_encoder_tokens
from ..postprocess import box_token_probabilities
from ..utils import move_targets_to_device
from .evaluator import CocoHBBAccumulator
from .optim import ConstantPhaseScheduler, WarmupStepPhaseScheduler, build_optimizer, build_scheduler

PHASE_NAMES = ("encoder_pretrain", "joint", "localization")
_PHASE_LABELS = {
    "encoder_pretrain": "Phase 1 - Encoder token pretraining",
    "joint": "Phase 2 - Joint training",
    "localization": "Phase 3 - Optional localization fine-tuning",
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
        self.sums[name] += float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
        self.counts[name] += float(count)

    def add_sum(self, name: str, total: torch.Tensor | float, count: int) -> None:
        self.add(name, total, count)

    def means(self) -> dict[str, float]:
        result = {name: self.sums[name] / self.counts[name] for name in self.sums if self.counts[name] > 0}
        return result


def _phase_mapping(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = get(config, f"training.phases.{name}", {})
    return value if isinstance(value, dict) else {}


def build_training_phase(config: dict[str, Any], name: str) -> TrainingPhase:
    if name not in PHASE_NAMES:
        raise ValueError(f"Unknown phase '{name}'. Choose from: {', '.join(PHASE_NAMES)}")
    values = _phase_mapping(config, name)
    defaults = {"encoder_pretrain": 200, "joint": 100, "localization": 10}
    epochs = int(values.get("epochs", defaults[name]))
    if epochs < 1:
        raise ValueError(f"training.phases.{name}.epochs must be positive.")
    if name == "encoder_pretrain":
        return TrainingPhase(name, epochs, False, True, False,
                             float(values.get("encoder_lr_scale", 1.0)), 0.0,
                             LossScales(encoder=1.0, decoder=0.0, auxiliary=0.0))
    if name == "joint":
        return TrainingPhase(name, epochs, True, True, True,
                             float(values.get("encoder_lr_scale", 0.25)),
                             float(values.get("decoder_lr_scale", 1.0)),
                             LossScales(encoder=float(values.get("encoder_loss_scale", 0.5)),
                                        auxiliary=float(values.get("auxiliary_scale", 1.0))),
                             coco_eval=bool(values.get("coco_eval", True)))
    return TrainingPhase(name, epochs, True, True, True,
                         float(values.get("encoder_lr_scale", 0.10)),
                         float(values.get("decoder_lr_scale", 1.0)),
                         LossScales(encoder=float(values.get("encoder_loss_scale", 0.25)),
                                    decoder_l1=float(values.get("decoder_l1_scale", 1.0)),
                                    decoder_gsiou=float(values.get("decoder_gsiou_scale", 1.0)),
                                    auxiliary=float(values.get("auxiliary_scale", 0.5))),
                         coco_eval=bool(values.get("coco_eval", True)))


def build_training_phases(config: dict[str, Any], *, include_optional: bool = False) -> list[TrainingPhase]:
    names = PHASE_NAMES if include_optional else PHASE_NAMES[:2]
    return [build_training_phase(config, name) for name in names]


def _previous_phase_name(name: str) -> str | None:
    index = PHASE_NAMES.index(name)
    return PHASE_NAMES[index - 1] if index > 0 else None


def _autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    if precision in {"bf16", "fp16"}:
        return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
    raise ValueError(f"Unknown precision: {precision}")


def _capture_base_trainability(model: nn.Module) -> dict[str, bool]:
    return {name: parameter.requires_grad for name, parameter in model.named_parameters()}


def _set_phase_trainability(model: nn.Module, phase: TrainingPhase, base: dict[str, bool]) -> None:
    for name, parameter in model.named_parameters():
        enabled = phase.decoder_trainable if name.startswith("decoder.") else phase.encoder_trainable
        parameter.requires_grad_(base.get(name, False) and enabled)
    for name in ("backbone", "text", "pan_neck", "encoder", "pan_alignment"):
        getattr(model, name).train(phase.encoder_trainable)
    model.decoder.train(phase.decoder_trainable)


def _token_probabilities(logits: torch.Tensor, valid_token_mask: torch.Tensor) -> torch.Tensor:
    tokens = logits[..., :valid_token_mask.shape[-1]].masked_fill(
        ~valid_token_mask[:, None, :], torch.finfo(logits.dtype).min,
    )
    return torch.cat((tokens, logits[..., -1:]), -1).float().softmax(-1)[..., :-1]


def _matched_span_values(probabilities, token_targets, batch_index, source_indices, target_indices):
    masks = token_targets[batch_index][target_indices].to(probabilities.device, dtype=torch.bool)
    selected = probabilities[batch_index, source_indices]
    mass = (selected * masks.to(selected.dtype)).sum(-1)
    hit = masks.gather(1, selected.argmax(-1).unsqueeze(1)).squeeze(1)
    return mass, hit


def _aligned_box_iou(predicted_cxcywh: torch.Tensor, target_cxcywh: torch.Tensor) -> torch.Tensor:
    pairwise, _ = box_iou(box_cxcywh_to_xyxy(predicted_cxcywh), box_cxcywh_to_xyxy(target_cxcywh))
    return pairwise.diagonal()


def _add_encoder_metrics(accumulator, *, outputs, targets, token_targets, valid_token_mask, indices,
                         prefix="encoder"):
    probabilities = _token_probabilities(outputs["pred_token_logits"], valid_token_mask)
    for b, (source, destination) in enumerate(indices):
        if source.numel():
            mass, _ = _matched_span_values(probabilities, token_targets, b, source, destination)
            accumulator.add_sum(f"{prefix}_span_mass", mass.sum(), mass.numel())

        active = torch.nonzero(outputs["query_mask"][b], as_tuple=False).flatten()
        if not active.numel() or not len(targets[b]["boxes"]):
            continue
        points = outputs["spatial_coordinates"][b, active].float()
        boxes = targets[b]["boxes"].to(device=points.device, dtype=points.dtype)
        phrase_masks = token_targets[b].to(device=points.device, dtype=probabilities.dtype)
        scores = probabilities[b, active]

        if prefix == "encoder":
            nearest = torch.cdist(boxes[:, :2], points).argmin(-1)
            center_mass = (scores[nearest] * phrase_masks).sum(-1)
            accumulator.add_sum("encoder_gt_span_mass", center_mass.sum(), center_mass.numel())

        inside = ((points[:, None, :] - boxes[None, :, :2]).abs() <= boxes[None, :, 2:] / 2).all(-1)
        spans, assignments = torch.unique(phrase_masks, dim=0, return_inverse=True)
        for group, span in enumerate(spans):
            member_boxes = boxes[assignments == group]
            region = inside[:, assignments == group].any(-1)
            if not region.any():
                overflow = ((points[:, None, :] - member_boxes[None, :, :2]).abs()
                            - member_boxes[None, :, 2:] / 2).clamp_min(0)
                region[overflow.square().sum(-1).min(-1).values.argmin()] = True
            phrase_scores = scores @ span
            accumulator.add(f"{prefix}_spatial_pointing", region[phrase_scores.argmax()].float())
            if prefix == "encoder" and (~region).any():
                accumulator.add("encoder_spatial_gap", phrase_scores[region].mean() - phrase_scores[~region].mean())


def _add_decoder_metrics(accumulator, *, outputs, targets, decoder_indices):
    for b, (source, destination) in enumerate(decoder_indices):
        if not source.numel():
            continue
        iou = _aligned_box_iou(outputs["pred_boxes"][b, source],
                               targets[b]["boxes"].to(outputs["pred_boxes"].device)[destination])
        accumulator.add_sum("decoder_box_iou", iou.sum(), iou.numel())


def _add_decoder_recalls(accumulator, *, outputs, targets, token_targets, probabilities, iou_threshold):
    token_id = probabilities[..., :-1].argmax(-1)
    for b, target in enumerate(targets):
        n = len(target["boxes"])
        if not n:
            continue
        active = torch.nonzero(outputs["query_mask"][b], as_tuple=False).flatten()
        predicted = box_cxcywh_to_xyxy(outputs["pred_boxes"][b, active])
        iou, _ = box_iou(predicted, box_cxcywh_to_xyxy(target["boxes"].to(predicted.device)))
        masks = token_targets[b].to(predicted.device, dtype=torch.bool)
        token_hit = masks[:, token_id[b, active]].transpose(0, 1)
        accumulator.add_sum("decoder_box_recall", (iou >= iou_threshold).any(0).float().sum(), n)
        accumulator.add_sum("grounded_recall", ((iou >= iou_threshold) & token_hit).any(0).float().sum(), n)


def _collect_batch_metrics(accumulator, *, outputs, targets, criterion, iou_threshold,
                           matches=None):
    token_targets = build_batch_token_targets(targets, outputs["text_offsets"], outputs["valid_token_mask"])
    encoder = outputs["encoder_outputs"]
    encoder_matches = (matches["encoder"] if matches and "encoder" in matches
                       else match_encoder_tokens(encoder, targets, token_targets)[0])
    _add_encoder_metrics(accumulator, outputs=encoder, targets=targets, token_targets=token_targets,
                         valid_token_mask=outputs["valid_token_mask"], indices=encoder_matches)
    pan = outputs["pan_outputs"]
    pan_matches = (matches["pan"] if matches and "pan" in matches
                   else match_encoder_tokens(pan, targets, token_targets)[0])
    _add_encoder_metrics(accumulator, outputs=pan, targets=targets, token_targets=token_targets,
                         valid_token_mask=outputs["valid_token_mask"], indices=pan_matches, prefix="pan")
    if "pred_boxes" in outputs:
        indices = (matches["decoder"] if matches and "decoder" in matches
                   else criterion.matcher(outputs, targets))
        probabilities = box_token_probabilities(outputs)
        _add_decoder_metrics(accumulator, outputs=outputs, targets=targets, decoder_indices=indices)
        _add_decoder_recalls(accumulator, outputs=outputs, targets=targets, token_targets=token_targets,
                             probabilities=probabilities, iou_threshold=iou_threshold)
        return probabilities
    return None


def _add_loss_metrics(accumulator, losses):
    for name, value in losses.items():
        if not name.startswith("_") and torch.is_tensor(value) and value.numel() == 1:
            accumulator.add(f"val_{name}", value)


@torch.no_grad()
def validation_summary(model, criterion, loader, device, precision, phase, loss_scales, *,
                       iou_threshold, image_size, ontology_classes) -> dict[str, float]:
    model.eval()
    accumulator = _MetricAccumulator()
    coco = (CocoHBBAccumulator(image_size=image_size, ontology_classes=ontology_classes,
                               iou_threshold=iou_threshold) if phase.coco_eval else None)
    for samples, targets, captions in loader:
        samples, targets = samples.to(device), move_targets_to_device(targets, device)
        with _autocast_context(device, precision):
            outputs = model(samples, captions, encoder_only=not phase.run_decoder)
            losses = criterion(outputs, targets, loss_scales=loss_scales, return_matches=True)
        _add_loss_metrics(accumulator, losses)
        token_probabilities = _collect_batch_metrics(
            accumulator, outputs=outputs, targets=targets, criterion=criterion,
            iou_threshold=iou_threshold, matches=losses.get("_matches"),
        )
        if coco is not None:
            coco.update(outputs=outputs, targets=targets, captions=captions,
                        token_probabilities=token_probabilities)
    metrics = accumulator.means()
    metrics["val_loss"] = metrics.get("val_loss_total", 0.0)
    if coco is not None:
        metrics.update(coco.compute(silent=True))
    return metrics


def _metric_line(label, metrics, keys):
    values = [f"{key}={metrics[key]:.4f}" for key in keys if key in metrics]
    return f"{label}: {' '.join(values)}" if values else None


def _phase_metric_lines(metrics, phase) -> list[str]:
    decoder = ["decoder_box_iou", "decoder_box_recall"]
    decoder_losses = ["val_decoder_objectness", "val_decoder_l1", "val_decoder_gsiou"]
    encoder = ["encoder_span_mass", "encoder_gt_span_mass", "encoder_spatial_pointing", "encoder_spatial_gap"]
    pan = ["pan_span_mass", "pan_spatial_pointing"]
    if phase.name == "encoder_pretrain":
        groups = [("encoder", encoder), ("PAN", pan),
                  ("encoder losses", ["val_encoder_token", "val_pan_token"])]
    else:
        groups = [("losses", ["val_encoder_token", "val_pan_token", *decoder_losses]),
                  ("encoder", encoder), ("PAN", pan), ("decoder", decoder),
                  ("COCO HBB", ["AP", "AP50", "AP75", "APS", "APM", "APL"]),
                  ("final detections", ["grounded_recall", *[key for key in metrics
                                                            if key.startswith("detection_recall@")]])]
    return [line for label, keys in groups if (line := _metric_line(label, metrics, keys)) is not None]


def _primary_metric(metrics, phase) -> tuple[str, float]:
    if not phase.coco_eval:
        return "val_loss", metrics["val_loss"]
    key = "AP75" if phase.name == "localization" else "AP"
    return key, metrics[key]


def _reported_metrics(metrics, phase) -> dict[str, float]:
    if phase.name != "encoder_pretrain":
        return dict(metrics)
    keys = ["val_loss", "encoder_span_mass", "encoder_gt_span_mass", "encoder_spatial_pointing",
            "encoder_spatial_gap", "pan_span_mass", "pan_spatial_pointing", "val_pan_token",
            *(key for key in metrics if key.startswith("val_encoder_"))]
    return {key: metrics[key] for key in keys if key in metrics}


def _write_metrics_csv(path: Path, row: dict[str, Any]) -> None:
    old_rows, fieldnames = [], []
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames, old_rows = list(reader.fieldnames or []), list(reader)
    fieldnames.extend(key for key in row if key not in fieldnames)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(old_rows)
        writer.writerow(row)


def _load_model_checkpoint(model, criterion, checkpoint_path: Path, expected_data_split, *,
                           allow_encoder_pretrain: bool = False) -> dict[str, Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    check_checkpoint_split(checkpoint, expected_data_split)
    model.load_checkpoint_weights(checkpoint, allow_encoder_pretrain=allow_encoder_pretrain)
    criterion.load_state_dict(checkpoint.get("criterion", {}), strict=True)
    return checkpoint


def train(*, model: nn.Module, criterion: SetCriterion, train_loader: DataLoader, val_loader: DataLoader,
          config: dict[str, Any], output_dir: str | Path, phase_name: str,
          resume: str | Path | None = None, init_checkpoint: str | Path | None = None) -> None:
    """Run one phase; old detector weights must match this run's real split."""
    data_split = training_split_metadata(train_loader.dataset, val_loader.dataset)
    phase = build_training_phase(config, phase_name)
    output_root = Path(output_dir).expanduser().resolve()
    phase_output = output_root / phase.name
    if not resume and (phase_output / "checkpoint_last.pt").exists():
        raise ValueError(f"{phase_output} already contains a run. Resume it or use a new output directory.")
    if resume and init_checkpoint:
        raise ValueError("Use either resume or init_checkpoint, not both.")
    device = torch.device(get(config, "training.device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    model.to(device)
    criterion.to(device)
    base_trainability = _capture_base_trainability(model)
    start_epoch = global_step = 0
    best_value = -math.inf if phase.coco_eval else math.inf
    initialization_source = None
    resume_checkpoint = None
    if resume:
        resume_path = Path(resume).expanduser().resolve()
        resume_checkpoint = _load_model_checkpoint(model, criterion, resume_path, data_split)
        if resume_checkpoint.get("phase", phase.name) != phase.name:
            raise ValueError("Resume checkpoint belongs to a different phase.")
        expected_metric = ("val_loss" if not phase.coco_eval else
                           "AP75" if phase.name == "localization" else "AP")
        if resume_checkpoint.get("primary_metric", {}).get("name") != expected_metric:
            raise ValueError("Resume checkpoint uses a different selection metric.")
        start_epoch = int(resume_checkpoint.get("phase_epoch", -1)) + 1
        global_step = int(resume_checkpoint.get("global_step", 0))
        best_value = float(resume_checkpoint["best_value"])
        initialization_source = str(resume_path)
    else:
        previous = _previous_phase_name(phase.name)
        resolved_init = (Path(init_checkpoint).expanduser().resolve() if init_checkpoint else
                         output_root / previous / "checkpoint_best.pt" if previous else None)
        if resolved_init is not None:
            initialized = _load_model_checkpoint(
                model, criterion, resolved_init, data_split,
                allow_encoder_pretrain=phase.name == "joint",
            )
            if phase.name == "joint" and initialized.get("phase") == "encoder_pretrain":
                print("Loaded Phase 1 encoder weights; the reference-coupled decoder starts fresh.")
            initialization_source = str(resolved_init)
    model.train()
    criterion.train()
    _set_phase_trainability(model, phase, base_trainability)
    optimizer = build_optimizer(model, config)
    accumulation = int(get(config, "training.accumulation_steps", 1))
    updates_per_epoch = max(1, math.ceil(len(train_loader) / accumulation))
    total_steps = phase.epochs * updates_per_epoch
    scheduler_type = str(get(config, "scheduler.type", "step")).casefold()
    if resume_checkpoint is not None and scheduler_type != resume_checkpoint["scheduler"].get("type", "cosine"):
        raise ValueError("Cannot change scheduler type while resuming.")
    scheduler = build_scheduler(
        optimizer, total_steps=total_steps,
        warmup_steps=round(total_steps * float(get(config, "scheduler.warmup_fraction", 0.0))),
        min_lr_ratio=float(get(config, "scheduler.min_lr_ratio", 0.01)), scheduler_type=scheduler_type,
        steps_per_epoch=updates_per_epoch,
        step_drop_last_epochs=get(config, "scheduler.step_drop_last_epochs", max(1, phase.epochs // 10)),
        step_gamma=float(get(config, "scheduler.step_gamma", 0.1)),
    )
    scheduler.set_phase_scales(encoder=phase.encoder_lr_scale, decoder=phase.decoder_lr_scale)
    precision = str(get(config, "training.precision", "bf16")).casefold()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        scheduler.load_state_dict(resume_checkpoint["scheduler"])
        if scaler.is_enabled() and resume_checkpoint.get("scaler"):
            scaler.load_state_dict(resume_checkpoint["scaler"])
    if start_epoch >= phase.epochs:
        raise ValueError(f"Phase {phase.name} already completed {start_epoch}/{phase.epochs} epochs.")
    phase_output.mkdir(parents=True, exist_ok=True)
    clip_norm, print_every = float(get(config, "training.gradient_clip_norm", 0.1)), int(get(config, "training.print_every", 20))
    threshold = float(get(config, "training.metrics.iou_threshold", 0.5))
    image_size = int(get(config, "data.image_size", 704))
    ontology = get_ontology(str(get(config, "data.dataset_type")))
    print(f"\n{phase.label}\nepochs: {phase.epochs}\noutput: {phase_output}")
    if isinstance(scheduler, WarmupStepPhaseScheduler):
        print(f"scheduler: step | warmup_updates={scheduler.warmup_steps} | LR x{scheduler.gamma:g} "
              f"from epoch {scheduler.drop_step // scheduler.steps_per_epoch + 1} (one drop)")
    elif isinstance(scheduler, ConstantPhaseScheduler):
        print(f"scheduler: constant | warmup_updates={scheduler.warmup_steps}")
    else:
        print(f"scheduler: cosine | warmup_updates={scheduler.warmup_steps} | min_lr_ratio={scheduler.min_lr_ratio:g}")
    if resume_checkpoint is not None:
        print(f"scheduler restored at update {scheduler.step_count}; no LR restart.")
    if initialization_source:
        print(f"initialized from: {initialization_source}")
    print(f"decoder={'on' if phase.run_decoder else 'off'} encoder_trainable={phase.encoder_trainable} "
          f"decoder_trainable={phase.decoder_trainable} coco_eval={phase.coco_eval}")
    metrics_path = phase_output / "metrics.csv"
    if resume is None and metrics_path.exists():
        metrics_path.unlink()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, phase.epochs):
        loss_scales = phase.loss_scales
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        model.train()
        criterion.train()
        _set_phase_trainability(model, phase, base_trainability)
        trainable_parameters = [p for p in model.parameters() if p.requires_grad]
        epoch_start, running_loss = time.time(), 0.0
        for batch_index, (samples, targets, captions) in enumerate(train_loader):
            samples, targets = samples.to(device), move_targets_to_device(targets, device)
            # A final partial accumulation window uses its actual microbatch count.
            window_start = (batch_index // accumulation) * accumulation
            window_size = min(accumulation, len(train_loader) - window_start)
            with _autocast_context(device, precision):
                outputs = model(samples, captions, encoder_only=not phase.run_decoder)
                losses = criterion(outputs, targets, loss_scales=loss_scales)
                loss = losses["loss_total"] / window_size
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, batch {batch_index + 1}.")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_parameters, clip_norm)
                if scaler.is_enabled():
                    scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    stepped = scaler.get_scale() >= scale
                else:
                    optimizer.step()
                    stepped = True
                optimizer.zero_grad(set_to_none=True)
                if stepped:
                    scheduler.step()
                    global_step += 1
            running_loss += float(losses["loss_total"].detach().cpu())
            if (batch_index + 1) % print_every == 0:
                print(f"{phase.label} | Epoch {epoch + 1}/{phase.epochs} | Batch {batch_index + 1}/{len(train_loader)} "
                      f"| loss={running_loss / (batch_index + 1):.4f}")
        metrics = validation_summary(model, criterion, val_loader, device, precision, phase, loss_scales,
                                     iou_threshold=threshold, image_size=image_size,
                                     ontology_classes=ontology.classes)
        elapsed, train_mean = time.time() - epoch_start, running_loss / max(1, len(train_loader))
        primary_name, primary_value = _primary_metric(metrics, phase)
        reported = _reported_metrics(metrics, phase)
        print(f"\n{phase.label} | Epoch {epoch + 1}/{phase.epochs} | train_loss={train_mean:.4f} "
              f"val_loss={metrics['val_loss']:.4f} seconds={elapsed:.1f}")
        for line in _phase_metric_lines(metrics, phase):
            print(line)
        _write_metrics_csv(metrics_path, {"phase": phase.name, "epoch": epoch + 1, "phase_epochs": phase.epochs,
                                         "train_loss": train_mean, "seconds": elapsed, "primary_metric": primary_name,
                                         "primary_value": primary_value, **reported})
        improved = primary_value > best_value if phase.coco_eval else primary_value < best_value
        if improved:
            best_value = primary_value
        checkpoint = {
            "data_split": data_split, "phase": phase.name, "phase_epoch": epoch, "phase_epochs": phase.epochs,
            "global_step": global_step, "model": model.state_dict(), "criterion": criterion.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "best_value": best_value, "validation_metrics": reported,
            "primary_metric": {"name": primary_name, "value": primary_value},
            "initialization_source": initialization_source, "config": config,
            "query_design": model.decoder.query_design,
        }
        torch.save(checkpoint, phase_output / "checkpoint_last.pt")
        if improved:
            best_path = phase_output / "checkpoint_best.pt"
            torch.save(checkpoint, best_path)
            print(f"new best: {primary_name}={primary_value:.4f} -> {best_path}")
