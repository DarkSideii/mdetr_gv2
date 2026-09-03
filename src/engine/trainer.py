from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from mdetr_gv2.config import get
from mdetr_gv2.data.collate import NestedTensor
from mdetr_gv2.engine.optim import build_optimizer, build_scheduler
from mdetr_gv2.utils import move_targets_to_device


def _autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    if precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    raise ValueError(f"Unknown precision: {precision}")


@torch.no_grad()
def validation_loss(
    model: nn.Module,
    criterion: nn.Module,
    loader: DataLoader,
    device: torch.device,
    precision: str,
) -> float:
    model.eval()
    running = 0.0
    batches = 0
    for samples, targets, captions in loader:
        samples = samples.to(device)
        targets = move_targets_to_device(targets, device)
        with _autocast_context(device, precision):
            outputs = model(samples, captions)
            losses = criterion(outputs, targets)
        running += float(losses["loss_total"].detach().cpu())
        batches += 1
    return running / max(1, batches)


def train(
    *,
    model: nn.Module,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict[str, Any],
    output_dir: str | Path,
    resume: str | Path | None = None,
) -> None:
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    device = torch.device(get(config, "training.device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    model.to(device)
    criterion.to(device)

    epochs = int(get(config, "training.epochs", 60))
    accumulation = int(get(config, "training.accumulation_steps", 1))
    precision = str(get(config, "training.precision", "bf16")).casefold()
    clip_norm = float(get(config, "training.gradient_clip_norm", 0.1))
    print_every = int(get(config, "training.print_every", 20))
    warmup_fraction = float(get(config, "scheduler.warmup_fraction", 0.05))
    min_lr_ratio = float(get(config, "scheduler.min_lr_ratio", 0.01))
    phase1_epochs = int(get(config, "training.phase1_epochs", 8))

    optimizer = build_optimizer(model, config)
    updates_per_epoch = max(1, len(train_loader) // accumulation)
    total_steps = epochs * updates_per_epoch
    warmup_steps = round(total_steps * warmup_fraction)
    scheduler = build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and precision == "fp16")

    start_epoch = 0
    best_val = float("inf")
    global_step = 0
    if resume:
        checkpoint = torch.load(Path(resume).expanduser(), map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        criterion.load_state_dict(checkpoint.get("criterion", {}), strict=False)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler.is_enabled() and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val = float(checkpoint.get("best_val", best_val))
        global_step = int(checkpoint.get("global_step", 0))

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, epochs):
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        model.train()
        criterion.train()
        epoch_start = time.time()
        running = 0.0

        # Warm the decoder auxiliary contribution from 0.25 to 1.0 during phase 1.
        if phase1_epochs > 0 and epoch < phase1_epochs:
            auxiliary_scale = 0.25 + 0.75 * (epoch / max(1, phase1_epochs - 1))
        else:
            auxiliary_scale = 1.0

        for batch_index, (samples, targets, captions) in enumerate(train_loader):
            samples = samples.to(device)
            targets = move_targets_to_device(targets, device)

            with _autocast_context(device, precision):
                outputs = model(samples, captions)
                losses = criterion(outputs, targets, auxiliary_scale=auxiliary_scale)
                loss = losses["loss_total"] / accumulation

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            should_step = (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(train_loader)
            if should_step:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            running += float(losses["loss_total"].detach().cpu())
            if (batch_index + 1) % print_every == 0:
                print(
                    f"epoch={epoch:02d} batch={batch_index + 1:05d}/{len(train_loader):05d} "
                    f"loss={running / (batch_index + 1):.4f} "
                    f"lr={max(group['lr'] for group in optimizer.param_groups):.3e}"
                )

        val = validation_loss(model, criterion, val_loader, device, precision)
        elapsed = time.time() - epoch_start
        train_mean = running / max(1, len(train_loader))
        print(
            f"epoch={epoch:02d} train_loss={train_mean:.4f} "
            f"val_loss={val:.4f} seconds={elapsed:.1f}"
        )

        checkpoint = {
            "epoch": epoch,
            "global_step": global_step,
            "model": model.state_dict(),
            "criterion": criterion.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "best_val": min(best_val, val),
            "config": config,
        }
        torch.save(checkpoint, output_path / "checkpoint_last.pt")
        if val < best_val:
            best_val = val
            torch.save(checkpoint, output_path / "checkpoint_best.pt")
