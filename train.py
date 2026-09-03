#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from mdetr_gv2.build import build_criterion, build_dataloaders, build_model
from mdetr_gv2.config import get, load_config
from mdetr_gv2.engine import train
from mdetr_gv2.utils.misc import seed_everything, trainable_parameter_count


def _append_explicit_overrides(args: argparse.Namespace) -> list[str]:
    overrides = list(args.set)

    mapping = {
        "encoder_layers": "model.encoder.layers",
        "decoder_layers": "model.decoder.layers",
        "encoder_points": "model.encoder.num_points",
        "decoder_self_points": "model.decoder.self_num_points",
        "decoder_cross_points": "model.decoder.cross_num_points",
        "position_mode": "model.position.mode",
        "lr_text_encoder": "optimizer.lr_text_encoder",
    }
    for attr, key in mapping.items():
        value = getattr(args, attr)
        if value is not None:
            overrides.append(f"{key}={value}")

    if args.train_text_encoder:
        overrides.append("model.text.frozen=false")
    elif args.freeze_text_encoder:
        overrides.append("model.text.frozen=true")

    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MDETR-Gv2.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    # Frequently changed architecture controls have direct CLI flags.
    parser.add_argument("--encoder-layers", type=int, default=None)
    parser.add_argument("--decoder-layers", type=int, default=None)
    parser.add_argument("--encoder-points", type=int, default=None)
    parser.add_argument("--decoder-self-points", type=int, default=None)
    parser.add_argument("--decoder-cross-points", type=int, default=None)
    parser.add_argument(
        "--position-mode",
        choices=["reference_rope", "sine_2d"],
        default=None,
    )

    text_group = parser.add_mutually_exclusive_group()
    text_group.add_argument(
        "--train-text-encoder",
        action="store_true",
        help="Unfreeze the CLIP text tower and train it.",
    )
    text_group.add_argument(
        "--freeze-text-encoder",
        action="store_true",
        help="Force the CLIP text tower to remain frozen.",
    )
    parser.add_argument(
        "--lr-text-encoder",
        type=float,
        default=None,
        help="Learning rate for CLIP tower parameters when unfrozen.",
    )

    args = parser.parse_args()
    config = load_config(args.config, _append_explicit_overrides(args))

    seed_everything(int(get(config, "training.seed", 42)))
    model = build_model(config)
    criterion = build_criterion(config)
    train_loader, val_loader = build_dataloaders(config)
    total, trainable = trainable_parameter_count(model)
    print(f"parameters total={total:,} trainable={trainable:,}")

    text_frozen = bool(get(config, "model.text.frozen", True))
    if text_frozen:
        print(
            "CLIP text tower: frozen; external projection LR="
            f"{float(get(config, 'optimizer.lr_text_projection', 5e-5)):.3g}"
        )
    else:
        print(
            "CLIP text tower: trainable; text-encoder LR="
            f"{float(get(config, 'optimizer.lr_text_encoder', 1e-6)):.3g}; "
            "external projection LR="
            f"{float(get(config, 'optimizer.lr_text_projection', 5e-5)):.3g}"
        )

    print(
        "architecture: "
        f"encoder_layers={int(get(config, 'model.encoder.layers', 3))}, "
        f"decoder_layers={int(get(config, 'model.decoder.layers', 6))}, "
        f"encoder_points={int(get(config, 'model.encoder.num_points', 4))}, "
        f"decoder_self_points={int(get(config, 'model.decoder.self_num_points', 4))}, "
        f"decoder_cross_points={int(get(config, 'model.decoder.cross_num_points', 4))}, "
        f"position={str(get(config, 'model.position.mode', 'reference_rope'))}"
    )

    output_dir = args.output_dir or get(config, "training.output_dir", "outputs/run")
    train(
        model=model,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        output_dir=Path(output_dir),
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
