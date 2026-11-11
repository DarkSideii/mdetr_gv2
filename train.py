#!/usr/bin/env python3
"""Train a learned-query detector phase with split-compatible checkpoints."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.build import build_criterion, build_dataloaders, build_model
from src.config import get, load_config
from src.engine import train
from src.engine.trainer import PHASE_NAMES
from src.utils.misc import seed_everything, trainable_parameter_count


def _append_explicit_overrides(args: argparse.Namespace) -> list[str]:
    overrides = list(args.set)
    mapping = {
        "num_queries": "model.num_queries",
        "encoder_layers": "model.encoder.layers",
        "decoder_layers": "model.decoder.layers",
        "encoder_points": "model.encoder.num_points",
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
    parser = argparse.ArgumentParser(description="Train one learned-query MDETR-Gv2 phase.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--phase", required=True, choices=PHASE_NAMES)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--init-checkpoint", default=None,
                        help="Initialize from a checkpoint with matching model weights.")
    parser.add_argument("--resume", default=None,
                        help="Restore model, optimizer and scheduler within the selected phase.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--num-queries", type=int, default=None,
                        help="Learned query count; defaults to model.num_queries (100).")
    parser.add_argument("--encoder-layers", type=int, default=None)
    parser.add_argument("--decoder-layers", type=int, default=None)
    parser.add_argument("--encoder-points", type=int, default=None)
    parser.add_argument("--decoder-cross-points", type=int, default=None)
    parser.add_argument("--position-mode", choices=["reference_rope", "sine_2d"], default=None)
    text_group = parser.add_mutually_exclusive_group()
    text_group.add_argument("--train-text-encoder", action="store_true")
    text_group.add_argument("--freeze-text-encoder", action="store_true")
    parser.add_argument("--lr-text-encoder", type=float, default=None)
    parser.add_argument("--synthetic-root", default=None,
                        help="Approved Copy-Paste directory with images/ and annotations/.")
    parser.add_argument("--synthetic-captions", default=None,
                        help="Caption CSV; defaults to <synthetic-root>/captions.csv.")
    parser.add_argument("--check-data-only", action="store_true",
                        help="Check loaders and one batch without constructing a model.")
    args = parser.parse_args()
    config = load_config(args.config, _append_explicit_overrides(args))
    if args.output_dir:
        config.setdefault("training", {})["output_dir"] = args.output_dir
    if args.synthetic_root:
        config.setdefault("data", {}).setdefault("synthetic", {})["root"] = args.synthetic_root
    if args.synthetic_captions:
        if not get(config, "data.synthetic.root"):
            parser.error("--synthetic-captions requires --synthetic-root or data.synthetic.root.")
        config.setdefault("data", {}).setdefault("synthetic", {})["captions"] = args.synthetic_captions
    seed_everything(int(get(config, "training.seed", 42)))
    train_loader, val_loader = build_dataloaders(config)
    from src.data.synthetic import attach_synthetic_data
    train_loader, val_loader = attach_synthetic_data(
        config, train_loader, val_loader, phase_name=args.phase, resume=args.resume,
    )
    if args.check_data_only:
        _, targets, _ = next(iter(train_loader))
        print(f"Data checks passed: {len(targets)} samples in first batch; no model constructed.")
        return 0
    model = build_model(config)
    criterion = build_criterion(config)
    total, trainable = trainable_parameter_count(model)
    print(f"parameters total={total:,} initially_trainable={trainable:,}")
    text_frozen = bool(get(config, "model.text.frozen", True))
    print("CLIP text tower: " + ("frozen" if text_frozen else
          f"trainable at {float(get(config, 'optimizer.lr_text_encoder', 1e-6)):.3g}"))
    print(
        "architecture: "
        f"num_queries={int(get(config, 'model.num_queries', 100))}, "
        "decoder_references=2d_initial/4d_refinement, "
        f"encoder_layers={int(get(config, 'model.encoder.layers', 3))}, "
        f"decoder_layers={int(get(config, 'model.decoder.layers', 6))}, "
        f"encoder_points={int(get(config, 'model.encoder.num_points', 4))}, "
        f"decoder_cross_points={int(get(config, 'model.decoder.cross_num_points', 4))}, "
        "decoder_self_attention=standard_mha, "
        f"position={str(get(config, 'model.position.mode', 'reference_rope'))}"
    )
    output_dir = args.output_dir or get(config, "training.output_dir", "outputs/run")
    train(model=model, criterion=criterion, train_loader=train_loader, val_loader=val_loader,
          config=config, output_dir=Path(output_dir), phase_name=args.phase,
          resume=args.resume, init_checkpoint=args.init_checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
