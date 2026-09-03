#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import torch

from mdetr_gv2.build import build_dataloaders, build_model
from mdetr_gv2.config import get, load_config
from mdetr_gv2.data.ontologies import get_ontology
from mdetr_gv2.engine import evaluate


def _append_architecture_overrides(args: argparse.Namespace) -> list[str]:
    overrides = list(args.set)
    mapping = {
        "encoder_layers": "model.encoder.layers",
        "decoder_layers": "model.decoder.layers",
        "encoder_points": "model.encoder.num_points",
        "decoder_self_points": "model.decoder.self_num_points",
        "decoder_cross_points": "model.decoder.cross_num_points",
        "position_mode": "model.position.mode",
    }
    for attr, key in mapping.items():
        value = getattr(args, attr)
        if value is not None:
            overrides.append(f"{key}={value}")
    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MDETR-Gv2 with COCO HBB metrics.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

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

    args = parser.parse_args()
    config = load_config(args.config, _append_architecture_overrides(args))
    device = torch.device(get(config, "training.device", "cuda"))
    model = build_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    _, val_loader = build_dataloaders(config)
    ontology = get_ontology(get(config, "data.dataset_type"))
    metrics = evaluate(
        model=model,
        loader=val_loader,
        device=device,
        image_size=int(get(config, "data.image_size", 704)),
        ontology_classes=ontology.classes,
        precision=str(get(config, "training.precision", "bf16")),
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
