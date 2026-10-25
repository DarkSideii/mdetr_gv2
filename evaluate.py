#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import torch

from src.build import build_evaluation_loader, build_model
from src.config import get, load_config
from src.data.ontologies import get_ontology
from src.data.holdout import check_checkpoint_split
from src.engine import evaluate
from src.utils.query_checkpoint import load_query_model_state


def _append_architecture_overrides(args: argparse.Namespace) -> list[str]:
    overrides = list(args.set)
    mapping = {
        "encoder_layers": "model.encoder.layers",
        "decoder_layers": "model.decoder.layers",
        "encoder_points": "model.encoder.num_points",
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
    parser.add_argument(
        "--split", choices=["val", "test"], default="val",
        help="val: fixed holdout from train/; test: original val/ for final evaluation only.",
    )
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    parser.add_argument("--encoder-layers", type=int, default=None)
    parser.add_argument("--decoder-layers", type=int, default=None)
    parser.add_argument("--encoder-points", type=int, default=None)
    parser.add_argument("--decoder-cross-points", type=int, default=None)
    parser.add_argument(
        "--position-mode",
        choices=["reference_rope", "sine_2d"],
        default=None,
    )

    args = parser.parse_args()
    config = load_config(args.config, _append_architecture_overrides(args))
    device = torch.device(get(config, "training.device", "cuda"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    training_split = checkpoint.get("data_split")
    check_checkpoint_split(checkpoint, training_split or {})
    evaluation_loader = build_evaluation_loader(
        config, split=args.split, training_split=training_split,
    )
    model = build_model(config).to(device)
    load_query_model_state(model, checkpoint)
    ontology = get_ontology(get(config, "data.dataset_type"))
    metrics = evaluate(
        model=model,
        loader=evaluation_loader,
        device=device,
        image_size=int(get(config, "data.image_size", 704)),
        ontology_classes=ontology.classes,
        precision=str(get(config, "training.precision", "bf16")),
    )
    if getattr(model, "query_mode", "dynamic") == "learned":
        metrics.pop("detection_recall@300", None)
        metrics.pop("detection_recall@500", None)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
