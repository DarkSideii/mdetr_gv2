# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Attach Copy-Paste and oversampled folders to the real training loader. Reuse training
augmentations while preserving the real validation split.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler

from ..config import get
from .box_format import parse_hbb_annotation
from .captions import captions_for_image, find_object_phrase_spans, load_caption_table
from .dataset import IMAGE_EXTENSIONS, Record
from .holdout import rgb_digest


class RealAndSyntheticDataset(ConcatDataset):
    def __init__(self, real, synthetic: list) -> None:
        super().__init__([real, *synthetic])
        self.role = "train"
        self.split_metadata = real.split_metadata
        self.ontology = real.ontology

    def set_epoch(self, epoch: int) -> None:
        for dataset in self.datasets:
            dataset.set_epoch(epoch)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(kind: str, path: Path, occupied: set[int]) -> int:
    raw = f"synthetic:{kind}:{path.resolve()}".encode()
    value = int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & ((1 << 63) - 1)
    if value in occupied:
        raise ValueError(f"Synthetic image ID collision: {path}")
    occupied.add(value)
    return value


def _pairs(root: Path) -> list[tuple[Path, Path]]:
    image_dir, annotation_dir = root / "images", root / "annotations"
    if not image_dir.is_dir() or not annotation_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ and annotations/ in {root}")

    def index(directory: Path, extensions: set[str]) -> dict[str, Path]:
        files: dict[str, Path] = {}
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            if not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError(f"File points outside its synthetic directory: {path}")
            key = path.stem.casefold()
            if key in files:
                raise ValueError(f"Duplicate synthetic basename: {files[key]} and {path}")
            files[key] = path
        return files

    images = index(image_dir, set(IMAGE_EXTENSIONS))
    labels = index(annotation_dir, {".txt"})
    if not images or images.keys() != labels.keys():
        missing_labels = sorted(images.keys() - labels.keys())[:5]
        missing_images = sorted(labels.keys() - images.keys())[:5]
        raise ValueError(
            f"Missing image/annotation pairs in {root}: "
            f"no annotation={missing_labels}, no image={missing_images}"
        )
    return [(images[key], labels[key]) for key in sorted(images)]


def _subset(real, root: Path, records: list[Record], transforms):
    subset = real.subset([], role="train", transforms=transforms,
                         caption_policy=real.caption_policy, split_metadata=real.split_metadata)
    subset.root = root
    subset.split = "."
    subset.image_dir = root / "images"
    subset.annotation_dir = root / "annotations"
    subset.records = records
    return subset


def _check_resume(resume: str | Path | None, fingerprint: str | None) -> None:
    if not resume:
        return
    checkpoint = torch.load(Path(resume).expanduser(), map_location="cpu", weights_only=True)
    previous = get(checkpoint.get("config", {}), "data.synthetic.fingerprint")
    if previous != fingerprint:
        raise ValueError("Synthetic data or augmentation policy changed; use --init-checkpoint for a new run.")


def _snapshot(config: dict[str, Any], phase: str, fingerprint: str, details: dict) -> None:
    path = Path(get(config, "training.output_dir", "outputs/run")).expanduser().resolve()
    path = path / phase / "synthetic_dataset.json"
    payload = {"fingerprint": fingerprint, **details}
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError("This output directory contains a different synthetic setup; choose a new output directory.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def attach_synthetic_data(
    config: dict[str, Any], train_loader: DataLoader, val_loader: DataLoader,
    *, phase_name: str, resume: str | Path | None = None,
) -> tuple[DataLoader, DataLoader]:
    cp_value = get(config, "data.synthetic.root")
    os_value = get(config, "data.synthetic.oversample_root")
    if not cp_value and not os_value:
        _check_resume(resume, None)
        return train_loader, val_loader

    real, validation = train_loader.dataset, val_loader.dataset
    if getattr(real, "role", None) != "train" or getattr(validation, "role", None) != "val":
        raise ValueError("Synthetic samples may only be attached after building the real train/holdout split.")
    if real.split_metadata != validation.split_metadata:
        raise ValueError("Real training and validation split metadata differ.")
    if not isinstance(train_loader.sampler, RandomSampler):
        raise ValueError("Expected the original shuffled real training loader.")

    roots = {}
    for kind, value in (("copy_paste", cp_value), ("oversample", os_value)):
        if not value:
            continue
        root = Path(value).expanduser().resolve()
        real_root = real.root.resolve()
        if root.is_relative_to(real_root) or real_root.is_relative_to(root):
            raise ValueError(f"{kind} must be stored outside the original real dataset: {root}")
        for other in roots.values():
            if root.is_relative_to(other) or other.is_relative_to(root):
                raise ValueError("Copy-Paste and oversampling roots must be separate.")
        roots[kind] = root

    captions_path = None
    caption_table = None
    if "copy_paste" in roots:
        path_value = get(config, "data.synthetic.captions")
        captions_path = (Path(path_value).expanduser().resolve() if path_value
                         else roots["copy_paste"] / "captions.csv")
        caption_table = load_caption_table(captions_path)

    originals = {record.image_path.name.casefold(): record for record in real.records}
    if len(originals) != len(real.records):
        raise ValueError("Real training basenames are ambiguous for oversample caption reuse.")
    holdout_names = {record.image_path.name.casefold() for record in validation.records}
    real_pixels = set(real.split_metadata.get("image_hashes", []))
    if not real_pixels:
        real_pixels = {rgb_digest(record.image_path)
                       for record in [*real.records, *validation.records]}
    seen_pixels: set[str] = set()
    occupied = {record.image_id for record in [*real.records, *validation.records]}
    datasets, inputs, counts = [], [], Counter()

    for kind, root in roots.items():
        records = []
        for image_path, annotation_path in _pairs(root):
            with Image.open(image_path) as image:
                if image.size != (real.image_size, real.image_size):
                    raise ValueError(f"Incorrect synthetic chip size: {image_path}: {image.size}")
            boxes, class_names, difficulties = parse_hbb_annotation(
                annotation_path, allowed_classes=real.ontology.classes,
                image_size=(real.image_size, real.image_size),
            )
            if boxes.numel() == 0:
                raise ValueError(f"Synthetic annotation is empty: {annotation_path}")

            if kind == "oversample":
                key = image_path.name.casefold()
                parent = originals.get(key)
                if parent is None or key in holdout_names:
                    raise ValueError(f"Oversample has no unambiguous real TRAIN parent: {image_path.name}")
                with Image.open(parent.image_path) as image:
                    source_boxes, source_names, source_difficulty = parse_hbb_annotation(
                        parent.annotation_path, allowed_classes=real.ontology.classes,
                        image_size=image.size,
                    )
                if (len(source_boxes) != len(boxes) or class_names != source_names
                        or not torch.equal(difficulties, source_difficulty)):
                    raise ValueError(f"Oversample changed its parent's object inventory: {image_path.name}")
                captions = parent.captions
            else:
                captions = captions_for_image(caption_table, image_path)
                if not captions:
                    raise ValueError(f"Missing Copy-Paste caption for {image_path.name}")

            for caption in captions:
                find_object_phrase_spans(caption, class_names, strict=True)
            pixels = rgb_digest(image_path)
            if pixels in real_pixels or pixels in seen_pixels:
                raise ValueError(f"Synthetic image duplicates a real or synthetic image: {image_path.name}")
            seen_pixels.add(pixels)
            records.append(Record(
                image_path, annotation_path, tuple(captions),
                _identity(kind, image_path, occupied),
            ))
            inputs.append((kind, image_path.as_posix(), pixels,
                           annotation_path.as_posix(), _hash_file(annotation_path), list(captions)))
            counts[kind] += 1

        transforms = deepcopy(real.transforms)
        if not transforms.train:
            raise ValueError("Synthetic training samples require the real training transforms.")
        datasets.append(_subset(real, root, records, transforms))

    fingerprint = hashlib.sha256(json.dumps({
        "split": real.split_metadata.get("fingerprint"),
        "inputs": inputs,
        "training_transforms": asdict(real.transforms),
        "augmentation_policy": "online_for_all_training_sources_v2",
        "normalization": [real.transforms.mean, real.transforms.std],
        "captions_csv": _hash_file(captions_path) if captions_path else None,
    }, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    _check_resume(resume, fingerprint)
    details = {"roots": {key: str(root) for key, root in roots.items()},
               "counts_by_kind": dict(counts), "count": sum(counts.values())}
    config.setdefault("data", {}).setdefault("synthetic", {}).update({
        **details, "fingerprint": fingerprint,
    })
    _snapshot(config, phase_name, fingerprint, details)

    combined = RealAndSyntheticDataset(real, datasets)
    kwargs = dict(batch_size=train_loader.batch_size, shuffle=True,
                  num_workers=train_loader.num_workers, collate_fn=train_loader.collate_fn,
                  pin_memory=train_loader.pin_memory, drop_last=train_loader.drop_last,
                  persistent_workers=train_loader.persistent_workers,
                  worker_init_fn=train_loader.worker_init_fn, generator=train_loader.generator,
                  timeout=train_loader.timeout)
    if train_loader.num_workers > 0:
        kwargs["prefetch_factor"] = train_loader.prefetch_factor
        kwargs["multiprocessing_context"] = train_loader.multiprocessing_context
    result = DataLoader(combined, **kwargs)
    print(f"Training: {len(real)} real + {counts['copy_paste']} Copy-Paste + "
          f"{counts['oversample']} oversampled images.")
    print("Validation: unchanged real-only holdout; original val/ remains final test.")
    if counts["copy_paste"]:
        print("Copy-Paste provenance is not inferred from pixels: use only composites whose "
              "donors and recipients belong to this run's real training groups.")
    return result, val_loader
