"""Attach an approved supplement through the EXISTING train.py entry point.

Real training/holdout split is unchanged. Oversampled variants stay normalization-
only; Copy-Paste images use the real training transforms, including box updates.
Oversamples reuse captions from their verified real training parent; no external
caption CSV or review.csv is read for them. Copy-Paste still requires approval and
external captions. Supports old/new HBB manifests. No captions are generated.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler

from tools.copy_paste import validate_copy_paste_item
from tools.synthetic_common import (
    VERSION, checked_item, digest, json_digest, normalized_label, pixel_digest,
    read_boxes, safe_path, write_json,
)
from ..config import get
from .captions import captions_for_image, find_object_phrase_spans, load_caption_table
from .dataset import Record
from .transforms import GroundingTransforms


class RealAndSyntheticDataset(ConcatDataset):
    """One shuffled stream, with a separate transform policy for each component."""
    def __init__(self, real, synthetic) -> None:
        parts = synthetic if isinstance(synthetic, (list, tuple)) else [synthetic]
        super().__init__([real, *parts])
        self.role = "train"
        self.split_metadata = real.split_metadata
        self.ontology = real.ontology

    def set_epoch(self, epoch: int) -> None:
        for dataset in self.datasets:
            dataset.set_epoch(epoch)


def _synthetic_identity(identifier: str, occupied: set[int]) -> int:
    value = int.from_bytes(hashlib.sha256(("synthetic:"+identifier).encode()).digest()[:8], "little")
    value &= (1 << 63)-1
    if value in occupied:
        raise ValueError(f"Synthetic image ID collision: {identifier}")
    occupied.add(value)
    return value


def _check_resume(resume: str | Path | None, signature: str | None) -> None:
    if not resume:
        return
    checkpoint = torch.load(Path(resume).expanduser(), map_location="cpu", weights_only=True)
    saved = get(checkpoint.get("config", {}), "data.synthetic.fingerprint")
    if saved != signature:
        raise ValueError(
            "Synthetic data/captions were changed or omitted, or the augmentation policy changed while resuming. "
            "Use the exact original setup to resume, or start a new run with --init-checkpoint."
        )


def _snapshot(config: dict[str, Any], phase_name: str, signature: str | None, details: dict) -> None:
    phase_dir = Path(get(config, "training.output_dir", "outputs/run")).expanduser().resolve()/phase_name
    path = phase_dir/"synthetic_dataset.json"
    payload = {"fingerprint": signature, **details}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("fingerprint") != signature:
            raise ValueError("This phase output has different synthetic data/settings. Use a new output directory.")
    elif signature is not None:
        write_json(path, payload)


def _subset(real, root: Path, records: list[Record], transforms):
    synthetic = real.subset([], role="train", transforms=transforms,
                            caption_policy=real.caption_policy, split_metadata=real.split_metadata)
    synthetic.root = root
    synthetic.split = "."
    synthetic.image_dir = root/"images"
    synthetic.annotation_dir = root/"annotations"
    synthetic.records = records
    return synthetic


def attach_synthetic_data(
    config: dict[str, Any], train_loader: DataLoader, val_loader: DataLoader,
    *, phase_name: str, resume: str | Path | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Validate before model construction; original validation loader is returned unchanged."""
    root_value = get(config, "data.synthetic.root")
    if not root_value:
        _check_resume(resume, None)
        _snapshot(config, phase_name, None, {})
        return train_loader, val_loader
    real, validation = train_loader.dataset, val_loader.dataset
    if getattr(real, "role", None) != "train" or getattr(validation, "role", None) != "val":
        raise ValueError("Build the original real train/holdout loaders before adding synthetic data.")
    if real.split_metadata != validation.split_metadata:
        raise ValueError("Real train and validation split metadata differ.")
    root = Path(root_value).expanduser().resolve()
    if root.is_relative_to(real.root.resolve()) or real.root.resolve().is_relative_to(root):
        raise ValueError("Synthetic dataset must be stored separately from the original dataset root.")
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != VERSION or manifest.get("status") != "approved":
        raise ValueError(
            "Only a ready/approved synthetic manifest may enter training. "
            "New oversamples are ready on export; Copy-Paste candidates must still be reviewed and approved."
        )
    if manifest.get("annotation_format") != "hbb8":
        raise ValueError("MDETR-Gv2 requires the exported hbb8 annotations.")
    source = manifest["source"]
    allowed = {normalized_label(c) for c in real.ontology.classes}
    if {normalized_label(c) for c in source["classes"]} != allowed:
        raise ValueError("Synthetic class list must match the real training ontology.")
    original_fingerprint = source.get("split_fingerprint")
    if original_fingerprint and original_fingerprint != real.split_metadata.get("fingerprint"):
        raise ValueError("Synthetic parents came from a different real split.")
    entries = manifest["records"]
    if not entries:
        raise ValueError("Approved synthetic dataset is empty.")
    captions_value = get(config, "data.synthetic.captions")
    captions_path = Path(captions_value).expanduser().resolve() if captions_value else root/"captions.csv"
    # The external table describes new composite scenes, not oversampled parents.
    # Ignore even an existing captions.csv for oversamples: the verified parent's
    # actual Record.captions is authoritative, independent of filename matching.
    needs_external_captions = any(item.get("kind") == "copy_paste" for item in entries)
    table = None
    if needs_external_captions:
        if not captions_path.is_file():
            raise FileNotFoundError(f"External captions are required for Copy-Paste images: {captions_path}")
        table = load_caption_table(captions_path)
    parents = {r.image_path.relative_to(real.root).as_posix(): r for r in real.records}
    verified_parents = {}
    parent_annotations = {}
    occupied = {r.image_id for r in [*real.records, *validation.records]}
    original_pixels = set(real.split_metadata.get("image_hashes", []))
    if not original_pixels:
        original_pixels = {pixel_digest(r.image_path) for r in [*real.records, *validation.records]}

    # Check parent source IDs against the persisted real split whenever available.
    split_path = Path(get(config, "training.output_dir", "outputs/run")).expanduser().resolve()/"train_val_split.json"
    real_groups = {}
    if split_path.is_file():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        if split.get("metadata", {}).get("fingerprint") != real.split_metadata.get("fingerprint"):
            raise ValueError("Current real split file and loader fingerprint differ.")
        real_groups = {r["image"]: str(r["group"]).casefold() for r in split["records"] if r["subset"] == "train"}

    seen_ids, seen_images, seen_annotations, seen_pixels = set(), set(), set(), set()
    records_by_kind = {"oversample": [], "copy_paste": []}
    reused_caption_identity = []
    for item in entries:
        kind = item.get("kind")
        if item.get("approved") is not True or kind not in records_by_kind:
            raise ValueError("Unapproved or unknown synthetic record.")
        for key, seen in (("id", seen_ids), ("image", seen_images), ("annotation", seen_annotations)):
            if item[key] in seen:
                raise ValueError(f"Duplicate synthetic {key}: {item[key]}")
            seen.add(item[key])
        lineage = item.get("parents", [])
        if not lineage or (kind == "oversample" and len(lineage) != 1):
            raise ValueError("Missing or invalid synthetic parent provenance.")
        for parent in lineage:
            original = parents.get(parent["image"])
            if original is None:
                raise ValueError(f"Synthetic parent is NOT in the real training subset: {parent['image']}")
            if original.annotation_path.relative_to(real.root).as_posix() != parent["annotation"]:
                raise ValueError("Synthetic parent annotation path mismatch.")
            if real_groups and real_groups.get(parent["image"]) != str(parent["group"]).casefold():
                raise ValueError("Synthetic source group differs from the saved real split.")
            if parent["image"] not in verified_parents:
                verified_parents[parent["image"]] = (pixel_digest(original.image_path), digest(original.annotation_path))
            if verified_parents[parent["image"]] != (parent["pixels_sha256"], parent["annotation_sha256"]):
                raise ValueError("A synthetic parent changed after augmentation generation.")
            if parent["image"] not in parent_annotations:
                from PIL import Image
                with Image.open(original.image_path) as im:
                    size = im.size
                parent_annotations[parent["image"]] = read_boxes(
                    original.annotation_path, source["classes"], size, source.get("input_format", "hbb8"),
                )
        boxes = checked_item(root, item, source["classes"])
        if kind == "copy_paste":
            validate_copy_paste_item(item, boxes, [parent_annotations[p["image"]] for p in lineage])
        else:
            # Caption reuse requires unchanged object inventory, including repeated
            # instances. Comparing the sequence also preserves target alignment.
            original_boxes = parent_annotations[lineage[0]["image"]]
            if len(boxes) != len(original_boxes) or any(
                (normalized_label(a.label), a.difficulty) != (normalized_label(b.label), b.difficulty)
                for a, b in zip(boxes, original_boxes)
            ):
                raise ValueError(f"Oversample changed the parent object inventory: {item['id']}")
            if item.get("oversample_version") == 2:
                if (Path(item["image"]).name != Path(lineage[0]["image"]).name
                        or Path(item["annotation"]).stem != Path(item["image"]).stem):
                    raise ValueError(f"Oversample v2 must preserve the original image filename: {item['id']}")
        if (item["width"], item["height"]) != (real.image_size, real.image_size):
            raise ValueError("Supplement image size differs from this model's configured input size.")
        ph = item["pixels_sha256"]
        if ph in original_pixels or ph in seen_pixels:
            raise ValueError("A synthetic sample duplicates real or other synthetic pixels.")
        seen_pixels.add(ph)
        ip, ap = safe_path(root, item["image"]), safe_path(root, item["annotation"])
        if kind == "oversample":
            original = parents[lineage[0]["image"]]
            captions = tuple(original.captions)
            if not captions:
                raise ValueError(f"Oversample parent has no captions: {original.image_path.name}")
            reused_caption_identity.append({
                "id": item["id"], "parent_image": lineage[0]["image"], "captions": list(captions),
            })
        else:
            captions = captions_for_image(table, ip)
            if not captions:
                raise ValueError(f"Missing external captions for Copy-Paste: {ip.name}")
        for caption in captions:
            find_object_phrase_spans(caption, [b.label for b in boxes], strict=True)
        records_by_kind[kind].append(Record(ip, ap, tuple(captions), _synthetic_identity(item["id"], occupied)))

    # Separate datasets avoid toggling a shared transform at __getitem__ time.
    # This is also safe for multiple persistent workers.
    parts = []
    if records_by_kind["oversample"]:
        normalizer = GroundingTransforms(image_size=real.image_size, train=False,
                                         mean=real.transforms.mean, std=real.transforms.std)
        parts.append(_subset(real, root, records_by_kind["oversample"], normalizer))
    cp_transform_settings = None
    if records_by_kind["copy_paste"]:
        transforms = deepcopy(real.transforms)
        if not getattr(transforms, "train", False):
            raise ValueError("Copy-Paste requires the real training augmentation pipeline with train=True.")
        if not is_dataclass(transforms):
            raise ValueError("Expected the repository's dataclass GroundingTransforms for fingerprinting.")
        cp_transform_settings = asdict(transforms)
        parts.append(_subset(real, root, records_by_kind["copy_paste"], transforms))

    identity = {"manifest": manifest,
                "caption_csv_sha256": digest(captions_path) if needs_external_captions else None,
                "post_export_stochastic_augmentation": False}
    if reused_caption_identity:
        identity["caption_policy_version"] = 2
        identity["oversample_caption_source"] = "real_parent"
        identity["parent_captions_sha256"] = json_digest(reused_caption_identity)
    if records_by_kind["copy_paste"]:
        identity["post_export_stochastic_augmentation"] = {"oversample": False, "copy_paste": True}
        identity["copy_paste_transforms"] = cp_transform_settings
        identity["augmentation_policy_version"] = 2
    # New parent-caption behavior is fingerprinted; an old external-caption run
    # cannot silently resume under a different policy. Copy-Paste-only identity
    # retains its existing scheme when its captions and augmentations are unchanged.
    signature = json_digest(identity)
    _check_resume(resume, signature)
    count = sum(len(part) for part in parts)
    details = {"root": str(root),
               "captions": str(captions_path) if needs_external_captions else None,
               "count": count, "oversample_caption_source": "real_parent",
               "counts_by_kind": {k: len(v) for k, v in records_by_kind.items()},
               "post_export_stochastic_augmentation": identity["post_export_stochastic_augmentation"],
               "copy_paste_transforms": cp_transform_settings}
    settings = config.setdefault("data", {}).setdefault("synthetic", {})
    settings.update({**details, "fingerprint": signature})
    _snapshot(config, phase_name, signature, details)
    if not isinstance(train_loader.sampler, RandomSampler):
        raise ValueError("Synthetic integration expects the repo's normal shuffled training loader.")
    combined = RealAndSyntheticDataset(real, parts)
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
    print(f"Training: {len(real)} real + {count} saved supplemental images = {len(combined)}.")
    print(f"Synthetic share: {count/len(combined):.1%}.")
    print(f"Oversample ({len(records_by_kind['oversample'])}): original parent captions, normalization only; "
          f"Copy-Paste ({len(records_by_kind['copy_paste'])}): normal training augmentations.")
    print("Real validation loader and real holdout fingerprint are unchanged.")
    return result, val_loader