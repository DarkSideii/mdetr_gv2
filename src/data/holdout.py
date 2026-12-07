# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Create a proportional holdout of intact source and duplicate groups. Require each selected class
on both sides and persist split provenance for checkpoint checks.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from PIL import Image

if TYPE_CHECKING:
    from .dataset import Record

PROTOCOL = "source_group_holdout_v2"


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_from_chip_name(name: str, dataset_type: str) -> str:
    stem = Path(name).stem
    for pattern in (r"(.+)__[0-9a-fA-F]{8,40}__x\d+_y\d+",
                    r"(.+)__\d+(?:\.\d+)?__\d+___\d+"):
        match = re.fullmatch(pattern, stem)
        if match:
            return match.group(1).casefold()
    pattern = r"(P\d+)_\d+" if dataset_type == "dota" else r"([tv]_\d+)_\d+"
    match = re.fullmatch(pattern, stem, flags=re.IGNORECASE)
    if match:
        return match.group(1).casefold()
    raise ValueError(
        f"Cannot identify the original source of chip {name!r}. "
        "Provide data.holdout.source_groups_csv with image,group columns. "
        "Individual sibling chips must not be randomly split."
    )


def _key(value: str) -> str:
    return value.replace("\\", "/").removeprefix("./").casefold()


def source_groups(
    records: Sequence[Record], root: Path, dataset_type: str,
    source_groups_csv: str | Path | None = None,
) -> list[str]:
    """Explicit scene groups > chipping manifest > recognized source names."""
    explicit = source_groups_csv is not None
    table = Path(source_groups_csv).expanduser() if explicit else root / "manifest.csv"
    if not table.is_absolute():
        table = root / table
    if not table.is_file():
        if explicit:
            raise FileNotFoundError(f"Source-group CSV does not exist: {table}")
        return [source_from_chip_name(r.image_path.name, dataset_type) for r in records]
    exact: dict[str, str] = {}
    by_stem: dict[str, set[str]] = defaultdict(set)
    with table.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        group_field = "group" if "group" in fields else "source_image"
        if not {"image", group_field}.issubset(fields):
            if not explicit:
                return [source_from_chip_name(r.image_path.name, dataset_type) for r in records]
            raise ValueError(f"{table} must contain image,group or image,source_image columns.")
        for row in reader:
            image = (row.get("image") or "").strip()
            group = (row.get(group_field) or "").strip()
            if not image or not group:
                raise ValueError(f"Missing image/group in {table}, row {reader.line_num}.")
            group = _key(group) if group_field == "group" else Path(_key(group)).stem
            image_key = _key(image)
            if image_key in exact and exact[image_key] != group:
                raise ValueError(f"Conflicting source groups for {image!r} in {table}.")
            exact[image_key] = group
            by_stem[Path(image_key).stem].add(group)
    result = []
    for record in records:
        keys = (_key(record.image_path.relative_to(root).as_posix()),
                _key(record.image_path.as_posix()), _key(record.image_path.name))
        group = next((exact[k] for k in keys if k in exact), None)
        if group is None:
            matches = by_stem.get(record.image_path.stem.casefold(), set())
            if len(matches) == 1:
                group = next(iter(matches))
        if group is None:
            raise ValueError(f"Missing or ambiguous source group for {record.image_path} in {table}.")
        result.append(group)
    return result


def rgb_digest(path: Path) -> str:
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        digest = hashlib.sha256(str(image.size).encode("ascii"))
        digest.update(image.tobytes())
    return digest.hexdigest()


def _balanced_whole_groups(
    entries: list[dict[str, Any]], groups: dict[str, list[int]],
    classes: Sequence[str], fraction: float, seed: int,
    saved: dict[str, Any] | None = None,
) -> tuple[set[str], dict[str, dict[str, int]]]:
    """Match class fractions, total instances and chip count; never split a group."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix, eye, hstack, vstack

    order = sorted(groups, key=lambda group: (_digest([seed, group]), group))
    if len(order) < 2:
        raise ValueError("At least two independent source/duplicate groups are required.")
    counts = np.array([
        [sum(entries[i]["class_counts"].get(c, 0) for i in groups[g]) for g in order]
        for c in classes
    ], dtype=np.int64)
    totals = counts.sum(axis=1)
    present = counts > 0
    support = present.sum(axis=1)
    problems = [f"{c}: {totals[j]} annotated instances in {support[j]} independent groups"
                for j, c in enumerate(classes) if totals[j] < 2 or support[j] < 2]
    if problems:
        raise ValueError(
            "Cannot represent every class in both train and validation without splitting sources:\n  "
            + "\n  ".join(problems)
            + "\nAdd independent sources or revise the selected ontology. No split was written."
        )
    sizes = np.array([len(groups[g]) for g in order], dtype=np.int64)
    if saved is not None:
        assignment: dict[str, str] = {}
        for row in saved["records"]:
            subset = row.get("subset")
            if subset not in {"train", "val"}:
                raise ValueError("Invalid saved split assignment.")
            if assignment.setdefault(row["group"], subset) != subset:
                raise ValueError("Saved split divides a source/duplicate group.")
        if set(assignment) != set(order):
            raise ValueError("Saved source groups differ from the current inventory.")
        selected = np.array([assignment[g] == "val" for g in order], dtype=np.int64)
    else:
        # Equal fractions per class preserve relative class prevalence, not equal class counts.
        raw = np.vstack((counts, counts.sum(axis=0), sizes))
        normalized = csc_matrix(raw / raw.sum(axis=1, keepdims=True))
        g, r = len(order), len(classes) + 2
        zero, identity = csc_matrix((r, r)), eye(r, format="csc")
        matrix = vstack((hstack((csc_matrix(raw), zero)),
                         hstack((normalized, -identity)),
                         hstack((normalized, identity))), format="csc")
        lower = np.r_[np.ones(len(classes)), 1, 1,
                      np.full(r, -np.inf), np.full(r, fraction)]
        upper = np.r_[totals - 1, totals.sum() - 1, sizes.sum() - 1,
                      np.full(r, fraction), np.full(r, np.inf)]
        print("Selecting proportional source-group holdout...", flush=True)
        result = milp(
            c=np.r_[np.zeros(g), np.full(len(classes), 1.0 / len(classes)), 1.0, 1.0],
            integrality=np.r_[np.ones(g), np.zeros(r)],
            bounds=Bounds(np.zeros(g + r), np.r_[np.ones(g), np.full(r, np.inf)]),
            constraints=LinearConstraint(matrix, lower, upper),
            options={"time_limit": 60.0, "mip_rel_gap": 0.005},
        )
        if result.status == 2:
            raise ValueError(
                "Class co-occurrence makes a whole-group split with every class on both sides "
                "infeasible. No split was written."
            )
        if result.status not in {0, 1} or result.x is None:
            raise RuntimeError(f"No feasible grouped split found: {result.message}")
        values = result.x[:g]
        if not np.isfinite(values).all() or not np.allclose(values, np.rint(values), atol=1e-6):
            raise RuntimeError("Solver returned a non-integral group assignment.")
        selected = np.rint(values).astype(np.int64)
        if result.status == 1:
            print("Solver limit: using a verified feasible split; optimal balance is unproven.")
    val_counts = counts @ selected
    if (not np.isin(selected, [0, 1]).all() or not 0 < selected.sum() < len(order)
            or (val_counts < 1).any() or (totals - val_counts < 1).any()):
        raise ValueError("Split violates class coverage or whole-group constraints.")
    summary = {
        c: {"train_instances": int(totals[j] - val_counts[j]),
            "val_instances": int(val_counts[j]),
            "train_groups": int(present[j] @ (1 - selected)),
            "val_groups": int(present[j] @ selected)}
        for j, c in enumerate(classes)
    }
    return {group for group, chosen in zip(order, selected) if chosen}, summary


def _persist_plan(path: Path, plan: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"Saved split differs from the current data/settings: {path}. "
                             "Use a new output directory; do not resplit a running experiment.")
        return
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        json.dump(plan, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            _persist_plan(path, plan)
    finally:
        tmp.unlink(missing_ok=True)


def partition_training_records(
    records: Sequence[Record], *, root: Path, dataset_type: str, manifest_path: Path,
    fraction: float = 0.10, seed: int = 42, source_groups_csv: str | Path | None = None,
) -> tuple[list[int], list[int], dict[str, Any]]:
    from .box_format import parse_hbb_annotation
    from .ontologies import get_ontology

    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("data.holdout.fraction must be between 0 and 1.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("data.holdout.seed must be a non-negative integer.")
    root, manifest_path = Path(root).resolve(), Path(manifest_path).expanduser().resolve()
    classes = tuple(get_ontology(dataset_type).classes)
    sources = source_groups(records, root, dataset_type, source_groups_csv)
    parent = {group: group for group in sources}

    def find(group: str) -> str:
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    seen_pixels: dict[str, str] = {}
    entries: list[dict[str, Any]] = []
    seen_images: set[str] = set()
    for record, source in zip(records, sources):
        name = record.image_path.relative_to(root).as_posix()
        if _key(name) in seen_images:
            raise ValueError(f"Duplicate training record: {name}")
        seen_images.add(_key(name))
        pixels = rgb_digest(record.image_path)
        other = seen_pixels.setdefault(pixels, source)
        first, second = sorted((find(source), find(other)))
        parent[second] = first
        with Image.open(record.image_path) as image:
            _, labels, _ = parse_hbb_annotation(
                record.annotation_path, allowed_classes=classes, image_size=image.size,
            )
        if not labels:
            raise ValueError(f"Empty annotation: {record.annotation_path}")
        entries.append({
            "image": name, "annotation": record.annotation_path.relative_to(root).as_posix(),
            "source": source, "pixels_sha256": pixels,
            "annotation_sha256": hashlib.sha256(record.annotation_path.read_bytes()).hexdigest(),
            "captions_sha256": _digest(record.captions), "class_counts": dict(Counter(labels)),
        })
    groups: dict[str, list[int]] = defaultdict(list)
    for index, entry in enumerate(entries):
        entry["group"] = find(entry["source"])
        groups[entry["group"]].append(index)
    saved = None
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        settings = {"protocol": PROTOCOL, "dataset_type": dataset_type,
                    "fraction": fraction, "seed": seed, "classes": list(classes)}
        old_inventory = [{k: v for k, v in r.items() if k != "subset"}
                         for r in saved.get("records", [])]
        if (any(saved.get("metadata", {}).get(k) != v for k, v in settings.items())
                or sorted(old_inventory, key=lambda r: r["image"])
                != sorted(entries, key=lambda r: r["image"])):
            raise ValueError(f"Saved split differs from current data/settings: {manifest_path}. "
                             "Use a new output directory for the new training run.")
    held_out, summary = _balanced_whole_groups(entries, groups, classes, fraction, seed, saved)
    for entry in entries:
        entry["subset"] = "val" if entry["group"] in held_out else "train"
    train_indices = [i for i, source in enumerate(sources) if find(source) not in held_out]
    val_indices = [i for i, source in enumerate(sources) if find(source) in held_out]
    entries.sort(key=lambda row: row["image"])
    metadata: dict[str, Any] = {
        "protocol": PROTOCOL, "fingerprint": _digest([PROTOCOL, dataset_type, fraction, seed, entries]),
        "dataset_type": dataset_type, "fraction": fraction, "seed": seed,
        "classes": list(classes), "class_counts": summary,
        "train_count": len(train_indices), "val_count": len(val_indices),
        "train_groups": len(groups) - len(held_out), "val_groups": len(held_out),
        "source_groups": sorted(set(sources)), "image_hashes": sorted(seen_pixels),
        "train_source_groups": sorted({r["source"] for r in entries if r["subset"] == "train"}),
        "val_source_groups": sorted({r["source"] for r in entries if r["subset"] == "val"}),
    }
    _persist_plan(manifest_path, {"metadata": metadata, "records": entries})
    train_total = sum(v["train_instances"] for v in summary.values())
    val_total = sum(v["val_instances"] for v in summary.values())
    print("Class distribution: annotated chip instances, not unique physical objects")
    print(f"{'class':22} {'train':>7} {'val':>7} {'train %':>8} {'val %':>8} {'groups T/V':>12}")
    for name, counts in summary.items():
        print(f"{name:22} {counts['train_instances']:7} {counts['val_instances']:7} "
              f"{100 * counts['train_instances'] / train_total:8.2f} "
              f"{100 * counts['val_instances'] / val_total:8.2f} "
              f"{counts['train_groups']:5}/{counts['val_groups']:<5}")
    return train_indices, val_indices, metadata


def check_checkpoint_split(checkpoint: dict[str, Any], expected: dict[str, Any]) -> None:
    actual = checkpoint.get("data_split")
    if (not isinstance(actual, dict) or actual.get("protocol") != PROTOCOL
            or not isinstance(actual.get("fingerprint"), str) or not actual["fingerprint"]):
        raise ValueError("Checkpoint predates this split protocol. Start Phase 1 from pretrained "
                         "backbone/CLIP weights in a new output directory, without detector weights.")
    if actual.get("fingerprint") != expected.get("fingerprint"):
        raise ValueError("Checkpoint and current train/validation split differ; refusing data leakage.")


def training_split_metadata(train_dataset: Any, val_dataset: Any) -> dict[str, Any]:
    train_meta = getattr(train_dataset, "split_metadata", None)
    val_meta = getattr(val_dataset, "split_metadata", None)
    if (not isinstance(train_meta, dict) or train_meta.get("protocol") != PROTOCOL
            or train_meta != val_meta or getattr(train_dataset, "role", None) != "train"
            or getattr(val_dataset, "role", None) != "val"):
        raise ValueError("Training requires matching source-grouped real train/holdout loaders.")
    return train_meta


def assert_test_disjoint(
    records: Sequence[Record], *, root: Path, dataset_type: str, training_split: dict[str, Any],
    source_groups_csv: str | Path | None = None,
) -> None:
    check_checkpoint_split({"data_split": training_split}, training_split)
    if training_split.get("dataset_type") != dataset_type:
        raise ValueError("Test dataset type differs from the checkpoint's training dataset.")
    sources = source_groups(records, root, dataset_type, source_groups_csv)
    overlap = set(sources) & set(training_split["source_groups"])
    if overlap:
        raise ValueError(f"Test/train-pool source overlap: {', '.join(sorted(overlap)[:5])}")
    training_hashes = set(training_split["image_hashes"])
    for record in records:
        if rgb_digest(record.image_path) in training_hashes:
            raise ValueError(f"Test image duplicates the train/holdout pool: {record.image_path}")
