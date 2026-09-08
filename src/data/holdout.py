"""Fixed, source-grouped training holdout; the existing val directory is test-only.

Only image/caption/annotation records from the original training pool enter the
split. Sources are inferred from known chip names or read from a source manifest.
Exact RGB duplicates also join groups. A fingerprint prevents split changes on
resume or between phases. This does not infer geographic overlap between scenes
with unrelated names; provide source_groups_csv for those scenes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence, TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from .dataset import Record

PROTOCOL = "source_group_holdout_v1"


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_from_chip_name(name: str, dataset_type: str) -> str:
    """Fail closed rather than guessing that an unrecognised chip is a new source."""
    stem = Path(name).stem
    # chips.py: SOURCE__pathhash__x000000_y000528
    match = re.fullmatch(r"(.+)__[0-9a-fA-F]{8,40}__x\d+_y\d+", stem)
    if match:
        return match.group(1).casefold()
    # DOTA devkit: SOURCE__scale__x___y
    match = re.fullmatch(r"(.+)__\d+(?:\.\d+)?__\d+___\d+", stem)
    if match:
        return match.group(1).casefold()
    pattern = r"(P\d+)_\d+" if dataset_type == "dota" else r"([tv]_\d+)_\d+"
    match = re.fullmatch(pattern, stem, flags=re.IGNORECASE)
    if match:
        return match.group(1).casefold()
    raise ValueError(
        f"Cannot identify the original source of chip {name!r}. "
        "Provide data.holdout.source_groups_csv with image,group columns, "
        "or a chipping manifest with image,source_image columns. "
        "Individual chips must not be randomly split."
    )


def _key(value: str) -> str:
    return value.replace("\\", "/").removeprefix("./").casefold()


def source_groups(
    records: Sequence[Record], root: Path, dataset_type: str,
    source_groups_csv: str | Path | None = None,
) -> list[str]:
    """Explicit scene groups > chips.py manifest > recognised source/chip names."""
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
                # A manifest used by a different preprocessing tool is not source
                # provenance. Known chip-name formats remain a safe fallback.
                return [source_from_chip_name(r.image_path.name, dataset_type) for r in records]
            raise ValueError(f"{table} must contain image,group or image,source_image columns.")
        for row in reader:
            image = (row.get("image") or "").strip()
            group = (row.get(group_field) or "").strip()
            if not image or not group:
                raise ValueError(f"Missing image/group in {table}, row {reader.line_num}.")
            # Ignore directory spelling for a source filename: copies of one source
            # in different folders must still be kept together. Explicit scene IDs
            # can group multiple different source images covering the same area.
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
    """Compare decoded pixels, not PNG/JPEG metadata or filenames."""
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        digest = hashlib.sha256(str(image.size).encode("ascii"))
        digest.update(image.tobytes())
    return digest.hexdigest()


def _nearest_whole_groups(groups: dict[str, list[int]], fraction: float, seed: int) -> set[str]:
    """Find an attainable holdout size nearest fraction * chips, not * groups.

    Seeded hash order breaks ties reproducibly. Bitset subset-sum keeps every
    original-source/duplicate group intact, even when groups have unequal sizes.
    """
    if len(groups) < 2:
        raise ValueError("At least two independent source/duplicate groups are required for a holdout.")
    total = sum(map(len, groups.values()))
    order = sorted(groups, key=lambda group: (_digest([seed, group]), group))
    reachable = 1
    parent: dict[int, tuple[int, str]] = {}
    for group in order:
        count = len(groups[group])
        shifted = reachable << count
        new = shifted & ~reachable
        while new:
            bit = new & -new
            size = bit.bit_length() - 1
            parent[size] = (size - count, group)
            new ^= bit
        reachable |= shifted
    candidates = [n for n in parent if 0 < n < total]
    size = min(candidates, key=lambda n: (abs(n - fraction * total), n))
    chosen: set[str] = set()
    while size:
        size, group = parent[size]
        chosen.add(group)
    return chosen


def _persist_plan(path: Path, plan: dict[str, Any]) -> None:
    """Write once; a changed inventory/seed/membership must not silently replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != plan:
            raise ValueError(
                f"The saved training holdout differs from the current data/settings: {path}. "
                "Use a NEW output directory and restart Phase 1; do not resplit a running experiment."
            )
        return
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        json.dump(plan, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(tmp, path)  # atomic create, never overwrites another run's plan
        except FileExistsError:
            _persist_plan(path, plan)
    finally:
        tmp.unlink(missing_ok=True)


def partition_training_records(
    records: Sequence[Record], *, root: Path, dataset_type: str, manifest_path: Path,
    fraction: float = 0.10, seed: int = 42, source_groups_csv: str | Path | None = None,
) -> tuple[list[int], list[int], dict[str, Any]]:
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("data.holdout.fraction must be between 0 and 1.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("data.holdout.seed must be a non-negative integer.")

    sources = source_groups(records, root, dataset_type, source_groups_csv)
    parent = {group: group for group in sources}

    def find(group: str) -> str:
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    seen_pixels: dict[str, str] = {}
    entries: list[dict[str, str]] = []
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
        entries.append({
            "image": name,
            "annotation": record.annotation_path.relative_to(root).as_posix(),
            "source": source,
            "pixels_sha256": pixels,
            "annotation_sha256": hashlib.sha256(record.annotation_path.read_bytes()).hexdigest(),
            "captions_sha256": _digest(record.captions),
        })

    groups: dict[str, list[int]] = defaultdict(list)
    for index, entry in enumerate(entries):
        entry["group"] = find(entry["source"])
        groups[entry["group"]].append(index)
    held_out = _nearest_whole_groups(groups, fraction, seed)
    for entry in entries:
        entry["subset"] = "val" if entry["group"] in held_out else "train"
    entries.sort(key=lambda entry: entry["image"])
    signature = _digest([PROTOCOL, dataset_type, fraction, seed, entries])
    train_indices = [i for i, source in enumerate(sources) if find(source) not in held_out]
    val_indices = [i for i, source in enumerate(sources) if find(source) in held_out]
    metadata: dict[str, Any] = {
        "protocol": PROTOCOL,
        "fingerprint": signature,
        "dataset_type": dataset_type,
        "fraction": fraction,
        "seed": seed,
        "train_count": len(train_indices),
        "val_count": len(val_indices),
        "train_groups": len(groups) - len(held_out),
        "val_groups": len(held_out),
        # Needed for final test-overlap checking without rebuilding a train loader.
        "source_groups": sorted(set(sources)),
        "image_hashes": sorted(seen_pixels),
    }
    _persist_plan(manifest_path, {"metadata": metadata, "records": entries})
    return train_indices, val_indices, metadata


def check_checkpoint_split(checkpoint: dict[str, Any], expected: dict[str, Any]) -> None:
    actual = checkpoint.get("data_split")
    if (not isinstance(actual, dict) or actual.get("protocol") != PROTOCOL
            or not isinstance(actual.get("fingerprint"), str) or not actual["fingerprint"]):
        raise ValueError(
            "This checkpoint predates the source-grouped training holdout. It may have "
            "trained on the new validation images. Start Phase 1 from pretrained backbone/CLIP "
            "weights in a NEW output directory, without --resume or --init-checkpoint."
        )
    if actual.get("fingerprint") != expected.get("fingerprint"):
        raise ValueError("Checkpoint and current train/validation split differ; refusing data leakage.")


def training_split_metadata(train_dataset: Any, val_dataset: Any) -> dict[str, Any]:
    train_meta = getattr(train_dataset, "split_metadata", None)
    val_meta = getattr(val_dataset, "split_metadata", None)
    if (not isinstance(train_meta, dict) or train_meta.get("protocol") != PROTOCOL
            or train_meta != val_meta
            or getattr(train_dataset, "role", None) != "train"
            or getattr(val_dataset, "role", None) != "val"):
        raise ValueError("Training requires matching grouped train/holdout loaders, not the test directory.")
    return train_meta


def assert_test_disjoint(
    records: Sequence[Record], *, root: Path, dataset_type: str, training_split: dict[str, Any],
    source_groups_csv: str | Path | None = None,
) -> None:
    """Test sources/pixels cannot be in either the train or internal validation pool."""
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
            raise ValueError(f"Test image duplicates an image from the training/holdout pool: {record.image_path}")
