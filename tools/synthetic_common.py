# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Share HBB parsing, source-provenance checks, and offline augmentation utilities. Keep generic
class lists independent of detector imports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageFont
from PIL.PngImagePlugin import PngInfo

VERSION = "offline_hbb_synthetic_v1"
CANDIDATE_KEY = "hbb_synthetic"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    label: str
    difficulty: int = 0

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return self.x0, self.y0, self.x1, self.y1

    @property
    def area(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0)


def normalized_label(value: str) -> str:
    return re.sub(r"[\s_-]+", " ", value.strip().casefold())


def class_lookup(classes: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in classes:
        if not value.strip() or any(c in value for c in "\n\r\t,"):
            raise ValueError(f"Invalid class name: {value!r}")
        key = normalized_label(value)
        if key in result:
            raise ValueError(f"Duplicate/ambiguous class spelling: {value!r}")
        result[key] = value.strip()
    if not result:
        raise ValueError("Provide at least one class.")
    return result


def get_classes(args: argparse.Namespace) -> list[str]:
    values = args.classes
    if args.classes_file:
        values = [s.strip() for s in Path(args.classes_file).read_text(encoding="utf-8-sig").splitlines()
                  if s.strip() and not s.lstrip().startswith("#")]
    return list(class_lookup(values or []).values())


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def pixel_digest(image: Image.Image | Path) -> str:
    if isinstance(image, Path):
        with Image.open(image) as opened:
            return pixel_digest(opened)
    rgb = image.convert("RGB")
    h = hashlib.sha256(str(rgb.size).encode("ascii"))
    h.update(rgb.tobytes())
    return h.hexdigest()


def json_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def safe_path(root: Path, relative: str) -> Path:
    part = Path(relative)
    if part.is_absolute() or ".." in part.parts:
        raise ValueError(f"Expected a safe relative path: {relative}")
    target = (root / part).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes root: {relative}")
    return target


def create_output(out: Path, protected_roots: list[Path]) -> Path:
    out = out.expanduser().resolve()
    for root in protected_roots:
        root = root.expanduser().resolve()
        if out.is_relative_to(root) or root.is_relative_to(out):
            raise ValueError(f"Output must be separate from input dataset: {root}")
    # Refuse overwrites, including incomplete previous runs.
    out.mkdir(parents=True, exist_ok=False)
    return out


def validate_boxes(boxes: list[Box], size: tuple[int, int]) -> None:
    w, h = size
    for box in boxes:
        if not all(math.isfinite(v) for v in box.xyxy):
            raise ValueError("Non-finite box coordinates.")
        if not (0 <= box.x0 < box.x1 <= w - 1 and 0 <= box.y0 < box.y1 <= h - 1):
            raise ValueError(f"Invalid/out-of-bounds box {box} in {size}")
        if not isinstance(box.difficulty, int) or box.difficulty < 0:
            raise ValueError("Difficulty must be a non-negative integer.")


def read_boxes(path: Path, classes: list[str], size: tuple[int, int], fmt: str = "hbb8") -> list[Box]:
    lookup = class_lookup(classes)
    if fmt not in {"hbb8", "xyxy"}:
        raise ValueError(f"Unsupported format: {fmt}")
    count = 8 if fmt == "hbb8" else 4
    result = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#") or line.casefold().startswith(("imagesource", "gsd")):
            continue
        try:
            parts = line.replace(",", " ").split()
            if len(parts) <= count:
                raise ValueError("Not enough coordinate/class fields")
            coords = [float(x) for x in parts[:count]]
            if not all(math.isfinite(x) for x in coords):
                raise ValueError("Non-finite coordinates")
            tail = parts[count:]
            difficulty = 0
            label = lookup.get(normalized_label(" ".join(tail)))
            if label is None and len(tail) > 1 and re.fullmatch(r"\d+", tail[-1]):
                difficulty = int(tail[-1])
                label = lookup.get(normalized_label(" ".join(tail[:-1])))
            if label is None:
                raise ValueError(f"Unknown class: {' '.join(tail)}")
            if fmt == "hbb8":
                pts = list(zip(coords[::2], coords[1::2]))
                x0, x1 = min(coords[::2]), max(coords[::2])
                y0, y1 = min(coords[1::2]), max(coords[1::2])
                expected = {(round(x, 5), round(y, 5)) for x, y in
                            [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]}
                actual = {(round(x, 5), round(y, 5)) for x, y in pts}
                if actual != expected or len(actual) != 4:
                    raise ValueError("Oriented/non-HBB annotation is not supported")
            else:
                x0, y0, x1, y1 = coords
            result.append(Box(x0, y0, x1, y1, label, difficulty))
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    validate_boxes(result, size)
    return result


def write_boxes(path: Path, boxes: list[Box], size: tuple[int, int], fmt: str = "hbb8") -> None:
    validate_boxes(boxes, size)
    if fmt not in {"hbb8", "xyxy"}:
        raise ValueError(f"Unsupported format: {fmt}")
    lines = []
    for b in boxes:
        coords = (b.x0, b.y0, b.x1, b.y0, b.x1, b.y1, b.x0, b.y1) if fmt == "hbb8" else b.xyxy
        lines.append(" ".join(f"{v:.6f}" for v in coords) + f" {b.label} {b.difficulty}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_inventory(root: Path, split_path: Path | None, classes: list[str], fmt: str) -> tuple[list[dict], dict]:
    """Read a training-only image folder or the training records of a saved split."""
    root = root.expanduser().resolve()
    if split_path is not None:
        split_path = split_path.expanduser().resolve()
        payload = json.loads(split_path.read_text(encoding="utf-8"))
        rows = payload["records"]
        meta = payload.get("metadata", {})
        input_digest = digest(split_path)
    else:
        rows = _folder_records(root)
        meta = {}
        input_digest = json_digest(rows)
    if not rows:
        raise ValueError("No input image/annotation pairs found.")

    groups, seen = defaultdict(set), set()
    for row in rows:
        required = ("image", "annotation", "subset", "group")
        if any(not row.get(k) for k in required):
            raise ValueError("Each split record requires image,annotation,subset,group.")
        subset = row["subset"]
        if subset not in {"train", "val", "test"}:
            raise ValueError(f"Unknown subset {subset!r}.")
        image = safe_path(root, row["image"])
        safe_path(root, row["annotation"])
        key = str(image).casefold()
        if key in seen:
            raise ValueError(f"Duplicate input image: {row['image']}")
        seen.add(key)
        groups[str(row["group"]).casefold()].add(subset)
    if any("train" in subsets and len(subsets) > 1 for subsets in groups.values()):
        raise ValueError("A source group crosses train and validation/test.")
    nontraining_hashes = set()
    for row in rows:
        if row["subset"] != "train":
            path = safe_path(root, row["image"])
            actual = pixel_digest(path)
            if row.get("pixels_sha256") and actual != row["pixels_sha256"]:
                raise ValueError(f"Non-training image changed since split: {path}")
            nontraining_hashes.add(actual)

    records = []
    for row in rows:
        if row["subset"] != "train":
            continue
        image_path = safe_path(root, row["image"])
        annotation_path = safe_path(root, row["annotation"])
        with Image.open(image_path) as image:
            size, pixels = image.size, pixel_digest(image)
        ah = digest(annotation_path)
        if row.get("pixels_sha256") and row["pixels_sha256"] != pixels:
            raise ValueError(f"Image changed since split: {image_path}")
        if row.get("annotation_sha256") and row["annotation_sha256"] != ah:
            raise ValueError(f"Annotation changed since split: {annotation_path}")
        if pixels in nontraining_hashes:
            raise ValueError(f"Training image duplicates validation/test pixels: {image_path}")
        boxes = read_boxes(annotation_path, classes, size, fmt)
        records.append({"image": row["image"], "annotation": row["annotation"],
                        "group": str(row["group"]), "source": row.get("source", row["group"]),
                        "pixels_sha256": pixels, "annotation_sha256": ah,
                        "width": size[0], "height": size[1], "boxes": [asdict(b) for b in boxes]})
    if not records:
        raise ValueError("No training records in the selected input.")
    return records, {"root": str(root), "input_sha256": input_digest,
                     "split_fingerprint": meta.get("fingerprint"), "classes": classes,
                     "input_format": fmt, "coordinate_convention": "pixel_center_max_w_minus_1",
                     "nontraining_pixels": sorted(nontraining_hashes)}

def boxes_of(record: dict) -> list[Box]:
    return [Box(**b) for b in record["boxes"]]


def parent_of(record: dict) -> dict:
    return {k: record[k] for k in ("image", "annotation", "group", "source", "pixels_sha256", "annotation_sha256")}


def count_classes(records: list[dict], classes: list[str]) -> list[dict]:
    instances: Counter = Counter()
    chips: Counter = Counter()
    groups: dict[str, set[str]] = defaultdict(set)
    for r in records:
        labels = [b["label"] for b in r["boxes"]]
        instances.update(labels)
        chips.update(set(labels))
        for label in set(labels):
            groups[label].add(r["group"])
    return [{"class": c, "instances": instances[c], "chips": chips[c], "groups": len(groups[c])}
            for c in sorted(classes, key=lambda c: (instances[c], c))]


def rare_labels(args: argparse.Namespace, stats: list[dict], classes: list[str]) -> set[str]:
    if args.rare_classes:
        lookup = class_lookup(classes)
        try:
            return {lookup[normalized_label(c)] for c in args.rare_classes}
        except KeyError as exc:
            raise ValueError(f"Rare/donor class absent from --classes: {exc}") from exc
    threshold = args.rare_threshold
    if threshold is None or threshold < 1:
        raise ValueError("Provide --rare-classes OR a positive --rare-threshold.")
    return {r["class"] for r in stats if 0 < r[args.rare_by] < threshold}


def add_input_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", required=True, type=Path,
                        help="Real dataset or training-only folder (read-only).")
    parser.add_argument("--split", type=Path,
                        help="Existing train_val_split.json; selects its training rows.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--classes", nargs="+")
    group.add_argument("--classes-file", type=Path,
                       help="One canonical class per line.")
    parser.add_argument("--format", choices=["hbb8", "xyxy"], default="hbb8")
    parser.add_argument("--out", required=True, type=Path)

def add_rare_args(parser: argparse.ArgumentParser, required: bool = True) -> None:
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument("--rare-classes", nargs="+")
    group.add_argument("--rare-threshold", type=int, help="Rare means 0 < count < this threshold.")
    parser.add_argument("--rare-by", choices=["instances", "chips"], default="instances")


def font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def checked_item(root: Path, item: dict, classes: list[str]) -> list[Box]:
    ip, ap = safe_path(root, item["image"]), safe_path(root, item["annotation"])
    if ((item.get("image_sha256") and digest(ip) != item["image_sha256"])
            or digest(ap) != item["annotation_sha256"]):
        raise ValueError(f"Candidate changed after generation/approval: {item['id']}")
    with Image.open(ip) as image:
        size = image.size
        if size != (item["width"], item["height"]) or pixel_digest(image) != item["pixels_sha256"]:
            raise ValueError(f"Image metadata mismatch: {item['id']}")
    boxes = read_boxes(ap, classes, size, "hbb8")
    if sorted({b.label for b in boxes}) != item["classes_present"]:
        raise ValueError(f"Class inventory mismatch: {item['id']}")
    return boxes

def _folder_records(root: Path) -> list[dict]:
    if any((root / name).is_dir() or (root / "images" / name).is_dir()
           for name in ("train", "val", "test")):
        raise ValueError("Use --split with the existing train_val_split.json for a full dataset, "
                         "or --root pointing to a training-only images/ and annotations/ folder.")
    images = root / "images"
    directories = [root / name for name in ("annotations", "labels") if (root / name).is_dir()]
    if not images.is_dir() or len(directories) != 1:
        raise ValueError(f"Expected images/ and one annotations/ or labels/ directory in {root}")
    labels, image_keys = {}, set()
    for path in sorted(directories[0].rglob("*")):
        if path.is_file() and path.suffix.casefold() == ".txt":
            key = path.relative_to(directories[0]).with_suffix("").as_posix().casefold()
            if key in labels:
                raise ValueError(f"Duplicate annotation: {path}")
            labels[key] = path
    rows = []
    for image in sorted(images.rglob("*")):
        if not image.is_file() or image.suffix.casefold() not in IMAGE_EXTENSIONS:
            continue
        key = image.relative_to(images).with_suffix("").as_posix().casefold()
        if key in image_keys or key not in labels:
            raise ValueError(f"Duplicate image or missing annotation: {image}")
        image_keys.add(key)
        stem = image.stem.casefold()
        match = re.fullmatch(
            r"(.+)__[0-9a-f]{8,40}__x\d+_y\d+|(.+)__\d+(?:\.\d+)?__\d+___\d+|((?:p\d+|[tv]_\d+))_\d+",
            stem,
        )
        group = next((v for v in match.groups() if v is not None), stem) if match else stem
        rows.append({"image": image.relative_to(root).as_posix(),
                     "annotation": labels[key].relative_to(root).as_posix(),
                     "subset": "train", "group": group})
    if image_keys != labels.keys():
        raise ValueError(f"Some annotations in {directories[0]} have no matching image.")
    return rows


def save_candidate(path: Path, image: Image.Image, item: dict, source: dict) -> None:
    metadata = PngInfo()
    provenance = {key: value for key, value in source.items()
                  if key != "nontraining_pixels"}
    metadata.add_itxt(CANDIDATE_KEY, json.dumps(
        {"schema": VERSION, "source": provenance, "record": item},
        ensure_ascii=False,
    ), zip=True)
    image.convert("RGB").save(path, pnginfo=metadata)


def load_candidates(root: Path) -> tuple[list[dict], dict]:
    records, pending, source = [], [], None
    images = root / "images"
    if not images.is_dir():
        raise FileNotFoundError(f"Missing image directory: {images}")
    for path in sorted(images.rglob("*")):
        if not path.is_file() or path.suffix.casefold() not in IMAGE_EXTENSIONS:
            continue
        with Image.open(path) as image:
            raw = image.info.get(CANDIDATE_KEY)
        if not raw:
            pending.append(path)
            continue
        payload = json.loads(raw)
        if payload.get("schema") != VERSION:
            raise ValueError(f"Unsupported candidate schema in {path}")
        if source is not None and source != payload["source"]:
            raise ValueError("Candidates use different training sources or classes.")
        source = payload["source"]
        record = payload["record"]
        if safe_path(root, record["image"]) != path.resolve():
            raise ValueError(f"Candidate filename differs from its saved record: {path}")
        records.append(record)

    if pending:
        pairs, labels = [], set()
        for path in pending:
            annotation = root / "annotations" / path.relative_to(images).with_suffix(".txt")
            for text in annotation.read_text(encoding="utf-8-sig").splitlines():
                line = text.strip()
                if not line or line.startswith("#") or line.casefold().startswith(("imagesource", "gsd")):
                    continue
                tail = line.replace(",", " ").split()[8:]
                if len(tail) > 1 and re.fullmatch(r"\d+", tail[-1]):
                    tail = tail[:-1]
                if not tail:
                    raise ValueError(f"Missing class label in {annotation}")
                labels.add(" ".join(tail))
            pairs.append((path, annotation))
        classes = source["classes"] if source else sorted({normalized_label(v) for v in labels})
        for path, annotation in pairs:
            with Image.open(path) as image:
                size, pixels = image.size, pixel_digest(image)
            boxes = read_boxes(annotation, classes, size)
            records.append({"id": path.stem, "kind": "image_pair",
                            "image": path.relative_to(root).as_posix(),
                            "annotation": annotation.relative_to(root).as_posix(),
                            "width": size[0], "height": size[1],
                            "pixels_sha256": pixels, "image_sha256": digest(path),
                            "annotation_sha256": digest(annotation),
                            "pasted_indices": [],
                            "classes_present": sorted({box.label for box in boxes})})
        if source is None:
            source = {"root": str(root), "classes": classes}
        print(f"{len(pending)} candidate images lack donor records; checking image/box consistency only.")
    if not records:
        raise ValueError(f"No candidate images found in {images}")
    if len({row["id"].casefold() for row in records}) != len(records):
        raise ValueError("Candidate IDs must be unique.")
    return sorted(records, key=lambda row: row["image"]), source
