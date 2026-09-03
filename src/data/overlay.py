#!/usr/bin/env python3
"""Create labeled HBB overlay images from chips produced by chips.py.

The chip labels are expected to be DOTA-style text lines:
    x1 y1 x2 y2 x3 y3 x4 y4 class_name difficulty

`chips.py` already converts/clips source oriented polygons to chip-local horizontal
bounding boxes (HBBs). This script DOES NOT recompute geometry from the original
large image; it validates those chip-local coordinates and draws them on the chip.

Preferred input is the root produced by chips.py because its manifest.csv records
exact image/annotation pairs. A manifest-free fallback also supports either:

    ROOT/images/train/*.png       ROOT/labels/train/*.txt
    ROOT/images/val/*.png         ROOT/labels/val/*.txt

or:

    ROOT/train/images/*.png       ROOT/train/labels/*.txt
    ROOT/val/images/*.png         ROOT/val/labels/*.txt

Usage:
    python overlay.py --dataset-location /data/DOTA_chips
    python overlay.py --dataset-location /data/FAIR1M_chips --no-show-coordinates

Dependencies:
    pip install pillow tqdm
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


Image.MAX_IMAGE_PIXELS = None

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

# Same MDETR-Gv2 class set used by chips.py.
DOTA_CLASSES = frozenset(
    {
        "plane",
        "ship",
        "small-vehicle",
        "large-vehicle",
        "storage-tank",
        "helicopter",
    }
)

FAIR1M_CLASSES = frozenset(
    {
        "dry-cargo-ship",
        "liquid-cargo-ship",
        "motorboat",
        "small-car",
        "van",
        "dump-truck",
        "cargo-truck",
        "other-vehicle",
        "bus",
    }
)

ALL_CLASSES = DOTA_CLASSES | FAIR1M_CLASSES

LABEL_ALIASES = {
    "motor-boat": "motorboat",
    "smallcar": "small-car",
    "cargotruck": "cargo-truck",
    "dumptruck": "dump-truck",
    "drycargoship": "dry-cargo-ship",
    "liquidcargoship": "liquid-cargo-ship",
    "smallvehicle": "small-vehicle",
    "largevehicle": "large-vehicle",
    "storagetank": "storage-tank",
    "othervehicle": "other-vehicle",
}


@dataclass(frozen=True)
class OverlayBox:
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    difficulty: int


@dataclass(frozen=True)
class Pair:
    image: Path
    annotation: Path
    split: str


def canonicalize_label(label: str) -> str:
    normalized = label.strip().casefold().replace("_", "-")
    normalized = re.sub(r"\s+", "-", normalized)
    normalized = re.sub(r"-+", "-", normalized).strip("-")
    return LABEL_ALIASES.get(normalized, normalized)


def infer_split(path: Path, root: Path) -> str:
    try:
        parts = [p.casefold() for p in path.relative_to(root).parts]
    except ValueError:
        parts = [p.casefold() for p in path.parts]
    aliases = {
        "train": "train",
        "training": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "test": "test",
        "testing": "test",
    }
    for part in parts:
        if part in aliases:
            return aliases[part]
    return "unsplit"


def is_under(path: Path, possible_parent: Path) -> bool:
    try:
        path.resolve().relative_to(possible_parent.resolve())
        return True
    except ValueError:
        return False


def pair_from_manifest(root: Path, manifest: Path) -> List[Pair]:
    pairs: List[Pair] = []
    with manifest.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"image", "annotation"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"{manifest} is missing required columns: {', '.join(sorted(required))}"
            )
        for row in reader:
            image_text = (row.get("image") or "").strip()
            ann_text = (row.get("annotation") or "").strip()
            if not image_text or not ann_text:
                continue
            image = root / image_text
            annotation = root / ann_text
            split = (row.get("split") or infer_split(image, root)).strip().casefold()
            pairs.append(Pair(image=image, annotation=annotation, split=split or "unsplit"))
    return pairs


def discover_pairs(root: Path, output_dir: Path) -> List[Pair]:
    """Discover chip image/label pairs if manifest.csv is absent."""

    image_index: Dict[Tuple[str, str], List[Path]] = defaultdict(list)
    annotations: List[Path] = []

    for path in root.rglob("*"):
        if not path.is_file() or is_under(path, output_dir):
            continue
        suffix = path.suffix.casefold()
        parent_parts = {p.casefold() for p in path.parts}
        split = infer_split(path, root)

        if suffix in IMAGE_EXTENSIONS and "images" in parent_parts:
            image_index[(split, path.stem.casefold())].append(path)
        elif suffix == ".txt" and ({"labels", "annotations"} & parent_parts):
            annotations.append(path)

    pairs: List[Pair] = []
    for annotation in sorted(annotations):
        split = infer_split(annotation, root)
        candidates = image_index.get((split, annotation.stem.casefold()), [])
        if not candidates:
            # Last-resort stem match if the split could not be inferred.
            candidates = [
                p
                for (candidate_split, stem), paths in image_index.items()
                if stem == annotation.stem.casefold()
                for p in paths
            ]
        if not candidates:
            continue
        # Prefer the closest path deterministically when duplicate stems exist.
        candidates = sorted(candidates, key=lambda p: (len(p.parts), p.as_posix()))
        pairs.append(Pair(candidates[0], annotation, split))

    return pairs


def parse_dota_hbb(
    path: Path,
    image_width: int,
    image_height: int,
    min_box_side: float,
    min_box_area: float,
    strict_classes: bool,
) -> Tuple[List[OverlayBox], List[Dict[str, str]]]:
    """Parse and validate chip-local DOTA-style HBB labels."""

    boxes: List[OverlayBox] = []
    issues: List[Dict[str, str]] = []

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        parts = stripped.replace(",", " ").split()
        if len(parts) < 9:
            issues.append(
                {
                    "line": str(line_number),
                    "reason": "malformed_line",
                    "details": "expected 8 coordinates plus a class label",
                }
            )
            continue

        try:
            coords = [float(v) for v in parts[:8]]
        except ValueError:
            issues.append(
                {
                    "line": str(line_number),
                    "reason": "non_numeric_coordinates",
                    "details": stripped,
                }
            )
            continue

        if not all(math.isfinite(v) for v in coords):
            issues.append(
                {
                    "line": str(line_number),
                    "reason": "non_finite_coordinates",
                    "details": stripped,
                }
            )
            continue

        tail = parts[8:]
        difficulty = 0
        if len(tail) >= 2:
            try:
                maybe_difficulty = float(tail[-1])
                if maybe_difficulty.is_integer():
                    difficulty = max(0, int(maybe_difficulty))
                    tail = tail[:-1]
            except ValueError:
                pass

        label = canonicalize_label(" ".join(tail))
        if not label:
            issues.append(
                {
                    "line": str(line_number),
                    "reason": "missing_label",
                    "details": stripped,
                }
            )
            continue

        if strict_classes and label not in ALL_CLASSES:
            issues.append(
                {
                    "line": str(line_number),
                    "reason": "unexpected_class",
                    "details": label,
                }
            )
            continue

        xs = coords[0::2]
        ys = coords[1::2]
        raw_x1, raw_y1, raw_x2, raw_y2 = min(xs), min(ys), max(xs), max(ys)

        # chips.py should already keep every coordinate inside the chip. Clamp tiny
        # floating-point spillover here, but log meaningful out-of-bounds values.
        outside = (
            raw_x1 < -1e-3
            or raw_y1 < -1e-3
            or raw_x2 > image_width - 1 + 1e-3
            or raw_y2 > image_height - 1 + 1e-3
        )

        x1 = max(0.0, min(float(image_width - 1), raw_x1))
        y1 = max(0.0, min(float(image_height - 1), raw_y1))
        x2 = max(0.0, min(float(image_width - 1), raw_x2))
        y2 = max(0.0, min(float(image_height - 1), raw_y2))

        width = x2 - x1
        height = y2 - y1
        area = width * height

        if outside:
            issues.append(
                {
                    "line": str(line_number),
                    "reason": "out_of_bounds_clamped",
                    "details": (
                        f"raw=({raw_x1:.3f},{raw_y1:.3f},{raw_x2:.3f},{raw_y2:.3f}) "
                        f"image={image_width}x{image_height}"
                    ),
                }
            )

        if width < min_box_side or height < min_box_side:
            issues.append(
                {
                    "line": str(line_number),
                    "reason": "box_side_too_small",
                    "details": f"w={width:.3f}, h={height:.3f}",
                }
            )
            continue

        if area < min_box_area:
            issues.append(
                {
                    "line": str(line_number),
                    "reason": "box_area_too_small",
                    "details": f"area={area:.3f}",
                }
            )
            continue

        boxes.append(OverlayBox(label, x1, y1, x2, y2, difficulty))

    return boxes, issues


def color_for_label(label: str) -> Tuple[int, int, int]:
    digest = hashlib.md5(label.encode("utf-8")).digest()
    return (
        60 + digest[0] % 180,
        60 + digest[1] % 180,
        60 + digest[2] % 180,
    )


def fmt_coord(value: float) -> str:
    rounded = round(value)
    if abs(value - rounded) < 1e-6:
        return str(int(rounded))
    return f"{value:.1f}"


def load_font(font_size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, font_size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_box(
    draw: ImageDraw.ImageDraw,
    box: OverlayBox,
    font: ImageFont.ImageFont,
    line_width: int,
    show_coordinates: bool,
) -> None:
    color = color_for_label(box.label)
    draw.rectangle((box.x1, box.y1, box.x2, box.y2), outline=color, width=line_width)

    text = box.label
    if show_coordinates:
        text += (
            f" [{fmt_coord(box.x1)},{fmt_coord(box.y1)},"
            f"{fmt_coord(box.x2)},{fmt_coord(box.y2)}]"
        )

    text_bbox = draw.textbbox((0, 0), text, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]

    label_x = max(0, min(int(box.x1), max(0, draw._image.size[0] - text_w - 8)))
    label_y = int(box.y1) - text_h - 6
    if label_y < 0:
        label_y = min(int(box.y1) + 3, max(0, draw._image.size[1] - text_h - 6))

    draw.rectangle(
        (label_x, label_y, label_x + text_w + 8, label_y + text_h + 6),
        fill=color,
    )
    draw.text((label_x + 4, label_y + 3), text, fill=(0, 0, 0), font=font)


def output_path_for(pair: Pair, output_dir: Path) -> Path:
    split = pair.split if pair.split else "unsplit"
    return output_dir / split / f"{pair.image.stem}.png"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Draw chip-local HBB labels/coordinates produced by chips.py. "
            "Uses manifest.csv when available and supports train/val layouts."
        )
    )
    parser.add_argument(
        "--dataset-location",
        "--dataset-dir",
        dest="dataset_dir",
        required=True,
        type=Path,
        help="Root of the chipped dataset produced by chips.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Overlay output directory. Default: <dataset-location>/overlays.",
    )
    parser.add_argument(
        "--show-coordinates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show [xmin,ymin,xmax,ymax] beside each class label. Default: enabled.",
    )
    parser.add_argument(
        "--strict-classes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only accept the hard-coded MDETR-Gv2 classes. Default: enabled.",
    )
    parser.add_argument("--font-size", type=int, default=14)
    parser.add_argument("--line-width", type=int, default=2)
    parser.add_argument(
        "--min-box-side",
        type=float,
        default=2.0,
        help="Overlay-time sanity check; should match chips.py default. Default: 2 px.",
    )
    parser.add_argument(
        "--min-box-area",
        type=float,
        default=4.0,
        help="Overlay-time sanity check; should match chips.py default. Default: 4 px^2.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing non-empty overlay directory before writing.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    root = args.dataset_dir.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {root}")
    if args.font_size < 6:
        raise SystemExit("--font-size must be at least 6")
    if args.line_width < 1:
        raise SystemExit("--line-width must be at least 1")
    if args.min_box_side <= 0 or args.min_box_area <= 0:
        raise SystemExit("box thresholds must be positive")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else root / "overlays"
    )

    if output_dir == root:
        raise SystemExit("--output-dir cannot be the dataset root")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(
                f"Output directory is not empty: {output_dir}\n"
                "Use --overwrite or choose another --output-dir."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = root / "manifest.csv"
    if manifest.is_file():
        try:
            pairs = pair_from_manifest(root, manifest)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Could not read {manifest}: {exc}") from exc
        source = "manifest.csv"
    else:
        pairs = discover_pairs(root, output_dir)
        source = "recursive discovery"

    pairs = [p for p in pairs if not is_under(p.image, output_dir)]
    if args.limit is not None:
        pairs = pairs[: args.limit]
    if not pairs:
        raise SystemExit(
            "No image/label pairs found. Expected chips.py manifest.csv or matching "
            "images + labels/annotations directories."
        )

    issue_path = output_dir / "invalid_overlay_annotations.csv"
    overlay_manifest_path = output_dir / "overlay_manifest.csv"

    counters: Counter = Counter()
    class_counts: Counter = Counter()
    font = load_font(args.font_size)

    issue_fields = ["image", "annotation", "line", "reason", "details"]
    manifest_fields = ["image", "annotation", "overlay", "split", "object_count", "classes"]

    with issue_path.open("w", encoding="utf-8", newline="") as issue_file, overlay_manifest_path.open(
        "w", encoding="utf-8", newline=""
    ) as manifest_file:
        issue_writer = csv.DictWriter(issue_file, fieldnames=issue_fields)
        overlay_writer = csv.DictWriter(manifest_file, fieldnames=manifest_fields)
        issue_writer.writeheader()
        overlay_writer.writeheader()

        for pair in tqdm(pairs, desc="creating overlays"):
            if not pair.image.is_file():
                counters["missing_images"] += 1
                issue_writer.writerow(
                    {
                        "image": str(pair.image),
                        "annotation": str(pair.annotation),
                        "line": "",
                        "reason": "missing_image",
                        "details": "",
                    }
                )
                continue
            if not pair.annotation.is_file():
                counters["missing_annotations"] += 1
                issue_writer.writerow(
                    {
                        "image": str(pair.image),
                        "annotation": str(pair.annotation),
                        "line": "",
                        "reason": "missing_annotation",
                        "details": "",
                    }
                )
                continue

            try:
                with Image.open(pair.image) as opened:
                    image = opened.convert("RGB")
            except (OSError, UnidentifiedImageError) as exc:
                counters["bad_images"] += 1
                issue_writer.writerow(
                    {
                        "image": str(pair.image),
                        "annotation": str(pair.annotation),
                        "line": "",
                        "reason": "image_read_error",
                        "details": str(exc),
                    }
                )
                continue

            try:
                boxes, issues = parse_dota_hbb(
                    pair.annotation,
                    image.width,
                    image.height,
                    args.min_box_side,
                    args.min_box_area,
                    args.strict_classes,
                )
            except OSError as exc:
                counters["annotation_read_errors"] += 1
                issue_writer.writerow(
                    {
                        "image": str(pair.image),
                        "annotation": str(pair.annotation),
                        "line": "",
                        "reason": "annotation_read_error",
                        "details": str(exc),
                    }
                )
                continue

            for issue in issues:
                counters[f"issue:{issue['reason']}"] += 1
                issue_writer.writerow(
                    {
                        "image": str(pair.image),
                        "annotation": str(pair.annotation),
                        **issue,
                    }
                )

            if not boxes:
                counters["images_without_valid_boxes"] += 1
                continue

            draw = ImageDraw.Draw(image)
            for box in boxes:
                draw_box(
                    draw,
                    box,
                    font=font,
                    line_width=args.line_width,
                    show_coordinates=args.show_coordinates,
                )
                class_counts[box.label] += 1

            out_path = output_path_for(pair, output_dir)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path, format="PNG", compress_level=3)

            counters["overlays_written"] += 1
            counters["boxes_drawn"] += len(boxes)
            per_image = Counter(box.label for box in boxes)

            try:
                image_rel = pair.image.relative_to(root).as_posix()
            except ValueError:
                image_rel = str(pair.image)
            try:
                ann_rel = pair.annotation.relative_to(root).as_posix()
            except ValueError:
                ann_rel = str(pair.annotation)

            overlay_writer.writerow(
                {
                    "image": image_rel,
                    "annotation": ann_rel,
                    "overlay": out_path.relative_to(output_dir).as_posix(),
                    "split": pair.split,
                    "object_count": len(boxes),
                    "classes": "|".join(sorted(per_image)),
                }
            )

    print("\nDone")
    print(f"Pair source: {source}")
    print(f"Pairs considered: {len(pairs)}")
    print(f"Overlays written: {counters['overlays_written']}")
    print(f"Boxes drawn: {counters['boxes_drawn']}")
    print(f"Overlay directory: {output_dir}")
    print(f"Overlay manifest: {overlay_manifest_path}")
    print(f"Validation log: {issue_path}")

    if class_counts:
        print("Classes drawn:")
        for label, count in sorted(class_counts.items(), key=lambda item: (-item[1], item[0])):
            print(f"  {label}: {count}")

    if counters["overlays_written"] == 0:
        print("ERROR: no overlays were written.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
