#!/usr/bin/env python3
"""Draw labelled horizontal bounding boxes from image/annotation pairs."""
from __future__ import annotations

import argparse
import hashlib
import math
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


Image.MAX_IMAGE_PIXELS = None

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

# Keep direct-script and module invocation available.
if __package__:
    from .label_normalization import canonicalize_hbb_label as canonicalize_label
    from .ontologies import HBB_CLASSES
else:
    from label_normalization import canonicalize_hbb_label as canonicalize_label
    from ontologies import HBB_CLASSES

DOTA_CLASSES = HBB_CLASSES["dota"]
FAIR1M_CLASSES = HBB_CLASSES["fair1m"]
ALL_CLASSES = DOTA_CLASSES | FAIR1M_CLASSES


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




def is_under(path: Path, possible_parent: Path) -> bool:
    try:
        path.resolve().relative_to(possible_parent.resolve())
        return True
    except ValueError:
        return False




def _index(directory: Path, extensions: set[str]) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    indexed = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.casefold() not in extensions:
            continue
        key = path.relative_to(directory).with_suffix("").as_posix().casefold()
        if key in indexed:
            raise ValueError(f"Duplicate input: {indexed[key]} and {path}")
        indexed[key] = path
    return indexed


def pair_directories(images: Path, annotations: Path) -> List[Pair]:
    images, annotations = images.resolve(), annotations.resolve()
    image_files = _index(images, IMAGE_EXTENSIONS)
    label_files = _index(annotations, {".txt"})
    by_stem = defaultdict(list)
    for name, path in label_files.items():
        by_stem[Path(name).name].append(path)

    pairs, missing, used = [], [], set()
    for name, image in image_files.items():
        label = label_files.get(name)
        if label is None:
            choices = by_stem.get(Path(name).name, [])
            if len(choices) > 1:
                raise ValueError(f"Ambiguous annotation for {image}")
            label = choices[0] if choices else None
        if label is None:
            missing.append(image.name)
            continue
        if label in used:
            raise ValueError(f"More than one image matches {label}")
        used.add(label)
        pairs.append(Pair(image, label))
    if missing:
        raise ValueError(f"Missing annotations for {len(missing)} images: {missing[:5]}")
    if not pairs:
        raise ValueError(f"No image/annotation pairs found in {images}")
    return pairs


def discover_pairs(root: Path, output_dir: Path) -> List[Pair]:
    if root.name.casefold() == "images":
        root = root.parent
    if (root / "images").is_dir():
        directories = [root]
    else:
        directories = [root / name for name in ("train", "val", "test")
                       if (root / name / "images").is_dir()]
    if not directories:
        raise ValueError(f"Missing images/ under {root}")

    pairs = []
    for directory in directories:
        images = directory / "images"
        labels = [directory / name for name in ("annotations", "labels")
                  if (directory / name).is_dir()]
        if len(labels) != 1:
            raise ValueError(f"Expected one annotations/ or labels/ directory under {directory}")
        if any(is_under(output_dir, path) or is_under(path, output_dir)
               for path in (images, labels[0])):
            raise ValueError("Overlay directory must be separate from source images and annotations")
        pairs.extend(pair_directories(images, labels[0]))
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
    return output_dir / f"{pair.image.stem}.png"

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Draw labelled horizontal bounding boxes.")
    parser.add_argument("--dataset-location", "--dataset-dir", dest="dataset_dir", type=Path)
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--annotation-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--show-coordinates", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-classes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--font-size", type=int, default=14)
    parser.add_argument("--line-width", type=int, default=2)
    parser.add_argument("--min-box-side", type=float, default=2.0)
    parser.add_argument("--min-box-area", type=float, default=4.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser

def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if bool(args.image_dir) != bool(args.annotation_dir):
        parser.error("Provide --image-dir and --annotation-dir together")
    if not args.dataset_dir and not args.image_dir:
        parser.error("Provide --dataset-location or --image-dir with --annotation-dir")
    if args.font_size < 6 or args.line_width < 1:
        parser.error("font-size must be at least 6 and line-width at least 1")
    if (any(not math.isfinite(x) or x <= 0 for x in (args.min_box_side, args.min_box_area))
            or args.limit is not None and args.limit < 1):
        parser.error("Box thresholds and limit must be positive")

    root = (args.dataset_dir or args.image_dir.parent).expanduser().resolve()
    output = (args.output_dir or root / "overlays").expanduser().resolve()
    if not root.is_dir() or output == root or is_under(root, output):
        parser.error("Invalid dataset or output directory")
    try:
        if args.image_dir:
            images = args.image_dir.expanduser().resolve()
            annotations = args.annotation_dir.expanduser().resolve()
            if any(is_under(output, p) or is_under(p, output) for p in (images, annotations)):
                raise ValueError("Overlay directory must be separate from source images and annotations")
            pairs = pair_directories(images, annotations)
        else:
            pairs = discover_pairs(root, output)
        if any(is_under(pair.image, output) or is_under(pair.annotation, output) for pair in pairs):
            raise ValueError("Overlay directory cannot contain input files")
        if args.limit is not None:
            pairs = pairs[:args.limit]
        targets = [output_path_for(pair, output) for pair in pairs]
        if len({str(path).casefold() for path in targets}) != len(targets):
            raise ValueError("Duplicate overlay filenames; use --image-dir for one dataset split")
        if output.exists() and any(output.iterdir()) and not args.overwrite:
            raise ValueError(f"Output directory is not empty: {output}. Use --overwrite")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    if output.exists() and args.overwrite:
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    counters, issues = Counter(), Counter()
    font = load_font(args.font_size)
    for pair in tqdm(pairs, desc="creating overlays"):
        try:
            with Image.open(pair.image) as image:
                canvas = image.convert("RGB")
            boxes, problems = parse_dota_hbb(
                pair.annotation, canvas.width, canvas.height,
                args.min_box_side, args.min_box_area, args.strict_classes,
            )
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            issues["read_error"] += 1
            if issues["read_error"] <= 3:
                print(f"Skipping {pair.image.name}: {exc}")
            continue
        issues.update(item["reason"] for item in problems)
        if not boxes:
            issues["no_valid_boxes"] += 1
            continue
        draw = ImageDraw.Draw(canvas)
        for box in boxes:
            draw_box(draw, box, font, args.line_width, args.show_coordinates)
        canvas.save(output_path_for(pair, output), format="PNG", compress_level=3)
        counters["images"] += 1
        counters["boxes"] += len(boxes)
    print(f"Overlays: {counters['images']} images, {counters['boxes']} boxes -> {output}")
    if issues:
        print("Skipped or invalid annotations:", dict(issues))
    return 0 if counters["images"] else 2

if __name__ == "__main__":
    raise SystemExit(main())
