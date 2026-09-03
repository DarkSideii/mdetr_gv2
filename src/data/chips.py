#!/usr/bin/env python3
"""Create filtered 704-style image chips for MDETR-Gv2.

The script recursively discovers source images and matching annotations inside a
DOTA-v1.5 or FAIR1M dataset root, keeps only the hard-coded MDETR-Gv2 classes,
creates overlapping square chips, clips/validates objects, and writes unified
DOTA-style horizontal-box annotations.

Examples
--------
DOTA-v1.5:
    python chips.py --dataset-location /data/DOTA-v1.5 \
        --image-size 704 --dataset-type dota

FAIR1M with 30% overlap:
    python chips.py --dataset-location /data/FAIR1M \
        --image-size 704 --dataset-type fair1m --overlap 0.30

Dependencies:
    pip install pillow tqdm
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, UnidentifiedImageError

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is optional
    def tqdm(iterable, **_kwargs):
        return iterable

# Remote-sensing source images can legitimately exceed Pillow's default limit.
Image.MAX_IMAGE_PIXELS = None

Point = Tuple[float, float]
Polygon = Tuple[Point, ...]

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}

# Hard-coded object classes requested for MDETR-Gv2.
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

EPSILON = 1e-8


@dataclass(frozen=True)
class Annotation:
    """One selected source annotation after parsing."""

    label: str
    raw_label: str
    polygon: Polygon
    difficulty: int
    object_index: int


@dataclass(frozen=True)
class ValidatedAnnotation:
    """One selected annotation validated in source-image coordinates."""

    label: str
    polygon: Polygon
    difficulty: int
    object_index: int
    area: float
    bbox: Tuple[float, float, float, float]


@dataclass(frozen=True)
class ChipBox:
    """One accepted chip-local HBB annotation."""

    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    difficulty: int
    visible_ratio: float


@dataclass
class ParseIssue:
    annotation_path: str
    object_index: int
    raw_label: str
    reason: str
    details: str


def canonicalize_label(label: str) -> str:
    """Normalize dataset labels to the exact caption/training class spelling."""

    normalized = label.strip().casefold().replace("_", "-")
    normalized = re.sub(r"\s+", "-", normalized)
    normalized = re.sub(r"-+", "-", normalized).strip("-")
    return LABEL_ALIASES.get(normalized, normalized)


def parse_dataset_type(value: str) -> str:
    normalized = value.strip().casefold().replace("_", "-")
    if normalized in {"dota", "dota1.5", "dota-1.5", "dota-v1.5", "dotav1.5"}:
        return "dota"
    if normalized in {"fair1m", "fair-1m"}:
        return "fair1m"
    raise argparse.ArgumentTypeError(
        "dataset type must be 'dota' (DOTA-v1.5) or 'fair1m'"
    )


def parse_overlap(value: str | float) -> float:
    """Accept overlap as either a fraction (0.25) or percentage (25)."""

    text = str(value).strip()
    if text.endswith("%"):
        text = text[:-1].strip()
    try:
        overlap = float(text)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("overlap must be numeric, e.g. 0.25, 25, or 25%") from exc

    if overlap > 1.0:
        overlap /= 100.0

    if not 0.0 <= overlap < 1.0:
        raise argparse.ArgumentTypeError(
            "overlap must be in [0, 1), or a percentage in [0, 100)"
        )
    return overlap


def finite_point(point: Point) -> bool:
    return math.isfinite(point[0]) and math.isfinite(point[1])


def points_close(a: Point, b: Point, tolerance: float = 1e-6) -> bool:
    return abs(a[0] - b[0]) <= tolerance and abs(a[1] - b[1]) <= tolerance


def clean_polygon(points: Iterable[Point]) -> Polygon:
    """Remove duplicate points and order the convex OBB vertices by angle."""

    cleaned: List[Point] = []
    for point in points:
        p = (float(point[0]), float(point[1]))
        if not finite_point(p):
            return tuple()
        if not cleaned or not points_close(cleaned[-1], p):
            cleaned.append(p)

    if len(cleaned) > 1 and points_close(cleaned[0], cleaned[-1]):
        cleaned.pop()

    unique: List[Point] = []
    for point in cleaned:
        if not any(points_close(point, existing) for existing in unique):
            unique.append(point)

    if len(unique) < 3:
        return tuple()

    center_x = sum(point[0] for point in unique) / len(unique)
    center_y = sum(point[1] for point in unique) / len(unique)
    unique.sort(key=lambda point: math.atan2(point[1] - center_y, point[0] - center_x))
    return tuple(unique)


def signed_polygon_area(polygon: Sequence[Point]) -> float:
    if len(polygon) < 3:
        return 0.0
    return 0.5 * sum(
        polygon[index][0] * polygon[(index + 1) % len(polygon)][1]
        - polygon[(index + 1) % len(polygon)][0] * polygon[index][1]
        for index in range(len(polygon))
    )


def polygon_area(polygon: Sequence[Point]) -> float:
    return abs(signed_polygon_area(polygon))


def is_convex(polygon: Sequence[Point]) -> bool:
    """Check convexity; source DOTA/FAIR1M OBBs should be convex."""

    if len(polygon) < 3:
        return False

    signs: List[bool] = []
    for index in range(len(polygon)):
        a = polygon[index]
        b = polygon[(index + 1) % len(polygon)]
        c = polygon[(index + 2) % len(polygon)]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (
            c[0] - b[0]
        )
        if abs(cross) > EPSILON:
            signs.append(cross > 0)
    return bool(signs) and all(sign == signs[0] for sign in signs)


def polygon_bbox(polygon: Sequence[Point]) -> Tuple[float, float, float, float]:
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _clip_against_vertical(
    polygon: Sequence[Point], boundary: float, keep_greater: bool
) -> List[Point]:
    if not polygon:
        return []

    def inside(point: Point) -> bool:
        return point[0] >= boundary - EPSILON if keep_greater else point[0] <= boundary + EPSILON

    def intersect(start: Point, end: Point) -> Point:
        dx = end[0] - start[0]
        if abs(dx) <= EPSILON:
            return boundary, start[1]
        ratio = (boundary - start[0]) / dx
        return boundary, start[1] + ratio * (end[1] - start[1])

    output: List[Point] = []
    previous = polygon[-1]
    previous_inside = inside(previous)

    for current in polygon:
        current_inside = inside(current)
        if current_inside:
            if not previous_inside:
                output.append(intersect(previous, current))
            output.append(current)
        elif previous_inside:
            output.append(intersect(previous, current))
        previous = current
        previous_inside = current_inside

    return list(clean_polygon(output)) if len(output) >= 3 else []


def _clip_against_horizontal(
    polygon: Sequence[Point], boundary: float, keep_greater: bool
) -> List[Point]:
    if not polygon:
        return []

    def inside(point: Point) -> bool:
        return point[1] >= boundary - EPSILON if keep_greater else point[1] <= boundary + EPSILON

    def intersect(start: Point, end: Point) -> Point:
        dy = end[1] - start[1]
        if abs(dy) <= EPSILON:
            return start[0], boundary
        ratio = (boundary - start[1]) / dy
        return start[0] + ratio * (end[0] - start[0]), boundary

    output: List[Point] = []
    previous = polygon[-1]
    previous_inside = inside(previous)

    for current in polygon:
        current_inside = inside(current)
        if current_inside:
            if not previous_inside:
                output.append(intersect(previous, current))
            output.append(current)
        elif previous_inside:
            output.append(intersect(previous, current))
        previous = current
        previous_inside = current_inside

    return list(clean_polygon(output)) if len(output) >= 3 else []


def clip_polygon_to_rect(
    polygon: Sequence[Point], left: float, top: float, right: float, bottom: float
) -> Polygon:
    """Clip a convex polygon to an axis-aligned rectangle."""

    clipped: List[Point] = list(polygon)
    clipped = _clip_against_vertical(clipped, left, keep_greater=True)
    clipped = _clip_against_vertical(clipped, right, keep_greater=False)
    clipped = _clip_against_horizontal(clipped, top, keep_greater=True)
    clipped = _clip_against_horizontal(clipped, bottom, keep_greater=False)
    return clean_polygon(clipped)


def parse_point_text(text: Optional[str]) -> Optional[Point]:
    if not text:
        return None
    values = [value for value in re.split(r"[,;\s]+", text.strip()) if value]
    if len(values) < 2:
        return None
    try:
        return float(values[0]), float(values[1])
    except ValueError:
        return None


def parse_dota_annotations(
    path: Path, selected_classes: frozenset[str]
) -> Tuple[List[Annotation], List[ParseIssue], Counter]:
    annotations: List[Annotation] = []
    issues: List[ParseIssue] = []
    raw_class_counts: Counter = Counter()

    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    object_index = 0

    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lower = stripped.casefold()
        if lower.startswith(("imagesource", "gsd", "acquisition", "'imagesource'", "'gsd'")):
            continue

        parts = stripped.replace(",", " ").split()
        if len(parts) < 9:
            issues.append(
                ParseIssue(str(path), object_index, "", "malformed_line", f"line {line_number}: fewer than 9 fields")
            )
            continue

        tail = parts[8:]
        difficulty = 0
        if len(tail) >= 2:
            try:
                possible_difficulty = float(tail[-1])
                if possible_difficulty.is_integer():
                    difficulty = int(possible_difficulty)
                    tail = tail[:-1]
            except ValueError:
                pass

        raw_label = " ".join(tail).strip()
        label = canonicalize_label(raw_label)
        if label:
            raw_class_counts[label] += 1

        try:
            coordinates = [float(value) for value in parts[:8]]
        except ValueError:
            if label in selected_classes:
                issues.append(
                    ParseIssue(
                        str(path),
                        object_index,
                        raw_label,
                        "non_numeric_coordinates",
                        f"line {line_number}",
                    )
                )
            object_index += 1
            continue

        if label in selected_classes:
            polygon = tuple(
                (coordinates[index], coordinates[index + 1])
                for index in range(0, 8, 2)
            )
            annotations.append(
                Annotation(label, raw_label, polygon, max(0, difficulty), object_index)
            )
        object_index += 1

    return annotations, issues, raw_class_counts


def find_first_text(element: ET.Element, paths: Sequence[str]) -> Optional[str]:
    for path in paths:
        value = element.findtext(path)
        if value is not None and value.strip():
            return value.strip()
    return None


def parse_fair1m_annotations(
    path: Path, selected_classes: frozenset[str]
) -> Tuple[List[Annotation], List[ParseIssue], Counter]:
    annotations: List[Annotation] = []
    issues: List[ParseIssue] = []
    raw_class_counts: Counter = Counter()

    root = ET.parse(path).getroot()
    # Be tolerant of namespace-qualified FAIR1M XML exports.
    for element in root.iter():
        if "}" in element.tag:
            element.tag = element.tag.rsplit("}", 1)[-1]

    objects = root.findall("./objects/object")
    if not objects:
        objects = root.findall(".//object")

    for object_index, obj in enumerate(objects):
        raw_label = find_first_text(
            obj,
            (
                "./possibleresult/name",
                "./possible_result/name",
                "./name",
                "./label",
                "./class",
            ),
        ) or ""
        label = canonicalize_label(raw_label)
        if label:
            raw_class_counts[label] += 1

        if label not in selected_classes:
            continue

        point_elements = obj.findall("./points/point")
        if not point_elements:
            point_elements = obj.findall("./coordinate/point")
        if not point_elements:
            point_elements = obj.findall(".//point")

        points = [parse_point_text(point.text) for point in point_elements]
        polygon = tuple(point for point in points if point is not None)

        # Fallback for PASCAL-VOC-style HBB XML variants.
        if len(polygon) < 3:
            values = {
                key: find_first_text(obj, (f"./bndbox/{key}", f".//{key}"))
                for key in ("xmin", "ymin", "xmax", "ymax")
            }
            try:
                if all(values.values()):
                    xmin = float(values["xmin"] or 0)
                    ymin = float(values["ymin"] or 0)
                    xmax = float(values["xmax"] or 0)
                    ymax = float(values["ymax"] or 0)
                    polygon = (
                        (xmin, ymin),
                        (xmax, ymin),
                        (xmax, ymax),
                        (xmin, ymax),
                    )
            except ValueError:
                polygon = tuple()

        if len(polygon) < 3:
            issues.append(
                ParseIssue(
                    str(path),
                    object_index,
                    raw_label,
                    "missing_or_bad_points",
                    "expected FAIR1M <points><point>x,y</point>... or a bndbox",
                )
            )
            continue

        difficulty_text = find_first_text(obj, ("./difficult", ".//difficult"))
        try:
            difficulty = int(float(difficulty_text)) if difficulty_text else 0
        except ValueError:
            difficulty = 0

        annotations.append(
            Annotation(label, raw_label, polygon, max(0, difficulty), object_index)
        )

    return annotations, issues, raw_class_counts


def validate_source_annotation(
    annotation: Annotation,
    image_width: int,
    image_height: int,
    min_source_inside_ratio: float,
    min_source_polygon_area: float,
) -> Tuple[Optional[ValidatedAnnotation], Optional[str], str]:
    polygon = clean_polygon(annotation.polygon)
    if len(polygon) < 3:
        return None, "degenerate_polygon", "fewer than three unique finite points"
    if not is_convex(polygon):
        return None, "non_convex_polygon", "OBB points do not form a convex polygon"

    original_area = polygon_area(polygon)
    if original_area < min_source_polygon_area:
        return (
            None,
            "source_polygon_too_small",
            f"polygon area {original_area:.4f} < {min_source_polygon_area:.4f}",
        )

    right = max(0.0, float(image_width - 1))
    bottom = max(0.0, float(image_height - 1))
    inside_polygon = clip_polygon_to_rect(polygon, 0.0, 0.0, right, bottom)
    inside_area = polygon_area(inside_polygon)
    inside_ratio = inside_area / original_area if original_area > EPSILON else 0.0

    if inside_ratio < min_source_inside_ratio:
        return (
            None,
            "mostly_outside_source_image",
            f"inside ratio {inside_ratio:.4f} < {min_source_inside_ratio:.4f}",
        )
    if inside_area < min_source_polygon_area or len(inside_polygon) < 3:
        return None, "empty_after_source_clip", "polygon vanished at source-image boundary"

    bbox = polygon_bbox(inside_polygon)
    return (
        ValidatedAnnotation(
            label=annotation.label,
            polygon=inside_polygon,
            difficulty=annotation.difficulty,
            object_index=annotation.object_index,
            area=inside_area,
            bbox=bbox,
        ),
        None,
        "",
    )


def generate_positions(length: int, chip_size: int, stride: int) -> List[int]:
    """Generate starts that cover the full source extent, including its far edge."""

    if length <= chip_size:
        return [0]

    last_start = length - chip_size
    positions = list(range(0, last_start + 1, stride))
    if positions[-1] != last_start:
        positions.append(last_start)
    return positions


def candidate_position_indices(
    positions: Sequence[int], object_min: float, object_max: float, chip_size: int
) -> range:
    """Return window indices whose chip interval has positive object overlap."""

    first = bisect.bisect_right(positions, object_min - chip_size)
    end = bisect.bisect_left(positions, object_max)
    return range(max(0, first), min(len(positions), end))


def make_chip_box(
    annotation: ValidatedAnnotation,
    x_start: int,
    y_start: int,
    chip_size: int,
    min_visible_ratio: float,
    min_box_side: float,
    min_box_area: float,
    max_aspect_ratio: float,
) -> Tuple[Optional[ChipBox], str]:
    right = float(x_start + chip_size - 1)
    bottom = float(y_start + chip_size - 1)
    clipped = clip_polygon_to_rect(
        annotation.polygon,
        float(x_start),
        float(y_start),
        right,
        bottom,
    )

    clipped_area = polygon_area(clipped)
    if clipped_area <= EPSILON:
        return None, "no_intersection"

    visible_ratio = clipped_area / annotation.area
    if visible_ratio + EPSILON < min_visible_ratio:
        return None, "low_visible_ratio"

    xmin, ymin, xmax, ymax = polygon_bbox(clipped)
    x1 = max(0.0, min(float(chip_size - 1), xmin - x_start))
    y1 = max(0.0, min(float(chip_size - 1), ymin - y_start))
    x2 = max(0.0, min(float(chip_size - 1), xmax - x_start))
    y2 = max(0.0, min(float(chip_size - 1), ymax - y_start))

    width = x2 - x1
    height = y2 - y1
    area = width * height

    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None, "non_finite_chip_box"
    if width < min_box_side or height < min_box_side:
        return None, "box_side_too_small"
    if area < min_box_area:
        return None, "box_area_too_small"

    aspect_ratio = max(width / height, height / width)
    if aspect_ratio > max_aspect_ratio:
        return None, "extreme_aspect_ratio"

    # Mark clipped objects difficult while preserving an existing difficulty flag.
    difficulty = max(annotation.difficulty, int(visible_ratio < 0.999))
    return (
        ChipBox(
            annotation.label,
            x1,
            y1,
            x2,
            y2,
            difficulty,
            visible_ratio,
        ),
        "accepted",
    )


def infer_split(path: Path, dataset_root: Path) -> str:
    try:
        relative_parts = [part.casefold() for part in path.relative_to(dataset_root).parts]
        # Include the dataset root itself so a run rooted at .../train or .../val
        # is assigned to that split instead of "unsplit".
        parts = [part.casefold() for part in dataset_root.parts] + relative_parts
    except ValueError:
        parts = [part.casefold() for part in path.parts]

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


def path_distance(a: Path, b: Path, root: Path) -> int:
    try:
        a_parts = a.relative_to(root).parts
    except ValueError:
        a_parts = a.parts
    try:
        b_parts = b.relative_to(root).parts
    except ValueError:
        b_parts = b.parts

    common = 0
    for left, right in zip(a_parts, b_parts):
        if left.casefold() != right.casefold():
            break
        common += 1
    return (len(a_parts) - common) + (len(b_parts) - common)


def choose_annotation(
    image_path: Path,
    candidates: Sequence[Path],
    dataset_root: Path,
    dataset_type: str,
) -> Tuple[Path, bool]:
    """Choose the closest same-split annotation when duplicate stems exist."""

    image_split = infer_split(image_path, dataset_root)

    def score(candidate: Path) -> Tuple[int, int, str]:
        candidate_split = infer_split(candidate, dataset_root)
        split_penalty = 0 if candidate_split == image_split else 1
        version_penalty = 0
        candidate_text = candidate.as_posix().casefold()
        if dataset_type == "dota" and not any(
            marker in candidate_text for marker in ("v1.5", "1.5", "labeltxt")
        ):
            version_penalty = 1
        return (
            split_penalty + version_penalty,
            path_distance(image_path.parent, candidate.parent, dataset_root),
            candidate.as_posix(),
        )

    ranked = sorted(candidates, key=score)
    ambiguous = len(ranked) > 1 and score(ranked[0])[:2] == score(ranked[1])[:2]
    return ranked[0], ambiguous


def is_under(path: Path, possible_parent: Path) -> bool:
    try:
        path.resolve().relative_to(possible_parent.resolve())
        return True
    except ValueError:
        return False


def discover_files(
    dataset_root: Path, output_dir: Path, dataset_type: str
) -> Tuple[List[Path], Dict[str, List[Path]]]:
    images: List[Path] = []
    annotation_index: Dict[str, List[Path]] = defaultdict(list)
    annotation_extension = ".txt" if dataset_type == "dota" else ".xml"

    for path in dataset_root.rglob("*"):
        if not path.is_file() or is_under(path, output_dir):
            continue
        suffix = path.suffix.casefold()
        if suffix in IMAGE_EXTENSIONS:
            images.append(path)
        elif suffix == annotation_extension:
            annotation_index[path.stem.casefold()].append(path)

    images.sort()
    for candidates in annotation_index.values():
        candidates.sort()
    return images, annotation_index


def safe_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-.")
    return (cleaned or "image")[:100]


def chip_basename(image_path: Path, dataset_root: Path, x: int, y: int) -> str:
    try:
        relative = image_path.relative_to(dataset_root).as_posix()
    except ValueError:
        relative = image_path.as_posix()
    digest = hashlib.sha1(relative.encode("utf-8")).hexdigest()[:8]
    return f"{safe_stem(image_path.stem)}__{digest}__x{x:06d}_y{y:06d}"


def format_coordinate(value: float) -> str:
    rounded = round(value)
    if abs(value - rounded) < 1e-6:
        return str(int(rounded))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def annotation_line(box: ChipBox) -> str:
    # Horizontal bounding box represented as a clockwise DOTA quadrilateral.
    coordinates = (
        box.x1,
        box.y1,
        box.x2,
        box.y1,
        box.x2,
        box.y2,
        box.x1,
        box.y2,
    )
    return " ".join(format_coordinate(value) for value in coordinates) + (
        f" {box.label} {box.difficulty}"
    )


def save_chip(image: Image.Image, x: int, y: int, chip_size: int, output_path: Path) -> None:
    crop_right = min(image.width, x + chip_size)
    crop_bottom = min(image.height, y + chip_size)
    crop = image.crop((x, y, crop_right, crop_bottom)).convert("RGB")

    if crop.size != (chip_size, chip_size):
        padded = Image.new("RGB", (chip_size, chip_size), (0, 0, 0))
        padded.paste(crop, (0, 0))
        crop = padded

    output_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(output_path, format="PNG", compress_level=3)


def validate_arguments(args: argparse.Namespace) -> None:
    if args.chip_size < 16:
        raise SystemExit("--chip-size must be at least 16 pixels")
    if args.min_visible_ratio <= 0.0 or args.min_visible_ratio > 1.0:
        raise SystemExit("--min-visible-ratio must be in (0, 1]")
    if args.min_source_inside_ratio <= 0.0 or args.min_source_inside_ratio > 1.0:
        raise SystemExit("--min-source-inside-ratio must be in (0, 1]")
    if args.min_box_side <= 0.0:
        raise SystemExit("--min-box-side must be positive")
    if args.min_box_area <= 0.0:
        raise SystemExit("--min-box-area must be positive")
    if args.max_aspect_ratio < 1.0:
        raise SystemExit("--max-aspect-ratio must be at least 1")
    if args.min_source_polygon_area <= 0.0:
        raise SystemExit("--min-source-polygon-area must be positive")
    if not 0.0 <= args.max_invalid_ratio <= 1.0:
        raise SystemExit("--max-invalid-ratio must be in [0, 1]")
    if args.min_objects < 1:
        raise SystemExit("--min-objects must be at least 1")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Chip DOTA-v1.5 or FAIR1M imagery, filter to the MDETR-Gv2 classes, "
            "and write validated chip-local DOTA-style HBB labels."
        )
    )
    parser.add_argument(
        "--dataset-location",
        "--dataset-dir",
        dest="dataset_dir",
        required=True,
        type=Path,
        help="Dataset root to scan recursively.",
    )
    parser.add_argument(
        "--image-size",
        "--chip-size",
        dest="chip_size",
        required=True,
        type=int,
        help="Square chip width/height in pixels, e.g. 704.",
    )
    parser.add_argument("--dataset-type", required=True, type=parse_dataset_type, help="dota or fair1m")
    parser.add_argument(
        "--overlap",
        type=parse_overlap,
        default=0.25,
        help="Fraction or percentage overlap. Default: 0.25 (25%%).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output root. Default: a sibling named <dataset>_chips_<type>_<size>_ov<percent>.",
    )

    # Box-quality thresholds. Defaults are deliberately lenient for DOTA-v1.5 tiny objects.
    parser.add_argument(
        "--min-visible-ratio",
        type=float,
        default=0.50,
        help="Minimum clipped polygon area / source polygon area. Default: 0.50.",
    )
    parser.add_argument(
        "--min-box-side",
        type=float,
        default=2.0,
        help="Minimum chip-local HBB width and height in pixels. Default: 2.",
    )
    parser.add_argument(
        "--min-box-area",
        type=float,
        default=4.0,
        help="Minimum chip-local HBB area in pixels squared. Default: 4.",
    )
    parser.add_argument(
        "--max-aspect-ratio",
        type=float,
        default=100.0,
        help="Reject extremely thin malformed HBBs above this ratio. Default: 100.",
    )
    parser.add_argument(
        "--min-source-inside-ratio",
        type=float,
        default=0.90,
        help="Minimum fraction of a source polygon that must lie inside its image. Default: 0.90.",
    )
    parser.add_argument(
        "--min-source-polygon-area",
        type=float,
        default=1.0,
        help="Minimum valid source polygon area in pixels squared. Default: 1.",
    )
    parser.add_argument(
        "--max-invalid-ratio",
        type=float,
        default=0.05,
        help="Fail if malformed selected source objects exceed this fraction. Default: 0.05.",
    )
    parser.add_argument(
        "--min-objects",
        type=int,
        default=1,
        help="Minimum accepted selected objects required to save a chip. Default: 1.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N source images (for testing).")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing output directory before processing.",
    )
    parser.add_argument(
        "--skip-bad-images",
        action="store_true",
        help="Log unreadable images and continue instead of stopping.",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()
    validate_arguments(args)

    dataset_root = args.dataset_dir.expanduser().resolve()
    if not dataset_root.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {dataset_root}")

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else dataset_root.parent
        / (
            f"{dataset_root.name}_chips_{args.dataset_type}_{args.chip_size}"
            f"_ov{int(round(args.overlap * 100))}"
        )
    )

    if output_dir == dataset_root or is_under(dataset_root, output_dir):
        raise SystemExit(
            "Output directory cannot be the dataset directory or one of its parents; "
            "this protects source data when --overwrite is used."
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(
                f"Output directory is not empty: {output_dir}\n"
                "Use --overwrite or choose --output-dir."
            )
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    issues_path = output_dir / "invalid_annotations.csv"
    manifest_path = output_dir / "manifest.csv"
    stats_path = output_dir / "stats.json"

    selected_classes = DOTA_CLASSES if args.dataset_type == "dota" else FAIR1M_CLASSES
    stride = max(1, int(round(args.chip_size * (1.0 - args.overlap))))

    images, annotation_index = discover_files(dataset_root, output_dir, args.dataset_type)
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be at least 1")
        images = images[: args.limit]

    if not images:
        raise SystemExit(f"No supported images found below: {dataset_root}")
    if not annotation_index:
        expected = ".txt" if args.dataset_type == "dota" else ".xml"
        raise SystemExit(f"No {expected} annotations found below: {dataset_root}")

    stats: Dict[str, object] = {
        "dataset_type": args.dataset_type,
        "dataset_dir": str(dataset_root),
        "output_dir": str(output_dir),
        "classes": sorted(selected_classes),
        "chip_size": args.chip_size,
        "overlap": args.overlap,
        "stride": stride,
        "thresholds": {
            "min_visible_ratio": args.min_visible_ratio,
            "min_box_side": args.min_box_side,
            "min_box_area": args.min_box_area,
            "max_aspect_ratio": args.max_aspect_ratio,
            "min_source_inside_ratio": args.min_source_inside_ratio,
            "min_source_polygon_area": args.min_source_polygon_area,
            "max_invalid_ratio": args.max_invalid_ratio,
            "min_objects": args.min_objects,
        },
        "source_images_found": len(images),
    }

    counters: Counter = Counter()
    output_class_counts: Counter = Counter()
    source_class_counts: Counter = Counter()
    split_chip_counts: Counter = Counter()

    issue_fields = [
        "source_image",
        "annotation",
        "object_index",
        "raw_label",
        "reason",
        "details",
    ]
    manifest_fields = [
        "image",
        "annotation",
        "split",
        "dataset_type",
        "source_image",
        "source_annotation",
        "x",
        "y",
        "chip_size",
        "overlap",
        "object_count",
        "classes",
        "class_counts_json",
    ]

    with issues_path.open("w", encoding="utf-8", newline="") as issue_file, manifest_path.open(
        "w", encoding="utf-8", newline=""
    ) as manifest_file:
        issue_writer = csv.DictWriter(issue_file, fieldnames=issue_fields)
        manifest_writer = csv.DictWriter(manifest_file, fieldnames=manifest_fields)
        issue_writer.writeheader()
        manifest_writer.writeheader()

        for image_path in tqdm(images, desc="chipping source images"):
            candidates = annotation_index.get(image_path.stem.casefold(), [])
            if not candidates:
                counters["images_without_annotation"] += 1
                continue

            annotation_path, ambiguous = choose_annotation(
                image_path, candidates, dataset_root, args.dataset_type
            )
            if ambiguous:
                counters["ambiguous_annotation_matches"] += 1

            try:
                if args.dataset_type == "dota":
                    parsed, parse_issues, raw_counts = parse_dota_annotations(
                        annotation_path, selected_classes
                    )
                else:
                    parsed, parse_issues, raw_counts = parse_fair1m_annotations(
                        annotation_path, selected_classes
                    )
            except (OSError, ET.ParseError, ValueError) as exc:
                counters["annotation_file_errors"] += 1
                issue_writer.writerow(
                    {
                        "source_image": str(image_path),
                        "annotation": str(annotation_path),
                        "object_index": "",
                        "raw_label": "",
                        "reason": "annotation_file_error",
                        "details": str(exc),
                    }
                )
                continue

            source_class_counts.update(raw_counts)
            counters["source_objects_all_classes"] += sum(raw_counts.values())
            counters["source_selected_candidates"] += len(parsed)

            for issue in parse_issues:
                issue_label = canonicalize_label(issue.raw_label) if issue.raw_label else ""
                if issue_label in selected_classes:
                    counters["invalid_selected_source_objects"] += 1
                counters[f"source_issue:{issue.reason}"] += 1
                issue_writer.writerow(
                    {
                        "source_image": str(image_path),
                        "annotation": issue.annotation_path,
                        "object_index": issue.object_index,
                        "raw_label": issue.raw_label,
                        "reason": issue.reason,
                        "details": issue.details,
                    }
                )

            if not parsed:
                counters["images_without_selected_objects"] += 1
                continue

            try:
                with Image.open(image_path) as opened:
                    image = opened.convert("RGB")
            except (OSError, UnidentifiedImageError) as exc:
                counters["image_read_errors"] += 1
                issue_writer.writerow(
                    {
                        "source_image": str(image_path),
                        "annotation": str(annotation_path),
                        "object_index": "",
                        "raw_label": "",
                        "reason": "image_read_error",
                        "details": str(exc),
                    }
                )
                if args.skip_bad_images:
                    continue
                raise SystemExit(f"Could not read image {image_path}: {exc}") from exc

            valid_annotations: List[ValidatedAnnotation] = []
            for annotation in parsed:
                validated, reason, details = validate_source_annotation(
                    annotation,
                    image.width,
                    image.height,
                    args.min_source_inside_ratio,
                    args.min_source_polygon_area,
                )
                if validated is None:
                    counters["invalid_selected_source_objects"] += 1
                    counters[f"source_issue:{reason}"] += 1
                    issue_writer.writerow(
                        {
                            "source_image": str(image_path),
                            "annotation": str(annotation_path),
                            "object_index": annotation.object_index,
                            "raw_label": annotation.raw_label,
                            "reason": reason,
                            "details": details,
                        }
                    )
                    continue
                valid_annotations.append(validated)

            if not valid_annotations:
                counters["images_without_valid_selected_objects"] += 1
                continue

            counters["images_with_valid_selected_objects"] += 1
            counters["valid_selected_source_objects"] += len(valid_annotations)

            x_positions = generate_positions(image.width, args.chip_size, stride)
            y_positions = generate_positions(image.height, args.chip_size, stride)

            # Map only windows touched by a selected object. Empty chips are intentionally omitted.
            window_objects: Dict[Tuple[int, int], List[int]] = defaultdict(list)
            for annotation_index_in_image, annotation in enumerate(valid_annotations):
                xmin, ymin, xmax, ymax = annotation.bbox
                x_indices = candidate_position_indices(
                    x_positions, xmin, xmax, args.chip_size
                )
                y_indices = candidate_position_indices(
                    y_positions, ymin, ymax, args.chip_size
                )
                for x_index in x_indices:
                    for y_index in y_indices:
                        window_objects[(x_index, y_index)].append(annotation_index_in_image)

            split = infer_split(image_path, dataset_root)
            image_rel = image_path.relative_to(dataset_root).as_posix()
            annotation_rel = annotation_path.relative_to(dataset_root).as_posix()

            for x_index, y_index in sorted(
                window_objects, key=lambda key: (y_positions[key[1]], x_positions[key[0]])
            ):
                x_start = x_positions[x_index]
                y_start = y_positions[y_index]
                accepted_boxes: List[ChipBox] = []
                seen_boxes = set()

                for annotation_index_in_image in window_objects[(x_index, y_index)]:
                    annotation = valid_annotations[annotation_index_in_image]
                    chip_box, reason = make_chip_box(
                        annotation,
                        x_start,
                        y_start,
                        args.chip_size,
                        args.min_visible_ratio,
                        args.min_box_side,
                        args.min_box_area,
                        args.max_aspect_ratio,
                    )
                    counters[f"chip_object:{reason}"] += 1
                    if chip_box is None:
                        continue

                    dedupe_key = (
                        chip_box.label,
                        round(chip_box.x1, 3),
                        round(chip_box.y1, 3),
                        round(chip_box.x2, 3),
                        round(chip_box.y2, 3),
                    )
                    if dedupe_key in seen_boxes:
                        counters["chip_object:duplicate"] += 1
                        continue
                    seen_boxes.add(dedupe_key)
                    accepted_boxes.append(chip_box)

                if len(accepted_boxes) < args.min_objects:
                    counters["chips_rejected_too_few_objects"] += 1
                    continue

                base = chip_basename(image_path, dataset_root, x_start, y_start)
                image_output = output_dir / "images" / split / f"{base}.png"
                label_output = output_dir / "labels" / split / f"{base}.txt"

                save_chip(image, x_start, y_start, args.chip_size, image_output)
                label_output.parent.mkdir(parents=True, exist_ok=True)
                label_output.write_text(
                    "\n".join(annotation_line(box) for box in accepted_boxes) + "\n",
                    encoding="utf-8",
                )

                chip_counts = Counter(box.label for box in accepted_boxes)
                output_class_counts.update(chip_counts)
                counters["chips_written"] += 1
                counters["objects_written"] += len(accepted_boxes)
                split_chip_counts[split] += 1

                manifest_writer.writerow(
                    {
                        "image": image_output.relative_to(output_dir).as_posix(),
                        "annotation": label_output.relative_to(output_dir).as_posix(),
                        "split": split,
                        "dataset_type": args.dataset_type,
                        "source_image": image_rel,
                        "source_annotation": annotation_rel,
                        "x": x_start,
                        "y": y_start,
                        "chip_size": args.chip_size,
                        "overlap": args.overlap,
                        "object_count": len(accepted_boxes),
                        "classes": "|".join(sorted(chip_counts)),
                        "class_counts_json": json.dumps(
                            dict(sorted(chip_counts.items())), separators=(",", ":")
                        ),
                    }
                )

    invalid_selected = int(counters["invalid_selected_source_objects"])
    valid_selected = int(counters["valid_selected_source_objects"])
    invalid_ratio = invalid_selected / max(1, valid_selected + invalid_selected)

    stats.update(
        {
            "counters": dict(sorted(counters.items())),
            "source_class_counts": dict(sorted(source_class_counts.items())),
            "output_class_counts": dict(sorted(output_class_counts.items())),
            "split_chip_counts": dict(sorted(split_chip_counts.items())),
            "invalid_selected_ratio": invalid_ratio,
        }
    )
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\nDone")
    print(f"Output directory: {output_dir}")
    print(f"Chip size / stride: {args.chip_size} / {stride}")
    print(f"Chips written: {counters['chips_written']}")
    print(f"Objects written: {counters['objects_written']}")
    print(f"Invalid selected source-object ratio: {invalid_ratio:.2%}")
    print(f"Manifest: {manifest_path}")
    print(f"Statistics: {stats_path}")
    print(f"Invalid-annotation log: {issues_path}")

    if counters["chips_written"] == 0:
        print(
            "ERROR: no chips were written. Check dataset layout, class spelling, and thresholds.",
            file=sys.stderr,
        )
        return 2

    if invalid_ratio > args.max_invalid_ratio:
        print(
            f"ERROR: invalid selected-object ratio {invalid_ratio:.2%} exceeds "
            f"--max-invalid-ratio {args.max_invalid_ratio:.2%}. Review {issues_path}.",
            file=sys.stderr,
        )
        return 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
