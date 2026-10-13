"""Shared HBB I/O, provenance and review helpers. No Torch or dataset ontology.

Coordinates are absolute pixel coordinates in [0, width-1] x [0, height-1].
Supported annotations: hbb8 (DOTA-style HBB corners) and xyxy text, each followed
by a class name and optional integer difficulty. Oriented polygons are rejected.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

VERSION = "offline_hbb_synthetic_v1"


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


def overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    return max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))


def load_inventory(root: Path, manifest: Path, classes: list[str], fmt: str) -> tuple[list[dict], dict]:
    """Read MDETR saved split JSON or generic CSV: image,annotation,subset,group.

    All groups (including non-training entries) participate in leakage checks.
    Only training images are read as augmentation parents. Exact duplicates in a
    provided validation/test inventory are excluded through their pixel hashes.
    """
    root = root.expanduser().resolve()
    manifest = manifest.expanduser().resolve()
    meta: dict = {}
    if manifest.suffix.casefold() == ".json":
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        rows = payload["records"]
        meta = payload.get("metadata", {})
    else:
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("The input manifest is empty.")
    groups: dict[str, set[str]] = defaultdict(set)
    seen: set[str] = set()
    for row in rows:
        required = ["image", "annotation", "subset", "group"]
        if any(not row.get(k) for k in required):
            raise ValueError(f"Manifest needs {','.join(required)} on every row.")
        subset = row["subset"]
        if subset not in {"train", "val", "test"}:
            raise ValueError(f"Unknown subset {subset!r}; use train/val/test.")
        image = safe_path(root, row["image"])
        safe_path(root, row["annotation"])
        key = str(image).casefold()
        if key in seen:
            raise ValueError(f"Duplicate manifest image: {row['image']}")
        seen.add(key)
        groups[str(row["group"]).casefold()].add(subset)
    if any("train" in s and len(s) > 1 for s in groups.values()):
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
        with Image.open(image_path) as im:
            size, pixels = im.size, pixel_digest(im)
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
        raise ValueError("No train records in manifest.")
    return records, {"root": str(root), "manifest_sha256": digest(manifest),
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
    parser.add_argument("--root", required=True, type=Path, help="Real dataset root (read-only).")
    parser.add_argument("--manifest", required=True, type=Path, help="Saved split JSON or generic inventory CSV.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--classes", nargs="+")
    group.add_argument("--classes-file", type=Path, help="One canonical class per line.")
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


def overlay(image: Image.Image, boxes: list[Box], pasted_index: int | None = None) -> Image.Image:
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    for i, box in enumerate(boxes):
        color = "#ff2975" if i == pasted_index else "#1dee9d"
        draw.rectangle(box.xyxy, outline=color, width=max(1, image.width // 300))
        label = f"{i}: {box.label}"
        label_font = font(max(8, min(14, image.width // 60)))
        bounds = draw.textbbox((0, 0), label, font=label_font, stroke_width=1)
        text_width, text_height = bounds[2]-bounds[0], bounds[3]-bounds[1]
        x = max(0, min(box.x0, image.width-text_width-2))
        y = max(0, min(box.y0-text_height-3, image.height-text_height-3))
        draw.text((x, y), label, fill=color, stroke_width=1, stroke_fill="black", font=label_font)
    return result


def save_candidate(out: Path, image: Image.Image, boxes: list[Box], item: dict, classes: list[str]) -> dict:
    stem = item["id"]
    ip = out / "images" / f"{stem}.png"
    ap = out / "annotations" / f"{stem}.txt"
    ip.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(ip)
    write_boxes(ap, boxes, image.size, "hbb8")
    parsed = read_boxes(ap, classes, image.size, "hbb8")
    if len(parsed) != len(boxes) or any(not np.allclose(a.xyxy, b.xyxy, atol=2e-6, rtol=0)
                                      or a.label != b.label for a, b in zip(parsed, boxes)):
        raise ValueError("Annotation round-trip failed.")
    op = out / "review" / f"{stem}_boxes.jpg"
    op.parent.mkdir(parents=True, exist_ok=True)
    overlay(image, boxes, item.get("pasted_index")).save(op, quality=95)
    return {**item, "image": ip.relative_to(out).as_posix(), "annotation": ap.relative_to(out).as_posix(),
            "width": image.width, "height": image.height, "image_sha256": digest(ip),
            "pixels_sha256": pixel_digest(image), "annotation_sha256": digest(ap),
            "classes_present": sorted({b.label for b in boxes})}


def build_review(out: Path, manifest: dict, columns: int = 4, rows: int = 4) -> None:
    items = manifest["records"]
    review_dir = out / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    # A human must explicitly accept every candidate. Never auto-approve.
    with (out / "review.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "decision", "notes"])
        writer.writeheader()
        writer.writerows({"id": r["id"], "decision": "", "notes": ""} for r in items)
    tiles = []
    tile_w, tile_h = 320, 350
    entries = []
    for item in items:
        image_path = safe_path(out, item["image"])
        annotated = review_dir / f"{item['id']}_boxes.jpg"
        with Image.open(annotated) as image:
            thumb = ImageOps.contain(image.convert("RGB"), (tile_w, 306))
        tile = Image.new("RGB", (tile_w, tile_h), "#20242a")
        tile.paste(thumb, ((tile_w - thumb.width) // 2, 0))
        d = ImageDraw.Draw(tile)
        d.text((6, 310), item["id"], fill="white", font=font(13))
        d.text((6, 329), item.get("kind", "") + " | " + ", ".join(item["classes_present"])[:32],
               fill="white", font=font(12))
        tiles.append(tile)
        detail = f'<a href="{html.escape(item["detail"])}">detail</a>' if item.get("detail") else ""
        entries.append(f'<article><h3>{html.escape(item["id"])}</h3>'
                       f'<a href="{html.escape(item["image"])}">clean image</a> · '
                       f'<a href="review/{html.escape(item["id"])}_boxes.jpg">boxes</a> · {detail}'
                       f'<br><img loading="lazy" src="review/{html.escape(item["id"])}_boxes.jpg" width="320"></article>')
    sheet_links = []
    per_sheet = columns * rows
    for start in range(0, len(tiles), per_sheet):
        batch = tiles[start:start + per_sheet]
        sheet = Image.new("RGB", (columns * tile_w, math.ceil(len(batch) / columns) * tile_h), "#20242a")
        for j, tile in enumerate(batch):
            sheet.paste(tile, ((j % columns) * tile_w, (j // columns) * tile_h))
        name = f"sheet_{start // per_sheet + 1:03d}.jpg"
        sheet.save(review_dir / name, quality=92)
        sheet_links.append(f'<a href="review/{name}">{name}</a>')
    (out / "review.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Synthetic review</title>'
        '<style>body{font-family:sans-serif}main{display:flex;flex-wrap:wrap;gap:20px}article{width:330px}</style>'
        '<h1>Review candidates</h1><p>Edit review.csv: decision must be accept or reject. '
        'Blank rows are NOT approved. Inspect full-size images and details, not thumbnails alone. '
        'Green boxes are originals; pink is the pasted object.</p>' + " · ".join(sheet_links) +
        '<main>' + "\n".join(entries) + '</main>', encoding="utf-8")


def finish_candidates(out: Path, source: dict, items: list[dict], report: dict) -> None:
    value = {"schema": VERSION, "status": "candidates", "annotation_format": "hbb8",
             "source": source, "records": items, "report": report}
    write_json(out / "manifest.json", value)
    build_review(out, value)
    print(f"Saved {len(items)} candidates to {out}; review {out / 'review.html'}")


def checked_item(root: Path, item: dict, classes: list[str]) -> list[Box]:
    ip, ap = safe_path(root, item["image"]), safe_path(root, item["annotation"])
    if digest(ip) != item["image_sha256"] or digest(ap) != item["annotation_sha256"]:
        raise ValueError(f"Candidate changed after generation/approval: {item['id']}")
    with Image.open(ip) as im:
        size = im.size
        if size != (item["width"], item["height"]) or pixel_digest(im) != item["pixels_sha256"]:
            raise ValueError(f"Image metadata mismatch: {item['id']}")
    boxes = read_boxes(ap, classes, size, "hbb8")
    if sorted({b.label for b in boxes}) != item["classes_present"]:
        raise ValueError(f"Class inventory mismatch: {item['id']}")
    return boxes
