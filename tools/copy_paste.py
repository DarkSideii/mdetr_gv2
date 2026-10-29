#!/usr/bin/env python3
"""Generate geometrically validated horizontal-box Copy-Paste composites. Record donor provenance
and retain the explicit candidate review and approval workflow.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .synthetic_common import (
    VERSION, Box, add_input_args, add_rare_args, boxes_of, checked_item,
    count_classes, create_output, digest, font, get_classes, json_digest,
    load_inventory, normalized_label, parent_of, pixel_digest, rare_labels,
    read_boxes, safe_path, validate_boxes, write_boxes, write_json,
)

GENERATOR_VERSION = "multi_hbb_copy_paste_v2"
TIGHT_MIN_SIDE = 10.0
POISSON_MIN_SIDE = 24.0
POISSON_STRENGTH = 0.5
COLOR_SHIFT_CAP = 12.0
FEATHER_PIXELS = 2.0


def raster_box(box: Box) -> tuple[int, int, int, int]:
    """Conservative pixel support [left, top, right, bottom), including endpoints."""
    return (math.floor(box.x0), math.floor(box.y0),
            math.ceil(box.x1) + 1, math.ceil(box.y1) + 1)


def intersects(a, b, gap: int = 0) -> bool:
    """Intersection of half-open raster rectangles, with an optional clear gap."""
    return (a[0] < b[2] + gap and a[2] > b[0] - gap
            and a[1] < b[3] + gap and a[3] > b[1] - gap)


def crop_geometry(boxes: list[Box], index: int, size: tuple[int, int],
                  min_side: float = 4.0) -> tuple[tuple[int, int, int, int], Box]:
    """Extract one isolated HBB plus margin; reject truncated/ambiguous donors."""
    box = boxes[index]
    w, h = size
    if box.difficulty != 0 or min(box.x1 - box.x0, box.y1 - box.y0) < min_side:
        raise ValueError("difficult or too-small donor")
    if box.x0 <= 0 or box.y0 <= 0 or box.x1 >= w - 1 or box.y1 >= h - 1:
        raise ValueError("edge/truncated donor")
    margin = max(3, math.ceil(.2 * max(box.x1 - box.x0, box.y1 - box.y0)))
    rect = (max(0, math.floor(box.x0) - margin), max(0, math.floor(box.y0) - margin),
            min(w, math.ceil(box.x1) + margin + 1), min(h, math.ceil(box.y1) + margin + 1))
    if any(j != index and intersects(rect, raster_box(other)) for j, other in enumerate(boxes)):
        raise ValueError("donor crop contains another annotation")
    return rect, replace(box, x0=box.x0-rect[0], y0=box.y0-rect[1],
                         x1=box.x1-rect[0], y1=box.y1-rect[1])


def extract_crop(image: Image.Image, boxes: list[Box], index: int,
                 min_side: float = 4.0) -> tuple[Image.Image, Box]:
    rect, local = crop_geometry(boxes, index, image.size, min_side)
    return image.crop(rect), local


def scale_box(box: Box, old_size: tuple[int, int], new_size: tuple[int, int]) -> Box:
    """Use Pillow's pixel-centre mapping, with ACTUAL rounded resize dimensions.

    Pillow coordinates are pixel edges, while this dataset labels pixel centres.
    Thus p_new = (p_old + 0.5) * (new_length / old_length) - 0.5.
    See https://pillow.readthedocs.io/en/stable/handbook/concepts.html#coordinate-system
    """
    sx, sy = new_size[0] / old_size[0], new_size[1] / old_size[1]
    return replace(box, x0=(box.x0+.5)*sx-.5, x1=(box.x1+.5)*sx-.5,
                   y0=(box.y0+.5)*sy-.5, y1=(box.y1+.5)*sy-.5)


def resize_donor(crop: Image.Image, local: Box, scale: float,
                 min_side: float = 4.0) -> tuple[Image.Image, Box]:
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    new_size = (max(1, round(crop.width*scale)), max(1, round(crop.height*scale)))
    box = scale_box(local, crop.size, new_size)
    validate_boxes([box], new_size)
    if min(box.x1-box.x0, box.y1-box.y0) < min_side:
        raise ValueError("scaled object is below min-object-side")
    # BICUBIC does not change the annotation convention; use the same size above.
    return crop.resize(new_size, Image.Resampling.BICUBIC), box


def border_mean(image: Image.Image) -> np.ndarray:
    a = np.asarray(image.convert("RGB"), dtype=float)
    return np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]], axis=0).mean(axis=0)


def safe_placement(size: tuple[int, int], rect, boxes: list[Box],
                   previous_crops: list, gap: int, edge_margin: int) -> bool:
    w, h = size
    if not (edge_margin <= rect[0] < rect[2] <= w-edge_margin
            and edge_margin <= rect[1] < rect[3] <= h-edge_margin):
        return False
    # Guard the WHOLE crop, not only its labelled object. Also guard earlier crops.
    return not (any(intersects(rect, raster_box(b), gap) for b in boxes)
                or any(intersects(rect, old, gap) for old in previous_crops))


def _color_offset(donor: np.ndarray, background: np.ndarray, box: Box) -> np.ndarray:
    height, width = donor.shape[:2]
    left, top, right, bottom = raster_box(box)
    left, top = max(0, left - 7), max(0, top - 7)
    right, bottom = min(width, right + 7), min(height, bottom + 7)
    yy, xx = np.ogrid[top:bottom, left:right]
    dx = np.maximum(np.maximum(box.x0 - xx, xx - box.x1), 0)
    dy = np.maximum(np.maximum(box.y0 - yy, yy - box.y1), 0)
    outside = ((xx < box.x0) | (xx > box.x1)
               | (yy < box.y0) | (yy > box.y1))
    ring = outside & (np.maximum(dx, dy) <= 7)
    delta = (donor[top:bottom, left:right].astype(np.int16)
             - background[top:bottom, left:right].astype(np.int16))
    changed = ring & (np.max(np.abs(delta), axis=2) >= 5)
    if changed.sum() < 16:
        return np.zeros(3, dtype=np.float32)
    return np.clip(np.median(delta[changed], axis=0),
                   -COLOR_SHIFT_CAP, COLOR_SHIFT_CAP).astype(np.float32)


def _poisson_patch(background: np.ndarray, donor_patch: np.ndarray,
                   alpha: np.ndarray, left: int, top: int) -> np.ndarray:
    height, width = background.shape[:2]
    patch_h, patch_w = donor_patch.shape[:2]
    x0, y0 = max(0, left - 8), max(0, top - 8)
    x1, y1 = min(width, left + patch_w + 8), min(height, top + patch_h + 8)
    target = np.ascontiguousarray(background[y0:y1, x0:x1])
    source = target.copy()
    px, py = left - x0, top - y0
    source[py:py+patch_h, px:px+patch_w] = donor_patch
    mask = np.zeros(target.shape[:2], dtype=np.uint8)
    core = np.where(alpha > 0, 255, 0).astype(np.uint8)
    core[[0, -1], :] = 0
    core[:, [0, -1]] = 0
    mask[py:py+patch_h, px:px+patch_w] = core
    if cv2.countNonZero(mask) < 16:
        raise ValueError("Poisson mask has insufficient support")
    x, y, w, h = cv2.boundingRect(mask)
    center = (x + w // 2, y + h // 2)
    blended = cv2.seamlessClone(
        cv2.cvtColor(source, cv2.COLOR_RGB2BGR),
        cv2.cvtColor(target, cv2.COLOR_RGB2BGR),
        mask, center, cv2.NORMAL_CLONE,
    )
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)[
        py:py+patch_h, px:px+patch_w
    ].astype(np.float32)


def paste_crop(recipient: Image.Image, existing: list[Box], crop: Image.Image, local: Box,
               x: int, y: int, *, previous_crops: list | None = None, gap: int = 2,
               edge_margin: int = 5) -> tuple[Image.Image, list[Box]]:
    rect = (x, y, x+crop.width, y+crop.height)
    if not safe_placement(recipient.size, rect, existing, previous_crops or [], gap, edge_margin):
        raise ValueError("out-of-bounds or overlapping crop placement")
    validate_boxes([local], crop.size)
    short_side = min(local.x1-local.x0, local.y1-local.y0)
    if short_side < TIGHT_MIN_SIDE:
        yy, xx = np.mgrid[:crop.height, :crop.width]
        distance = np.minimum.reduce([xx, yy, crop.width-1-xx, crop.height-1-yy]).astype(float)
        margin = min(local.x0, local.y0, crop.width-1-local.x1, crop.height-1-local.y1)
        feather = max(1., min(4., margin*.5))
        alpha = np.clip(distance/feather, 0, 1)
        left, top, right, bottom = raster_box(local)
        alpha[top:bottom, left:right] = 1.0
        result = recipient.copy()
        result.paste(crop, (x, y), Image.fromarray((alpha*255).astype(np.uint8)))
    else:
        background = np.asarray(recipient.convert("RGB"), dtype=np.uint8).copy()
        donor = np.asarray(crop.convert("RGB"), dtype=np.uint8)
        left, top, right, bottom = raster_box(local)
        local_background = background[y:y+crop.height, x:x+crop.width]
        shift = _color_offset(donor, local_background, local)
        pixels = np.clip(donor[top:bottom, left:right].astype(np.float32) - shift, 0, 255)

        yy, xx = np.ogrid[top:bottom, left:right]
        distance = np.minimum.reduce(np.broadcast_arrays(
            xx-local.x0, local.x1-xx, yy-local.y0, local.y1-yy,
        ))
        width = min(FEATHER_PIXELS, max(0.75, short_side/6))
        alpha = np.clip((distance + 0.5)/width, 0, 1).astype(np.float32)
        alpha *= ((xx >= local.x0) & (xx <= local.x1)
                  & (yy >= local.y0) & (yy <= local.y1))

        dest_left, dest_top = x+left, y+top
        original = background[dest_top:y+bottom, dest_left:x+right].astype(np.float32)
        blended = pixels*alpha[..., None] + original*(1-alpha[..., None])
        if short_side >= POISSON_MIN_SIDE:
            poisson = _poisson_patch(
                background, np.clip(np.rint(pixels), 0, 255).astype(np.uint8),
                alpha, dest_left, dest_top,
            )
            blended = (1-POISSON_STRENGTH)*blended + POISSON_STRENGTH*poisson
        background[dest_top:y+bottom, dest_left:x+right] = np.clip(
            np.rint(blended), 0, 255).astype(np.uint8)
        result = Image.fromarray(background)

    added = replace(local, x0=local.x0+x, y0=local.y0+y, x1=local.x1+x, y1=local.y1+y)
    validate_boxes([added], result.size)
    return result, [*existing, added]

def load_regions(path: Path | None) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = defaultdict(list)
    if path is None:
        return {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"image", "x0", "y0", "x1", "y1"}.issubset(reader.fieldnames or []):
            raise ValueError("placement-regions needs image,x0,y0,x1,y1[,class]")
        for row in reader:
            coords = tuple(float(row[k]) for k in ("x0", "y0", "x1", "y1"))
            if (not row["image"] or not all(math.isfinite(v) for v in coords)
                    or not (0 <= coords[0] < coords[2] and 0 <= coords[1] < coords[3])):
                raise ValueError("invalid placement region")
            result[row["image"]].append({"box": coords, "class": (row.get("class") or "").strip()})
    return dict(result)


def find_placement(recipient: Image.Image, boxes: list[Box], crop: Image.Image, local: Box,
                   rng: np.random.Generator, *, previous_crops: list, policy: str,
                   regions: list[dict] | None, trials: int, gap: int, edge_margin: int,
                   max_difference: float | None) -> tuple[int, int, float] | None:
    """First feasible random draw, NOT lowest colour difference among draws.

    Random-safe means geometric safety, not semantic suitability. Human review
    must still judge the composite. Optional regions can restrict the search.
    """
    w, h = recipient.size
    xmax, ymax = w-crop.width-edge_margin, h-crop.height-edge_margin
    if xmax < edge_margin or ymax < edge_margin:
        return None
    anchors = [b for b in boxes if b.label == local.label and .5 <= math.sqrt(b.area/local.area) <= 2]
    if policy == "same-class" and not anchors:
        return None
    allowed = [r for r in (regions or []) if not r["class"]
               or normalized_label(r["class"]) == normalized_label(local.label)]
    if regions is not None and not allowed:
        return None
    donor_border = border_mean(crop)
    for _ in range(trials):
        if allowed:
            r = allowed[int(rng.integers(len(allowed)))]["box"]
            lx, ly = max(edge_margin, math.ceil(r[0])), max(edge_margin, math.ceil(r[1]))
            hx, hy = min(xmax, math.floor(r[2])+1-crop.width), min(ymax, math.floor(r[3])+1-crop.height)
            if hx < lx or hy < ly:
                continue
            x, y = int(rng.integers(lx, hx+1)), int(rng.integers(ly, hy+1))
        elif policy == "same-class":
            anchor = anchors[int(rng.integers(len(anchors)))]
            angle = float(rng.uniform(0, 2*math.pi))
            radius = float(rng.uniform(1.2, 4.5))*max(crop.size)
            x = round((anchor.x0+anchor.x1)/2+radius*math.cos(angle)-crop.width/2)
            y = round((anchor.y0+anchor.y1)/2+radius*math.sin(angle)-crop.height/2)
        else:
            x, y = int(rng.integers(edge_margin, xmax+1)), int(rng.integers(edge_margin, ymax+1))
        rect = (x, y, x+crop.width, y+crop.height)
        if not safe_placement(recipient.size, rect, boxes, previous_crops, gap, edge_margin):
            continue
        diff = float(np.abs(border_mean(recipient.crop(rect))-donor_border).mean())
        if max_difference is None or diff <= max_difference:
            return x, y, diff
    return None


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _same_boxes(first: list[Box], second: list[Box]) -> bool:
    return len(first) == len(second) and all(
        a.label == b.label and a.difficulty == b.difficulty
        and np.allclose(a.xyxy, b.xyxy, atol=2e-6, rtol=0)
        for a, b in zip(first, second)
    )


def validate_copy_paste_item(item: dict, boxes: list[Box],
                             parent_boxes: list[list[Box]] | None = None) -> None:
    """Recheck new geometry/provenance; also accept the prior single-object format.

    parent_boxes, when supplied by the loader, verifies labels and the unchanged
    recipient prefix against the actual training annotations, not only metadata.
    """
    parents = item.get("parents", [])
    if len(parents) < 2:
        raise ValueError("Copy-Paste needs a recipient and at least one donor")
    for key in ("image", "pixels_sha256", "group"):
        values = [str(p[key]).casefold() for p in parents]
        if len(set(values)) != len(values):
            raise ValueError("Copy-Paste parents repeat an image, pixels or source group")
    validate_boxes(boxes, (item["width"], item["height"]))
    version = item.get("copy_paste_version", 1)
    if version == 1:
        if len(parents) != 2:
            raise ValueError("Legacy Copy-Paste requires exactly two parents")
        index = _integer(item.get("pasted_index"), "pasted_index")
        if index != len(boxes)-1:
            raise ValueError("Legacy pasted box must be the last annotation")
        if any(intersects(raster_box(boxes[index]), raster_box(b)) for b in boxes[:index]):
            raise ValueError("Pasted box overlaps a recipient annotation")
        if parent_boxes is not None and not _same_boxes(parent_boxes[1], boxes[:index]):
            raise ValueError("Recipient annotations were changed")
        return
    if version != 2 or item.get("recipient_parent_index") != 0:
        raise ValueError("Unsupported Copy-Paste record version/recipient index")
    original = _integer(item.get("original_box_count"), "original_box_count")
    pastes = item.get("pastes", [])
    if not pastes or len(parents) != len(pastes)+1 or original+len(pastes) != len(boxes):
        raise ValueError("Copy-Paste object/parent counts differ")
    if item.get("pasted_indices") != list(range(original, len(boxes))):
        raise ValueError("pasted_indices must identify exactly the appended boxes")
    gap = _integer(item.get("geometry", {}).get("gap"), "gap")
    edge = _integer(item["geometry"].get("edge_margin"), "edge_margin")
    if parent_boxes is not None and not _same_boxes(parent_boxes[0], boxes[:original]):
        raise ValueError("Recipient annotations were changed")
    patches = []
    for j, paste in enumerate(pastes):
        if paste.get("rotation_degrees", 0.0) != 0.0:
            raise ValueError("This format supports scaling/translation, not donor rotation")
        index = original+j
        if paste.get("bbox_index") != index or paste.get("donor_parent_index") != j+1:
            raise ValueError("Pasted-box/donor-parent mapping differs")
        donor_index = _integer(paste.get("donor_object_index"), "donor_object_index")
        old_rect = paste["donor_crop_xyxy_exclusive"]
        if len(old_rect) != 4 or any(type(v) is not int for v in old_rect):
            raise ValueError("Invalid donor crop rectangle")
        l, t, r, b = old_rect
        if not (0 <= l < r and 0 <= t < b):
            raise ValueError("Invalid donor crop size")
        old_size = (r-l, b-t)
        new_size = tuple(paste["crop_size"])
        if len(new_size) != 2 or any(type(v) is not int or v < 1 for v in new_size):
            raise ValueError("Invalid resized crop dimensions")
        scale = float(paste["requested_scale"])
        if not math.isfinite(scale) or scale <= 0 or new_size != tuple(max(1, round(v*scale)) for v in old_size):
            raise ValueError("Recorded scale and crop dimensions differ")
        donor = Box(*paste["donor_box_xyxy"], boxes[index].label, boxes[index].difficulty)
        if parent_boxes is not None:
            if donor_index >= len(parent_boxes[j+1]) or not _same_boxes([donor], [parent_boxes[j+1][donor_index]]):
                raise ValueError("Pasted object differs from its donor annotation")
        local = replace(donor, x0=donor.x0-l, x1=donor.x1-l, y0=donor.y0-t, y1=donor.y1-t)
        validate_boxes([local], old_size)
        expected = scale_box(local, old_size, new_size)
        validate_boxes([expected], new_size)
        x, y = paste["paste_xy"]
        if type(x) is not int or type(y) is not int:
            raise ValueError("Paste coordinates must be integers")
        expected = replace(expected, x0=expected.x0+x, x1=expected.x1+x,
                           y0=expected.y0+y, y1=expected.y1+y)
        if not _same_boxes([expected], [boxes[index]]):
            raise ValueError("Final HBB differs from donor transform")
        rect = (x, y, x+new_size[0], y+new_size[1])
        if not safe_placement((item["width"], item["height"]), rect, boxes[:index], patches, gap, edge):
            raise ValueError("Pasted region is out of bounds or introduces overlap")
        patches.append(rect)


def _save_candidate(out: Path, image: Image.Image, boxes: list[Box], item: dict, classes: list[str]) -> dict:
    """Save clean pixels + labels only; do not create individual review JPEGs."""
    item = {**item, "width": image.width, "height": image.height}
    validate_copy_paste_item(item, boxes)
    ip = out / "images" / f"{item['id']}.png"
    ap = out / "annotations" / f"{item['id']}.txt"
    ip.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(ip)
    write_boxes(ap, boxes, image.size, "hbb8")
    if not _same_boxes(boxes, read_boxes(ap, classes, image.size, "hbb8")):
        raise ValueError("Annotation round-trip failed")
    return {**item, "image": ip.relative_to(out).as_posix(), "annotation": ap.relative_to(out).as_posix(),
            "image_sha256": digest(ip), "pixels_sha256": pixel_digest(image),
            "annotation_sha256": digest(ap), "classes_present": sorted({b.label for b in boxes})}


def write_review_csv(out: Path, items: list[dict]) -> None:
    with (out / "review.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "decision", "notes"])
        writer.writeheader()
        writer.writerows({"id": item["id"], "decision": "", "notes": ""} for item in items)


def build_contact_sheets(out: Path, items: list[dict], classes: list[str], per_sheet: int = 25) -> None:
    """Only sheet_*.jpg in a new review folder. All pasted HBBs are pink."""
    if not 1 <= per_sheet <= 100:
        raise ValueError("sheet-size must be between 1 and 100")
    review = out / "review"
    review.mkdir(parents=True, exist_ok=True)
    # Never delete user files or decisions; only replace previously generated sheets.
    for path in review.glob("sheet_*.jpg"):
        path.unlink()
    columns = math.ceil(math.sqrt(per_sheet))
    tile_w, image_h, text_h = 360, 360, 58
    for start in range(0, len(items), per_sheet):
        batch = items[start:start+per_sheet]
        sheet = Image.new("RGB", (columns*tile_w, math.ceil(len(batch)/columns)*(image_h+text_h)), "#20242a")
        for k, item in enumerate(batch):
            boxes = checked_item(out, item, classes)
            with Image.open(safe_path(out, item["image"])) as im:
                image = im.convert("RGB")
            thumb = ImageOps.contain(image, (tile_w, image_h), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(thumb)
            added = set(item.get("pasted_indices", [item.get("pasted_index")]))
            for i, box in enumerate(boxes):
                small = scale_box(box, image.size, thumb.size)
                color = "#ff2975" if i in added else "#1dee9d"
                draw.rectangle(small.xyxy, outline=color, width=2)
                text = f"{i}: {box.label}"
                x, y = max(0, small.x0), max(0, small.y0-12)
                draw.text((x, y), text, font=font(10), fill=color, stroke_width=1, stroke_fill="black")
            tile = Image.new("RGB", (tile_w, image_h+text_h), "#20242a")
            tile.paste(thumb, ((tile_w-thumb.width)//2, (image_h-thumb.height)//2))
            draw = ImageDraw.Draw(tile)
            draw.text((5, image_h+3), item["id"], font=font(14), fill="white")
            counts = Counter(boxes[i].label for i in added if isinstance(i, int))
            summary = "Added: " + ", ".join(f"{v} {c}" for c, v in sorted(counts.items()))
            # Split long summaries over two lines rather than truncating the candidate ID.
            draw.text((5, image_h+22), summary[:49], font=font(11), fill="#ff79a7")
            draw.text((5, image_h+38), summary[49:98], font=font(11), fill="#ff79a7")
            sheet.paste(tile, ((k % columns)*tile_w, (k // columns)*(image_h+text_h)))
        sheet.save(review / f"sheet_{start//per_sheet+1:03d}.jpg", quality=95, subsampling=0)


def _validate_args(args: argparse.Namespace) -> None:
    for key in ("count", "min_objects", "max_objects", "max_instance_uses", "max_donor_uses",
                "max_recipient_uses", "max_group_uses", "placement_trials", "donor_trials", "max_attempts"):
        _integer(getattr(args, key), key, 1)
    if args.min_objects > args.max_objects:
        raise ValueError("min-objects must not exceed max-objects")
    if not (math.isfinite(args.scale_min) and math.isfinite(args.scale_max)
            and 0 < args.scale_min <= args.scale_max):
        raise ValueError("Require 0 < scale-min <= scale-max, both finite")
    if not math.isfinite(args.min_object_side) or args.min_object_side <= 0:
        raise ValueError("min-object-side must be finite and positive")
    if not math.isfinite(args.max_paste_fraction) or not 0 < args.max_paste_fraction <= 1:
        raise ValueError("max-paste-fraction must be in (0,1]")
    if args.max_border_difference is not None and (not math.isfinite(args.max_border_difference)
                                                  or not 0 <= args.max_border_difference <= 255):
        raise ValueError("max-border-difference must be in [0,255]")
    _integer(args.edge_margin, "edge-margin")
    _integer(args.gap, "gap")
    _integer(args.seed, "seed")
    if not 1 <= args.sheet_size <= 100:
        raise ValueError("sheet-size must be between 1 and 100")


def generate(args: argparse.Namespace) -> None:
    _validate_args(args)
    classes = get_classes(args)
    records, source = load_inventory(args.root, args.manifest, classes, args.format)
    rare = rare_labels(args, count_classes(records, classes), classes)
    if not rare:
        raise ValueError("No present classes meet the threshold; inspect the audit or use --rare-classes")
    rng = np.random.default_rng(args.seed)
    root = Path(source["root"])
    all_boxes = [boxes_of(r) for r in records]

    @lru_cache(maxsize=24)
    def read_image(name: str) -> Image.Image:
        with Image.open(safe_path(root, name)) as opened:
            return opened.convert("RGB").copy()

    # Build the donor bank once; each reference is a real instance, not a generated crop.
    bank: list[tuple[int, int, tuple[int, int, int, int], Box]] = []
    rejected: Counter = Counter()
    seen_instances = set()
    for i, record in enumerate(records):
        for j, box in enumerate(all_boxes[i]):
            if box.label not in rare:
                continue
            key = (record["pixels_sha256"], tuple(box.xyxy), box.label)
            if key in seen_instances:
                continue
            try:
                rect, local = crop_geometry(all_boxes[i], j, (record["width"], record["height"]), args.min_object_side)
            except ValueError as exc:
                rejected[str(exc)] += 1
                continue
            seen_instances.add(key)
            bank.append((i, j, rect, local))
    if not bank:
        raise ValueError(f"No isolated eligible donors. Rejections: {dict(rejected)}")
    print("Eligible donor instances:", dict(Counter(d[3].label for d in bank)), flush=True)
    regions = load_regions(args.placement_regions)
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
               if k not in {"func", "out", "root", "manifest", "classes_file"}}
    if args.placement_regions:
        options["placement_regions_sha256"] = digest(args.placement_regions)
    options["generator_version"] = GENERATOR_VERSION
    prefix = "cp2_" + json_digest([source["manifest_sha256"], source["classes"], options])[:10]
    out = create_output(args.out, [args.root])
    used_pairs: set[tuple[str, str]] = set()
    donor_uses, instance_uses, recipient_uses, group_uses = Counter(), Counter(), Counter(), Counter()
    added_classes: Counter = Counter()
    seen_pixels = {r["pixels_sha256"] for r in records} | set(source["nontraining_pixels"])
    items: list[dict] = []
    attempts, interrupted = 0, False
    try:
        for attempts in range(1, args.max_attempts+1):
            if len(items) >= args.count:
                break
            candidates = [i for i, r in enumerate(records)
                          if recipient_uses[r["pixels_sha256"]] < args.max_recipient_uses
                          and group_uses[r["group"].casefold()] < args.max_group_uses]
            available = [d for d in bank
                         if instance_uses[(records[d[0]]["pixels_sha256"], d[1])] < args.max_instance_uses
                         and donor_uses[records[d[0]]["pixels_sha256"]] < args.max_donor_uses
                         and group_uses[records[d[0]]["group"].casefold()] < args.max_group_uses]
            if not candidates or not available:
                rejected["global parent reuse limits exhausted"] += 1
                break
            ri = candidates[int(rng.integers(len(candidates)))]
            recipient = records[ri]
            rh, rg = recipient["pixels_sha256"], recipient["group"].casefold()
            desired = int(rng.integers(args.min_objects, args.max_objects+1))
            selected = []
            chosen_groups, chosen_pixels = {rg}, {rh}
            patches: list = []
            boxes = list(all_boxes[ri])
            image = read_image(recipient["image"]).copy()
            area_used = 0
            for _slot in range(desired):
                placed = False
                for _trial in range(args.donor_trials):
                    # Class -> source group -> donor instance sampling. No same-class recipient gate by default.
                    pool: dict[str, dict[str, list]] = {}
                    for donor in available:
                        dr = records[donor[0]]
                        dh, dg = dr["pixels_sha256"], dr["group"].casefold()
                        if dg in chosen_groups or dh in chosen_pixels or tuple(sorted((rh, dh))) in used_pairs:
                            continue
                        pool.setdefault(donor[3].label, {}).setdefault(dg, []).append(donor)
                    if not pool:
                        break
                    labels = sorted(pool)
                    label = labels[int(rng.integers(len(labels)))]
                    groups = sorted(pool[label])
                    group = groups[int(rng.integers(len(groups)))]
                    choices = pool[label][group]
                    di, bi, rect, local = choices[int(rng.integers(len(choices)))]
                    donor = records[di]
                    scale = float(rng.uniform(args.scale_min, args.scale_max))
                    crop = read_image(donor["image"]).crop(rect)
                    try:
                        resized, new_local = resize_donor(crop, local, scale, args.min_object_side)
                    except ValueError as exc:
                        rejected[str(exc)] += 1
                        continue
                    area = resized.width*resized.height
                    if area_used+area > args.max_paste_fraction*image.width*image.height:
                        rejected["composite paste-area budget"] += 1
                        continue
                    position = find_placement(
                        image, boxes, resized, new_local, rng, previous_crops=patches, policy=args.context,
                        regions=regions.get(recipient["image"], []) if args.placement_regions else None,
                        trials=args.placement_trials, gap=args.gap, edge_margin=args.edge_margin,
                        max_difference=args.max_border_difference,
                    )
                    if position is None:
                        rejected["no safe placement"] += 1
                        continue
                    x, y, difference = position
                    index = len(boxes)
                    image, boxes = paste_crop(image, boxes, resized, new_local, x, y,
                                              previous_crops=patches, gap=args.gap, edge_margin=args.edge_margin)
                    patches.append((x, y, x+resized.width, y+resized.height))
                    selected.append((di, bi, {
                        "bbox_index": index, "donor_parent_index": len(selected)+1,
                        "donor_object_index": bi, "donor_box_xyxy": list(all_boxes[di][bi].xyxy),
                        "donor_crop_xyxy_exclusive": list(rect), "requested_scale": scale,
                        "actual_scale_xy": [resized.width/crop.width, resized.height/crop.height],
                        "crop_size": list(resized.size), "paste_xy": [x, y],
                        "border_difference": difference, "rotation_degrees": 0.0,
                    }))
                    chosen_groups.add(donor["group"].casefold())
                    chosen_pixels.add(donor["pixels_sha256"])
                    area_used += area
                    placed = True
                    break
                if not placed:
                    break
            if len(selected) < args.min_objects:
                rejected["fewer than min-objects safely placed"] += 1
                continue
            pixels = pixel_digest(image)
            if pixels in seen_pixels:
                rejected["unchanged or duplicate pixels"] += 1
                continue
            item = {
                "id": f"{prefix}_{len(items):06d}", "kind": "copy_paste", "copy_paste_version": 2,
                "recipient_parent_index": 0,
                "parents": [parent_of(recipient), *[parent_of(records[i]) for i, _, _ in selected]],
                "original_box_count": len(all_boxes[ri]),
                "pasted_indices": list(range(len(all_boxes[ri]), len(boxes))),
                "pastes": [p for _, _, p in selected],
                "requested_objects": desired,
                "geometry": {"gap": args.gap, "edge_margin": args.edge_margin},
            }
            item = _save_candidate(out, image, boxes, item, classes)
            validate_copy_paste_item(item, boxes, [all_boxes[ri], *[all_boxes[i] for i, _, _ in selected]])
            items.append(item)
            seen_pixels.add(pixels)
            recipient_uses[rh] += 1
            group_uses[rg] += 1
            for di, bi, _ in selected:
                dh, dg = records[di]["pixels_sha256"], records[di]["group"].casefold()
                used_pairs.add(tuple(sorted((rh, dh))))
                donor_uses[dh] += 1
                instance_uses[(dh, bi)] += 1
                added_classes[all_boxes[di][bi].label] += 1
                group_uses[dg] += 1
            if len(items) == 1 or len(items) % 25 == 0:
                print(f"Saved {len(items)}/{args.count} composites; {sum(instance_uses.values())} added objects", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted: retaining completed candidates and their review files.", flush=True)
    report = {
        "requested": args.count, "created": len(items), "attempts": attempts, "interrupted": interrupted,
        "rare_classes": sorted(rare), "eligible_donor_instances": dict(Counter(d[3].label for d in bank)),
        "rejections": dict(rejected), "options": options,
        "objects_per_composite": dict(Counter(str(len(r["pastes"])) for r in items)),
        "added_instance_counts": dict(added_classes),
        "parent_draws": len(items)+sum(instance_uses.values()),
        "unique_parent_images": len(set(donor_uses) | set(recipient_uses)),
        "unique_donor_instances": len(instance_uses),
        "unique_source_groups": len(group_uses),
        "maximum_instance_reuse": max(instance_uses.values(), default=0),
    }
    write_json(out / "manifest.json", {"schema": VERSION, "status": "candidates", "annotation_format": "hbb8",
                                       "generator_version": GENERATOR_VERSION,
                                       "compositor": {"mode": "tight_rgb_feather_poisson",
                                                      "tight_min_side": TIGHT_MIN_SIDE,
                                                      "poisson_min_side": POISSON_MIN_SIDE,
                                                      "poisson_strength": POISSON_STRENGTH,
                                                      "color_shift_cap": COLOR_SHIFT_CAP,
                                                      "feather_pixels": FEATHER_PIXELS},
                                       "source": source,
                                       "records": items, "report": report})
    write_review_csv(out, items)
    build_contact_sheets(out, items, classes, args.sheet_size)
    print(f"Saved {len(items)} composites to {out}.\nReview: {out/'review'}\nDecisions: {out/'review.csv'}")
    print("Added instances:", report["added_instance_counts"])
    print("Objects/composite:", report["objects_per_composite"])
    if len(items) < args.count:
        print(f"Shortfall: {len(items)}/{args.count}; safety constraints were NOT relaxed.")


def approve(args: argparse.Namespace) -> None:
    """Combine accepted legacy/new Copy-Paste and oversampled files, unchanged."""
    source, selected, evidence, protected = None, [], [], []
    seen_ids, seen_pixels = set(), set()
    for directory in args.candidates:
        directory = directory.expanduser().resolve()
        manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != VERSION or manifest.get("status") != "candidates":
            raise ValueError(f"Not a candidate dataset: {directory}")
        if source is None:
            source = manifest["source"]
        elif source != manifest["source"]:
            raise ValueError("Candidate batches must use the same classes and real input split")
        protected.extend([directory, Path(source["root"])])
        with (directory/"review.csv").open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ["id", "decision", "notes"]:
                raise ValueError("review.csv header must be id,decision,notes")
            reviews = list(reader)
        available = {r["id"] for r in manifest["records"]}
        by_id = {}
        for row in reviews:
            if row["id"] in by_id or row["id"] not in available:
                raise ValueError(f"Duplicate/unknown review ID: {row['id']}")
            decision = (row["decision"] or "").strip().casefold()
            if decision not in {"", "accept", "reject"}:
                raise ValueError("Review decision must be accept, reject, or blank")
            by_id[row["id"]] = decision
        for item in manifest["records"]:
            if by_id.get(item["id"]) != "accept":
                continue
            boxes = checked_item(directory, item, source["classes"])
            if item.get("kind") == "copy_paste":
                validate_copy_paste_item(item, boxes)
            elif item.get("kind") != "oversample":
                raise ValueError("Unknown candidate kind")
            if item["id"] in seen_ids or item["pixels_sha256"] in seen_pixels:
                raise ValueError(f"Duplicate approved candidate: {item['id']}")
            seen_ids.add(item["id"])
            seen_pixels.add(item["pixels_sha256"])
            selected.append((directory, item))
        evidence.append({"candidate_manifest_sha256": json_digest(manifest), "reviews": reviews})
    if not selected:
        raise ValueError("No explicitly accepted candidates; edit review.csv first")
    out = create_output(args.out, protected)
    approved = []
    for directory, item in selected:
        for key in ("image", "annotation"):
            destination = safe_path(out, item[key])
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(safe_path(directory, item[key]), destination)
        approved.append({k: v for k, v in item.items() if k != "detail"} | {"approved": True})
    write_json(out/"manifest.json", {"schema": VERSION, "status": "approved", "annotation_format": "hbb8",
                                     "source": source, "records": approved, "review_evidence": evidence})
    with (out/"inventory.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "annotation", "kind", "classes_present"])
        for item in approved:
            writer.writerow([Path(item["image"]).name, item["annotation"], item["kind"],
                             json.dumps(item["classes_present"], ensure_ascii=False)])
    print(f"Approved {len(approved)} images into {out}. Add external captions.csv before training.")


def sheets(args: argparse.Namespace) -> None:
    """Regenerate sheets without changing clean images, manifests or review decisions."""
    root = args.candidates.expanduser().resolve()
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != VERSION:
        raise ValueError("Unsupported candidate schema")
    build_contact_sheets(root, manifest["records"], manifest["source"]["classes"], args.sheet_size)
    print(f"Contact sheets: {root/'review'}")


def parser(*, utility: bool = False) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    if utility:
        sub = p.add_subparsers(dest="command", required=True)
        a = sub.add_parser("approve", help="Export accepted candidates")
        a.add_argument("--candidates", type=Path, nargs="+", required=True)
        a.add_argument("--out", type=Path, required=True)
        a.set_defaults(func=approve)
        sheets_parser = sub.add_parser("sheets", help="Regenerate candidate contact sheets")
        sheets_parser.add_argument("--candidates", type=Path, required=True)
        sheets_parser.add_argument("--sheet-size", type=int, default=25)
        sheets_parser.set_defaults(func=sheets)
        return p
    add_input_args(p)
    add_rare_args(p)
    p.add_argument("--count", type=int, default=500, help="Target number of composites, not pasted objects")
    p.add_argument("--min-objects", type=int, default=1)
    p.add_argument("--max-objects", type=int, default=4, help="Random target count per composite; may fall back to min-objects")
    p.add_argument("--scale-min", type=float, default=.8)
    p.add_argument("--scale-max", type=float, default=1.2)
    p.add_argument("--context", choices=["random", "any", "same-class"], default="random",
                   help="random/any: random-safe positions, not semantic context matching")
    p.add_argument("--placement-regions", type=Path, help="Optional CSV: image,x0,y0,x1,y1,class; coordinates inclusive")
    p.add_argument("--min-object-side", type=float, default=4., help="Minimum HBB side before AND after scaling")
    p.add_argument("--edge-margin", type=int, default=5, help="Whole-crop distance from recipient edge")
    p.add_argument("--gap", type=int, default=2, help="Clear pixels between crop supports and existing HBBs/crops")
    p.add_argument("--max-paste-fraction", type=float, default=.30, help="Total rectangular paste area / recipient area cap")
    p.add_argument("--max-instance-uses", type=int, default=4, help="Per original donor instance across successful composites")
    p.add_argument("--max-donor-uses", type=int, default=8, help="Per donor image across successful composites")
    p.add_argument("--max-recipient-uses", type=int, default=2)
    p.add_argument("--max-group-uses", type=int, default=50, help="Combined donor/recipient appearances per source group")
    p.add_argument("--max-border-difference", type=float, default=None, help="Optional RGB-border filter; disabled by default")
    p.add_argument("--placement-trials", type=int, default=100)
    p.add_argument("--donor-trials", type=int, default=40, help="Donor/scale proposals per insertion slot")
    p.add_argument("--max-attempts", type=int, default=50000, help="Maximum recipient-composite proposals")
    p.add_argument("--sheet-size", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=generate)
    return p


def main() -> None:
    p = parser(utility=len(sys.argv) > 1 and sys.argv[1] in {"approve", "sheets"})
    args = p.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        p.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()