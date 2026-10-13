#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import io
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .synthetic_common import (
    Box, add_input_args, add_rare_args, boxes_of, count_classes,
    create_output, get_classes, load_inventory, pixel_digest, rare_labels,
    read_boxes, safe_path, validate_boxes, write_boxes, write_json,
)

PIXEL_AUGMENTATIONS = ("gamma", "local_contrast", "posterize", "pixel_dropout")
AUGMENTATIONS = ("zoom_translate", "perspective", "cutout", "jpeg") + PIXEL_AUGMENTATIONS
# Run selected augmentations in this order to keep geometric labels valid and
# apply pixel erasures only after all resizing / color changes are complete.
AUGMENTATION_ORDER = (
    "zoom_translate", "perspective", "gamma", "local_contrast", "jpeg",
    "posterize", "cutout", "pixel_dropout",
)


def warp_boxes(boxes: list[Box], matrix: np.ndarray, size: tuple[int, int]) -> list[Box]:
    """Transform all four HBB corners and enclose them; never drop an object.

    For perspective transforms this is a conservative enclosing HBB, not a tight
    segmentation-derived box. Reject clipping instead of leaving cropped objects
    in the image without valid targets.
    """
    result = []
    for b in boxes:
        points = np.array([[b.x0, b.y0, 1], [b.x1, b.y0, 1],
                           [b.x1, b.y1, 1], [b.x0, b.y1, 1]], dtype=float)
        p = (matrix @ points.T).T
        if (p[:, 2] <= 1e-9).any():
            raise ValueError("Invalid homography denominator.")
        p = p[:, :2] / p[:, 2:]
        x0, y0 = p.min(axis=0)
        x1, y1 = p.max(axis=0)
        result.append(Box(float(x0), float(y0), float(x1), float(y1), b.label, b.difficulty))
    validate_boxes(result, size)
    if any(b.x1 - b.x0 < 2 or b.y1 - b.y0 < 2 for b in result):
        raise ValueError("Transformation makes an object smaller than two pixels.")
    return result


def warp_image(image: Image.Image, matrix: np.ndarray) -> Image.Image:
    # Boxes use integer pixel centers. Pillow's resampler works at half-pixel
    # centers in its edge coordinate system, so convert the forward transform.
    shift = np.array([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
    inverse = np.linalg.inv(shift @ matrix @ np.linalg.inv(shift))
    inverse /= inverse[2, 2]
    data = tuple(inverse.reshape(-1)[:8])
    pixels = np.asarray(image.convert("RGB"))
    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]], axis=0)
    fill = tuple(int(x) for x in np.median(border, axis=0))
    return image.transform(image.size, Image.Transform.PERSPECTIVE, data,
                           resample=Image.Resampling.BICUBIC, fillcolor=fill)


def homography(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    a, b = [], []
    for (x, y), (u, v) in zip(source, destination):
        a += [[x, y, 1, 0, 0, 0, -u*x, -u*y], [0, 0, 0, x, y, 1, -v*x, -v*y]]
        b += [u, v]
    return np.append(np.linalg.solve(np.asarray(a, float), np.asarray(b, float)), 1.).reshape(3, 3)


def augment(image: Image.Image, boxes: list[Box], kind: str, strength: float,
            rng: np.random.Generator,
            prior_erasure_mask: np.ndarray | None = None,
            ) -> tuple[Image.Image, list[Box], dict]:
    """Apply one operation; stacked orchestration happens in augment_stack()."""
    if kind not in AUGMENTATIONS or not math.isfinite(strength) or not 0 < strength <= 1:
        raise ValueError("Choose a supported augmentation and 0 < strength <= 1.")
    image = image.convert("RGB")
    w, h = image.size
    if kind == "gamma":
        # One shared nonlinear RGB tone curve, rather than the real pipeline's
        # linear brightness/contrast/color jitter. No coordinates are changed.
        direction = float(rng.choice((-1., 1.)))
        gamma = float(math.exp(direction * rng.uniform(.25, .9) * strength))
        lut = np.rint(255. * (np.arange(256, dtype=np.float64) / 255.) ** gamma).astype(np.uint8)
        result = Image.fromarray(lut[np.asarray(image)])
        return result, list(boxes), {"name": kind, "strength": strength, "gamma": gamma}

    if kind == "local_contrast":
        # Change luminance relative to a LOCAL mean, not global contrast jitter.
        # The smoothed image is only a reference; it is not a second blur aug.
        pixels = np.asarray(image, dtype=np.float32)
        luma = pixels @ np.array([.2126, .7152, .0722], dtype=np.float32)
        radius = max(1., float(min(w, h) * rng.uniform(.025, .06)))
        reference = Image.fromarray(np.rint(luma).clip(0, 255).astype(np.uint8))
        local_mean = np.asarray(reference.filter(ImageFilter.BoxBlur(radius)), dtype=np.float32)
        direction = float(rng.choice((-1., 1.)))
        factor = float(math.exp(direction * rng.uniform(.35, 1.) * strength * math.log(2.5)))
        changed = pixels + ((factor - 1.) * (luma - local_mean))[..., None]
        clipped = float(np.any((changed < 0) | (changed > 255), axis=-1).mean())
        result = Image.fromarray(np.rint(changed).clip(0, 255).astype(np.uint8))
        return result, list(boxes), {
            "name": kind, "strength": strength, "factor": factor,
            "radius_pixels": radius, "clipped_pixel_fraction": clipped}

    if kind == "posterize":
        # Reduce tonal precision using uniformly spaced levels. This introduces
        # quantization/banding, unlike additive noise or brightness jitter.
        bits = int(np.clip(round(8. - rng.uniform(3., 5.) * strength), 3, 7))
        levels = 2 ** bits
        pixels = np.asarray(image, dtype=np.float32)
        quantized = np.rint(pixels * ((levels - 1) / 255.)) * (255. / (levels - 1))
        result = Image.fromarray(np.rint(quantized).clip(0, 255).astype(np.uint8))
        return result, list(boxes), {
            "name": kind, "strength": strength, "bits_per_channel": bits,
            "levels_per_channel": levels}

    if kind == "pixel_dropout":
        # Sparse whole-pixel dead/hot sensor defects, not Gaussian noise. Limit
        # corruption separately in EVERY annotated HBB, including common classes
        # sharing a rare-class chip. Only remove mask entries while enforcing
        # limits, so overlapping boxes cannot undo an earlier protection.
        probability = float(rng.uniform(.005, .025) * strength)
        max_object_fraction = .05 * strength
        mask = rng.random((h, w)) < probability
        if prior_erasure_mask is not None:
            if prior_erasure_mask.shape != (h, w):
                raise ValueError("Cumulative erasure mask has the wrong image size.")
            # Erasing a cutout pixel again has no benefit. More importantly,
            # cutout + dropout must share a 5% budget PER annotated HBB.
            mask &= ~prior_erasure_mask
        for box in boxes:
            x0, y0 = max(0, math.floor(box.x0)), max(0, math.floor(box.y0))
            x1, y1 = min(w, math.ceil(box.x1) + 1), min(h, math.ceil(box.y1) + 1)
            region = mask[y0:y1, x0:x1]
            budget = int(math.floor(region.size * max_object_fraction))
            if prior_erasure_mask is not None:
                already = int(prior_erasure_mask[y0:y1, x0:x1].sum())
                remaining = max(0, int(math.floor(region.size * .05)) - already)
                budget = min(budget, remaining)
            marked = np.flatnonzero(region)
            if marked.size > budget:
                remove = rng.choice(marked, size=marked.size - budget, replace=False)
                rows, columns = np.divmod(remove, x1 - x0)
                mask[y0 + rows, x0 + columns] = False
        count = int(mask.sum())
        if count == 0:
            raise ValueError("No safe pixel dropout after object protection; variant skipped.")
        pixels = np.asarray(image).copy()
        replacements = rng.integers(0, 2, count, dtype=np.uint8) * np.uint8(255)
        pixels[mask] = replacements[:, None]
        return Image.fromarray(pixels), list(boxes), {
            "name": kind, "strength": strength, "probability": probability,
            "masked_pixels": count, "masked_fraction": float(mask.mean()),
            "max_object_corruption": max_object_fraction,
            "max_combined_hbb_corruption": .05,
            "replacement": "black_or_white"}

    if kind == "jpeg":
        lo = int(70 - 55 * strength)
        hi = int(85 - 40 * strength)
        quality = int(rng.integers(lo, hi + 1))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            result = compressed.convert("RGB").copy()
        return result, list(boxes), {"name": kind, "quality": quality}

    if kind == "cutout":
        # Union-mask accounting prevents several individually-small erasures
        # from cumulatively hiding most of any object.
        mask = np.zeros((h, w), dtype=bool)
        rectangles = []
        limit = 0.05  # never mask more than 5% of ANY annotation's raster HBB
        target_area = int(w * h * (0.05 + 0.15 * strength))
        for _ in range(120):
            rw = int(rng.integers(max(2, int(w * .06)), max(3, int(w * .25))))
            rh = int(rng.integers(max(2, int(h * .06)), max(3, int(h * .25))))
            rw, rh = min(rw, w), min(rh, h)
            x, y = int(rng.integers(w-rw+1)), int(rng.integers(h-rh+1))
            trial = mask.copy()
            trial[y:y+rh, x:x+rw] = True
            safe = True
            for box in boxes:
                x0, y0 = int(math.floor(box.x0)), int(math.floor(box.y0))
                x1, y1 = int(math.ceil(box.x1))+1, int(math.ceil(box.y1))+1
                if trial[y0:y1, x0:x1].mean() > limit:
                    safe = False
                    break
            if safe:
                mask = trial
                rectangles.append([x, y, x+rw, y+rh])
                if mask.sum() >= target_area or len(rectangles) >= 8:
                    break
        if not rectangles:
            raise ValueError("No safe cutout region; variant skipped.")
        pixels = np.asarray(image).copy()
        fill = np.median(pixels.reshape(-1, 3), axis=0).astype(np.uint8)
        pixels[mask] = fill
        return Image.fromarray(pixels), list(boxes), {
            "name": kind, "rectangles_xyxy_exclusive": rectangles,
            "max_object_occlusion": limit, "masked_fraction": float(mask.mean())}

    for _ in range(60):
        if kind == "zoom_translate":
            scale = float(rng.uniform(1-.3*strength, 1+.5*strength))
            dx, dy = rng.uniform(-.12*strength, .12*strength, 2) * [w, h]
            matrix = np.array([[scale, 0., (1-scale)*(w-1)/2+dx],
                               [0., scale, (1-scale)*(h-1)/2+dy], [0., 0., 1.]])
        else:
            src = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=float)
            inset = rng.uniform(.01, .12*strength+.01, (4, 2)) * [w-1, h-1]
            dst = src + inset * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
            matrix = homography(src, dst)
        try:
            changed_boxes = warp_boxes(boxes, matrix, image.size)
        except ValueError:
            continue
        return warp_image(image, matrix), changed_boxes, {
            "name": kind, "strength": strength, "forward_pixel_center_matrix": matrix.tolist()}
    raise ValueError("Could not transform without clipping/shrinking objects; variant skipped.")


def draw_augmentation_chances(kinds: list[str], rng: np.random.Generator) -> dict[str, dict]:
    """Independent fresh U(0,1) chance and roll for every enabled operation/image."""
    if not kinds or len(set(kinds)) != len(kinds) or any(k not in AUGMENTATIONS for k in kinds):
        raise ValueError("Provide distinct supported --augmentations.")
    decisions: dict[str, dict] = {}
    for kind in kinds:
        chance = float(rng.random())
        roll = float(rng.random())
        decisions[kind] = {"chance": chance, "roll": roll, "selected": roll < chance}
    if not any(value["selected"] for value in decisions.values()):
        # Do not export an unchanged duplicate if all independently sampled
        # selections miss. This fallback is internal, not a CLI probability.
        fallback = str(rng.choice(kinds))
        decisions[fallback]["selected"] = True
        decisions[fallback]["fallback"] = True
    return decisions


def augment_stack(
    image: Image.Image, boxes: list[Box], kinds: list[str], strength: float,
    rng: np.random.Generator,
) -> tuple[Image.Image, list[Box], dict]:
    """Apply independently selected operations while preserving every source HBB.

    Cutout runs before pixel_dropout and its exact union mask is given to
    pixel_dropout so both together cannot exceed 5% erasure in any HBB.
    Geometric operations that cannot keep EVERY box intact are omitted, not
    applied with clipping or missing labels.
    """
    decisions = draw_augmentation_chances(kinds, rng)
    image = image.convert("RGB")
    original = [(b.label, b.difficulty) for b in boxes]
    current_boxes = list(boxes)
    applied = []
    skipped = {}
    cutout_mask = None

    for kind in AUGMENTATION_ORDER:
        if kind not in decisions or not decisions[kind]["selected"]:
            continue
        try:
            next_image, next_boxes, details = augment(
                image, current_boxes, kind, strength, rng,
                prior_erasure_mask=cutout_mask if kind == "pixel_dropout" else None,
            )
            if next_image.size != image.size:
                raise ValueError("An augmentation unexpectedly changed the image size.")
            validate_boxes(next_boxes, image.size)
            if len(next_boxes) != len(original) or [
                (b.label, b.difficulty) for b in next_boxes
            ] != original:
                raise ValueError("An augmentation changed the object inventory.")
        except ValueError as exc:
            skipped[kind] = str(exc)
            continue

        image, current_boxes = next_image, next_boxes
        applied.append(details)
        if kind == "cutout":
            w, h = image.size
            cutout_mask = np.zeros((h, w), dtype=bool)
            for x0, y0, x1, y1 in details["rectangles_xyxy_exclusive"]:
                cutout_mask[y0:y1, x0:x1] = True

    if not applied:
        raise ValueError("No selected augmentations could safely be applied.")
    return image, current_boxes, {
        "name": "random_stack",
        "strength": strength,
        "decisions": decisions,
        "operations": applied,
        "skipped_operations": skipped,
    }


def audit(args: argparse.Namespace) -> None:
    classes = get_classes(args)
    records, source = load_inventory(args.root, args.manifest, classes, args.format)
    stats = count_classes(records, classes)
    out = create_output(args.out, [args.root])
    with (out / "class_counts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "instances", "chips", "groups"])
        writer.writeheader()
        writer.writerows(stats)
    write_json(out / "audit.json", {"source": source, "classes": stats, "training_images": len(records)})
    for r in stats:
        print(f"{r['class']:<28} instances={r['instances']:<8} chips={r['chips']:<8} groups={r['groups']}")
    print(f"Reports: {out}")


# Preserve the exact source suffix rather than saving PNG bytes under a JPEG name.
# JPEG is necessarily re-encoded; hashes are computed from the ACTUAL saved file.
_IMAGE_ENCODINGS = {
    ".png": ("PNG", {}),
    ".jpg": ("JPEG", {"quality": 100, "subsampling": 0}),
    ".jpeg": ("JPEG", {"quality": 100, "subsampling": 0}),
    ".tif": ("TIFF", {}),
    ".tiff": ("TIFF", {}),
    ".bmp": ("BMP", {}),
    ".webp": ("WEBP", {"lossless": True}),
}


def _output_names(record: dict) -> tuple[str, str]:
    name = Path(record["image"]).name
    if Path(name).suffix.casefold() not in _IMAGE_ENCODINGS:
        raise ValueError(f"Unsupported source-image extension for filename preservation: {name}")
    return f"images/{name}", f"annotations/{Path(name).stem}.txt"


def _check_output_names(records: list[dict]) -> None:
    """Fail before writing if distinct source paths would collide in a flat output."""
    seen: dict[str, str] = {}
    for record in records:
        for relative in _output_names(record):
            key = relative.casefold()
            if key in seen:
                raise ValueError(
                    f"Original filenames collide at {relative}: {seen[key]} and {record['image']}. "
                    "Use an input inventory with unique image basenames/stems; no files were overwritten."
                )
            seen[key] = record["image"]


def _save_ready_variant(
    out: Path, image: Image.Image, boxes: list[Box], parent: dict,
    classes: list[str], seen_pixels: set[str],
) -> str | None:
    """Write only a verified image and its matching HBB .txt annotation."""
    expected = boxes_of(parent)
    if len(boxes) != len(expected) or any(
        (a.label, a.difficulty) != (b.label, b.difficulty)
        for a, b in zip(boxes, expected)
    ):
        raise ValueError("Oversampling must preserve every parent's class and difficulty.")
    if image.size != (parent["width"], parent["height"]):
        raise ValueError("Oversampling must preserve original chip dimensions.")
    validate_boxes(boxes, image.size)
    image_rel, annotation_rel = _output_names(parent)
    ip, ap = safe_path(out, image_rel), safe_path(out, annotation_rel)
    if ip.exists() or ap.exists():
        raise FileExistsError(f"Refusing to overwrite an exported pair: {ip.name}")
    image_format, settings = _IMAGE_ENCODINGS[ip.suffix.casefold()]
    wrote_image = wrote_annotation = False
    try:
        with ip.open("xb") as handle:
            wrote_image = True
            image.convert("RGB").save(handle, format=image_format, **settings)
        with Image.open(ip) as saved:
            if saved.size != image.size:
                raise ValueError("Image dimensions changed during export.")
            pixels = pixel_digest(saved)
        if pixels in seen_pixels:
            ip.unlink()
            wrote_image = False
            return None
        wrote_annotation = True
        write_boxes(ap, boxes, image.size, "hbb8")
        parsed = read_boxes(ap, classes, image.size, "hbb8")
        if len(parsed) != len(boxes) or any(
            not np.allclose(a.xyxy, b.xyxy, atol=2e-6, rtol=0)
            or (a.label, a.difficulty) != (b.label, b.difficulty)
            for a, b in zip(parsed, boxes)
        ):
            raise ValueError("Annotation read-back verification failed.")
        return pixels
    except Exception:
        # Never leave half of a training pair when writing fails.
        if wrote_image:
            ip.unlink(missing_ok=True)
        if wrote_annotation:
            ap.unlink(missing_ok=True)
        raise


def generate(args: argparse.Namespace) -> None:
    classes = get_classes(args)
    records, source = load_inventory(args.root, args.manifest, classes, args.format)
    rare = rare_labels(args, count_classes(records, classes), classes)
    if args.copies_per_image != 1:
        raise ValueError("Exact original filenames permit only --copies-per-image 1 per output directory.")
    if args.max_new < 1:
        raise ValueError("--max-new must be positive.")
    if not 0 < args.strength <= 1 or not math.isfinite(args.strength):
        raise ValueError("--strength must be finite and in (0, 1].")
    if not args.augmentations or len(set(args.augmentations)) != len(args.augmentations):
        raise ValueError("List each enabled augmentation once.")

    eligible = [r for r in records if rare.intersection(b["label"] for b in r["boxes"])]
    if not eligible:
        raise ValueError("No eligible rare-class training images; check the class audit/threshold.")
    _check_output_names(eligible)

    out = create_output(args.out, [args.root])
    (out / "images").mkdir()
    (out / "annotations").mkdir()
    rng = np.random.default_rng(args.seed)
    rng.shuffle(eligible)
    seen_pixels = {r["pixels_sha256"] for r in records} | set(source["nontraining_pixels"])
    failures = Counter()
    applied_counts = Counter()
    saved_count = 0

    for record in eligible:
        if saved_count >= args.max_new:
            break
        with Image.open(safe_path(Path(source["root"]), record["image"])) as opened:
            original = opened.convert("RGB")
        try:
            image, boxes, details = augment_stack(
                original, boxes_of(record), args.augmentations, args.strength, rng,
            )
            saved_pixels = _save_ready_variant(out, image, boxes, record, classes, seen_pixels)
        except ValueError as exc:
            failures[str(exc)] += 1
            continue
        if saved_pixels is None:
            failures["unchanged or duplicate exported pixels"] += 1
            continue
        seen_pixels.add(saved_pixels)
        saved_count += 1
        applied_counts.update(op["name"] for op in details["operations"])

    print(f"Saved {saved_count} image/annotation pairs to {out}")
    print(f"Applied operations: {dict(applied_counts)}")
    if failures:
        print(f"Skipped candidates: {dict(failures)}")
    if not saved_count:
        raise ValueError("No safe augmented images were created.")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audit", help="Count the training subset; generate nothing.")
    add_input_args(a)
    a.set_defaults(func=audit)
    g = sub.add_parser("generate", help="Write only images/ and annotations/ with original filenames.")
    add_input_args(g)
    add_rare_args(g)
    g.add_argument("--copies-per-image", type=int, default=1, choices=[1],
                   help="One extra variant per original per output directory, preserving its exact filename.")
    g.add_argument("--max-new", type=int, default=500, help="Safety cap; randomizes jobs before limiting.")
    g.add_argument("--augmentations", choices=AUGMENTATIONS, nargs="+", required=True,
                   help=("Each enabled operation gets its own fresh, internally randomized "
                         "probability for each image; multiple operations may stack."))
    g.add_argument("--strength", type=float, default=.7,
                   help="Augmentation severity in (0, 1]; not selection probability.")
    g.add_argument("--seed", type=int, default=None,
                   help="Optional reproducible seed; default uses fresh system randomness.")
    g.set_defaults(func=generate)
    return p


def main() -> None:
    p = parser()
    args = p.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError, KeyError) as exc:
        p.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()