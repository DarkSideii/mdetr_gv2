"""Replay Copy-Paste pixels with HBB-tight and conservative Poisson blending.

This optional, manifest-free refinement identifies each composite's original
recipient by exact unchanged-background pixels. Existing composite pixels are
the source of the pasted objects. Donor identities, scales, placements, labels
and captions are never regenerated or rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .synthetic_common import Box, read_boxes

DOTA_CLASSES = ["plane", "ship", "small vehicle", "large vehicle", "storage tank", "helicopter"]


@dataclass
class Recipient:
    path: Path
    annotation: Path
    score: float
    pixels: np.ndarray
    boxes: list[Box]


def _images(directory: Path, *, png_only: bool = False) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing image directory: {directory}")
    extensions = {".png"} if png_only else {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not paths:
        raise ValueError(f"No supported images in {directory}.")
    return paths


def _rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def _sample_locations(width: int, height: int, seed: int, count: int = 256):
    # Probes identify the recipient. They NEVER redraw donor choices or positions.
    rng = np.random.default_rng(seed + 10007 * width + 37 * height)
    xx = rng.integers(0, width, size=count, dtype=np.int32)
    yy = rng.integers(0, height, size=count, dtype=np.int32)
    return yy, xx


def _boxes_match_prefix(composite: list[Box], original: list[Box]) -> bool:
    if len(composite) <= len(original):
        return False
    return all(a.label == b.label and a.difficulty == b.difficulty
               and np.allclose(a.xyxy, b.xyxy, rtol=0, atol=1e-3)
               for a, b in zip(composite, original))


def _intersection(a: Box, b: Box) -> float:
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(
        0.0, min(a.y1, b.y1) - max(a.y0, b.y0)
    )


class RecipientIndex:
    def __init__(self, image_dir: Path, annotation_dir: Path, seed: int):
        self.by_size: dict[tuple[int, int], tuple[list[Path], np.ndarray, tuple[np.ndarray, np.ndarray]]] = {}
        groups: dict[tuple[int, int], list[tuple[Path, np.ndarray]]] = {}
        self.annotation_dir = annotation_dir
        self.seed = seed
        real_paths = _images(image_dir)
        print(f"Indexing {len(real_paths)} real recipient images...", flush=True)
        for index, path in enumerate(real_paths, 1):
            if not (annotation_dir / f"{path.stem}.txt").is_file():
                raise FileNotFoundError(f"Missing real annotation: {path.stem}.txt")
            pixels = _rgb(path)
            h, w = pixels.shape[:2]
            xy = _sample_locations(w, h, seed)
            groups.setdefault((h, w), []).append((path, pixels[xy].copy()))
            if index % 500 == 0:
                print(f"  {index}/{len(real_paths)} indexed", flush=True)
        for size, entries in groups.items():
            paths = [p for p, _ in entries]
            vectors = np.stack([v for _, v in entries], axis=0)
            self.by_size[size] = paths, vectors, _sample_locations(size[1], size[0], seed)

    def match(self, composite_pixels: np.ndarray, composite_boxes: list[Box],
              *, min_exact: float = 0.60) -> Recipient:
        h, w = composite_pixels.shape[:2]
        if (h, w) not in self.by_size:
            raise ValueError(f"No real recipients have size {w}x{h}")
        paths, vectors, coords = self.by_size[(h, w)]
        probe = composite_pixels[coords]
        scores = np.all(vectors == probe[None, ...], axis=2).mean(axis=1)
        # The unchanged annotation prefix guards against near-identical chips.
        order = np.argsort(-scores, kind="stable")[: min(16, len(paths))]
        candidates: list[Recipient] = []
        for i in order:
            if scores[i] < 0.35:
                break
            path = paths[i]
            annotation = self.annotation_dir / (path.stem + ".txt")
            boxes = read_boxes(annotation, DOTA_CLASSES, (w, h), "hbb8")
            if not _boxes_match_prefix(composite_boxes, boxes):
                continue
            image = _rgb(path)
            exact = float(np.all(image == composite_pixels, axis=2).mean())
            if exact >= min_exact:
                candidates.append(Recipient(path, annotation, exact, image, boxes))
        if not candidates:
            best = float(scores[order[0]]) if len(order) else 0
            raise ValueError(f"No verified recipient: best sampled exact match={best:.3f}. "
                             "Need original train/ chips and unchanged composite PNGs.")
        candidates.sort(key=lambda c: c.score, reverse=True)
        if len(candidates) >= 2 and candidates[0].score - candidates[1].score < 0.02:
            raise ValueError(f"Ambiguous recipient between {candidates[0].path} "
                             f"and {candidates[1].path}; refusing to modify this composite.")
        return candidates[0]


def _rect(box: Box, margin: int, width: int, height: int) -> tuple[int, int, int, int]:
    return (max(0, math.floor(box.x0) - margin),
            max(0, math.floor(box.y0) - margin),
            min(width, math.ceil(box.x1) + 1 + margin),
            min(height, math.ceil(box.y1) + 1 + margin))


def _color_offset(source: np.ndarray, original: np.ndarray, box: Box,
                  cap: float) -> np.ndarray:
    """Estimate donor-background color offset just outside the inserted HBB.

    Matching is conservative: small shifts only, no alteration of object shape.
    """
    h, w = source.shape[:2]
    left, top, right, bottom = _rect(box, 7, w, h)
    yy, xx = np.ogrid[top:bottom, left:right]
    dx = np.maximum(np.maximum(box.x0 - xx, xx - box.x1), 0)
    dy = np.maximum(np.maximum(box.y0 - yy, yy - box.y1), 0)
    exterior = ((xx < box.x0) | (xx > box.x1) | (yy < box.y0) | (yy > box.y1))
    ring = exterior & (np.maximum(dx, dy) <= 7)
    diff = source[top:bottom, left:right].astype(np.int16) - original[top:bottom, left:right].astype(np.int16)
    changed = ring & (np.max(np.abs(diff), axis=2) >= 5)
    if changed.sum() < 16:
        return np.zeros(3, dtype=np.float32)
    return np.clip(np.median(diff[changed], axis=0), -cap, cap).astype(np.float32)


def _poisson_patch(destination: np.ndarray, corrected_source: np.ndarray, box: Box,
                   *, mask_alpha: np.ndarray, l: int, t: int, r: int, b: int) -> np.ndarray:
    """Poisson clone using a padded local ROI; only the bbox interior is eligible.

    The donor buffer is not part of the mask. OpenCV returns RGB via BGR
    conversion. The caller mixes this gradient-domain solution with the
    direct feathered paste to prevent small satellite objects washing out.
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Poisson blending requires OpenCV: python -m pip install opencv-python-headless") from exc
    height, width = destination.shape[:2]
    pad = 8
    x0, y0 = max(0, l - pad), max(0, t - pad)
    x1, y1 = min(width, r + pad), min(height, b + pad)
    background = np.ascontiguousarray(destination[y0:y1, x0:x1])
    donor = background.copy()
    donor[t-y0:b-y0, l-x0:r-x0] = corrected_source
    mask = np.zeros(background.shape[:2], dtype=np.uint8)
    inner = (mask_alpha > 0.0).astype(np.uint8) * 255
    # OpenCV's Poisson solver needs a zero-mask border for an unambiguous ROI.
    inner[[0, -1], :] = 0
    inner[:, [0, -1]] = 0
    mask[t-y0:b-y0, l-x0:r-x0] = inner
    if cv2.countNonZero(mask) < 16:
        raise ValueError("Insufficient Poisson mask support")
    center = (background.shape[1] // 2, background.shape[0] // 2)
    result = cv2.seamlessClone(
        cv2.cvtColor(donor, cv2.COLOR_RGB2BGR),
        cv2.cvtColor(background, cv2.COLOR_RGB2BGR),
        mask, center, cv2.NORMAL_CLONE,
    )
    patch = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)[t-y0:b-y0, l-x0:r-x0]
    return patch.astype(np.float32)


def _apply_tight_paste(destination: np.ndarray, source: np.ndarray, original: np.ndarray,
                       box: Box, *, feather: float, color_cap: float,
                       min_refine_side: float, poisson_strength: float = 0.5,
                       poisson_min_side: float = 24.0) -> dict:
    h, w = destination.shape[:2]
    short = min(box.x1 - box.x0, box.y1 - box.y0)
    if short < min_refine_side:
        # Do not blur away tiny-object details. Keep the old donor transition.
        old_margin = max(3, math.ceil(0.2 * max(box.x1 - box.x0, box.y1 - box.y0)))
        l, t, r, b = _rect(box, old_margin, w, h)
        destination[t:b, l:r] = source[t:b, l:r]
        return {"mode": "preserved_tiny", "shift_rgb": [0.0, 0.0, 0.0]}

    # Repaste only the original labelled HBB, NOT the former 20% donor buffer.
    l, t, r, b = _rect(box, 0, w, h)
    yy, xx = np.ogrid[t:b, l:r]
    signed_distance = np.minimum.reduce(np.broadcast_arrays(
        xx - box.x0, box.x1 - xx, yy - box.y0, box.y1 - yy
    ))
    inside = (xx >= box.x0) & (xx <= box.x1) & (yy >= box.y0) & (yy <= box.y1)
    width_px = min(feather, max(0.75, short / 6.0))
    alpha = (np.clip((signed_distance + 0.5) / width_px, 0, 1) * inside).astype(np.float32)
    shift = _color_offset(source, original, box, color_cap)
    crop = np.clip(source[t:b, l:r].astype(np.float32) - shift.reshape(1, 1, 3), 0, 255)
    background = destination[t:b, l:r].astype(np.float32)
    # Previous conservative method: background-matched tight crop + alpha feather.
    base = crop * alpha[..., None] + background * (1 - alpha[..., None])
    mode = "tight_hbb_blended"
    if poisson_strength > 0 and short >= poisson_min_side:
        poisson = _poisson_patch(
            destination, np.clip(np.rint(crop), 0, 255).astype(np.uint8), box,
            mask_alpha=alpha, l=l, t=t, r=r, b=b,
        )
        # Preserve at least half of the original object signal: a full
        # Poisson solution can flatten nearly uniform small satellite objects.
        base = base * (1 - poisson_strength) + poisson * poisson_strength
        mode = "tight_hbb_poisson_blended"
    destination[t:b, l:r] = np.clip(np.rint(base), 0, 255).astype(np.uint8)
    return {"mode": mode, "shift_rgb": [round(float(v), 2) for v in shift]}


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def refine_existing(args: argparse.Namespace) -> None:
    cp_root = Path(args.cp_root).expanduser().resolve()
    real_root = Path(args.real_root).expanduser().resolve()
    if not cp_root.is_dir() or not real_root.is_dir():
        raise ValueError("cp-root and real-root must exist")
    image_dir = cp_root / "images"
    annotation_dir = cp_root / "annotations"
    real_image_dir = real_root / "train" / "images"
    real_annotation_dir = real_root / "train" / "annotations"
    out_dir = cp_root / args.out_name
    if args.out_name in ("", ".", "..", "images", "annotations") or Path(args.out_name).name != args.out_name:
        raise ValueError("out-name must be a single new directory name, not images/annotations")
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_dir}")
    if not (annotation_dir.is_dir() and real_annotation_dir.is_dir()):
        raise FileNotFoundError("Both Copy-Paste and original train annotations/ are required")
    if (args.feather <= 0 or args.max_color_shift < 0 or args.min_refine_side < 1
            or not 0 <= args.poisson_strength <= 0.5
            or args.poisson_min_side < args.min_refine_side):
        raise ValueError("Invalid feather, color shift, minimum side, or Poisson settings")
    if args.poisson_strength > 0:
        try:
            import cv2  # noqa: F401 — checked once before processing
        except ImportError as exc:
            raise RuntimeError(
                "Poisson blending requires OpenCV: python -m pip install opencv-python-headless"
            ) from exc
    cp_images = _images(image_dir, png_only=True)
    index = RecipientIndex(real_image_dir, real_annotation_dir, args.seed)
    caption_path = cp_root / "captions.csv"
    captions_before = _sha256(caption_path)
    folder = Path(tempfile.mkdtemp(prefix="._imagev2_build_", dir=cp_root))
    report: list[dict] = []
    total_refined = total_tiny = total_poisson = 0
    try:
        for i, path in enumerate(cp_images, 1):
            source = _rgb(path)
            h, w = source.shape[:2]
            annotation = annotation_dir / (path.stem + ".txt")
            if not annotation.is_file():
                raise FileNotFoundError(f"Missing Copy-Paste annotation: {annotation}")
            boxes = read_boxes(annotation, DOTA_CLASSES, (w, h), "hbb8")
            recipient = index.match(source, boxes)
            pastes = boxes[len(recipient.boxes):]
            if not pastes:
                raise ValueError(f"No new pasted boxes in {path.name}")
            for j, box in enumerate(pastes):
                for prior in [*recipient.boxes, *pastes[:j]]:
                    if _intersection(box, prior) > 0:
                        raise ValueError(f"Pasted bbox overlaps existing bbox in {path.name}")
            destination = recipient.pixels.copy()
            effects = []
            for box in sorted(pastes, key=lambda b: min(b.x1 - b.x0, b.y1 - b.y0) >= args.min_refine_side):
                # Preserve tiny supports first; tight replays then cannot be overwritten.
                effect = _apply_tight_paste(destination, source, recipient.pixels, box,
                                            feather=args.feather, color_cap=args.max_color_shift,
                                            min_refine_side=args.min_refine_side,
                                            poisson_strength=args.poisson_strength,
                                            poisson_min_side=args.poisson_min_side)
                effects.append({"box": list(box.xyxy), "class": box.label, **effect})
                if effect["mode"] == "preserved_tiny":
                    total_tiny += 1
                else:
                    total_refined += 1
                    if effect["mode"] == "tight_hbb_poisson_blended":
                        total_poisson += 1
            Image.fromarray(destination, "RGB").save(folder / path.name)
            report.append({"image": path.name, "recipient": recipient.path.name,
                           "original_exact_fraction": round(recipient.score, 5),
                           "pasted_objects": len(pastes), "effects": effects})
            if i == 1 or i % 25 == 0 or i == len(cp_images):
                print(f"Refined {i}/{len(cp_images)} images | objects={total_refined}, "
                      f"tiny-preserved={total_tiny}", flush=True)
        if _sha256(caption_path) != captions_before:
            raise RuntimeError("Caption file changed during refinement; refusing to publish imagev2")
        summary = {
            "source_dir": str(image_dir), "output_dir": str(out_dir),
            "recipient_dir": str(real_image_dir),
            "seed": args.seed, "seed_purpose": "deterministic recipient identification only; no donor or placement redraw",
            "original_image_count": len(cp_images), "images_written": len(report),
            "objects_tight_blended": total_refined, "objects_poisson_blended": total_poisson,
            "objects_preserved_tiny": total_tiny,
            "captions_sha256_unchanged": captions_before,
            "annotation_policy": "never written; all original bboxes, classes and captions retained",
            "feather": args.feather, "max_color_shift": args.max_color_shift,
            "min_refine_side": args.min_refine_side,
            "poisson_strength": args.poisson_strength,
            "poisson_min_side": args.poisson_min_side,
            "images": report,
        }
        (folder / "_refinement_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if out_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {out_dir}")
        os.rename(folder, out_dir)
        print(f"Finished: {len(report)} images -> {out_dir}")
        print(f"Objects blended={total_refined} | Poisson blended={total_poisson} "
              f"| tiny objects preserved={total_tiny}")
        print("Existing images/, annotations/, and captions.csv were not changed.")
    finally:
        if folder.exists():
            shutil.rmtree(folder)
