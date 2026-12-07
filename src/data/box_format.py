# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Parse validated horizontal-box annotations and convert box coordinates. Normalize labels against
the active ontology.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import torch

from .label_normalization import validate_label


def xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x0, y0, x1, y1 = boxes.unbind(-1)
    return torch.stack(((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0), dim=-1)


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), dim=-1)


def parse_hbb_annotation(
    path: str | Path,
    *,
    allowed_classes: Iterable[str],
    image_size: tuple[int, int],
    hbb_tolerance: float = 1e-3,
) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    """
    Parse DOTA-style quadrilateral lines and require exact horizontal rectangles.

    Format:
        x1 y1 x2 y2 x3 y3 x4 y4 class [difficulty]
    """
    annotation_path = Path(path)
    boxes: list[list[float]] = []
    labels: list[str] = []
    difficulties: list[int] = []
    width, height = image_size

    for line_number, raw_line in enumerate(
        annotation_path.read_text(encoding="utf-8", errors="strict").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.casefold().startswith(("imagesource", "gsd")):
            continue

        parts = line.replace(",", " ").split()
        if len(parts) < 9:
            raise ValueError(f"{annotation_path}:{line_number}: expected at least 9 fields.")

        try:
            coords = [float(value) for value in parts[:8]]
        except ValueError as exc:
            raise ValueError(
                f"{annotation_path}:{line_number}: non-numeric coordinates."
            ) from exc

        if not all(math.isfinite(value) for value in coords):
            raise ValueError(f"{annotation_path}:{line_number}: non-finite coordinates.")

        tail = parts[8:]
        difficulty = 0
        if len(tail) >= 2:
            try:
                maybe = float(tail[-1])
                if maybe.is_integer():
                    difficulty = int(maybe)
                    tail = tail[:-1]
            except ValueError:
                pass

        label = validate_label(" ".join(tail), allowed_classes)
        xs = coords[0::2]
        ys = coords[1::2]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)

        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"{annotation_path}:{line_number}: degenerate box.")

        expected = {
            (round(xmin, 6), round(ymin, 6)),
            (round(xmax, 6), round(ymin, 6)),
            (round(xmax, 6), round(ymax, 6)),
            (round(xmin, 6), round(ymax, 6)),
        }
        actual = {(round(xs[i], 6), round(ys[i], 6)) for i in range(4)}
        if expected != actual:
            max_error = max(
                min(abs(x - ex) + abs(y - ey) for ex, ey in expected) for x, y in actual
            )
            if max_error > hbb_tolerance:
                raise ValueError(
                    f"{annotation_path}:{line_number}: oriented/non-HBB geometry remains."
                )

        if xmin < -hbb_tolerance or ymin < -hbb_tolerance:
            raise ValueError(f"{annotation_path}:{line_number}: negative box coordinate.")
        if xmax > width - 1 + hbb_tolerance or ymax > height - 1 + hbb_tolerance:
            raise ValueError(f"{annotation_path}:{line_number}: box exceeds image bounds.")

        boxes.append(
            [
                max(0.0, min(float(width - 1), xmin)),
                max(0.0, min(float(height - 1), ymin)),
                max(0.0, min(float(width - 1), xmax)),
                max(0.0, min(float(height - 1), ymax)),
            ]
        )
        labels.append(label)
        difficulties.append(max(0, difficulty))

    if boxes:
        return (
            torch.tensor(boxes, dtype=torch.float32),
            labels,
            torch.tensor(difficulties, dtype=torch.int64),
        )
    return (
        torch.zeros((0, 4), dtype=torch.float32),
        [],
        torch.zeros((0,), dtype=torch.int64),
    )
