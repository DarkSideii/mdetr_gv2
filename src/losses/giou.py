# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Generalized intersection over union (GIoU).

The inputs are XYXY boxes with positive area. Coordinates may be in pixels
or normalized units, provided both inputs use the same coordinate system.
"""
from __future__ import annotations

import torch
from torchvision.ops import generalized_box_iou


def pairwise_giou(
    boxes1_xyxy: torch.Tensor,
    boxes2_xyxy: torch.Tensor,
) -> torch.Tensor:
    """Return the standard N-by-M GIoU matrix for Hungarian matching."""
    return generalized_box_iou(boxes1_xyxy, boxes2_xyxy)


def aligned_giou_loss(
    boxes1_xyxy: torch.Tensor,
    boxes2_xyxy: torch.Tensor,
) -> torch.Tensor:
    """Return the per-pair standard GIoU loss, 1 - GIoU, before reduction."""
    if boxes1_xyxy.shape != boxes2_xyxy.shape:
        raise ValueError("Aligned GIoU inputs must have the same shape.")
    return 1.0 - pairwise_giou(boxes1_xyxy, boxes2_xyxy).diagonal()
