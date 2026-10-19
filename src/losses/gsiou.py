"""Compute pairwise and aligned scale-adaptive IoU losses. Use absolute pixel-space box sizes for
the scale term.
"""
from __future__ import annotations

import math

import torch

from .box_ops import box_area, generalized_box_iou


def pairwise_gsiou(
    boxes1_xyxy: torch.Tensor,
    boxes2_xyxy: torch.Tensor,
    *,
    gamma: float = -3.0,
    kappa: float = 16.0,
) -> torch.Tensor:
    """
    Generalized Scale-Adaptive IoU.

    Inputs must be absolute pixel-space xyxy boxes. The exponent therefore keeps
    the 704-pixel scale assumed by the project configuration.
    """
    if kappa <= 0:
        raise ValueError("kappa must be positive.")
    giou = generalized_box_iou(boxes1_xyxy, boxes2_xyxy)
    area1 = box_area(boxes1_xyxy)[:, None]
    area2 = box_area(boxes2_xyxy)[None, :]
    scale = torch.sqrt((area1 + area2).clamp_min(0.0))
    exponent = 1.0 - gamma * torch.exp(-scale / (math.sqrt(2.0) * kappa))
    magnitude = giou.abs().clamp_min(1e-12).pow(exponent)
    return torch.where(giou == 0, torch.zeros_like(giou), giou.sign() * magnitude)


def aligned_gsiou_loss(
    boxes1_xyxy: torch.Tensor,
    boxes2_xyxy: torch.Tensor,
    *,
    gamma: float = -3.0,
    kappa: float = 16.0,
) -> torch.Tensor:
    if boxes1_xyxy.shape != boxes2_xyxy.shape:
        raise ValueError("Aligned GSIoU inputs must have the same shape.")
    if boxes1_xyxy.numel() == 0:
        return boxes1_xyxy.sum() * 0.0
    scores = pairwise_gsiou(boxes1_xyxy, boxes2_xyxy, gamma=gamma, kappa=kappa)
    return 1.0 - scores.diagonal()
