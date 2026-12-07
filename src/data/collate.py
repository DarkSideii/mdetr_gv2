# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Pad image batches and retain their masks, targets, and captions. Move the resulting nested
tensors together.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class NestedTensor:
    tensors: torch.Tensor
    mask: torch.Tensor

    def to(self, device: torch.device | str) -> "NestedTensor":
        return NestedTensor(self.tensors.to(device), self.mask.to(device))


def nested_tensor_from_list(images: list[torch.Tensor]) -> NestedTensor:
    if not images:
        raise ValueError("Cannot collate an empty batch.")
    max_channels = max(image.shape[0] for image in images)
    max_height = max(image.shape[1] for image in images)
    max_width = max(image.shape[2] for image in images)

    batch = images[0].new_zeros((len(images), max_channels, max_height, max_width))
    mask = torch.ones((len(images), max_height, max_width), dtype=torch.bool)
    for image, padded, padded_mask in zip(images, batch, mask):
        channels, height, width = image.shape
        padded[:channels, :height, :width].copy_(image)
        padded_mask[:height, :width] = False
    return NestedTensor(batch, mask)


def collate_grounding_batch(
    batch: list[tuple[torch.Tensor, dict[str, Any]]],
) -> tuple[NestedTensor, list[dict[str, Any]], list[str]]:
    images, targets = zip(*batch)
    target_list = list(targets)
    captions = [target["caption"] for target in target_list]
    return nested_tensor_from_list(list(images)), target_list, captions
