# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Flatten P3-P5 features and masks into encoder memory. Retain level shapes, reference
coordinates, and valid-image ratios.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class FlattenedMultiScale:
    memory: torch.Tensor
    padding_mask: torch.Tensor
    spatial_shapes: torch.Tensor
    level_start_index: torch.Tensor
    base_coordinates: torch.Tensor
    reference_points: torch.Tensor
    valid_ratios: torch.Tensor


def _valid_ratio(mask: torch.Tensor) -> torch.Tensor:
    batch, height, width = mask.shape
    valid_height = (~mask[:, :, 0]).sum(dim=1)
    valid_width = (~mask[:, 0, :]).sum(dim=1)
    return torch.stack((valid_width.float() / width, valid_height.float() / height), dim=-1)


def unflatten_multiscale(
    memory: torch.Tensor, features: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Restore the original pyramid shapes without copying spatial metadata to CPU."""
    shapes = [feature.shape[-2:] for feature in features]
    chunks = memory.split([height * width for height, width in shapes], dim=1)
    return [chunk.transpose(1, 2).reshape(memory.shape[0], memory.shape[-1], height, width)
            for chunk, (height, width) in zip(chunks, shapes)]


def flatten_multiscale(
    features: list[torch.Tensor],
    image_padding_mask: torch.Tensor,
) -> FlattenedMultiScale:
    if len(features) != 3:
        raise ValueError("Expected exactly three feature levels: P3, P4 and P5.")

    flattened: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    base_coordinates: list[torch.Tensor] = []
    shapes: list[tuple[int, int]] = []
    ratios: list[torch.Tensor] = []

    batch = features[0].shape[0]
    device = features[0].device
    dtype = features[0].dtype

    for feature in features:
        _, _, height, width = feature.shape
        shapes.append((height, width))
        flattened.append(feature.flatten(2).transpose(1, 2))

        mask = F.interpolate(
            image_padding_mask[:, None].float(),
            size=(height, width),
            mode="nearest",
        )[:, 0].bool()
        masks.append(mask.flatten(1))
        ratios.append(_valid_ratio(mask))

        y, x = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype) + 0.5,
            torch.arange(width, device=device, dtype=dtype) + 0.5,
            indexing="ij",
        )
        coords = torch.stack((x / width, y / height), dim=-1).reshape(1, height * width, 2)
        base_coordinates.append(coords.expand(batch, -1, -1))

    memory = torch.cat(flattened, dim=1)
    padding_mask = torch.cat(masks, dim=1)
    coords = torch.cat(base_coordinates, dim=1)
    spatial_shapes = torch.as_tensor(shapes, dtype=torch.long, device=device)
    level_sizes = spatial_shapes.prod(dim=1)
    level_start_index = torch.cat(
        (level_sizes.new_zeros((1,)), level_sizes.cumsum(dim=0)[:-1])
    )
    valid_ratios = torch.stack(ratios, dim=1)

    reference_points = coords[:, :, None, :] * valid_ratios[:, None, :, :]
    return FlattenedMultiScale(
        memory=memory,
        padding_mask=padding_mask,
        spatial_shapes=spatial_shapes,
        level_start_index=level_start_index,
        base_coordinates=coords,
        reference_points=reference_points,
        valid_ratios=valid_ratios,
    )
