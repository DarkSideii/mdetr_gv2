# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.ops import official_ms_deform_attn


def deformable_value_reference(value, spatial_shapes, locations, weights):
    """Independent bilinear aggregation, one batch and head at a time."""
    batches, _, heads, channels = value.shape
    outputs = []
    for batch in range(batches):
        head_outputs = []
        for head in range(heads):
            result = value.new_zeros(locations.shape[1], channels)
            start = 0
            for level, (height, width) in enumerate(spatial_shapes.tolist()):
                stop = start + height * width
                image = value[batch, start:stop, head].T.reshape(1, channels, height, width)
                grid = locations[batch, :, head, level].unsqueeze(0) * 2 - 1
                sampled = F.grid_sample(image, grid, align_corners=False)[0].permute(1, 2, 0)
                result = result + (sampled * weights[batch, :, head, level, :, None]).sum(1)
                start = stop
            head_outputs.append(result)
        outputs.append(torch.cat(head_outputs, dim=-1))
    return torch.stack(outputs)


class CPUReferenceDeformableAttention(nn.Module):
    """Test-only MMCV interface using independent PyTorch bilinear aggregation.

    This lets CPU tests exercise the production wrapper and transformer without
    installing a compiled extension. It is not evidence that an MMCV kernel ran;
    the separately named CUDA integration tests use the real, unpatched operator.
    Parameter names match MMCV so those tests can compare identical weights.
    """

    def __init__(self, *, embed_dims, num_heads, num_levels, num_points,
                 im2col_step=64, dropout=0.0, batch_first=True):
        super().__init__()
        assert batch_first and embed_dims % num_heads == 0
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.im2col_step = im2col_step
        self.batch_first = batch_first
        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)
        angles = torch.arange(num_heads, dtype=torch.float32) * (2 * math.pi / num_heads)
        directions = torch.stack((angles.cos(), angles.sin()), -1)
        directions /= directions.abs().amax(-1, keepdim=True)
        grid = directions[:, None, None].repeat(1, num_levels, num_points, 1)
        grid *= torch.arange(1, num_points + 1)[None, None, :, None]
        with torch.no_grad():
            self.sampling_offsets.weight.zero_()
            self.sampling_offsets.bias.copy_(grid.flatten())
            self.attention_weights.weight.zero_()
            self.attention_weights.bias.zero_()
            nn.init.xavier_uniform_(self.value_proj.weight)
            self.value_proj.bias.zero_()
            nn.init.xavier_uniform_(self.output_proj.weight)
            self.output_proj.bias.zero_()

    def forward(self, *, query, key, value, identity, query_pos,
                key_padding_mask, reference_points, spatial_shapes, level_start_index):
        assert key is None and query_pos is None
        expected_starts = torch.cat((spatial_shapes.new_zeros(1), spatial_shapes.prod(1).cumsum(0)[:-1]))
        torch.testing.assert_close(level_start_index, expected_starts)
        batch, queries, _ = query.shape
        projected = self.value_proj(value)
        if key_padding_mask is not None:
            projected = projected.masked_fill(key_padding_mask[..., None], 0.0)
        projected = projected.view(batch, -1, self.num_heads, self.embed_dims // self.num_heads)
        offsets = self.sampling_offsets(query).view(
            batch, queries, self.num_heads, self.num_levels, self.num_points, 2,
        )
        weights = self.attention_weights(query).view(
            batch, queries, self.num_heads, self.num_levels * self.num_points,
        ).softmax(-1).view(batch, queries, self.num_heads, self.num_levels, self.num_points)
        center = reference_points[:, :, None, :, None, :2]
        if reference_points.shape[-1] == 2:
            normalizer = spatial_shapes[:, [1, 0]]
            locations = center + offsets / normalizer[None, None, None, :, None]
        elif reference_points.shape[-1] == 4:
            locations = center + offsets / self.num_points * reference_points[:, :, None, :, None, 2:] * 0.5
        else:
            raise ValueError("Reference points must have two or four coordinates.")
        self.last_sampling_locations = locations
        self.last_attention_weights = weights
        aggregated = deformable_value_reference(projected, spatial_shapes, locations, weights)
        return self.dropout(self.output_proj(aggregated)) + identity


@pytest.fixture
def cpu_deformable(monkeypatch):
    """Use a test-only CPU operator; production attention wrapper stays intact."""
    monkeypatch.setattr(official_ms_deform_attn, "require_mmcv_operator",
                        lambda: CPUReferenceDeformableAttention)
    return CPUReferenceDeformableAttention
