from __future__ import annotations

"""Key-aware multi-scale deformable attention with 2D RoPE on Q and sampled K.

Design basis:
- Sampling offsets, reference-point geometry, radial offset initialization, and
  value aggregation follow OpenMMLab MMCV's Apache-2.0
  MultiScaleDeformableAttention implementation.
- Key-aware sampled Q/K weighting follows the published Lite-DETR KDA idea.
- Axial 2D rotary frequencies follow the published RoPE-ViT formulation.

The custom part samples projected keys and computes RoPE-aware QK logits. The
actual weighted value aggregation still uses MMCV's official deformable
attention function, including its compiled CUDA implementation when available.
"""

import math
import warnings

import torch
import torch.nn.functional as F
from torch import nn


def require_mmcv_primitives():
    try:
        from mmcv.ops.multi_scale_deform_attn import (
            MultiScaleDeformableAttnFunction,
            multi_scale_deformable_attn_pytorch,
        )
    except (ImportError, ModuleNotFoundError) as exc:
        raise ImportError(
            "Reference RoPE requires the full official MMCV deformable-attention "
            "extension. Install a PyTorch/CUDA-compatible build with:\n"
            "  python -m pip install -U openmim\n"
            "  mim install 'mmcv>=2.1,<3'"
        ) from exc
    return MultiScaleDeformableAttnFunction, multi_scale_deformable_attn_pytorch


class AxialRoPE2D(nn.Module):
    """RoPE-ViT-style axial 2D rotary transform for arbitrary coordinates."""

    def __init__(
        self,
        head_dim: int,
        *,
        theta: float = 100.0,
        coordinate_scale: float = 88.0,
    ) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError("Each attention head must be divisible by 4 for axial 2D RoPE.")
        if theta <= 1.0:
            raise ValueError("RoPE theta must be greater than 1.")
        if coordinate_scale <= 0:
            raise ValueError("RoPE coordinate_scale must be positive.")

        # RoPE-ViT axial construction: one quarter of the real channels per axis
        # becomes one quarter complex frequencies; x and y are concatenated.
        inv_freq = 1.0 / (
            theta
            ** (
                torch.arange(0, head_dim, 4, dtype=torch.float32)[: head_dim // 4]
                / head_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.head_dim = int(head_dim)
        self.coordinate_scale = float(coordinate_scale)

    def forward(self, x: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Rotate the final feature dimension using x/y coordinates.

        ``x`` ends in ``head_dim`` and ``coordinates`` ends in 2. All leading
        dimensions may broadcast, which supports query and sampled-key tensors.
        """
        if x.shape[-1] != self.head_dim:
            raise ValueError(
                f"Expected final dimension {self.head_dim}, got {x.shape[-1]}."
            )
        if coordinates.shape[-1] != 2:
            raise ValueError("2D RoPE coordinates must end in (x, y).")

        original_dtype = x.dtype
        values = x.float().reshape(*x.shape[:-1], -1, 2)
        complex_values = torch.view_as_complex(values.contiguous())

        scaled = coordinates.float() * self.coordinate_scale
        phase_x = scaled[..., 0:1] * self.inv_freq
        phase_y = scaled[..., 1:2] * self.inv_freq
        phase = torch.cat((phase_x, phase_y), dim=-1)
        rotation = torch.polar(torch.ones_like(phase), phase)

        rotated = torch.view_as_real(complex_values * rotation).flatten(-2)
        return rotated.to(dtype=original_dtype)


def _sample_multiscale_projected_features(
    projected: torch.Tensor,
    spatial_shapes: torch.Tensor,
    sampling_locations: torch.Tensor,
) -> torch.Tensor:
    """Sample projected K features at deformable locations.

    Args:
        projected: [B, S, H, D]
        spatial_shapes: [L, 2] in (height, width)
        sampling_locations: [B, Q, H, L, P, 2] normalized x/y

    Returns:
        [B, Q, H, L, P, D]
    """
    if projected.ndim != 4:
        raise ValueError("projected features must be [B,S,H,D].")
    batch, _, num_heads, head_dim = projected.shape
    if sampling_locations.shape[0] != batch or sampling_locations.shape[2] != num_heads:
        raise ValueError("Sampling locations do not match projected features.")

    sizes = [int(height.item() * width.item()) for height, width in spatial_shapes]
    if sum(sizes) != projected.shape[1]:
        raise ValueError("spatial_shapes do not sum to the projected sequence length.")

    level_values = projected.split(sizes, dim=1)
    sampled_levels: list[torch.Tensor] = []
    for level, (height_tensor, width_tensor) in enumerate(spatial_shapes):
        height = int(height_tensor.item())
        width = int(width_tensor.item())
        value = level_values[level].permute(0, 2, 3, 1).reshape(
            batch * num_heads,
            head_dim,
            height,
            width,
        )
        grid = (2.0 * sampling_locations[:, :, :, level] - 1.0).transpose(1, 2)
        grid = grid.reshape(batch * num_heads, grid.shape[2], grid.shape[3], 2)

        # grid_sample is more numerically reliable in fp32 for the extra K path.
        sample_dtype = value.dtype
        if value.dtype in {torch.float16, torch.bfloat16}:
            sampled = F.grid_sample(
                value.float(),
                grid.float(),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).to(sample_dtype)
        else:
            sampled = F.grid_sample(
                value,
                grid.to(value.dtype),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )

        # B*H,D,Q,P -> B,Q,H,P,D
        sampled = sampled.reshape(
            batch,
            num_heads,
            head_dim,
            sampling_locations.shape[1],
            sampling_locations.shape[4],
        ).permute(0, 3, 1, 4, 2)
        sampled_levels.append(sampled)

    return torch.stack(sampled_levels, dim=3)


class RoPEKeyAwareMultiScaleDeformableAttention(nn.Module):
    """Multi-scale deformable attention with RoPE-aware sampled Q/K weights.

    Offsets are predicted exactly as in Deformable DETR/MMCV. Projected keys are
    sampled at those locations, both Q and sampled K are rotated by their actual
    2D coordinates, and their scaled dot products determine the attention
    weights. A learned query-only deformable bias is retained to preserve the
    useful geometric prior of the official operator. MMCV performs the weighted
    value aggregation.
    """

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        num_levels: int,
        num_points: int,
        dropout: float,
        rope_theta: float = 100.0,
        rope_scale: float = 88.0,
        im2col_step: int = 64,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")
        head_dim = d_model // num_heads
        if head_dim % 4 != 0:
            raise ValueError("Per-head dimension must be divisible by 4 for 2D RoPE.")
        if num_levels < 1 or num_points < 1:
            raise ValueError("num_levels and num_points must be positive.")
        if head_dim & (head_dim - 1):
            warnings.warn(
                "A power-of-two head dimension is faster in MMCV deformable CUDA kernels.",
                stacklevel=2,
            )

        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_levels = int(num_levels)
        self.num_points = int(num_points)
        self.head_dim = int(head_dim)
        self.im2col_step = int(im2col_step)

        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.output_projection = nn.Linear(d_model, d_model)
        self.sampling_offsets = nn.Linear(
            d_model,
            num_heads * num_levels * num_points * 2,
        )
        # This is added as a learned geometric prior to the RoPE QK logits.
        # The name is retained so optimizer grouping treats it like MMCV's
        # attention-weight projection.
        self.attention_weights = nn.Linear(
            d_model,
            num_heads * num_levels * num_points,
        )
        self.rope = AxialRoPE2D(
            head_dim,
            theta=rope_theta,
            coordinate_scale=rope_scale,
        )
        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.query_projection.weight)
        nn.init.zeros_(self.query_projection.bias)
        nn.init.xavier_uniform_(self.key_projection.weight)
        nn.init.zeros_(self.key_projection.bias)
        nn.init.xavier_uniform_(self.value_projection.weight)
        nn.init.zeros_(self.value_projection.bias)
        nn.init.xavier_uniform_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

        nn.init.zeros_(self.sampling_offsets.weight)
        angles = torch.arange(self.num_heads, dtype=torch.float32) * (
            2.0 * math.pi / self.num_heads
        )
        directions = torch.stack((angles.cos(), angles.sin()), dim=-1)
        directions = directions / directions.abs().amax(dim=-1, keepdim=True)
        directions = directions.view(self.num_heads, 1, 1, 2).repeat(
            1,
            self.num_levels,
            self.num_points,
            1,
        )
        for point_index in range(self.num_points):
            directions[:, :, point_index] *= point_index + 1
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(directions.reshape(-1))

        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)

    def _sampling_locations(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, num_queries, _ = query.shape
        offsets = self.sampling_offsets(query).view(
            batch,
            num_queries,
            self.num_heads,
            self.num_levels,
            self.num_points,
            2,
        )

        if reference_points.shape[-1] == 2:
            normalizer = torch.stack(
                (spatial_shapes[:, 1], spatial_shapes[:, 0]),
                dim=-1,
            ).to(dtype=query.dtype)
            locations = (
                reference_points[:, :, None, :, None, :]
                + offsets / normalizer[None, None, None, :, None, :]
            )
        elif reference_points.shape[-1] == 4:
            locations = (
                reference_points[:, :, None, :, None, :2]
                + offsets
                / self.num_points
                * reference_points[:, :, None, :, None, 2:]
                * 0.5
            )
        else:
            raise ValueError("reference_points must contain xy or cxcywh values.")
        return offsets, locations

    @staticmethod
    def _physical_coordinates(
        coordinates: torch.Tensor,
        valid_ratios: torch.Tensor | None,
    ) -> torch.Tensor:
        if valid_ratios is None:
            return coordinates
        ratios = valid_ratios.clamp_min(1e-6)
        if coordinates.ndim == 4:  # B,Q,L,2
            return coordinates / ratios[:, None, :, :]
        if coordinates.ndim == 6:  # B,Q,H,L,P,2
            return coordinates / ratios[:, None, None, :, None, :]
        raise ValueError("Unsupported coordinate tensor rank.")

    def forward(
        self,
        *,
        query: torch.Tensor,
        value: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        valid_ratios: torch.Tensor | None = None,
        key: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if query.ndim != 3 or value.ndim != 3:
            raise ValueError("query and value must be [batch, length, channels].")
        if query.shape[-1] != self.d_model or value.shape[-1] != self.d_model:
            raise ValueError("query/value channel dimension does not match d_model.")
        if spatial_shapes.shape != (self.num_levels, 2):
            raise ValueError("spatial_shapes must match the configured feature levels.")
        if reference_points.shape[:2] != query.shape[:2]:
            raise ValueError("reference_points must align with the query batch and length.")
        if reference_points.shape[2] != self.num_levels:
            raise ValueError("reference_points must contain one entry per feature level.")
        if key is None:
            key = value
        if key.shape != value.shape:
            raise ValueError("key and value must have identical [B,S,C] shapes.")

        batch, num_queries, _ = query.shape
        num_values = value.shape[1]
        if int(spatial_shapes.prod(dim=1).sum().item()) != num_values:
            raise ValueError("spatial_shapes do not sum to the value length.")

        query_heads = self.query_projection(query).view(
            batch,
            num_queries,
            self.num_heads,
            self.head_dim,
        )
        key_projected = self.key_projection(key)
        value_projected = self.value_projection(value)
        if key_padding_mask is not None:
            if key_padding_mask.shape != value.shape[:2]:
                raise ValueError("key_padding_mask must be [batch, value_length].")
            key_projected = key_projected.masked_fill(key_padding_mask[..., None], 0.0)
            value_projected = value_projected.masked_fill(key_padding_mask[..., None], 0.0)

        key_heads = key_projected.view(
            batch,
            num_values,
            self.num_heads,
            self.head_dim,
        )
        value_heads = value_projected.view(
            batch,
            num_values,
            self.num_heads,
            self.head_dim,
        )

        _, sampling_locations = self._sampling_locations(
            query,
            reference_points,
            spatial_shapes,
        )
        sampled_keys = _sample_multiscale_projected_features(
            key_heads,
            spatial_shapes,
            sampling_locations,
        )

        query_coordinates = self._physical_coordinates(
            reference_points[..., :2],
            valid_ratios,
        )
        sampled_coordinates = self._physical_coordinates(
            sampling_locations,
            valid_ratios,
        )
        expanded_queries = query_heads[:, :, :, None, None, :]
        rotated_queries = self.rope(
            expanded_queries,
            query_coordinates[:, :, None, :, None, :],
        )
        rotated_keys = self.rope(sampled_keys, sampled_coordinates)

        qk_logits = (
            rotated_queries.float() * rotated_keys.float()
        ).sum(dim=-1) / math.sqrt(self.head_dim)
        geometric_bias = self.attention_weights(query).view(
            batch,
            num_queries,
            self.num_heads,
            self.num_levels,
            self.num_points,
        )
        attention = (qk_logits + geometric_bias.float()).flatten(-2).softmax(dim=-1)
        attention = attention.view(
            batch,
            num_queries,
            self.num_heads,
            self.num_levels,
            self.num_points,
        ).to(dtype=value_heads.dtype)

        deform_function, deform_pytorch = require_mmcv_primitives()
        if value_heads.is_cuda:
            output = deform_function.apply(
                value_heads,
                spatial_shapes,
                level_start_index,
                sampling_locations,
                attention,
                self.im2col_step,
            )
        else:
            output = deform_pytorch(
                value_heads,
                spatial_shapes,
                sampling_locations,
                attention,
            )
        return self.dropout(self.output_projection(output))
