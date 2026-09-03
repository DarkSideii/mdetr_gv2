from __future__ import annotations

import torch
from torch import nn

from .official_ms_deform_attn import OfficialMultiScaleDeformableAttention


class OfficialDeformableQuerySelfAttention(nn.Module):
    """
    Deformable self-attention for irregular dynamic queries.

    Dynamic query features are scattered onto sparse P3/P4/P5 grids at their
    current reference centers. The official MMCV multi-scale deformable operator
    then samples those sparse grids. Only the sparse-grid adapter is local; the
    deformable attention implementation itself is entirely MMCV.
    """

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        num_levels: int = 3,
        num_points: int = 4,
        dropout: float = 0.1,
        im2col_step: int = 64,
    ) -> None:
        super().__init__()
        self.attention = OfficialMultiScaleDeformableAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            dropout=dropout,
            im2col_step=im2col_step,
        )
        self.num_levels = num_levels

    @staticmethod
    def _scatter_level(
        queries: torch.Tensor,
        centers: torch.Tensor,
        query_mask: torch.Tensor,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, num_queries, channels = queries.shape
        x = (centers[..., 0] * width).floor().long().clamp(0, width - 1)
        y = (centers[..., 1] * height).floor().long().clamp(0, height - 1)
        indices = y * width + x

        values = queries.new_zeros((batch, height * width, channels))
        counts = queries.new_zeros((batch, height * width, 1))
        valid_values = queries * query_mask.unsqueeze(-1).to(queries.dtype)

        values.scatter_add_(
            1,
            indices.unsqueeze(-1).expand(-1, -1, channels),
            valid_values,
        )
        counts.scatter_add_(
            1,
            indices.unsqueeze(-1),
            query_mask.unsqueeze(-1).to(queries.dtype),
        )
        values = values / counts.clamp_min(1.0)
        empty_mask = counts.squeeze(-1) == 0
        return values, empty_mask

    def forward(
        self,
        *,
        query: torch.Tensor,
        positioned_query: torch.Tensor,
        reference_boxes: torch.Tensor,
        query_mask: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        valid_ratios: torch.Tensor,
    ) -> torch.Tensor:
        if spatial_shapes.shape[0] != self.num_levels:
            raise ValueError("Query self-attention received the wrong number of levels.")

        centers = reference_boxes[..., :2].clamp(0.0, 1.0)
        sparse_values: list[torch.Tensor] = []
        sparse_masks: list[torch.Tensor] = []
        for level in range(self.num_levels):
            height = int(spatial_shapes[level, 0].item())
            width = int(spatial_shapes[level, 1].item())
            values, mask = self._scatter_level(
                query,
                centers,
                query_mask,
                height,
                width,
            )
            sparse_values.append(values)
            sparse_masks.append(mask)

        value = torch.cat(sparse_values, dim=1)
        key_padding_mask = torch.cat(sparse_masks, dim=1)
        reference_points = centers[:, :, None, :] * valid_ratios[:, None, :, :]

        output = self.attention(
            query=positioned_query,
            value=value,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            key_padding_mask=key_padding_mask,
        )
        return output * query_mask.unsqueeze(-1).to(output.dtype)
