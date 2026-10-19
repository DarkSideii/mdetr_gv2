"""Wrap the official MMCV multiscale deformable-attention operator. Leave residual connections and
dropout to the surrounding transformer layer.
"""
from __future__ import annotations

import torch
from torch import nn


def require_mmcv_operator():
    try:
        from mmcv.ops import MultiScaleDeformableAttention
    except (ImportError, ModuleNotFoundError) as exc:
        raise ImportError(
            "MDETR-Gv2 requires the official MMCV MultiScaleDeformableAttention operator. "
            "Install a PyTorch/CUDA-compatible build with:\n"
            "  python -m pip install -U openmim\n"
            "  mim install 'mmcv>=2.1,<3'\n"
            "No local CUDA/C++ fallback is provided by design."
        ) from exc
    return MultiScaleDeformableAttention


class OfficialMultiScaleDeformableAttention(nn.Module):
    """Thin validation wrapper around mmcv.ops.MultiScaleDeformableAttention."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        num_levels: int,
        num_points: int,
        dropout: float,
        im2col_step: int = 64,
    ) -> None:
        super().__init__()
        operator = require_mmcv_operator()
        # MMCV's module includes its own residual path when identity is omitted.
        # We disable its internal dropout and pass a zero identity in forward so
        # the surrounding encoder/decoder layer owns the residual and dropout.
        self.attention = operator(
            embed_dims=d_model,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            im2col_step=im2col_step,
            dropout=0.0,
            batch_first=True,
        )

    @property
    def sampling_offsets(self) -> nn.Module:
        return self.attention.sampling_offsets

    @property
    def attention_weights(self) -> nn.Module:
        return self.attention.attention_weights

    def forward(
        self,
        *,
        query: torch.Tensor,
        value: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if query.ndim != 3 or value.ndim != 3:
            raise ValueError("query and value must be [batch, length, channels].")
        if spatial_shapes.ndim != 2 or spatial_shapes.shape[-1] != 2:
            raise ValueError("spatial_shapes must be [levels, 2].")
        if reference_points.shape[:2] != query.shape[:2]:
            raise ValueError("reference_points must align with the query batch and length.")

        return self.attention(
            query=query,
            key=None,
            value=value,
            identity=torch.zeros_like(query),
            query_pos=None,
            key_padding_mask=key_padding_mask,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
        )
