from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from mdetr_gv2.models.heads import MLP
from mdetr_gv2.models.position import ReferencePositionAdapter
from mdetr_gv2.ops import (
    OfficialDeformableQuerySelfAttention,
    OfficialMultiScaleDeformableAttention,
)


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(min=eps, max=1 - eps)
    return torch.log(x / (1 - x))


class DecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        num_levels: int,
        self_points: int,
        cross_points: int,
        dim_feedforward: int,
        dropout: float,
        position: ReferencePositionAdapter,
    ) -> None:
        super().__init__()
        self.position = position
        self.self_attention = OfficialDeformableQuerySelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=self_points,
            dropout=dropout,
        )
        self.cross_attention = OfficialMultiScaleDeformableAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=cross_points,
            dropout=dropout,
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        query: torch.Tensor,
        *,
        reference_boxes: torch.Tensor,
        query_mask: torch.Tensor,
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        valid_ratios: torch.Tensor,
    ) -> torch.Tensor:
        positioned = self.position(query, reference_boxes)
        self_update = self.self_attention(
            query=query,
            positioned_query=positioned,
            reference_boxes=reference_boxes,
            query_mask=query_mask,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
        )
        query = self.norm1(query + self.dropout(self_update))

        positioned = self.position(query, reference_boxes)
        reference_input = reference_boxes[:, :, None, :].repeat(
            1, 1, spatial_shapes.shape[0], 1
        )
        reference_input[..., :2] *= valid_ratios[:, None, :, :]
        reference_input[..., 2:] *= valid_ratios[:, None, :, :]

        cross_update = self.cross_attention(
            query=positioned,
            value=memory,
            reference_points=reference_input,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            key_padding_mask=memory_padding_mask,
        )
        query = self.norm2(query + self.dropout(cross_update))
        ff = self.linear2(self.dropout(self.activation(self.linear1(query))))
        query = self.norm3(query + self.dropout(ff))
        return query * query_mask.unsqueeze(-1).to(query.dtype)


class DeformableDecoder(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        num_levels: int,
        self_points: int,
        cross_points: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        position_mode: str,
        rope_base: float,
        rope_scale: float,
        detach_reference_points: bool = True,
    ) -> None:
        super().__init__()
        position = ReferencePositionAdapter(
            d_model,
            mode=position_mode,
            rope_base=rope_base,
            rope_scale=rope_scale,
        )
        prototype = DecoderLayer(
            d_model=d_model,
            num_heads=num_heads,
            num_levels=num_levels,
            self_points=self_points,
            cross_points=cross_points,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            position=position,
        )
        self.layers = nn.ModuleList(deepcopy(prototype) for _ in range(num_layers))
        self.box_heads = nn.ModuleList(MLP(d_model, d_model, 4, 3) for _ in range(num_layers))
        self.detach_reference_points = detach_reference_points
        for head in self.box_heads:
            nn.init.zeros_(head.layers[-1].weight)
            nn.init.zeros_(head.layers[-1].bias)

    def forward(
        self,
        query: torch.Tensor,
        reference_boxes: torch.Tensor,
        query_mask: torch.Tensor,
        *,
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        valid_ratios: torch.Tensor,
    ) -> list[torch.Tensor]:
        boxes: list[torch.Tensor] = []
        current = reference_boxes

        for layer, box_head in zip(self.layers, self.box_heads):
            query = layer(
                query,
                reference_boxes=current,
                query_mask=query_mask,
                memory=memory,
                memory_padding_mask=memory_padding_mask,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
            )
            updated = torch.sigmoid(inverse_sigmoid(current) + box_head(query))
            updated = torch.where(query_mask.unsqueeze(-1), updated, current)
            boxes.append(updated)
            current = updated.detach() if self.detach_reference_points else updated

        return boxes
