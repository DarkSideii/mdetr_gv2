from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from mdetr_gv2.models.position import ReferencePositionAdapter
from mdetr_gv2.ops import OfficialMultiScaleDeformableAttention


class EncoderLayer(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        num_levels: int,
        num_points: int,
        dim_feedforward: int,
        dropout: float,
        position: ReferencePositionAdapter,
    ) -> None:
        super().__init__()
        self.position = position
        self.self_attention = OfficialMultiScaleDeformableAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            dropout=dropout,
        )
        self.text_attention = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.text_gate = nn.Parameter(torch.tensor(-2.0))
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        memory: torch.Tensor,
        *,
        base_coordinates: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        memory_padding_mask: torch.Tensor,
        text_tokens: torch.Tensor,
        text_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        positioned = self.position(memory, base_coordinates)
        update = self.self_attention(
            query=positioned,
            value=memory,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            key_padding_mask=memory_padding_mask,
        )
        memory = self.norm1(memory + self.dropout(update))

        text_update, _ = self.text_attention(
            query=memory,
            key=text_tokens,
            value=text_tokens,
            key_padding_mask=text_padding_mask,
            need_weights=False,
        )
        memory = self.norm2(memory + torch.sigmoid(self.text_gate) * self.dropout(text_update))
        ff = self.linear2(self.dropout(self.activation(self.linear1(memory))))
        return self.norm3(memory + self.dropout(ff))


class DeformableMultimodalEncoder(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        num_levels: int,
        num_points: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        position_mode: str,
        rope_base: float,
        rope_scale: float,
    ) -> None:
        super().__init__()
        position = ReferencePositionAdapter(
            d_model,
            mode=position_mode,
            rope_base=rope_base,
            rope_scale=rope_scale,
        )
        prototype = EncoderLayer(
            d_model=d_model,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            position=position,
        )
        self.layers = nn.ModuleList(deepcopy(prototype) for _ in range(num_layers))

    def forward(
        self,
        memory: torch.Tensor,
        *,
        base_coordinates: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        memory_padding_mask: torch.Tensor,
        text_tokens: torch.Tensor,
        text_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        text_padding_mask = ~text_attention_mask
        for layer in self.layers:
            memory = layer(
                memory,
                base_coordinates=base_coordinates,
                reference_points=reference_points,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                memory_padding_mask=memory_padding_mask,
                text_tokens=text_tokens,
                text_padding_mask=text_padding_mask,
            )
        return memory
