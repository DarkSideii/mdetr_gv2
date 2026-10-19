"""Refine dynamic reference boxes and phrase grounding through decoder layers. Combine query self-
attention with deformable image cross-attention.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from ..grounding import PredictedPhraseFusion
from ..heads import MLP
from ..position import ReferencePositionAdapter
from ...ops import (
    OfficialMultiScaleDeformableAttention,
    RoPEKeyAwareMultiScaleDeformableAttention,
)


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(min=eps, max=1 - eps)
    return torch.log(x / (1 - x))


@dataclass
class DecoderOutput:
    boxes: list[torch.Tensor]
    grounding_logits: list[torch.Tensor]


class DecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        num_levels: int,
        cross_points: int,
        dim_feedforward: int,
        dropout: float,
        position: ReferencePositionAdapter,
        position_mode: str,
        rope_base: float,
        rope_scale: float,
    ) -> None:
        super().__init__()
        self.cross_position = position
        self.self_position = ReferencePositionAdapter(d_model, mode="sine_2d")
        self.position_mode = position_mode
        self.self_attention = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        if position_mode == "reference_rope":
            self.cross_attention: nn.Module = RoPEKeyAwareMultiScaleDeformableAttention(
                d_model=d_model,
                num_heads=num_heads,
                num_levels=num_levels,
                num_points=cross_points,
                dropout=dropout,
                rope_theta=rope_base,
                rope_scale=rope_scale,
            )
        elif position_mode == "sine_2d":
            self.cross_attention = OfficialMultiScaleDeformableAttention(
                d_model=d_model,
                num_heads=num_heads,
                num_levels=num_levels,
                num_points=cross_points,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown position mode: {position_mode}")

        self.grounding_fusion = PredictedPhraseFusion(d_model, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm_self = nn.LayerNorm(d_model)
        self.norm_cross = nn.LayerNorm(d_model)
        self.norm_ffn = nn.LayerNorm(d_model)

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
        text_tokens: torch.Tensor,
        valid_token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        active = query_mask.unsqueeze(-1).to(query.dtype)
        query = query * active

        positioned = self.self_position(query, reference_boxes)
        self_update, _ = self.self_attention(
            query=positioned,
            key=positioned,
            value=query,
            key_padding_mask=~query_mask,
            need_weights=False,
        )
        query = self.norm_self(query + self.dropout(self_update)) * active

        positioned = self.cross_position(query, reference_boxes)
        reference_input = reference_boxes[:, :, None, :].repeat(
            1,
            1,
            spatial_shapes.shape[0],
            1,
        )
        reference_input[..., :2] *= valid_ratios[:, None, :, :]
        reference_input[..., 2:] *= valid_ratios[:, None, :, :]

        common = dict(
            query=positioned,
            value=memory,
            reference_points=reference_input,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            key_padding_mask=memory_padding_mask,
        )
        if self.position_mode == "reference_rope":
            cross_update = self.cross_attention(**common, valid_ratios=valid_ratios)
        else:
            cross_update = self.cross_attention(**common)
        query = self.norm_cross(query + self.dropout(cross_update)) * active

        grounding = self.grounding_fusion(
            query,
            text_tokens,
            valid_token_mask,
            query_mask=query_mask,
        )
        query = grounding.features

        ff = self.linear2(self.dropout(self.activation(self.linear1(query))))
        query = self.norm_ffn(query + self.dropout(ff)) * active
        return query, grounding.logits


class DeformableDecoder(nn.Module):
    """Dynamic-query decoder with standard query self-attention."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        num_levels: int,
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
            cross_points=cross_points,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            position=position,
            position_mode=position_mode,
            rope_base=rope_base,
            rope_scale=rope_scale,
        )
        self.layers = nn.ModuleList(deepcopy(prototype) for _ in range(num_layers))
        self.box_heads = nn.ModuleList(
            MLP(d_model, d_model, 4, 3) for _ in range(num_layers)
        )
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
        text_tokens: torch.Tensor,
        valid_token_mask: torch.Tensor,
    ) -> DecoderOutput:
        boxes: list[torch.Tensor] = []
        grounding_logits: list[torch.Tensor] = []
        current = reference_boxes

        for layer, box_head in zip(self.layers, self.box_heads):
            query, layer_grounding = layer(
                query,
                reference_boxes=current,
                query_mask=query_mask,
                memory=memory,
                memory_padding_mask=memory_padding_mask,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                text_tokens=text_tokens,
                valid_token_mask=valid_token_mask,
            )
            updated = torch.sigmoid(inverse_sigmoid(current) + box_head(query))
            updated = torch.where(query_mask.unsqueeze(-1), updated, current)
            boxes.append(updated)
            grounding_logits.append(layer_grounding)
            current = updated.detach() if self.detach_reference_points else updated

        return DecoderOutput(boxes=boxes, grounding_logits=grounding_logits)
