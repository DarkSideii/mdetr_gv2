"""Encode multiscale visual memory with progressive predicted-phrase fusion. Expose final and
intermediate grounding outputs for supervision.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from ..grounding import PredictedPhraseFusion
from ..position import ReferencePositionAdapter
from ...ops import (
    OfficialMultiScaleDeformableAttention,
    RoPEKeyAwareMultiScaleDeformableAttention,
)


@dataclass
class MultimodalEncoderOutput:
    memory: torch.Tensor
    grounding_logits: torch.Tensor
    intermediate_grounding_logits: list[torch.Tensor]


class EncoderLayer(nn.Module):
    """Visual deformable attention followed by prediction-driven language fusion."""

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
        position_mode: str,
        rope_base: float,
        rope_scale: float,
    ) -> None:
        super().__init__()
        self.position = position
        self.position_mode = position_mode
        if position_mode == "reference_rope":
            self.self_attention: nn.Module = RoPEKeyAwareMultiScaleDeformableAttention(
                d_model=d_model,
                num_heads=num_heads,
                num_levels=num_levels,
                num_points=num_points,
                dropout=dropout,
                rope_theta=rope_base,
                rope_scale=rope_scale,
            )
        elif position_mode == "sine_2d":
            self.self_attention = OfficialMultiScaleDeformableAttention(
                d_model=d_model,
                num_heads=num_heads,
                num_levels=num_levels,
                num_points=num_points,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown position mode: {position_mode}")

        self.grounding_fusion = PredictedPhraseFusion(d_model, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.norm_visual = nn.LayerNorm(d_model)
        self.norm_ffn = nn.LayerNorm(d_model)

    def forward(
        self,
        memory: torch.Tensor,
        *,
        base_coordinates: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        valid_ratios: torch.Tensor,
        memory_padding_mask: torch.Tensor,
        text_tokens: torch.Tensor,
        valid_token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positioned = self.position(memory, base_coordinates)
        common = dict(
            query=positioned,
            value=memory,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            key_padding_mask=memory_padding_mask,
        )
        if self.position_mode == "reference_rope":
            visual_update = self.self_attention(**common, valid_ratios=valid_ratios)
        else:
            visual_update = self.self_attention(**common)
        memory = self.norm_visual(memory + self.dropout(visual_update))

        dense_query_mask = ~memory_padding_mask
        grounding = self.grounding_fusion(
            memory,
            text_tokens,
            valid_token_mask,
            query_mask=dense_query_mask,
        )
        memory = grounding.features

        ff = self.linear2(self.dropout(self.activation(self.linear1(memory))))
        memory = self.norm_ffn(memory + self.dropout(ff))
        memory = memory * dense_query_mask.unsqueeze(-1).to(memory.dtype)
        return memory, grounding.logits


class DeformableMultimodalEncoder(nn.Module):
    """Progressive encoder-side open-vocabulary grounding and fusion."""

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
            position_mode=position_mode,
            rope_base=rope_base,
            rope_scale=rope_scale,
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
        valid_ratios: torch.Tensor,
        memory_padding_mask: torch.Tensor,
        text_tokens: torch.Tensor,
        valid_token_mask: torch.Tensor,
    ) -> MultimodalEncoderOutput:
        layer_logits: list[torch.Tensor] = []
        for layer in self.layers:
            memory, grounding_logits = layer(
                memory,
                base_coordinates=base_coordinates,
                reference_points=reference_points,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                memory_padding_mask=memory_padding_mask,
                text_tokens=text_tokens,
                valid_token_mask=valid_token_mask,
            )
            layer_logits.append(grounding_logits)

        return MultimodalEncoderOutput(
            memory=memory,
            grounding_logits=layer_logits[-1],
            intermediate_grounding_logits=layer_logits[:-1],
        )
