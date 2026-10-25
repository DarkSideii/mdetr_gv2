"""MDETR-G-style 2D query references with Gv2 deformable RoPE and phrase fusion.

The source query/reference convention is DarkSideii/mdetr_g, transformer.py at
7b69eb26768b4836a71d7aa4bbf56a015ca05580: zero target content, learned query
positions, sigmoid(linear(query_pos)) XY points, and differentiable XY refinement.
Full cxcywh predictions are independent of the sampling references. This is not
an implementation of original DETR's global image attention.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from ..grounding import PredictedPhraseFusion
from ..heads import MLP
from ..position.reference_position import SineReferenceEmbedding
from ..queries.learned_queries import LearnedQueryInitializer
from ...ops import OfficialMultiScaleDeformableAttention, RoPEKeyAwareMultiScaleDeformableAttention
from .decoder import inverse_sigmoid


@dataclass
class PointDecoderOutput:
    boxes: list[torch.Tensor]
    grounding_logits: list[torch.Tensor]
    initial_reference_points: torch.Tensor
    reference_points: list[torch.Tensor]


class PointDecoderLayer(nn.Module):
    """Query self-attention, 2D deformable image attention, Gv2 phrase fusion, FFN."""

    def __init__(self, *, d_model: int, num_heads: int, num_levels: int,
                 cross_points: int, dim_feedforward: int, dropout: float,
                 position_mode: str, rope_base: float, rope_scale: float) -> None:
        super().__init__()
        self.position_mode = position_mode
        self.self_attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True,
        )
        common = dict(d_model=d_model, num_heads=num_heads, num_levels=num_levels,
                      num_points=cross_points, dropout=dropout)
        if position_mode == "reference_rope":
            self.cross_attention = RoPEKeyAwareMultiScaleDeformableAttention(
                **common, rope_theta=rope_base, rope_scale=rope_scale,
            )
            self.sine_position = None
        elif position_mode == "sine_2d":
            self.cross_attention = OfficialMultiScaleDeformableAttention(**common)
            self.sine_position = SineReferenceEmbedding(d_model)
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

    def forward(self, query: torch.Tensor, query_pos: torch.Tensor, *,
                reference_points: torch.Tensor, query_mask: torch.Tensor,
                memory: torch.Tensor, memory_padding_mask: torch.Tensor,
                spatial_shapes: torch.Tensor, level_start_index: torch.Tensor,
                valid_ratios: torch.Tensor, text_tokens: torch.Tensor,
                valid_token_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if reference_points.shape != (*query.shape[:2], 2):
            raise ValueError("Learned decoder references must be [B,Q,2], not boxes.")
        active = query_mask.unsqueeze(-1).to(query.dtype)
        query = query * active
        positioned = query + query_pos
        update = self.self_attention(
            positioned, positioned, value=query, key_padding_mask=~query_mask,
            need_weights=False,
        )[0]
        query = self.norm_self(query + self.dropout(update)) * active
        positioned = query + query_pos
        if self.sine_position is not None:
            positioned = positioned + self.sine_position(reference_points)
        common = dict(
            query=positioned, value=memory,
            reference_points=reference_points[:, :, None, :] * valid_ratios[:, None, :, :],
            spatial_shapes=spatial_shapes, level_start_index=level_start_index,
            key_padding_mask=memory_padding_mask,
        )
        if self.position_mode == "reference_rope":
            update = self.cross_attention(**common, valid_ratios=valid_ratios)
        else:
            update = self.cross_attention(**common)
        query = self.norm_cross(query + self.dropout(update)) * active
        grounding = self.grounding_fusion(query, text_tokens, valid_token_mask, query_mask=query_mask)
        query = grounding.features
        ff = self.linear2(self.dropout(self.activation(self.linear1(query))))
        return self.norm_ffn(query + self.dropout(ff)) * active, grounding.logits


class LearnedPointDecoder(nn.Module):
    """Learned positional queries; refine sampling XY, predict separate full boxes."""

    query_design = "mdetr_g_2d_v2"

    def __init__(self, *, d_model: int, num_heads: int, num_levels: int,
                 cross_points: int, num_layers: int, dim_feedforward: int,
                 dropout: float, position_mode: str, rope_base: float,
                 rope_scale: float, num_queries: int = 100) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive.")
        prototype = PointDecoderLayer(
            d_model=d_model, num_heads=num_heads, num_levels=num_levels,
            cross_points=cross_points, dim_feedforward=dim_feedforward, dropout=dropout,
            position_mode=position_mode, rope_base=rope_base, rope_scale=rope_scale,
        )
        self.layers = nn.ModuleList(deepcopy(prototype) for _ in range(num_layers))
        self.norm = nn.LayerNorm(d_model)
        # One shared bbox readout, as in MDETR-G. Retain the existing optimizer's
        # box_heads namespace so these weights use the configured head LR.
        self.box_heads = nn.ModuleList([MLP(d_model, d_model, 4, 3)])
        self.ref_point_head = nn.Linear(d_model, 2)
        # Only inter-layer transitions need a refinement head. A last-layer XY
        # update would never be consumed and would have no training gradient.
        self.refine_heads = nn.ModuleList(nn.Linear(d_model, 2) for _ in range(num_layers - 1))
        for head in self.refine_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.learned_queries = LearnedQueryInitializer(d_model, num_queries=num_queries)

    def forward(self, query: torch.Tensor, query_pos: torch.Tensor, query_mask: torch.Tensor, *,
                memory: torch.Tensor, memory_padding_mask: torch.Tensor,
                spatial_shapes: torch.Tensor, level_start_index: torch.Tensor,
                valid_ratios: torch.Tensor, text_tokens: torch.Tensor,
                valid_token_mask: torch.Tensor) -> PointDecoderOutput:
        current = self.ref_point_head(query_pos).sigmoid().clamp(1e-5, 1 - 1e-5)
        initial = current
        boxes, logits, references = [], [], []
        for index, layer in enumerate(self.layers):
            references.append(current)
            query, grounding = layer(
                query, query_pos, reference_points=current, query_mask=query_mask,
                memory=memory, memory_padding_mask=memory_padding_mask,
                spatial_shapes=spatial_shapes, level_start_index=level_start_index,
                valid_ratios=valid_ratios, text_tokens=text_tokens, valid_token_mask=valid_token_mask,
            )
            boxes.append(self.box_heads[0](self.norm(query)).sigmoid())
            logits.append(grounding)
            if index < len(self.refine_heads):
                # Match original MDETR-G: no reference detach between layers.
                # No width/height is fed back into attention.
                current = (inverse_sigmoid(current) + self.refine_heads[index](query)).sigmoid()
                current = current.clamp(1e-5, 1 - 1e-5)
        return PointDecoderOutput(boxes, logits, initial, references)
