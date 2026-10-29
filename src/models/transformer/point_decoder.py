"""Deformable RoPE decoder with learned positions and box-coupled 2D sampling points."""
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


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(min=eps, max=1 - eps)
    return torch.log(x / (1 - x))


@dataclass
class PointDecoderOutput:
    boxes: list[torch.Tensor]
    grounding_logits: list[torch.Tensor]
    initial_reference_points: torch.Tensor
    reference_points: list[torch.Tensor]


class PointDecoderLayer(nn.Module):
    """Query self-attention, point-based image attention, phrase fusion and FFN."""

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
            raise ValueError("Decoder references must be [B,Q,2].")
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
    """Predict box centers relative to, and refine, the attention XY points."""

    query_design = "mdetr_g_2d_box_refine_v3"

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
        # Keep the box-head namespace and its configured optimizer learning rate.
        self.box_heads = nn.ModuleList([MLP(d_model, d_model, 4, 3)])
        # Start with zero center offsets; retain the existing size initialization.
        with torch.no_grad():
            self.box_heads[0].layers[-1].weight[:2].zero_()
            self.box_heads[0].layers[-1].bias[:2].zero_()
        self.ref_point_head = nn.Linear(d_model, 2)
        self.learned_queries = LearnedQueryInitializer(d_model, num_queries=num_queries)

    def forward(self, query: torch.Tensor, query_pos: torch.Tensor, query_mask: torch.Tensor, *,
                memory: torch.Tensor, memory_padding_mask: torch.Tensor,
                spatial_shapes: torch.Tensor, level_start_index: torch.Tensor,
                valid_ratios: torch.Tensor, text_tokens: torch.Tensor,
                valid_token_mask: torch.Tensor) -> PointDecoderOutput:
        current = self.ref_point_head(query_pos).sigmoid().clamp(1e-5, 1 - 1e-5)
        initial = current
        boxes, logits, references = [], [], []
        for layer in self.layers:
            references.append(current)
            query, grounding = layer(
                query, query_pos, reference_points=current, query_mask=query_mask,
                memory=memory, memory_padding_mask=memory_padding_mask,
                spatial_shapes=spatial_shapes, level_start_index=level_start_index,
                valid_ratios=valid_ratios, text_tokens=text_tokens, valid_token_mask=valid_token_mask,
            )
            delta = self.box_heads[0](self.norm(query))
            xy = (inverse_sigmoid(current) + delta[..., :2]).sigmoid()
            boxes.append(torch.cat((xy, delta[..., 2:].sigmoid()), dim=-1))
            logits.append(grounding)
            # Auxiliary box losses supervise each layer's update directly.
            current = xy.detach()
        return PointDecoderOutput(boxes, logits, initial, references)
