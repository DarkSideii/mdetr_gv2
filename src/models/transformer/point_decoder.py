"""Deformable box refinement with region-text prediction heads."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from ..heads import MLP, TextSimilarityHead
from ..position.reference_position import SineReferenceEmbedding
from ..queries.learned_queries import LearnedQueryInitializer
from ...ops import OfficialMultiScaleDeformableAttention, RoPEKeyAwareMultiScaleDeformableAttention


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(min=eps, max=1 - eps)
    return torch.log(x / (1 - x))


@dataclass
class PointDecoderOutput:
    boxes: list[torch.Tensor]
    phrase_logits: list[torch.Tensor]
    initial_reference_points: torch.Tensor


class PointDecoderLayer(nn.Module):
    """Query self-attention, deformable memory attention, and FFN."""

    def __init__(self, *, d_model: int, num_heads: int, num_levels: int,
                 cross_points: int, dim_feedforward: int, dropout: float,
                 position_mode: str, rope_base: float, rope_scale: float) -> None:
        super().__init__()
        self.position_mode = position_mode
        self.self_attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True,
        )
        common = dict(d_model=d_model, num_heads=num_heads, num_levels=num_levels,
                      num_points=cross_points)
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
                valid_ratios: torch.Tensor) -> torch.Tensor:
        if (reference_points.shape[:-1] != query.shape[:2]
                or reference_points.shape[-1] not in (2, 4)):
            raise ValueError("Decoder references must be [B,Q,2] or [B,Q,4].")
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
            positioned = positioned + self.sine_position(reference_points[..., :2])
        ratios = valid_ratios
        if reference_points.shape[-1] == 4:
            ratios = torch.cat((ratios, ratios), dim=-1)
        common = dict(
            query=positioned, value=memory,
            reference_points=reference_points[:, :, None, :] * ratios[:, None, :, :],
            spatial_shapes=spatial_shapes, level_start_index=level_start_index,
            key_padding_mask=memory_padding_mask,
        )
        if self.position_mode == "reference_rope":
            update = self.cross_attention(**common, valid_ratios=valid_ratios)
        else:
            update = self.cross_attention(**common)
        query = self.norm_cross(query + self.dropout(update)) * active
        ff = self.linear2(self.dropout(self.activation(self.linear1(query))))
        return self.norm_ffn(query + self.dropout(ff)) * active


class LearnedPointDecoder(nn.Module):
    """Refine boxes with independent heads and box-relative deformable attention."""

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
        box_head = MLP(d_model, d_model, 4, 3)
        nn.init.zeros_(box_head.layers[-1].weight)
        nn.init.zeros_(box_head.layers[-1].bias)
        self.box_heads = nn.ModuleList(deepcopy(box_head) for _ in range(num_layers))
        # Start with small boxes; subsequent heads initially make no correction.
        nn.init.constant_(self.box_heads[0].layers[-1].bias[2:], -2.0)
        phrase_head = TextSimilarityHead(d_model)
        self.phrase_heads = nn.ModuleList(deepcopy(phrase_head) for _ in range(num_layers))
        self.ref_point_head = nn.Linear(d_model, 2)
        self.learned_queries = LearnedQueryInitializer(d_model, num_queries=num_queries)

    def forward(self, query: torch.Tensor, query_pos: torch.Tensor, query_mask: torch.Tensor, *,
                memory: torch.Tensor, memory_padding_mask: torch.Tensor,
                spatial_shapes: torch.Tensor, level_start_index: torch.Tensor,
                valid_ratios: torch.Tensor, phrase_features: torch.Tensor,
                phrase_mask: torch.Tensor) -> PointDecoderOutput:
        if (phrase_features.ndim != 3 or phrase_mask.shape != phrase_features.shape[:2]
                or phrase_features.shape[0] != query.shape[0]
                or phrase_features.shape[2] != query.shape[2] or phrase_mask.dtype != torch.bool):
            raise ValueError("Phrase features must be [B,P,D] with a boolean [B,P] mask.")
        current = self.ref_point_head(query_pos).sigmoid().clamp(1e-5, 1 - 1e-5)
        initial = current
        boxes, logits = [], []
        for layer, box_head, phrase_head in zip(
            self.layers, self.box_heads, self.phrase_heads,
        ):
            query = layer(
                query, query_pos, reference_points=current, query_mask=query_mask,
                memory=memory, memory_padding_mask=memory_padding_mask,
                spatial_shapes=spatial_shapes, level_start_index=level_start_index,
                valid_ratios=valid_ratios,
            )
            features = self.norm(query)
            delta = box_head(features)
            if current.shape[-1] == 2:
                xy = (inverse_sigmoid(current) + delta[..., :2]).sigmoid()
                box = torch.cat((xy, delta[..., 2:].sigmoid()), dim=-1)
            else:
                box = (inverse_sigmoid(current) + delta).sigmoid()
            boxes.append(box)
            logits.append(phrase_head(features, phrase_features, phrase_mask))
            # Each head is supervised directly; reference updates stop gradients.
            current = box.detach()
        return PointDecoderOutput(boxes, logits, initial)
