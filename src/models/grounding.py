"""Predict caption-token relevance and fuse the predicted phrase into visual features. Gate fusion
with foreground probability and mask inactive queries.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class GroundingFusionOutput:
    features: torch.Tensor
    logits: torch.Tensor
    token_weights: torch.Tensor
    phrase_features: torch.Tensor
    foreground_probability: torch.Tensor


class PredictedPhraseFusion(nn.Module):
    """Predict caption-token relevance and inject the predicted phrase embedding.

    No class vocabulary, known phrase, or ground-truth span is provided to this
    module. Every visual candidate compares itself with the full valid caption
    token sequence. The resulting differentiable token distribution forms a
    predicted phrase representation that is fed back into the candidate feature.
    """

    def __init__(
        self,
        d_model: int,
        *,
        dropout: float = 0.1,
        initial_fusion_bias: float = -2.0,
        no_object_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.visual_query = nn.Linear(d_model, d_model)
        self.text_key = nn.Linear(d_model, d_model)
        self.text_value = nn.Linear(d_model, d_model)
        self.no_object = nn.Linear(d_model, 1)
        self.phrase_projection = nn.Linear(d_model, d_model)
        self.fusion_gate = nn.Linear(2 * d_model, 1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

        nn.init.zeros_(self.fusion_gate.weight)
        nn.init.constant_(self.fusion_gate.bias, initial_fusion_bias)
        nn.init.constant_(self.no_object.bias, no_object_bias)

    def forward(
        self,
        visual_features: torch.Tensor,
        text_tokens: torch.Tensor,
        valid_token_mask: torch.Tensor,
        *,
        query_mask: torch.Tensor | None = None,
    ) -> GroundingFusionOutput:
        if visual_features.ndim != 3 or text_tokens.ndim != 3:
            raise ValueError("visual_features and text_tokens must be [B,N,C] and [B,T,C].")
        if visual_features.shape[0] != text_tokens.shape[0]:
            raise ValueError("Visual and text batch sizes differ.")
        if visual_features.shape[-1] != self.d_model or text_tokens.shape[-1] != self.d_model:
            raise ValueError("Feature dimensions do not match d_model.")
        if valid_token_mask.shape != text_tokens.shape[:2]:
            raise ValueError("valid_token_mask must be [B,T].")
        if not valid_token_mask.any(dim=1).all():
            raise ValueError("Every caption must contain at least one valid non-special token.")
        if query_mask is not None and query_mask.shape != visual_features.shape[:2]:
            raise ValueError("query_mask must be [B,N].")

        queries = self.visual_query(visual_features)
        keys = self.text_key(text_tokens)
        values = self.text_value(text_tokens)
        token_logits = torch.einsum("bnc,btc->bnt", queries, keys) / math.sqrt(self.d_model)
        token_logits = token_logits.masked_fill(
            ~valid_token_mask[:, None, :],
            torch.finfo(token_logits.dtype).min,
        )

        no_object_logit = self.no_object(visual_features)
        logits = torch.cat((token_logits, no_object_logit), dim=-1)
        full_probability = logits.softmax(dim=-1)
        foreground_probability = 1.0 - full_probability[..., -1]

        token_weights = token_logits.softmax(dim=-1)
        active: torch.Tensor | None = None
        if query_mask is not None:
            # Mask before the weighted sum so the returned token weights are the
            # same differentiable tensor that drives predicted-phrase fusion.
            active = query_mask.unsqueeze(-1).to(token_weights.dtype)
            token_weights = token_weights * active

        phrase_features = torch.einsum("bnt,btc->bnc", token_weights, values)
        gate = torch.sigmoid(
            self.fusion_gate(torch.cat((visual_features, phrase_features), dim=-1))
        )
        gate = gate * foreground_probability.unsqueeze(-1)
        update = self.phrase_projection(phrase_features)
        fused = self.norm(visual_features + self.dropout(gate * update))

        if query_mask is not None:
            assert active is not None
            fused = fused * active
            foreground_probability = foreground_probability * query_mask.to(
                foreground_probability.dtype
            )

        return GroundingFusionOutput(
            features=fused,
            logits=logits,
            token_weights=token_weights,
            phrase_features=phrase_features,
            foreground_probability=foreground_probability,
        )
