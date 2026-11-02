"""Score spatial image features against caption tokens."""
from __future__ import annotations

import math
import torch
from torch import nn


class TokenAlignment(nn.Module):
    """Predict caption-token and no-object logits without modifying image features."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.visual_query = nn.Linear(d_model, d_model)
        self.text_key = nn.Linear(d_model, d_model)
        self.no_object = nn.Linear(d_model, 1)
        nn.init.zeros_(self.no_object.bias)

    def forward(
        self,
        visual_features: torch.Tensor,
        text_tokens: torch.Tensor,
        valid_token_mask: torch.Tensor,
    ) -> torch.Tensor:
        if visual_features.ndim != 3 or text_tokens.ndim != 3:
            raise ValueError("visual_features and text_tokens must be [B,N,C] and [B,T,C].")
        if visual_features.shape[0] != text_tokens.shape[0]:
            raise ValueError("Visual and text batch sizes differ.")
        if visual_features.shape[-1] != self.d_model or text_tokens.shape[-1] != self.d_model:
            raise ValueError("Feature dimensions do not match d_model.")
        if valid_token_mask.shape != text_tokens.shape[:2]:
            raise ValueError("valid_token_mask must be [B,T].")
        queries = self.visual_query(visual_features)
        keys = self.text_key(text_tokens)
        token_logits = torch.einsum("bnc,btc->bnt", queries, keys) / math.sqrt(self.d_model)
        token_logits = token_logits.masked_fill(
            ~valid_token_mask[:, None, :],
            torch.finfo(token_logits.dtype).min,
        )

        return torch.cat((token_logits, self.no_object(visual_features)), dim=-1)
