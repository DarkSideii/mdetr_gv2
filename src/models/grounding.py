# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Predict object-phrase boundaries in caption token sequences."""
from __future__ import annotations

import torch
from torch import nn


class CaptionSpanPredictor(nn.Module):
    """Classify each caption token as outside, beginning, or inside a phrase."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(d_model, 3)

    def forward(
        self,
        text_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if text_tokens.ndim != 3 or text_tokens.shape[-1] != self.classifier.in_features:
            raise ValueError("Caption token features must have shape [B, T, d_model].")
        return self.classifier(text_tokens)
