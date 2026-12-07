# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Extract stride-8, stride-16, and stride-32 visual features through timm. Keep the detector
backbone interface restricted to P3-P5.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class CSPDarknetBackbone(nn.Module):
    """
    CSPDarknet feature extractor backed by timm.

    Only reduction-8, reduction-16 and reduction-32 outputs are returned (P3/P4/P5).
    P2 is deliberately unavailable.
    """

    def __init__(
        self,
        model_name: str = "cspdarknet53",
        *,
        pretrained: bool = True,
        target_reductions: Sequence[int] = (8, 16, 32),
    ) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError("Install timm before constructing CSPDarknetBackbone.") from exc

        try:
            self.body = timm.create_model(model_name, pretrained=pretrained, features_only=True)
        except Exception as exc:
            candidates = timm.list_models("*cspdarknet*")
            raise RuntimeError(
                f"Could not create timm backbone '{model_name}'. "
                f"Available CSPDarknet-like models: {candidates}"
            ) from exc

        reductions = list(self.body.feature_info.reduction())
        channels = list(self.body.feature_info.channels())
        self.keep_indices: list[int] = []
        self.out_channels: list[int] = []
        for reduction in target_reductions:
            matches = [index for index, value in enumerate(reductions) if value == reduction]
            if not matches:
                raise ValueError(
                    f"Backbone '{model_name}' does not expose stride-{reduction}; "
                    f"reported reductions are {reductions}."
                )
            index = matches[-1]
            self.keep_indices.append(index)
            self.out_channels.append(channels[index])

        if tuple(target_reductions) != (8, 16, 32):
            raise ValueError("MDETR-Gv2 is fixed to P3/P4/P5 reductions (8,16,32).")

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        features = self.body(images)
        selected = [features[index] for index in self.keep_indices]
        if len(selected) != 3:
            raise RuntimeError("CSPDarknet must return exactly P3, P4 and P5.")
        return selected
