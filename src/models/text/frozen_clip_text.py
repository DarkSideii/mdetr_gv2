# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Encode caption tokens with CLIP and project them into detector features. Preserve token offsets
and optional text-tower freezing.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class TextBatch:
    token_features: torch.Tensor
    attention_mask: torch.Tensor
    valid_token_mask: torch.Tensor
    offsets: torch.Tensor
    input_ids: torch.Tensor


class FrozenCLIPTextEncoder(nn.Module):
    """CLIP text tower with configurable freezing plus a trainable detector projection.

    The default Gv2 configuration keeps CLIP frozen. Setting ``frozen=False``
    enables gradients through the CLIP text tower and allows it to train with
    its own optimizer learning rate.
    """

    def __init__(
        self,
        model_name: str,
        d_model: int,
        *,
        max_length: int = 77,
        local_files_only: bool = False,
        frozen: bool = True,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoTokenizer, CLIPTextModel
        except ImportError as exc:
            raise ImportError("Install transformers before constructing the CLIP text path.") from exc

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            local_files_only=local_files_only,
        )
        if not getattr(self.tokenizer, "is_fast", False):
            raise RuntimeError("A fast CLIP tokenizer is required for character-to-BPE offsets.")

        self.clip = CLIPTextModel.from_pretrained(
            model_name,
            local_files_only=local_files_only,
        )

        hidden_size = int(self.clip.config.hidden_size)
        self.projection = nn.Linear(hidden_size, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.max_length = int(max_length)
        self.frozen = True
        self.set_frozen(frozen)

    def set_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze only the CLIP tower.

        The external projection and normalization remain trainable in both modes.
        """
        self.frozen = bool(frozen)
        for parameter in self.clip.parameters():
            parameter.requires_grad_(not self.frozen)
        if self.frozen:
            self.clip.eval()

    def train(self, mode: bool = True) -> "FrozenCLIPTextEncoder":
        super().train(mode)
        if self.frozen:
            self.clip.eval()
        else:
            self.clip.train(mode)
        return self

    def forward(self, captions: list[str], device: torch.device) -> TextBatch:
        encoded = self.tokenizer(
            captions,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
        )
        offsets = encoded.pop("offset_mapping").to(device)
        special_tokens_mask = encoded.pop("special_tokens_mask").to(device).bool()
        encoded = {key: value.to(device) for key, value in encoded.items()}

        if self.frozen:
            with torch.no_grad():
                hidden = self.clip(**encoded).last_hidden_state
        else:
            hidden = self.clip(**encoded).last_hidden_state

        projected = self.norm(self.projection(hidden))
        attention_mask = encoded["attention_mask"].bool()
        valid_token_mask = attention_mask & ~special_tokens_mask
        return TextBatch(
            token_features=projected,
            attention_mask=attention_mask,
            valid_token_mask=valid_token_mask,
            offsets=offsets,
            input_ids=encoded["input_ids"],
        )
