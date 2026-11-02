"""Spatial token alignment and PAN fusion followed by text-free box decoding."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..data.collate import NestedTensor
from .backbone import CSPDarknetBackbone
from .fusion import PANNeck
from .grounding import TokenAlignment
from .text import FrozenCLIPTextEncoder
from .transformer import LearnedPointDecoder, DeformableMultimodalEncoder
from .transformer.multiscale import flatten_multiscale, unflatten_multiscale


class MDETRGv2(nn.Module):
    """Ground captions in a spatial PAN pyramid for learned-query detection."""

    def __init__(
        self,
        *,
        backbone_name: str,
        backbone_pretrained: bool,
        clip_model_name: str,
        clip_local_files_only: bool,
        clip_frozen: bool,
        d_model: int,
        num_heads: int,
        num_feature_levels: int,
        neck_blocks: int,
        encoder_layers: int,
        decoder_layers: int,
        encoder_points: int,
        decoder_cross_points: int,
        dim_feedforward: int,
        dropout: float,
        position_mode: str,
        rope_base: float,
        rope_scale: float,
        num_queries: int = 100,
    ) -> None:
        super().__init__()
        if isinstance(num_queries, bool) or not isinstance(num_queries, int) or num_queries < 1:
            raise ValueError("num_queries must be a positive integer.")
        if num_feature_levels != 3:
            raise ValueError("MDETR-Gv2 only supports P3/P4/P5.")

        self.backbone = CSPDarknetBackbone(
            backbone_name,
            pretrained=backbone_pretrained,
        )
        self.text = FrozenCLIPTextEncoder(
            clip_model_name,
            d_model,
            local_files_only=clip_local_files_only,
            frozen=clip_frozen,
        )
        self.pan_neck = PANNeck(
            self.backbone.out_channels,
            d_model,
            num_blocks=neck_blocks,
        )
        self.encoder = DeformableMultimodalEncoder(
            d_model=d_model,
            num_heads=num_heads,
            num_levels=num_feature_levels,
            num_points=encoder_points,
            num_layers=encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            position_mode=position_mode,
            rope_base=rope_base,
            rope_scale=rope_scale,
        )
        self.pan_alignment = TokenAlignment(d_model)
        self.decoder = LearnedPointDecoder(
            num_queries=num_queries,
            d_model=d_model,
            num_heads=num_heads,
            num_levels=num_feature_levels,
            cross_points=decoder_cross_points,
            num_layers=decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            position_mode=position_mode,
            rope_base=rope_base,
            rope_scale=rope_scale,
        )

    def load_checkpoint_weights(
        self, checkpoint: dict[str, Any], *, allow_encoder_pretrain: bool = False,
    ) -> None:
        """Restore weights or initialize from matching Phase 1 encoder weights."""
        state = checkpoint["model"]
        if allow_encoder_pretrain and checkpoint.get("phase") == "encoder_pretrain":
            current = self.state_dict()
            encoder = {key: value for key, value in state.items()
                       if not key.startswith("decoder.")}
            expected = {key for key in current if not key.startswith("decoder.")}
            missing, unexpected = expected - encoder.keys(), encoder.keys() - expected
            if missing or unexpected:
                raise RuntimeError(
                    "Phase 1 encoder keys do not match: "
                    f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
                )
            mismatched = [key for key in encoder if encoder[key].shape != current[key].shape]
            if mismatched:
                raise RuntimeError(f"Phase 1 encoder size mismatch: {sorted(mismatched)}")
            # Keep the decoder's fresh initialization.
            current.update(encoder)
            state = current
        elif checkpoint.get("query_design") != self.decoder.query_design:
            raise ValueError(
                f"Checkpoint decoder design {checkpoint.get('query_design')!r} is incompatible "
                f"with {self.decoder.query_design!r}. Initialize joint training from an "
                "encoder_pretrain checkpoint; do not resume or evaluate the old decoder."
            )
        self.load_state_dict(state, strict=True)

    def _encode(
        self,
        samples: NestedTensor,
        captions: list[str],
    ) -> dict[str, Any]:
        text = self.text(captions, samples.tensors.device)
        visual_features = self.backbone(samples.tensors)
        visual_pyramid = self.pan_neck.project(visual_features)
        multiscale = flatten_multiscale(visual_pyramid, samples.mask)

        encoded = self.encoder(
            multiscale.memory,
            base_coordinates=multiscale.base_coordinates,
            reference_points=multiscale.reference_points,
            spatial_shapes=multiscale.spatial_shapes,
            level_start_index=multiscale.level_start_index,
            valid_ratios=multiscale.valid_ratios,
            memory_padding_mask=multiscale.padding_mask,
            text_tokens=text.token_features,
            valid_token_mask=text.valid_token_mask,
        )
        active = ~multiscale.padding_mask
        logits = encoded.grounding_logits.float()
        token_weights = logits[..., :-1].softmax(-1)
        token_weights = token_weights * text.valid_token_mask[:, None, :] * active.unsqueeze(-1)
        phrase_features = token_weights.to(text.token_features.dtype) @ text.token_features
        foreground = logits.softmax(-1)[..., :-1].sum(-1, keepdim=True) * active.unsqueeze(-1)
        fused_pyramid = self.pan_neck(
            unflatten_multiscale(encoded.memory, visual_pyramid),
            unflatten_multiscale(phrase_features, visual_pyramid),
            unflatten_multiscale(foreground.to(encoded.memory.dtype), visual_pyramid),
        )
        memory = torch.cat([feature.flatten(2).transpose(1, 2) for feature in fused_pyramid], dim=1)
        memory = memory.masked_fill(multiscale.padding_mask.unsqueeze(-1), 0.0)
        pan_logits = self.pan_alignment(memory, text.token_features, text.valid_token_mask)
        return {
            "text": text,
            "multiscale": multiscale,
            "memory": memory,
            "grounding_logits": encoded.grounding_logits,
            "pan_logits": pan_logits,
            "intermediate_grounding_logits": encoded.intermediate_grounding_logits,
            "dense_query_mask": active,
            "feature_shapes": [feature.shape[-2:] for feature in fused_pyramid],
        }

    @staticmethod
    def _encoder_public_outputs(state: dict[str, Any]) -> dict[str, Any]:
        text = state["text"]
        return {
            "encoder_outputs": {
                "pred_token_logits": state["grounding_logits"],
                "query_mask": state["dense_query_mask"],
                "spatial_coordinates": state["multiscale"].base_coordinates,
            },
            "pan_outputs": {
                "pred_token_logits": state["pan_logits"],
                "query_mask": state["dense_query_mask"],
                "spatial_coordinates": state["multiscale"].base_coordinates,
                "feature_shapes": state["feature_shapes"],
                "valid_ratios": state["multiscale"].valid_ratios,
            },
            "encoder_grounding_aux": [
                {"pred_token_logits": logits, "query_mask": state["dense_query_mask"]}
                for logits in state["intermediate_grounding_logits"]
            ],
            "text_offsets": text.offsets,
            "valid_token_mask": text.valid_token_mask,
            "text_attention_mask": text.attention_mask,
        }

    def forward_encoder(self, samples: NestedTensor, captions: list[str]) -> dict[str, Any]:
        """Train caption-token grounding without encoder box predictions."""
        return self._encoder_public_outputs(self._encode(samples, captions))

    def forward(
        self,
        samples: NestedTensor,
        captions: list[str],
        *,
        encoder_only: bool = False,
    ) -> dict[str, Any]:
        state = self._encode(samples, captions)
        if encoder_only:
            return self._encoder_public_outputs(state)
        multiscale = state["multiscale"]
        memory = state["memory"]

        queries = self.decoder.learned_queries(memory)
        decoded = self.decoder(
            queries.content, queries.query_pos, queries.query_mask,
            memory=memory,
            memory_padding_mask=multiscale.padding_mask,
            spatial_shapes=multiscale.spatial_shapes,
            level_start_index=multiscale.level_start_index,
            valid_ratios=multiscale.valid_ratios,
        )

        aux_outputs = [
            {
                "pred_boxes": boxes,
                "pred_objectness_logits": objectness_logits,
                "query_mask": queries.query_mask,
            }
            for boxes, objectness_logits in zip(
                decoded.boxes[:-1],
                decoded.objectness_logits[:-1],
            )
        ]

        return {
            **self._encoder_public_outputs(state),
            "pred_boxes": decoded.boxes[-1],
            "pred_objectness_logits": decoded.objectness_logits[-1],
            "query_mask": queries.query_mask,
            "aux_outputs": aux_outputs,
            "initial_reference_points": decoded.initial_reference_points,
        }
