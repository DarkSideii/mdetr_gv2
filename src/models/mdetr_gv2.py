"""Caption-span extraction, text-guided PAN fusion, and phrase-scored box prediction."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from ..data.collate import NestedTensor
from ..data.phrase_token_targets import (
    build_span_targets, decode_candidate_spans, decode_spans, pool_spans,
)
from .backbone import CSPDarknetBackbone
from .fusion import PANNeck
from .grounding import CaptionSpanPredictor
from .text import FrozenCLIPTextEncoder
from .transformer import LearnedPointDecoder, DeformableVisualEncoder
from .transformer.multiscale import flatten_multiscale, unflatten_multiscale


class MDETRGv2(nn.Module):
    """Fuse selected caption phrases into spatial features for learned-query detection."""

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
        max_candidate_spans: int = 8,
        min_span_confidence: float = 0.25,
    ) -> None:
        super().__init__()
        if isinstance(num_queries, bool) or not isinstance(num_queries, int) or num_queries < 1:
            raise ValueError("num_queries must be a positive integer.")
        if num_feature_levels != 3:
            raise ValueError("MDETR-Gv2 only supports P3/P4/P5.")
        self.max_candidate_spans = max_candidate_spans
        self.min_span_confidence = min_span_confidence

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
        self.encoder = DeformableVisualEncoder(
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
        self.span_predictor = CaptionSpanPredictor(d_model)
        self.region_text_logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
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
        self.load_state_dict(state, strict=True)

    def _encode(
        self,
        samples: NestedTensor,
        captions: list[str],
        phrase_spans: list[torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        text = self.text(captions, samples.tensors.device)
        span_logits = self.span_predictor(text.token_features)
        predicted_spans = decode_spans(span_logits, text.valid_token_mask)
        candidate_spans = decode_candidate_spans(
            span_logits, text.valid_token_mask,
            max_candidate_spans=self.max_candidate_spans,
            min_span_confidence=self.min_span_confidence,
        )
        fusion_spans = candidate_spans
        if phrase_spans is not None:
            _, annotated = build_span_targets(
                [{"phrase_spans": spans} for spans in phrase_spans], text.offsets, text.valid_token_mask,
            )
            fusion_spans = [torch.unique(spans, dim=0) for spans in annotated]
        phrase_features, phrase_mask = pool_spans(text.token_features, fusion_spans)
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
        )
        fused_pyramid = self.pan_neck(
            unflatten_multiscale(encoded, visual_pyramid), phrase_features, phrase_mask,
        )
        memory = torch.cat([feature.flatten(2).transpose(1, 2) for feature in fused_pyramid], dim=1)
        memory = memory.masked_fill(multiscale.padding_mask.unsqueeze(-1), 0.0)
        return {
            "text": text,
            "multiscale": multiscale,
            "memory": memory,
            "span_logits": span_logits,
            "pred_spans": predicted_spans,
            "candidate_spans": candidate_spans,
            "phrase_features": phrase_features,
            "phrase_mask": phrase_mask,
            "pan_features": fused_pyramid,
            "region_text_scale": self.region_text_logit_scale.clamp(max=math.log(100.0)).exp(),
        }

    @staticmethod
    def _encoder_public_outputs(state: dict[str, Any]) -> dict[str, Any]:
        text = state["text"]
        return {
            "span_logits": state["span_logits"],
            "pred_spans": state["pred_spans"],
            "candidate_spans": state["candidate_spans"],
            "text_features": text.token_features,
            "pan_outputs": {
                "features": state["pan_features"],
                "valid_ratios": state["multiscale"].valid_ratios,
            },
            "region_text_scale": state["region_text_scale"],
            "text_offsets": text.offsets,
            "valid_token_mask": text.valid_token_mask,
        }

    def forward_encoder(
        self, samples: NestedTensor, captions: list[str], *,
        phrase_spans: list[torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        return self.forward(samples, captions, encoder_only=True, phrase_spans=phrase_spans)

    def forward(
        self,
        samples: NestedTensor,
        captions: list[str],
        *,
        encoder_only: bool = False,
        phrase_spans: list[torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        if phrase_spans is not None and (not encoder_only or not self.training):
            raise ValueError("Annotated phrase spans are only accepted during Phase 1 training.")
        state = self._encode(samples, captions, phrase_spans)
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
            phrase_features=state["phrase_features"],
            phrase_mask=state["phrase_mask"],
        )

        aux_outputs = [
            {
                "pred_boxes": boxes,
                "pred_phrase_logits": phrase_logits,
                "phrase_mask": state["phrase_mask"],
                "query_mask": queries.query_mask,
            }
            for boxes, phrase_logits in zip(
                decoded.boxes[:-1],
                decoded.phrase_logits[:-1],
            )
        ]

        return {
            **self._encoder_public_outputs(state),
            "pred_boxes": decoded.boxes[-1],
            "pred_phrase_logits": decoded.phrase_logits[-1],
            "phrase_mask": state["phrase_mask"],
            "query_mask": queries.query_mask,
            "aux_outputs": aux_outputs,
            "initial_reference_points": decoded.initial_reference_points,
        }
