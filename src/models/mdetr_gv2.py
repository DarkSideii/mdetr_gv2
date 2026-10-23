"""Assemble the visual backbone, text tower, multimodal encoder, and grounding decoder. Accept
only images and captions for detector inference.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..data.collate import NestedTensor
from .backbone import CSPDarknetBackbone
from .fusion import VisualPAN
from .heads import EncoderProposalHead
from .queries import DynamicQuerySelector
from .queries.learned_queries import LearnedQueryInitializer
from .text import FrozenCLIPTextEncoder
from .transformer import DeformableDecoder, DeformableMultimodalEncoder
from .transformer.multiscale import flatten_multiscale


class MDETRGv2(nn.Module):
    """Open-vocabulary caption grounding with encoder-side predicted phrase fusion."""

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
        max_queries: int,
        min_queries: int,
        query_threshold: float,
        per_token_seed: int,
        query_mode: str = "dynamic",
    ) -> None:
        super().__init__()
        if query_mode not in {"dynamic", "learned"}:
            raise ValueError("query_mode must be dynamic or learned.")
        self.query_mode = query_mode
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
        self.fusion = VisualPAN(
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
        self.proposal_head = EncoderProposalHead(d_model)
        self.query_selector = DynamicQuerySelector(
            max_queries=max_queries,
            min_queries=min_queries,
            score_threshold=query_threshold,
            per_token_seed=per_token_seed,
        )
        self.decoder = DeformableDecoder(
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
        if query_mode == "learned":
            # Under decoder.* so Phase 2 unfreezes and optimizes both embeddings.
            # Do not consume extra RNG state for shared Phase 1 initialization.
            with torch.random.fork_rng(devices=[]):
                self.decoder.learned_queries = LearnedQueryInitializer(d_model)

    def _encode(
        self,
        samples: NestedTensor,
        captions: list[str],
    ) -> dict[str, Any]:
        text = self.text(captions, samples.tensors.device)
        visual_features = self.backbone(samples.tensors)
        visual_pyramid = self.fusion(visual_features)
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
        objectness_logits, proposal_boxes = self.proposal_head(
            encoded.memory,
            multiscale.base_coordinates,
        )
        dense_query_mask = ~multiscale.padding_mask

        return {
            "text": text,
            "multiscale": multiscale,
            "memory": encoded.memory,
            "grounding_logits": encoded.grounding_logits,
            "intermediate_grounding_logits": encoded.intermediate_grounding_logits,
            "objectness_logits": objectness_logits,
            "proposal_boxes": proposal_boxes,
            "dense_query_mask": dense_query_mask,
        }

    @staticmethod
    def _encoder_public_outputs(state: dict[str, Any]) -> dict[str, Any]:
        text = state["text"]
        return {
            "encoder_outputs": {
                "pred_boxes": state["proposal_boxes"],
                "pred_token_logits": state["grounding_logits"],
                "pred_objectness": state["objectness_logits"],
                "query_mask": state["dense_query_mask"],
            },
            "encoder_grounding_aux": [
                {
                    "pred_token_logits": logits,
                    "query_mask": state["dense_query_mask"],
                }
                for logits in state["intermediate_grounding_logits"]
            ],
            "text_offsets": text.offsets,
            "valid_token_mask": text.valid_token_mask,
            "text_attention_mask": text.attention_mask,
        }

    def forward_encoder(
        self,
        samples: NestedTensor,
        captions: list[str],
    ) -> dict[str, Any]:
        """Run only the visual/text path, multimodal encoder, and dense heads."""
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
        text = state["text"]
        multiscale = state["multiscale"]
        memory = state["memory"]

        if self.query_mode == "learned":
            queries = self.decoder.learned_queries(memory)
        else:
            queries = self.query_selector(
                memory=memory,
                proposal_boxes=state["proposal_boxes"],
                token_logits=state["grounding_logits"],
                objectness_logits=state["objectness_logits"],
                memory_padding_mask=multiscale.padding_mask,
                valid_token_mask=text.valid_token_mask,
            )
        decoded = self.decoder(
            queries.content,
            queries.reference_boxes,
            queries.query_mask,
            memory=memory,
            memory_padding_mask=multiscale.padding_mask,
            spatial_shapes=multiscale.spatial_shapes,
            level_start_index=multiscale.level_start_index,
            valid_ratios=multiscale.valid_ratios,
            text_tokens=text.token_features,
            valid_token_mask=text.valid_token_mask,
        )

        aux_outputs = [
            {
                "pred_boxes": boxes,
                "pred_token_logits": grounding_logits,
                "query_mask": queries.query_mask,
            }
            for boxes, grounding_logits in zip(
                decoded.boxes[:-1],
                decoded.grounding_logits[:-1],
            )
        ]

        outputs = self._encoder_public_outputs(state)
        outputs.update(
            {
                "pred_boxes": decoded.boxes[-1],
                "pred_token_logits": decoded.grounding_logits[-1],
                "query_mask": queries.query_mask,
                "aux_outputs": aux_outputs,
            }
        )
        if self.query_mode == "dynamic":
            for auxiliary in aux_outputs:
                auxiliary["pred_seed_scores"] = queries.seed_scores
            outputs.update({
                "pred_seed_scores": queries.seed_scores,
                "pred_grounding_confidence": queries.grounding_confidence,
                "pred_objectness": queries.objectness_logits,
                "selected_encoder_indices": queries.indices,
                "selected_encoder_token_logits": queries.encoder_token_logits,
            })
        else:
            # Diagnostic provenance, not selected encoder seeds or fake scores.
            outputs["initial_reference_boxes"] = queries.reference_boxes
        return outputs
