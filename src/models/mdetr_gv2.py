from __future__ import annotations

from typing import Any

import torch
from torch import nn

from mdetr_gv2.data.collate import NestedTensor
from mdetr_gv2.models.backbone import CSPDarknetBackbone
from mdetr_gv2.models.fusion import TextGuidedPAN
from mdetr_gv2.models.heads import EncoderProposalHead, SoftTokenHead
from mdetr_gv2.models.queries import DynamicQuerySelector
from mdetr_gv2.models.text import FrozenCLIPTextEncoder
from mdetr_gv2.models.transformer import DeformableDecoder, DeformableMultimodalEncoder
from mdetr_gv2.models.transformer.multiscale import flatten_multiscale


class MDETRGv2(nn.Module):
    """CSPDarknet + frozen CLIP + text-guided PAN + deformable encoder/decoder."""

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
        encoder_layers: int,
        decoder_layers: int,
        encoder_points: int,
        decoder_self_points: int,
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
    ) -> None:
        super().__init__()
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
        self.fusion = TextGuidedPAN(self.backbone.out_channels, d_model)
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
        self.soft_token_head = SoftTokenHead(d_model)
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
            self_points=decoder_self_points,
            cross_points=decoder_cross_points,
            num_layers=decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            position_mode=position_mode,
            rope_base=rope_base,
            rope_scale=rope_scale,
        )

    def forward(
        self,
        samples: NestedTensor,
        captions: list[str],
    ) -> dict[str, Any]:
        text = self.text(captions, samples.tensors.device)
        visual_features = self.backbone(samples.tensors)
        fused = self.fusion(
            visual_features,
            text.token_features,
            text.attention_mask,
        )
        multiscale = flatten_multiscale(fused, samples.mask)
        memory = self.encoder(
            multiscale.memory,
            base_coordinates=multiscale.base_coordinates,
            reference_points=multiscale.reference_points,
            spatial_shapes=multiscale.spatial_shapes,
            level_start_index=multiscale.level_start_index,
            memory_padding_mask=multiscale.padding_mask,
            text_tokens=text.token_features,
            text_attention_mask=text.attention_mask,
        )

        token_logits = self.soft_token_head(memory, text.token_features)
        objectness_logits, proposal_boxes = self.proposal_head(
            memory,
            multiscale.base_coordinates,
        )
        queries = self.query_selector(
            memory=memory,
            proposal_boxes=proposal_boxes,
            token_logits=token_logits,
            objectness_logits=objectness_logits,
            memory_padding_mask=multiscale.padding_mask,
            valid_token_mask=text.valid_token_mask,
        )

        decoder_boxes = self.decoder(
            queries.content,
            queries.reference_boxes,
            queries.query_mask,
            memory=memory,
            memory_padding_mask=multiscale.padding_mask,
            spatial_shapes=multiscale.spatial_shapes,
            level_start_index=multiscale.level_start_index,
            valid_ratios=multiscale.valid_ratios,
        )

        aux_outputs = [
            {
                "pred_boxes": boxes,
                "pred_token_logits": queries.token_logits,
                "query_mask": queries.query_mask,
                "pred_seed_scores": queries.seed_scores,
            }
            for boxes in decoder_boxes[:-1]
        ]

        return {
            "pred_boxes": decoder_boxes[-1],
            "pred_token_logits": queries.token_logits,
            "pred_seed_scores": queries.seed_scores,
            "pred_objectness": queries.objectness_logits,
            "query_mask": queries.query_mask,
            "aux_outputs": aux_outputs,
            "encoder_outputs": {
                "pred_boxes": queries.reference_boxes,
                "pred_token_logits": queries.token_logits,
                "pred_objectness": queries.objectness_logits,
                "query_mask": queries.query_mask,
            },
            "text_offsets": text.offsets,
            "valid_token_mask": text.valid_token_mask,
            "text_attention_mask": text.attention_mask,
        }
