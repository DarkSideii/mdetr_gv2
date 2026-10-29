"""Assemble the visual backbone, text tower, multimodal encoder, and grounding decoder. Accept
only images and captions for detector inference.
"""
from __future__ import annotations

from typing import Any

from torch import nn

from ..data.collate import NestedTensor
from .backbone import CSPDarknetBackbone
from .fusion import VisualPAN
from .heads import EncoderBoxHead
from .text import FrozenCLIPTextEncoder
from .transformer import LearnedPointDecoder, DeformableMultimodalEncoder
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
        self.proposal_head = EncoderBoxHead(d_model)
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
        """Strictly restore this decoder, or transfer only a Phase 1 encoder."""
        state = checkpoint["model"]
        if allow_encoder_pretrain and checkpoint.get("phase") == "encoder_pretrain":
            current = self.state_dict()
            encoder = {key: value for key, value in state.items() if not key.startswith("decoder.")}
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
            # Decoder tensors remain freshly initialized, including the new box semantics.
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
        proposal_boxes = self.proposal_head(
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

        queries = self.decoder.learned_queries(memory)
        decoded = self.decoder(
            queries.content, queries.query_pos, queries.query_mask,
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
        outputs["initial_reference_points"] = decoded.initial_reference_points
        return outputs
