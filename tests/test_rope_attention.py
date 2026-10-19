"""Test rotary coordinate contracts and decoder attention interfaces. Skip the compiled-operator
check when MMCV is unavailable.
"""
from __future__ import annotations

import inspect

import pytest
import torch

from src.models.transformer.decoder import DecoderLayer, DeformableDecoder
from src.ops.rope_ms_deform_attn import (
    AxialRoPE2D,
    RoPEKeyAwareMultiScaleDeformableAttention,
    require_mmcv_primitives,
)


def test_axial_rope_preserves_norm_and_relative_position():
    rope = AxialRoPE2D(32, theta=100.0, coordinate_scale=88.0)
    x = torch.randn(2, 5, 4, 32)
    coords = torch.rand(2, 5, 1, 2)
    assert torch.allclose(
        x.norm(dim=-1),
        rope(x, coords).norm(dim=-1),
        atol=1e-5,
        rtol=1e-5,
    )

    q = torch.randn(1, 1, 32)
    k = torch.randn(1, 1, 32)
    q_pos = torch.tensor([[[0.20, 0.30]]])
    k_pos = torch.tensor([[[0.55, 0.60]]])
    shift = torch.tensor([[[0.10, -0.05]]])
    score_a = (rope(q, q_pos) * rope(k, k_pos)).sum()
    score_b = (rope(q, q_pos + shift) * rope(k, k_pos + shift)).sum()
    assert torch.allclose(score_a, score_b, atol=2e-4, rtol=2e-4)


def test_corrected_qk_rope_and_standard_decoder_self_attention_contracts():
    rope_source = inspect.getsource(RoPEKeyAwareMultiScaleDeformableAttention.forward)
    for term in (
        "sampling_locations",
        "sampled_keys",
        "rotated_queries",
        "rotated_keys",
        "qk_logits",
        "deform_function.apply",
        "deform_pytorch",
    ):
        assert term in rope_source

    decoder_source = inspect.getsource(DecoderLayer)
    assert "nn.MultiheadAttention" in decoder_source
    assert "key_padding_mask=~query_mask" in decoder_source
    assert "DeformableQuerySelfAttention" not in decoder_source
    assert "self_points" not in inspect.signature(DeformableDecoder.__init__).parameters


def test_official_mmcv_value_aggregation_is_available_or_skipped():
    try:
        function, pytorch_reference = require_mmcv_primitives()
    except ImportError:
        pytest.skip("Compiled/full MMCV deformable primitives are not installed here.")
    assert function.__module__.startswith("mmcv.")
    assert pytorch_reference.__module__.startswith("mmcv.")
