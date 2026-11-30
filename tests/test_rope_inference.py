"""Regression coverage for the optional RoPE inference implementations."""
import math

import pytest
import torch

from src.ops import rope_ms_deform_attn as rope


@pytest.mark.parametrize("mode", ["fused_rope", "fused_key_qk"])
def test_cpu_and_training_remain_reference(monkeypatch, cpu_deformable, mode):
    torch.manual_seed(42)
    attention = rope.RoPEKeyAwareMultiScaleDeformableAttention(
        d_model=8, num_heads=2, num_levels=2, num_points=2,
    )
    inputs = dict(
        query=torch.rand(1, 3, 8), value=torch.rand(1, 8, 8),
        reference_points=torch.rand(1, 3, 2, 2),
        spatial_shapes=torch.tensor([[2, 3], [1, 2]]),
        level_start_index=torch.tensor([0, 6]),
    )
    monkeypatch.setattr(rope, "_ROPE_INFERENCE_MODE", "native")
    attention.eval()
    with torch.inference_mode():
        expected = attention(**inputs)
    state = {k: v.clone() for k, v in attention.state_dict().items()}
    rope.set_rope_inference_mode(mode)
    rope.rope_inference_stats(reset=True)

    def unexpected():
        pytest.fail("Optional Triton kernel loaded for a CPU fallback.")

    monkeypatch.setattr(rope, "_load_sampled_key_dot", unexpected)
    with torch.inference_mode():
        actual = attention(**inputs)
    assert torch.equal(expected, actual)
    stats = rope.rope_inference_stats()
    assert stats["calls"]["native"] == stats["fallback_calls"] == 1
    attention.train()
    attention(**inputs).sum().backward()
    assert attention.query_projection.weight.grad is not None
    assert all(torch.equal(v, state[k]) for k, v in attention.state_dict().items())


@pytest.fixture
def gb10_fp32():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    if not rope._validated_cuda_device(device):
        pytest.skip("The optimized kernel is validated only on GB10")
    pytest.importorskip("triton")
    old_precision = torch.get_float32_matmul_precision()
    old_mm = torch.backends.cuda.matmul.allow_tf32
    old_conv = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield device
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_mm
        torch.backends.cudnn.allow_tf32 = old_conv


@pytest.mark.parametrize("queries", [300, 10164])
def test_fused_key_scores_match_reference(gb10_fp32, queries):
    from src.ops.rope_key_qk_triton import sampled_key_dot
    torch.manual_seed(42)
    device = gb10_fp32
    shapes = torch.tensor([[88, 88], [44, 44], [22, 22]], device=device)
    starts = torch.tensor([0, 7744, 9680], device=device)
    key = torch.randn(1, 10164, 8, 32, device=device)
    query = torch.randn(1, queries, 8, 32, device=device)
    loc = torch.rand(1, queries, 8, 3, 4, 2, device=device)
    loc.reshape(-1, 2)[:7] = torch.tensor(
        [[-.2, .5], [1.2, .5], [0., 0.], [1., 1.],
         [-.001, .5], [1.001, .5], [.5, .5]], device=device,
    )
    qc = torch.rand(1, queries, 3, 2, device=device)
    kc = loc.clone()
    rotary = rope.AxialRoPE2D(32).to(device)
    with torch.inference_mode():
        sampled = rope._sample_multiscale_projected_features(key, shapes, loc)
        expected = rope.rotary_dot(
            query[:, :, :, None, None, :], sampled,
            qc[:, :, None, :, None, :], kc, rotary.inv_freq, rotary.coordinate_scale,
        ) / math.sqrt(32)
        actual = sampled_key_dot(
            key, query, shapes, starts, loc, qc, kc,
            rotary.inv_freq, rotary.coordinate_scale,
        ) / math.sqrt(32)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("reference_dim", [2, 4])
def test_optimized_attention_dispatch_and_output(monkeypatch, gb10_fp32, reference_dim):
    if rope._load_sampled_key_dot() is None:
        pytest.skip("Triton CUDA primitives are unavailable")
    rope.require_mmcv_primitives()
    device = gb10_fp32
    torch.manual_seed(42)
    attention = rope.RoPEKeyAwareMultiScaleDeformableAttention(
        d_model=256, num_heads=8, num_levels=3, num_points=4,
    ).to(device).eval()
    reference = torch.rand(1, 300, 3, reference_dim, device=device)
    if reference_dim == 4:
        reference[..., 2:] *= .1
    inputs = dict(
        query=torch.randn(1, 300, 256, device=device),
        value=torch.randn(1, 10164, 256, device=device),
        reference_points=reference,
        spatial_shapes=torch.tensor([[88, 88], [44, 44], [22, 22]], device=device),
        level_start_index=torch.tensor([0, 7744, 9680], device=device),
        valid_ratios=torch.ones(1, 3, 2, device=device),
    )
    monkeypatch.setattr(rope, "_ROPE_INFERENCE_MODE", "native")
    with torch.inference_mode():
        expected = attention(**inputs)
        for mode in ("fused_rope", "fused_key_qk"):
            rope.set_rope_inference_mode(mode)
            rope.rope_inference_stats(reset=True)
            actual = attention(**inputs)
            stats = rope.rope_inference_stats()
            assert stats["calls"][mode] == 1 and stats["fallback_calls"] == 0
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
