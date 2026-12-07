# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Wrapper contracts on CPU, plus unpatched MMCV CUDA forward/backward parity."""
from importlib.util import find_spec

import pytest
import torch
from conftest import CPUReferenceDeformableAttention

from src.ops import official_ms_deform_attn
from src.ops.official_ms_deform_attn import OfficialMultiScaleDeformableAttention


def make_attention(*, levels=2, points=2, heads=2):
    return OfficialMultiScaleDeformableAttention(
        d_model=heads * 4, num_heads=heads, num_levels=levels, num_points=points,
    )


def attention_inputs(reference_dim=2):
    references = torch.full((2, 3, 2, reference_dim), 0.5)
    if reference_dim == 4:
        references[..., 2:] = 0.4
    return {
        "query": torch.randn(2, 3, 8),
        "value": torch.randn(2, 16, 8),
        "reference_points": references,
        "spatial_shapes": torch.tensor([[3, 4], [2, 2]]),
        "level_start_index": torch.tensor([0, 12]),
        "key_padding_mask": torch.tensor([[False] * 15 + [True]] * 2),
    }


@pytest.mark.parametrize("reference_dim", [2, 4])
def test_wrapper_keeps_residual_and_dropout_outside_operator(cpu_deformable, reference_dim):
    attention = make_attention(levels=1, heads=1)
    with torch.no_grad():
        for projection in (attention.attention.value_proj, attention.attention.output_proj):
            projection.weight.copy_(torch.eye(4))
            projection.bias.zero_()
        distance = 0.5 if reference_dim == 2 else 1.0
        attention.sampling_offsets.bias.copy_(torch.tensor([-distance, 0., distance, 0.]))
    references = torch.tensor([[[[0.5, 0.5]]]])
    if reference_dim == 4:
        references = torch.cat((references, torch.ones_like(references)), -1)
    inputs = {
        "query": torch.full((1, 1, 4), 9.0),
        "value": torch.tensor([[[1., 0., 0., 0.], [0., 2., 0., 0.]]]),
        "reference_points": references,
        "spatial_shapes": torch.tensor([[1, 2]]),
        "level_start_index": torch.tensor([0]),
    }
    output = attention(**inputs)
    torch.testing.assert_close(output, torch.tensor([[[0.5, 1., 0., 0.]]]))
    assert attention.attention.dropout.p == 0
    padded = attention(**inputs, key_padding_mask=torch.tensor([[False, True]]))
    torch.testing.assert_close(padded, torch.tensor([[[0.5, 0., 0., 0.]]]))


@pytest.mark.parametrize("reference_dim", [2, 4])
def test_padding_is_inert_and_sampling_has_finite_gradients(cpu_deformable, reference_dim):
    torch.manual_seed(4)
    attention = make_attention()
    # At initialization both query projections are zero; perturb them to exercise
    # the learned query-to-sampling paths as well as the value/reference paths.
    with torch.no_grad():
        attention.sampling_offsets.weight.normal_(std=0.02)
        attention.attention_weights.weight.normal_(std=0.1)
    inputs = attention_inputs(reference_dim)
    differentiable = ("query", "value", "reference_points")
    for name in differentiable:
        inputs[name].requires_grad_()
    output = attention(**inputs)
    changed = inputs["value"].detach().clone()
    changed[inputs["key_padding_mask"]] = 10000
    torch.testing.assert_close(output, attention(**{**inputs, "value": changed}))
    output.square().mean().backward()
    for name in differentiable:
        gradient = inputs[name].grad
        assert gradient is not None and torch.isfinite(gradient).all(), name
        assert torch.count_nonzero(gradient), name
    assert torch.count_nonzero(inputs["value"].grad[inputs["key_padding_mask"]]) == 0
    for parameter in attention.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad)


@pytest.mark.parametrize("reference_dim", [2, 4])
def test_real_mmcv_cuda_matches_independent_cpu_forward_and_backward(monkeypatch, reference_dim):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable; compiled MMCV forward/backward requires a GPU.")
    if find_spec("mmcv") is None:
        pytest.skip("MMCV is not installed; compiled deformable attention cannot run.")
    official_ms_deform_attn.require_mmcv_operator()
    torch.manual_seed(9)
    # Construct the production operator before installing any CPU test double.
    gpu = make_attention().cuda()
    assert torch.count_nonzero(gpu.attention_weights.weight) == 0
    assert torch.count_nonzero(gpu.attention_weights.bias) == 0
    with torch.no_grad():
        gpu.sampling_offsets.weight.normal_(std=0.02)
        gpu.attention_weights.weight.normal_(std=0.1)
    with monkeypatch.context() as patch:
        patch.setattr(official_ms_deform_attn, "require_mmcv_operator",
                      lambda: CPUReferenceDeformableAttention)
        cpu = make_attention()
    cpu.load_state_dict({name: value.cpu() for name, value in gpu.state_dict().items()}, strict=True)
    cpu_inputs = attention_inputs(reference_dim)
    cpu_inputs["reference_points"][..., :2].uniform_(0.35, 0.65)
    gpu_inputs = {name: tensor.clone().cuda() for name, tensor in cpu_inputs.items()}
    differentiable = ("query", "value", "reference_points")
    for name in differentiable:
        cpu_inputs[name].requires_grad_()
        gpu_inputs[name].requires_grad_()
    expected = cpu(**cpu_inputs)
    actual = gpu(**gpu_inputs)
    torch.testing.assert_close(actual.cpu(), expected, atol=3e-5, rtol=3e-4)
    expected.square().sum().backward()
    actual.square().sum().backward()
    torch.cuda.synchronize()
    for name in differentiable:
        torch.testing.assert_close(gpu_inputs[name].grad.cpu(), cpu_inputs[name].grad,
                                   atol=5e-5, rtol=5e-4)
    for name, cpu_parameter in cpu.named_parameters():
        gpu_parameter = dict(gpu.named_parameters())[name]
        torch.testing.assert_close(gpu_parameter.grad.cpu(), cpu_parameter.grad,
                                   atol=5e-5, rtol=5e-4)
