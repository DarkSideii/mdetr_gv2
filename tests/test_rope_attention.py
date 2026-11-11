import math
from copy import deepcopy
from importlib.util import find_spec

import pytest
import torch

from src.ops.rope_ms_deform_attn import (
    AxialRoPE2D,
    RoPEKeyAwareMultiScaleDeformableAttention,
    _sample_multiscale_projected_features,
    require_mmcv_primitives,
)


def make_attention(*, levels=2, points=2, heads=2):
    return RoPEKeyAwareMultiScaleDeformableAttention(
        d_model=heads * 4, num_heads=heads, num_levels=levels,
        num_points=points, rope_theta=100.0, rope_scale=8.0,
    )


def attention_inputs(reference_dim=2):
    references = torch.full((2, 3, 2, reference_dim), 0.5)
    if reference_dim == 4:
        references[..., 2:] = 0.4
    return {
        "query": torch.randn(2, 3, 8),
        "value": torch.randn(2, 16, 8),
        "key": torch.randn(2, 16, 8),
        "reference_points": references,
        "spatial_shapes": torch.tensor([[3, 4], [2, 2]]),
        "level_start_index": torch.tensor([0, 12]),
        "key_padding_mask": torch.tensor([[False] * 15 + [True]] * 2),
        "valid_ratios": torch.tensor([[[0.75, 1.0], [1.0, 1.0]]] * 2),
    }


def test_axial_rope_preserves_norm_and_relative_position():
    torch.manual_seed(1)
    rope = AxialRoPE2D(32, theta=100.0, coordinate_scale=88.0)
    x = torch.randn(2, 5, 4, 32)
    coordinates = torch.rand(2, 5, 1, 2)
    torch.testing.assert_close(rope(x, torch.zeros_like(coordinates)), x)
    torch.testing.assert_close(rope(x, coordinates).norm(dim=-1), x.norm(dim=-1))
    q, k = torch.randn(1, 1, 32), torch.randn(1, 1, 32)
    q_pos, k_pos = torch.tensor([[[0.20, 0.30]]]), torch.tensor([[[0.55, 0.60]]])
    shift = torch.tensor([[[0.10, -0.05]]])
    score = (rope(q, q_pos) * rope(k, k_pos)).sum()
    translated = (rope(q, q_pos + shift) * rope(k, k_pos + shift)).sum()
    torch.testing.assert_close(score, translated, atol=2e-4, rtol=2e-4)
    assert not torch.isclose(score, (rope(q, q_pos) * rope(k, k_pos + shift)).sum())


def test_axial_rope_rotates_x_and_y_pairs_at_expected_frequencies():
    rope = AxialRoPE2D(8, theta=100.0, coordinate_scale=2.0)
    features = torch.tensor([[1.0, 0.0] * 4])
    angles = torch.tensor([0.5, 0.05, 1.0, 0.1])
    expected = torch.stack((angles.cos(), angles.sin()), -1).flatten().unsqueeze(0)
    torch.testing.assert_close(rope(features, torch.tensor([[0.25, 0.5]])), expected)


def test_sampled_keys_preserve_batch_head_query_and_level_order():
    shapes = torch.tensor([[2, 3], [1, 2]])
    features = torch.empty(2, 8, 3, 4)
    locations = torch.empty(2, 2, 3, 2, 1, 2)
    expected = torch.empty(2, 2, 3, 2, 1, 4)
    for batch in range(2):
        for head in range(3):
            start = 0
            for level, (height, width) in enumerate(shapes.tolist()):
                for row in range(height):
                    for col in range(width):
                        features[batch, start + row * width + col, head] = (
                            1000 * batch + 100 * head + 10 * level
                            + 3 * row + col + torch.arange(4) / 10
                        )
                for query in range(2):
                    row, col = (batch + query) % height, (head + query) % width
                    locations[batch, query, head, level, 0] = torch.tensor(
                        [(col + 0.5) / width, (row + 0.5) / height],
                    )
                    expected[batch, query, head, level, 0] = features[
                        batch, start + row * width + col, head,
                    ]
                start += height * width
    actual = _sample_multiscale_projected_features(features, shapes, locations)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-6)


@pytest.mark.parametrize("reference_dim", [2, 4])
def test_offsets_use_pixel_units_for_points_and_box_units_for_boxes(reference_dim):
    attention = make_attention()
    with torch.no_grad():
        attention.sampling_offsets.bias.copy_(torch.tensor([1.0, 2.0]).repeat(8))
    query = torch.zeros(1, 1, 8)
    shapes = torch.tensor([[4, 8], [2, 4]])
    references = torch.tensor([[[[0.25, 0.5], [0.5, 0.25]]]])
    if reference_dim == 4:
        references = torch.cat((references, torch.tensor([[[[0.4, 0.2], [0.2, 0.6]]]])), -1)
    offsets, locations = attention._sampling_locations(query, references, shapes)
    center = references[:, :, None, :, None, :2]
    if reference_dim == 2:
        expected = center + offsets / torch.tensor([[[[[[8, 4]], [[4, 2]]]]]])
    else:
        expected = center + offsets * references[:, :, None, :, None, 2:] / 4
        larger = references.clone()
        larger[..., 2:] *= 2
        _, larger_locations = attention._sampling_locations(query, larger, shapes)
        torch.testing.assert_close(larger_locations - center, 2 * (locations - center))
    torch.testing.assert_close(locations, expected)


def test_rope_query_and_sample_coordinates_share_unpadded_frame():
    ratios = torch.tensor([[[0.5, 0.75], [0.25, 1.0]]])
    physical = torch.tensor([0.4, 0.6])
    points = (ratios * physical).unsqueeze(1)
    samples = points[:, :, None, :, None, :].expand(1, 1, 2, 2, 3, 2)
    transform = RoPEKeyAwareMultiScaleDeformableAttention._physical_coordinates
    torch.testing.assert_close(transform(points, ratios), physical.expand_as(points))
    torch.testing.assert_close(transform(samples, ratios), physical.expand_as(samples))


def test_sampled_keys_and_rope_determine_value_weights(cpu_deformable):
    attention = make_attention(levels=1, points=2, heads=1)
    with torch.no_grad():
        for projection in (attention.query_projection, attention.key_projection,
                           attention.value_projection, attention.output_projection):
            projection.weight.copy_(torch.eye(4))
            projection.bias.zero_()
        attention.sampling_offsets.bias.copy_(torch.tensor([-0.5, 0.0, 0.5, 0.0]))
    inputs = {
        "query": torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
        "key": torch.tensor([[[2.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]]),
        "value": torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]]),
        "reference_points": torch.tensor([[[[0.5, 0.5]]]]),
        "spatial_shapes": torch.tensor([[1, 2]]), "level_start_index": torch.tensor([0]),
    }
    # Samples sit a quarter-image from the reference, so relative rotation is +/-2.
    logits = torch.tensor([2 * math.cos(2), -math.cos(2)]) / 2
    expected = (logits.softmax(0)[:, None] * inputs["value"][0]).sum(0)
    output = attention(**inputs)
    torch.testing.assert_close(output[0, 0], expected)
    assert not torch.allclose(output[0, 0], inputs["value"].mean(1)[0])
    swapped = attention(**{**inputs, "key": inputs["key"].flip(1)})
    assert not torch.allclose(output, swapped)
    padded = attention(**{
        **inputs,
        "key": torch.cat((inputs["key"], torch.zeros(1, 2, 4)), 1),
        "value": torch.cat((inputs["value"], torch.zeros(1, 2, 4)), 1),
        "reference_points": torch.tensor([[[[0.25, 0.5]]]]),
        "spatial_shapes": torch.tensor([[1, 4]]),
        "valid_ratios": torch.tensor([[[0.5, 1.0]]]),
        "key_padding_mask": torch.tensor([[False, False, True, True]]),
    })
    torch.testing.assert_close(padded, output)


@pytest.mark.parametrize("reference_dim", [2, 4])
def test_padding_is_inert_and_attention_has_finite_gradients(cpu_deformable, reference_dim):
    torch.manual_seed(4)
    attention = make_attention()
    inputs = attention_inputs(reference_dim)
    for name in ("query", "key", "value", "reference_points"):
        inputs[name].requires_grad_()
    output = attention(**inputs)
    changed = dict(inputs)
    for name in ("key", "value"):
        changed[name] = inputs[name].detach().clone()
        changed[name][inputs["key_padding_mask"]] = 10000
    torch.testing.assert_close(output, attention(**changed))
    output.square().mean().backward()
    for name in ("query", "key", "value", "reference_points"):
        gradient = inputs[name].grad
        assert gradient is not None and torch.isfinite(gradient).all(), name
        assert torch.count_nonzero(gradient), name
    for name in ("key", "value"):
        assert torch.count_nonzero(inputs[name].grad[inputs["key_padding_mask"]]) == 0
    for projection in (attention.query_projection, attention.key_projection,
                       attention.sampling_offsets, attention.attention_weights):
        assert torch.isfinite(projection.weight.grad).all()
        assert torch.count_nonzero(projection.weight.grad)


@pytest.mark.parametrize("reference_dim", [2, 4])
def test_real_mmcv_cuda_matches_cpu_forward_and_backward(reference_dim):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable; compiled MMCV forward/backward requires a GPU.")
    if find_spec("mmcv") is None:
        pytest.skip("MMCV is not installed; compiled deformable attention cannot run.")
    require_mmcv_primitives()
    torch.manual_seed(9)
    cpu = make_attention()
    gpu = deepcopy(cpu).cuda()
    cpu_inputs = attention_inputs(reference_dim)
    cpu_inputs["reference_points"][..., :2].uniform_(0.35, 0.65)
    gpu_inputs = {name: tensor.clone().cuda() for name, tensor in cpu_inputs.items()}
    differentiable = ("query", "key", "value", "reference_points")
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
        torch.testing.assert_close(
            gpu_inputs[name].grad.cpu(), cpu_inputs[name].grad, atol=5e-5, rtol=5e-4,
        )
    for cpu_parameter, gpu_parameter in zip(cpu.parameters(), gpu.parameters()):
        torch.testing.assert_close(
            gpu_parameter.grad.cpu(), cpu_parameter.grad, atol=5e-5, rtol=5e-4,
        )

