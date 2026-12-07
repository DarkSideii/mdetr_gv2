# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec

import pytest
import torch

from src.models.transformer.point_decoder import LearnedPointDecoder
from src.ops.official_ms_deform_attn import require_mmcv_operator


def make_decoder(queries=5):
    return LearnedPointDecoder(
        d_model=16, num_heads=2, num_levels=2, cross_points=2,
        num_layers=3, dim_feedforward=32, dropout=0.0,
        num_queries=queries,
    )


def decoder_inputs(decoder, device="cpu"):
    memory = torch.randn(2, 20, 16, device=device)
    queries = decoder.learned_queries(memory)
    return {
        "query": queries.content, "query_pos": queries.query_pos, "query_mask": queries.query_mask,
        "memory": memory,
        "memory_padding_mask": torch.zeros(2, 20, dtype=torch.bool, device=device),
        "spatial_shapes": torch.tensor([[4, 4], [2, 2]], device=device),
        "level_start_index": torch.tensor([0, 16], device=device),
        "valid_ratios": torch.tensor([[[1.0, 1.0], [1.0, 1.0]],
                                   [[0.75, 1.0], [0.5, 1.0]]], device=device),
        "phrase_features": torch.randn(2, 3, 16, device=device),
        "phrase_mask": torch.tensor([[True, True, False], [True, False, False]], device=device),
    }


@pytest.mark.parametrize("queries", [1, 7, 300])
def test_query_count_and_small_box_initialization(cpu_deformable, queries):
    torch.manual_seed(12)
    decoder = make_decoder(queries)
    inputs = decoder_inputs(decoder)
    assert inputs["query"].shape == (2, queries, 16)
    assert torch.count_nonzero(inputs["query"]) == 0
    assert inputs["query_mask"].all()
    output = decoder(**inputs)
    assert output.initial_reference_points.shape == (2, queries, 2)
    for boxes, logits in zip(output.boxes, output.phrase_logits):
        assert boxes.shape == (2, queries, 4)
        assert logits.shape == (2, queries, 3)
        torch.testing.assert_close(boxes[..., :2], output.initial_reference_points)
        torch.testing.assert_close(boxes[..., 2:], torch.full_like(boxes[..., 2:], -2).sigmoid())
        assert ((boxes > 0) & (boxes < 1)).all()


def test_refined_boxes_drive_next_attention_and_detach_between_heads(cpu_deformable):
    torch.manual_seed(13)
    decoder = make_decoder()
    deltas = torch.tensor([[0.25, -0.4, -1.5, -2.5],
                           [0.2, 0.1, 0.3, -0.2], [-0.1, 0.3, -0.1, 0.2]])
    with torch.no_grad():
        decoder.ref_point_head.weight.zero_()
        decoder.ref_point_head.bias.copy_(torch.tensor([0.4, 0.6]).logit())
        for head, delta in zip(decoder.box_heads, deltas):
            head.layers[-1].bias.copy_(delta)
    inputs = decoder_inputs(decoder)
    references = []
    sampling = []

    def capture_attention(module, args, kwargs, result):
        references.append(kwargs["reference_points"])
        sampling.append((module.sampling_offsets(kwargs["query"]).view(2, 5, 2, 2, 2, 2),
                         module.attention.last_sampling_locations))

    handles = [layer.cross_attention.register_forward_hook(capture_attention, with_kwargs=True)
               for layer in decoder.layers]
    try:
        output = decoder(**inputs)
    finally:
        for handle in handles:
            handle.remove()
    current = torch.tensor([0.4, 0.6]).expand(2, 5, 2)
    torch.testing.assert_close(output.initial_reference_points, current)
    for index, delta in enumerate(deltas):
        ratios = inputs["valid_ratios"]
        if index:
            ratios = torch.cat((ratios, ratios), -1)
        expected_reference = current[:, :, None] * ratios[:, None]
        torch.testing.assert_close(references[index], expected_reference)
        assert references[index].requires_grad == (index == 0)
        offsets, locations = sampling[index]
        if index:
            center = expected_reference[:, :, None, :, None, :2]
            extent = expected_reference[:, :, None, :, None, 2:]
            torch.testing.assert_close(locations, center + offsets * extent / 4)
            current = (current.logit() + delta).sigmoid()
        else:
            current = torch.cat(((current.logit() + delta[:2]).sigmoid(),
                                 delta[2:].sigmoid().expand(2, 5, 2)), -1)
        torch.testing.assert_close(output.boxes[index], current)
    biases = [head.layers[-1].bias for head in decoder.box_heads]
    final_grads = torch.autograd.grad(output.boxes[-1].sum(), biases,
                                      allow_unused=True, retain_graph=True)
    assert final_grads[0] is None and final_grads[1] is None
    assert torch.count_nonzero(final_grads[2]) == 4
    sum(boxes.sum() for boxes in output.boxes).backward()
    for bias in biases:
        assert torch.isfinite(bias.grad).all() and (bias.grad > 0).all()


def test_phrase_scoring_masks_padding_and_preserves_candidate_order(cpu_deformable):
    torch.manual_seed(14)
    decoder = make_decoder()
    inputs = decoder_inputs(decoder)
    output = decoder(**inputs)
    changed = inputs["phrase_features"].clone()
    changed[~inputs["phrase_mask"]] = 1000
    masked = decoder(**{**inputs, "phrase_features": changed})
    permutation = torch.tensor([2, 0, 1])
    permuted = decoder(**{
        **inputs, "phrase_features": inputs["phrase_features"][:, permutation],
        "phrase_mask": inputs["phrase_mask"][:, permutation],
    })
    empty = decoder(**{**inputs, "phrase_mask": torch.zeros_like(inputs["phrase_mask"])})
    for index, logits in enumerate(output.phrase_logits):
        torch.testing.assert_close(masked.phrase_logits[index], logits)
        torch.testing.assert_close(permuted.phrase_logits[index], logits[..., permutation])
        assert torch.count_nonzero(logits.masked_select(~inputs["phrase_mask"][:, None])) == 0
        assert torch.count_nonzero(empty.phrase_logits[index]) == 0
        torch.testing.assert_close(permuted.boxes[index], output.boxes[index])
        torch.testing.assert_close(empty.boxes[index], output.boxes[index])


def test_inactive_query_cannot_change_active_detections(cpu_deformable):
    torch.manual_seed(15)
    decoder = make_decoder()
    with torch.no_grad():
        for head in decoder.box_heads:
            head.layers[-1].weight.normal_(std=0.1)
    inputs = decoder_inputs(decoder)
    inputs["query_mask"][:, -1] = False
    original = decoder(**inputs)
    changed_positions = inputs["query_pos"].clone()
    changed_positions[:, -1] += 100
    changed_content = inputs["query"].clone()
    changed_content[:, -1] = 100
    changed = decoder(**{**inputs, "query_pos": changed_positions, "query": changed_content})
    for index in range(3):
        torch.testing.assert_close(changed.boxes[index][:, :-1], original.boxes[index][:, :-1])
        torch.testing.assert_close(changed.phrase_logits[index][:, :-1],
                                   original.phrase_logits[index][:, :-1])


def assert_decoder_gradients(decoder, inputs):
    inputs["memory"].requires_grad_()
    inputs["phrase_features"].requires_grad_()
    output = decoder(**inputs)
    loss = sum(boxes.square().mean() for boxes in output.boxes)
    loss = loss + sum(logits.square().mean() for logits in output.phrase_logits)
    assert torch.isfinite(loss)
    loss.backward()
    for name in ("memory", "phrase_features"):
        assert torch.isfinite(inputs[name].grad).all()
        assert torch.count_nonzero(inputs[name].grad)
    assert torch.count_nonzero(inputs["phrase_features"].grad[~inputs["phrase_mask"]]) == 0
    parameters = [decoder.learned_queries.query_pos.weight, decoder.ref_point_head.weight]
    for layer, box_head, phrase_head in zip(decoder.layers, decoder.box_heads, decoder.phrase_heads):
        parameters.extend((layer.cross_attention.sampling_offsets.weight,
                           layer.cross_attention.attention_weights.weight,
                           box_head.layers[-1].weight, phrase_head.projection.weight))
    for parameter in parameters:
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad)


def test_decoder_forward_backward_through_every_refinement_layer(cpu_deformable):
    torch.manual_seed(16)
    decoder = make_decoder()
    assert_decoder_gradients(decoder, decoder_inputs(decoder))


def test_real_mmcv_cuda_decoder_forward_backward():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable; compiled MMCV decoder integration requires a GPU.")
    if find_spec("mmcv") is None:
        pytest.skip("MMCV is not installed; compiled decoder integration cannot run.")
    require_mmcv_operator()
    torch.manual_seed(16)
    decoder = make_decoder().cuda()
    assert_decoder_gradients(decoder, decoder_inputs(decoder, "cuda"))
    torch.cuda.synchronize()
