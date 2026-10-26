"""Public learned-model interfaces and optional real CUDA decoder integration."""
import inspect
from types import SimpleNamespace

import pytest
import torch

from conftest import batch, criterion, make_model, source_module


def test_image_caption_only_forward(modules):
    parameters = inspect.signature(modules.model.MDETRGv2.forward).parameters
    assert list(parameters) == ['self', 'samples', 'captions', 'encoder_only']
    assert parameters['encoder_only'].default is False
    assert 'targets' not in inspect.signature(modules.post.postprocess_open_vocabulary).parameters
    assert 'classes' not in inspect.signature(modules.post.postprocess_open_vocabulary).parameters
    model = make_model(modules, num_queries=11)
    samples, captions, targets = batch()
    out = model(samples, captions)
    losses = criterion(modules)(out, targets)
    assert torch.isfinite(losses['loss_total'])
    assert 'pred_objectness' not in out and 'pred_objectness' not in out['encoder_outputs']
    losses['loss_total'].backward()
    assert model.proposal_head.box.layers[-1].weight.grad is not None


@pytest.mark.parametrize('mode', ['reference_rope', 'sine_2d'])
def test_position_modes_retain_2d_references(modules, mode):
    model = make_model(modules, num_queries=10, position_mode=mode)
    samples, captions, targets = batch()
    outputs = model(samples, captions)
    assert outputs['initial_reference_points'].shape == (2, 10, 2)
    criterion(modules)(outputs, targets)['loss_total'].backward()
    assert model.decoder.ref_point_head.weight.grad.abs().sum() > 0


def test_grounding_masks_padding_and_keeps_no_object(modules):
    fusion = modules.common['PredictedPhraseFusion'](16, dropout=0.)
    visual = torch.randn(2, 3, 16, requires_grad=True)
    text = torch.randn(2, 5, 16, requires_grad=True)
    valid = torch.tensor([[False, True, True, True, False]]).expand(2, -1)
    active = torch.tensor([[True, True, False]]).expand(2, -1)
    result = fusion(visual, text, valid, query_mask=active)
    assert result.logits.shape == (2, 3, 6)
    assert torch.count_nonzero(result.token_weights[..., [0, 4]]) == 0
    assert torch.count_nonzero(result.features[:, 2]) == 0
    assert ((result.foreground_probability >= 0) & (result.foreground_probability <= 1)).all()
    result.logits[..., -1].sum().backward()
    assert fusion.no_object.weight.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_real_cuda_rope_point_decoder_backward():
    pytest.importorskip('mmcv.ops')
    from src.models.transformer.point_decoder import LearnedPointDecoder
    model = LearnedPointDecoder(
        d_model=32, num_heads=4, num_levels=3, cross_points=2, num_layers=2,
        dim_feedforward=64, dropout=0., position_mode='reference_rope',
        rope_base=100., rope_scale=8., num_queries=17).cuda()
    memory = torch.randn(2, 21, 32, device='cuda', requires_grad=True)
    q = model.learned_queries(memory)
    result = model(
        q.content, q.query_pos, q.query_mask, memory=memory,
        memory_padding_mask=torch.zeros(2, 21, dtype=torch.bool, device='cuda'),
        spatial_shapes=torch.tensor([[4, 4], [2, 2], [1, 1]], device='cuda'),
        level_start_index=torch.tensor([0, 16, 20], device='cuda'),
        valid_ratios=torch.ones(2, 3, 2, device='cuda'),
        text_tokens=torch.randn(2, 5, 32, device='cuda'),
        valid_token_mask=torch.ones(2, 5, dtype=torch.bool, device='cuda'))
    loss = sum(x.square().mean() for x in result.boxes + result.grounding_logits)
    loss.backward()
    assert result.initial_reference_points.shape == (2, 17, 2)
    assert torch.isfinite(loss)
    assert model.learned_queries.query_pos.weight.grad.abs().sum() > 0
    assert model.ref_point_head.weight.grad.abs().sum() > 0
