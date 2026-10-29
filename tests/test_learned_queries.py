"""Learned-only model, supervision, phase and diagnostic contracts."""
from copy import deepcopy
import inspect
import json
from types import SimpleNamespace

import pytest
import torch

from conftest import ROOT, batch, criterion, make_model
from diagnostic_helpers import _toy_collected_cache


@pytest.mark.parametrize('count', [1, 17, 100, 200, 300])
def test_forward_shapes_and_gradients(modules, count):
    model = make_model(modules, num_queries=count)
    samples, captions, targets = batch()
    output = model(samples, captions)
    assert output['pred_boxes'].shape == (2, count, 4)
    assert output['query_mask'].shape == (2, count) and output['query_mask'].all()
    assert output['initial_reference_points'].shape == (2, count, 2)
    assert output['pred_token_logits'].shape == (2, count, output['valid_token_mask'].shape[-1] + 1)
    assert not hasattr(model, 'query_selector')
    assert not any('objectness' in name for name, _ in model.named_parameters())
    loss = criterion(modules)(output, targets)
    assert not any('objectness' in key for key in loss)
    assert torch.isfinite(loss['loss_total'])
    loss['loss_total'].backward()
    for parameter in (model.decoder.learned_queries.query_pos.weight,
                      model.decoder.ref_point_head.weight,
                      model.decoder.box_heads[0].layers[-1].weight,
                      model.decoder.layers[0].grounding_fusion.no_object.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_zero_content_and_image_independent_positions(modules):
    bank = modules.common['LearnedQueryInitializer'](32, 17)
    first = bank(torch.randn(2, 21, 32))
    other = bank(torch.randn(2, 21, 32))
    assert torch.count_nonzero(first.content) == 0
    torch.testing.assert_close(first.query_pos, other.query_pos, rtol=0, atol=0)
    assert first.query_pos.requires_grad


@pytest.mark.parametrize('phase_name', ['encoder_pretrain', 'joint', 'localization'])
def test_phase_trainability(modules, phase_name):
    model = make_model(modules, num_queries=10)
    phase = modules.trainer.build_training_phase({}, phase_name)
    base = modules.trainer._capture_base_trainability(model)
    modules.trainer._set_phase_trainability(model, phase, base)
    samples, captions, targets = batch()
    output = model(samples, captions, encoder_only=not phase.run_decoder)
    loss = criterion(modules)(output, targets, loss_scales=phase.loss_scales)
    loss['loss_total'].backward()
    assert model.proposal_head.training == phase.encoder_trainable
    for name, parameter in model.named_parameters():
        expected = phase.decoder_trainable if name.startswith('decoder.') else phase.encoder_trainable
        assert parameter.requires_grad == expected
        if not expected:
            assert parameter.grad is None
    query = model.decoder.learned_queries.query_pos.weight
    assert (query.grad is not None) == phase.decoder_trainable


def test_no_object_trains_every_unmatched_query(modules):
    c = criterion(modules)
    logits = torch.zeros(1, 4, 3, requires_grad=True)
    predictions = dict(pred_token_logits=logits, query_mask=torch.tensor([[True, True, True, False]]))
    masks = [torch.tensor([[True, False]])]
    pairs = [(torch.tensor([0]), torch.tensor([0]))]
    loss = c._token_loss(predictions, masks, pairs, decoder=True)
    loss.backward()
    assert (logits.grad[0, 1:3, -1] < 0).all()
    assert logits.grad[0, 3].abs().sum() == 0


@pytest.mark.parametrize('layers', [1, 3, 6])
def test_encoder_auxiliary_weights_unchanged(modules, layers):
    logits = [torch.tensor([[[-100., .2 * i, -100., 0.]]], requires_grad=True) for i in range(layers)]
    mask = torch.ones(1, 1, dtype=torch.bool)
    output = dict(
        encoder_outputs=dict(pred_boxes=torch.tensor([[[.5, .5, .2, .2]]]),
                             pred_token_logits=logits[-1], query_mask=mask),
        encoder_grounding_aux=[dict(pred_token_logits=value, query_mask=mask) for value in logits[:-1]],
        text_offsets=torch.tensor([[[0, 0], [0, 4], [0, 0]]]),
        valid_token_mask=torch.tensor([[False, True, False]]),
    )
    targets = [dict(boxes=torch.tensor([[.5, .5, .2, .2]]), phrase_spans=torch.tensor([[0, 4]]))]
    scales = modules.common['LossScales'](encoder=.5, decoder=0.)
    loss = criterion(modules)(output, targets, loss_scales=scales)
    expected = .5 * (2 * -logits[-1].log_softmax(-1)[0, 0, 1]
                    + .5 * sum(-value.log_softmax(-1)[0, 0, 1] for value in logits[:-1]))
    torch.testing.assert_close(loss['loss_total'], expected)


def test_auxiliary_outputs_have_independent_matching(modules):
    c = criterion(modules)
    calls = []
    handle = c.matcher.register_forward_hook(lambda _m, _a, _o: calls.append(1))
    samples, captions, targets = batch()
    out = make_model(modules, num_queries=10)(samples, captions)
    c(out, targets)
    handle.remove()
    assert len(calls) == 2 + len(out['aux_outputs'])


def test_encoder_boxes_are_not_decoder_initialization(modules):
    model = make_model(modules).eval()
    samples, captions, _ = batch()
    before = model(samples, captions)
    with torch.no_grad():
        model.proposal_head.box.layers[-1].bias.add_(2.)
    after = model(samples, captions)
    assert not torch.equal(before['encoder_outputs']['pred_boxes'], after['encoder_outputs']['pred_boxes'])
    torch.testing.assert_close(before['pred_boxes'], after['pred_boxes'], rtol=0, atol=0)
    torch.testing.assert_close(before['pred_token_logits'], after['pred_token_logits'], rtol=0, atol=0)


def test_box_readout_refines_next_attention_references(modules):
    model = make_model(modules).eval()
    memory = torch.randn(2, 21, 32)
    q = model.decoder.learned_queries(memory)
    kwargs = dict(memory=memory, memory_padding_mask=torch.zeros(2, 21, dtype=torch.bool),
                  spatial_shapes=torch.tensor([[4, 4], [2, 2], [1, 1]]),
                  level_start_index=torch.tensor([0, 16, 20]), valid_ratios=torch.ones(2, 3, 2),
                  text_tokens=torch.randn(2, 5, 32), valid_token_mask=torch.ones(2, 5, dtype=torch.bool))
    before = model.decoder(q.content, q.query_pos, q.query_mask, **kwargs)
    with torch.no_grad():
        model.decoder.box_heads[0].layers[-1].bias[:2].add_(.2)
    after = model.decoder(q.content, q.query_pos, q.query_mask, **kwargs)
    assert not torch.equal(before.boxes[-1], after.boxes[-1])
    torch.testing.assert_close(before.initial_reference_points, after.initial_reference_points, rtol=0, atol=0)
    assert not torch.equal(before.reference_points[1], after.reference_points[1])
    assert not hasattr(model.decoder, 'refine_heads')
    for result in (before, after):
        for index, reference in enumerate(result.reference_points[1:], 1):
            torch.testing.assert_close(reference, result.boxes[index - 1][..., :2].detach(), rtol=0, atol=0)
            assert not reference.requires_grad


def test_center_loss_directly_supervises_initial_references(modules):
    model = make_model(modules).eval()
    samples, captions, _ = batch()
    output = model(samples, captions)
    first_xy = output['aux_outputs'][0]['pred_boxes'][..., :2]
    torch.testing.assert_close(first_xy, output['initial_reference_points'])
    # XY output weights start at zero, isolating the direct reference -> box path.
    first_xy.sum().backward()
    for parameter in (model.decoder.ref_point_head.weight,
                      model.decoder.learned_queries.query_pos.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_phase_metrics_and_selection(modules):
    samples, captions, targets = batch()
    out = make_model(modules)(samples, captions)
    c = criterion(modules)
    matches = c(out, targets, return_matches=True)['_matches']
    t = modules.trainer
    acc = t._MetricAccumulator()
    t._collect_batch_metrics(acc, outputs=out, targets=targets, criterion=c, iou_threshold=.5, matches=matches)
    metrics = acc.means()
    assert {'encoder_span_mass', 'encoder_coarse_iou', 'decoder_span_mass', 'decoder_box_iou'} <= metrics.keys()
    assert not any('seed' in k or 'objectness' in k or 'gain' in k for k in metrics)
    metrics.update(val_loss=1.2, AP=.2, AP75=.1)
    for phase_name in ('encoder_pretrain', 'joint', 'localization'):
        phase = t.build_training_phase({}, phase_name)
        expected = {'encoder_pretrain': ('negative_val_loss', -1.2),
                    'joint': ('AP', .2), 'localization': ('AP75', .1)}[phase_name]
        assert t._primary_metric(metrics, phase) == expected
        assert t._phase_metric_lines(metrics, phase)


def test_strict_checkpoint_roundtrip(modules, tmp_path):
    model = make_model(modules, num_queries=17)
    state = {'model': model.state_dict(), 'criterion': criterion(modules).state_dict(),
             'data_split': {'fingerprint': 'test'}, 'phase': 'joint',
             'query_design': model.decoder.query_design}
    path = tmp_path/'checkpoint.pt'
    torch.save(state, path)
    restored = make_model(modules, seed=9, num_queries=17)
    modules.trainer._load_model_checkpoint(restored, criterion(modules), path, state['data_split'])
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    with pytest.raises(RuntimeError, match='size mismatch'):
        modules.trainer._load_model_checkpoint(make_model(modules, num_queries=18), criterion(modules), path, state['data_split'])
    with pytest.raises(ValueError, match='split differ'):
        modules.trainer._load_model_checkpoint(restored, criterion(modules), path, {})


def test_phase_one_transfer_preserves_fresh_decoder(modules, tmp_path):
    source = make_model(modules, num_queries=17)
    state = {'model': source.state_dict(), 'phase': 'encoder_pretrain',
             'query_design': 'mdetr_g_2d_v2', 'data_split': {'fingerprint': 'test'}}
    # Old Phase 1 checkpoints include the now-removed, untrained refinement heads.
    state['model']['decoder.refine_heads.0.weight'] = torch.randn(2, 32)
    state['model']['decoder.refine_heads.0.bias'] = torch.randn(2)
    path = tmp_path/'encoder.pt'
    torch.save(state, path)
    restored = make_model(modules, seed=9, num_queries=11)
    fresh_decoder = deepcopy(restored.decoder.state_dict())
    with pytest.raises(ValueError, match='decoder design'):
        modules.trainer._load_model_checkpoint(restored, criterion(modules), path, state['data_split'])
    modules.trainer._load_model_checkpoint(
        restored, criterion(modules), path, state['data_split'], allow_encoder_pretrain=True)
    for key, value in restored.state_dict().items():
        if not key.startswith('decoder.'):
            torch.testing.assert_close(value, state['model'][key], rtol=0, atol=0)
    for key, value in restored.decoder.state_dict().items():
        torch.testing.assert_close(value, fresh_decoder[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match='split differ'):
        modules.trainer._load_model_checkpoint(
            restored, criterion(modules), path, {}, allow_encoder_pretrain=True)


@pytest.mark.parametrize('corruption', ['missing', 'unexpected', 'shape'])
def test_phase_one_transfer_strictly_validates_encoder(modules, corruption):
    model = make_model(modules)
    before = deepcopy(model.state_dict())
    state = deepcopy(before)
    key = next(key for key in state if key.startswith('encoder.') and state[key].ndim > 1)
    if corruption == 'missing':
        del state[key]
    elif corruption == 'unexpected':
        state['encoder.unexpected'] = torch.ones(1)
    else:
        state[key] = torch.ones(1)
    with pytest.raises(RuntimeError, match='Phase 1 encoder'):
        model.load_checkpoint_weights({'model': state, 'phase': 'encoder_pretrain'},
                                      allow_encoder_pretrain=True)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


@pytest.mark.parametrize('design', [None, 'mdetr_g_2d_v2'])
@pytest.mark.parametrize('allow_encoder_pretrain', [False, True])
def test_old_trained_decoder_rejected_even_with_matching_keys(modules, design, allow_encoder_pretrain):
    # A one-layer old decoder has no refine_heads, so strict keys alone are insufficient.
    model = make_model(modules, decoder_layers=1)
    checkpoint = {'model': model.state_dict(), 'phase': 'joint', 'query_design': design}
    with pytest.raises(ValueError, match='decoder design'):
        model.load_checkpoint_weights(checkpoint, allow_encoder_pretrain=allow_encoder_pretrain)


def test_postprocess_does_not_export_binary_objectness(modules):
    samples, captions, _ = batch()
    output = make_model(modules)(samples, captions)
    result = modules.post.postprocess_open_vocabulary(output, captions, image_size=64)
    assert len(result) == 2 and len(result[0]) == 100
    assert all('objectness' not in row and 'no_object_probability' in row for rows in result for row in rows)


def test_recall_uses_fixed_evaluation_budget(modules):
    gt = dict(annotations=[dict(image_id=1, category_id=1, bbox=[0, 0, 10, 10])])
    false = [dict(image_id=1, category_id=1, bbox=[50, 50, 10, 10], score=1.) for _ in range(100)]
    true = dict(image_id=1, category_id=1, bbox=[0, 0, 10, 10], score=.5)
    assert modules.evaluator.detection_recalls(gt, [*false, true]) == {'detection_recall@100': 0.}
    assert modules.evaluator.detection_recalls(gt, [*false[:99], true]) == {'detection_recall@100': 1.}


def test_diagnostic_collection_and_visualization(modules, monkeypatch, tmp_path):
    d = modules.diagnostic
    cache = _toy_collected_cache(modules, monkeypatch, tmp_path)
    assert cache['version'] == d.CACHE_VERSION == 2
    for record in cache['records']:
        assert set(record['stages']) == {'decoder'}
        assert 'objectness' not in record['stages']['decoder']
    rows, per_class, ceilings = d.recall_tables(cache)
    assert all(row['K'] in (100, 'all') for row in rows)
    assert all(row['K'] == 100 for row in per_class)
    audit, counts, confidence = d.prediction_audit(cache)
    assert len(audit) == 200 and len(counts) == 2 and ceilings
    assert not any('objectness' in key for row in confidence for key in row)
    path = tmp_path/'cache.pt'; torch.save(cache, path)
    d.cmd_visualize(SimpleNamespace(cache=path, out=tmp_path/'visuals', count=2, topk=3, seed=42))
    assert len(list((tmp_path/'visuals').glob('*.jpg'))) == 2


def test_diagnostic_analysis(modules, monkeypatch, tmp_path):
    d = modules.diagnostic
    cache = _toy_collected_cache(modules, monkeypatch, tmp_path)
    path = tmp_path/'cache.pt'; torch.save(cache, path)
    def fake_coco(gt, predictions, cap):
        perfect = len(predictions) == len(gt['annotations']) and all(p['score'] == 1. for p in predictions)
        result = dict(AP=1., AP50=1., AP75=1.) if perfect else dict(AP=.1, AP50=.2, AP75=.05)
        classes = [dict(class_id=i, **{'class': c}, **result) for i, c in enumerate(cache['classes'])]
        return result, classes, SimpleNamespace(_gts={})
    monkeypatch.setattr(d, 'coco_eval', fake_coco)
    d.cmd_analyze(SimpleNamespace(cache=path, out=tmp_path/'analysis'))
    summary = json.loads((tmp_path/'analysis/summary.json').read_text())
    assert len(summary['score_sweep']) == 4
    assert all(row['score'] in ('phrase', 'foreground') for row in summary['score_sweep'])
    assert all('R100_global' in row and 'R300_global' not in row for row in summary['per_class'])


def test_optional_real_coco_oracle(modules):
    pytest.importorskip('pycocotools.coco')
    gt = dict(info={}, images=[dict(id=1, width=64, height=64)], categories=[dict(id=1, name='ship')],
              annotations=[dict(id=1, image_id=1, category_id=1, bbox=[10, 10, 20, 20], area=400, iscrowd=0)])
    summary, _, _ = modules.diagnostic.coco_eval(gt, modules.diagnostic.perfect_predictions(gt))
    assert summary['AP'] > .999
