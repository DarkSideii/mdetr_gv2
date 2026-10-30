"""Learned-only model, supervision, phase and diagnostic contracts."""
import json
from types import SimpleNamespace

import pytest
import torch

from conftest import batch, criterion, make_model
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


def test_no_object_trains_every_unmatched_query(modules):
    c = criterion(modules)
    logits = torch.zeros(1, 4, 3, requires_grad=True)
    predictions = dict(pred_token_logits=logits, query_mask=torch.tensor([[True, True, True, False]]))
    masks = [torch.tensor([[True, False]])]
    pairs = [(torch.tensor([0]), torch.tensor([0]))]
    loss = c._token_loss(predictions, masks, pairs)
    loss.backward()
    assert (logits.grad[0, 1:3, -1] < 0).all()
    assert logits.grad[0, 3].abs().sum() == 0


def test_auxiliary_outputs_have_independent_matching(modules):
    c = criterion(modules)
    calls = []
    handle = c.matcher.register_forward_hook(lambda _m, _a, _o: calls.append(1))
    samples, captions, targets = batch()
    out = make_model(modules, num_queries=10)(samples, captions)
    c(out, targets)
    handle.remove()
    assert len(calls) == 1 + len(out['aux_outputs'])


def test_phase_metrics_and_selection(modules):
    samples, captions, targets = batch()
    out = make_model(modules)(samples, captions)
    c = criterion(modules)
    matches = c(out, targets, return_matches=True)['_matches']
    t = modules.trainer
    acc = t._MetricAccumulator()
    t._collect_batch_metrics(acc, outputs=out, targets=targets, criterion=c, iou_threshold=.5, matches=matches)
    metrics = acc.means()
    assert {'decoder_span_mass', 'decoder_box_iou'} <= metrics.keys()
    assert not any('seed' in k or 'objectness' in k or 'gain' in k for k in metrics)
    metrics.update(val_loss=1.2, AP=.2, AP75=.1)
    for phase_name in ('joint', 'localization'):
        phase = t.build_training_phase({}, phase_name)
        expected = {'joint': ('AP', .2), 'localization': ('AP75', .1)}[phase_name]
        assert t._primary_metric(metrics, phase) == expected
        assert t._phase_metric_lines(metrics, phase)


def test_strict_checkpoint_roundtrip(modules, tmp_path):
    model = make_model(modules, num_queries=17)
    state = {'model': model.state_dict(), 'criterion': criterion(modules).state_dict(),
             'data_split': {'fingerprint': 'test'}, 'query_design': model.decoder.query_design}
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
