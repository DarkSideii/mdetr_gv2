"""CPU contract/regression checks without downloading backbone/CLIP/MMCV weights.

Source modules are loaded with explicit substitutes for optional heavy imports.
The actual query initializers, decoder layers, grounding, matcher, GSIoU,
criterion, checkpoint loader and trainer functions are exercised. CUDA kernel
and full-dataset performance validation are separate integration checks.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def source_module(relative, dependencies=None, *, source=None, tag=None):
    """Execute actual source after replacing only its project-relative imports."""
    path = ROOT / relative
    tree = ast.parse(path.read_text() if source is None else source, filename=str(path))
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and (node.level or (node.module or '').startswith('src.'))
    )]
    name = '_query_mode_test_' + (tag or relative.replace('/', '_').replace('.', '_'))
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__dict__.update(dependencies or {})
    sys.modules[name] = module  # dataclass resolves its module while being defined
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    return module


def symbols(module):
    return {k: v for k, v in vars(module).items() if not k.startswith('__')}


class Samples:
    def __init__(self, tensors, mask):
        self.tensors, self.mask = tensors, mask

    def to(self, device):
        return Samples(self.tensors.to(device), self.mask.to(device))


class FakeAttention(nn.Module):
    def __init__(self, *, d_model, **kwargs):
        super().__init__()
        self.projection = nn.Linear(d_model, d_model)

    def forward(self, *, query, value, reference_points=None, **kwargs):
        # Reference-aware substitute: tests real gradient flow through XY updates.
        coordinate = 0. if reference_points is None else reference_points.mean((-1, -2)).unsqueeze(-1)
        return self.projection(query + value.mean(1, keepdim=True) + coordinate)


@pytest.fixture(scope='module')
def modules():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    common = {}
    for path in ['src/losses/box_ops.py', 'src/losses/gsiou.py',
                 'src/data/phrase_token_targets.py', 'src/losses/matcher.py',
                 'src/losses/criterion.py', 'src/models/heads.py',
                 'src/models/grounding.py', 'src/models/position/reference_position.py',
                 'src/models/queries/dynamic_queries.py', 'src/models/queries/learned_queries.py']:
        common.update(symbols(source_module(path, common)))
    common.update(OfficialMultiScaleDeformableAttention=FakeAttention,
                  RoPEKeyAwareMultiScaleDeformableAttention=FakeAttention)
    decoder = source_module('src/models/transformer/decoder.py', common)
    common.update(symbols(decoder))
    point_decoder = source_module('src/models/transformer/point_decoder.py', common)
    common.update(symbols(point_decoder))

    class FakeBackbone(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.out_channels = [8, 8, 8]
            self.projection = nn.Conv2d(3, 8, 1)

        def forward(self, images):
            x = self.projection(images)
            return [torch.nn.functional.adaptive_avg_pool2d(x, side) for side in (4, 2, 1)]

    class FakePAN(nn.Module):
        def __init__(self, channels, d_model, **kwargs):
            super().__init__()
            self.projections = nn.ModuleList(nn.Conv2d(c, d_model, 1) for c in channels)

        def forward(self, features):
            return [p(f) for p, f in zip(self.projections, features)]

    class FakeText(nn.Module):
        def __init__(self, _name, d_model, **kwargs):
            super().__init__()
            self.embedding = nn.Embedding(128, d_model)

        def forward(self, captions, device):
            words = [list(re.finditer(r'\w+', caption)) for caption in captions]
            length = max(map(len, words)) + 2
            ids = torch.zeros(len(captions), length, device=device, dtype=torch.long)
            offsets = torch.zeros(len(captions), length, 2, device=device, dtype=torch.long)
            valid = torch.zeros_like(ids, dtype=torch.bool)
            for b, matches in enumerate(words):
                for t, word in enumerate(matches, 1):
                    ids[b, t] = sum(map(ord, word.group())) % 126 + 1
                    offsets[b, t] = torch.tensor(word.span(), device=device)
                    valid[b, t] = True
            return SimpleNamespace(token_features=self.embedding(ids), offsets=offsets,
                                   valid_token_mask=valid, attention_mask=torch.ones_like(valid))

    class FakeEncoder(nn.Module):
        def __init__(self, *, d_model, num_layers, **kwargs):
            super().__init__()
            self.layers = nn.ModuleList(common['PredictedPhraseFusion'](d_model, dropout=0.)
                                        for _ in range(num_layers))

        def forward(self, memory, *, text_tokens, valid_token_mask, memory_padding_mask, **kwargs):
            logits = []
            for layer in self.layers:
                result = layer(memory, text_tokens, valid_token_mask, query_mask=~memory_padding_mask)
                memory = result.features
                logits.append(result.logits)
            return SimpleNamespace(memory=memory, grounding_logits=logits[-1],
                                   intermediate_grounding_logits=logits[:-1])

    def flatten(features, image_mask):
        batch = features[0].shape[0]
        shapes = torch.tensor([f.shape[-2:] for f in features])
        coords = []
        for h, w in shapes.tolist():
            y, x = torch.meshgrid(torch.arange(h)+.5, torch.arange(w)+.5, indexing='ij')
            coords.append(torch.stack([x/w, y/h], -1).reshape(-1, 2))
        coords = torch.cat(coords).unsqueeze(0).expand(batch, -1, -1)
        memory = torch.cat([f.flatten(2).transpose(1, 2) for f in features], 1)
        sizes = shapes.prod(-1)
        return SimpleNamespace(memory=memory, padding_mask=torch.zeros(memory.shape[:2], dtype=torch.bool),
                               spatial_shapes=shapes, base_coordinates=coords,
                               reference_points=coords[:, :, None].expand(-1, -1, 3, -1),
                               valid_ratios=torch.ones(batch, 3, 2),
                               level_start_index=torch.cat([sizes.new_zeros(1), sizes.cumsum(0)[:-1]]))

    common.update(CSPDarknetBackbone=FakeBackbone, VisualPAN=FakePAN,
                  FrozenCLIPTextEncoder=FakeText, DeformableMultimodalEncoder=FakeEncoder,
                  NestedTensor=Samples, flatten_multiscale=flatten)
    model = source_module('src/models/mdetr_gv2.py', common)
    config = source_module('src/config.py')
    common.update(symbols(config), MDETRGv2=model.MDETRGv2)
    checkpoint = source_module('src/utils/query_checkpoint.py', common)
    common.update(symbols(checkpoint), move_targets_to_device=lambda targets, device: targets)
    trainer = source_module('src/engine/trainer.py', common)
    post = source_module('src/postprocess.py', common)
    build = source_module('src/build.py', common)
    diagnostic = source_module('tools/diagnostic_testing.py')
    yield SimpleNamespace(common=common, model=model, config=config, checkpoint=checkpoint,
                          trainer=trainer, post=post, build=build, diagnostic=diagnostic)
    torch.set_num_threads(old_threads)


def make_model(m, mode='dynamic', seed=42, cls=None, **extra):
    torch.manual_seed(seed)
    kwargs = dict(backbone_name='fake', backbone_pretrained=False, clip_model_name='fake',
                  clip_local_files_only=True, clip_frozen=True, d_model=32, num_heads=4,
                  num_feature_levels=3, neck_blocks=1, encoder_layers=3, decoder_layers=2,
                  encoder_points=2, decoder_cross_points=2, dim_feedforward=64, dropout=0.,
                  position_mode='reference_rope', rope_base=100., rope_scale=8.,
                  max_queries=10, min_queries=3, query_threshold=.0, per_token_seed=1)
    kwargs.update(extra)
    if mode is not None:
        kwargs['query_mode'] = mode
    return (cls or m.model.MDETRGv2)(**kwargs)


def batch():
    torch.manual_seed(93)
    samples = Samples(torch.randn(2, 3, 32, 32), torch.zeros(2, 32, 32, dtype=torch.bool))
    captions = ['ship near large vehicle', 'ship near large vehicle']
    targets = [dict(boxes=torch.tensor([[.3, .4, .2, .15], [.7, .6, .15, .1]]),
                    phrase_spans=torch.tensor([[0, 4], [10, 23]])) for _ in captions]
    return samples, captions, targets


def criterion(m, mode='dynamic'):
    return m.common['SetCriterion'](m.common['HungarianMatcher'](image_size=64), image_size=64,
                                    encoder_objectness_enabled=mode == 'dynamic')


def assert_equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_equal(x, y)
    else:
        assert a == b


def test_learned_initializer_100_active_independent_of_memory(modules):
    q = modules.common['LearnedQueryInitializer'](32)
    a, b = q(torch.randn(2, 21, 32)), q(torch.randn(2, 9, 32))
    assert a.content.shape == (2, 100, 32)
    assert a.query_pos.shape == (2, 100, 32)
    assert a.query_mask.all() and a.query_mask.dtype == torch.bool
    assert_equal(a.content, b.content)
    assert_equal(a.query_pos[0], a.query_pos[1])
    assert_equal(a.query_pos, b.query_pos)
    assert torch.count_nonzero(a.content) == 0
    assert not hasattr(q, 'reference_logits')


@pytest.mark.parametrize('mode', ['dynamic', 'learned'])
def test_forward_is_open_vocabulary_and_uses_same_criterion(modules, mode):
    model = make_model(modules, mode)
    samples, captions, targets = batch()
    outputs = model(samples, captions)
    n = 100 if mode == 'learned' else 10
    assert outputs['pred_boxes'].shape == (2, n, 4)
    assert outputs['pred_token_logits'].shape[-1] == outputs['valid_token_mask'].shape[-1] + 1
    assert 'pred_logits' not in outputs  # No categorical head.
    assert len(outputs['aux_outputs']) == 1
    losses = criterion(modules, mode)(outputs, targets)
    assert all(torch.isfinite(v) for v in losses.values())
    assert 'decoder_gsiou' in losses and 'aux_0_gsiou' in losses
    assert 'encoder_intermediate_token' not in losses
    losses['loss_total'].backward()
    assert model.encoder.layers[0].visual_query.weight.grad is not None
    if mode == 'learned':
        assert 'selected_encoder_indices' not in outputs and 'pred_objectness' not in outputs
        assert 'initial_reference_points' in outputs
        assert 'pred_objectness' not in outputs['encoder_outputs']
        assert 'encoder_objectness' not in losses
        for parameter in model.decoder.learned_queries.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
    else:
        assert 'selected_encoder_indices' in outputs and 'pred_objectness' in outputs


def test_dynamic_is_identical_to_prebranch_model(modules):
    # The pinned original blob is available in a normal repository checkout.
    result = subprocess.run(['git', 'cat-file', 'blob', 'cf5c067b3c53e9b02218c88301d1c87328b30761'],
                            cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        pytest.skip('Pinned baseline blob unavailable; use a Git checkout for parity regression.')
    legacy = source_module('src/models/mdetr_gv2.py', modules.common,
                           source=result.stdout, tag='original_model')
    old = make_model(modules, mode=None, cls=legacy.MDETRGv2).eval()
    new = make_model(modules, mode='dynamic').eval()
    assert_equal(old.state_dict(), new.state_dict())
    samples, captions, targets = batch()
    a, b = old(samples, captions), new(samples, captions)
    assert_equal(a, b)
    assert_equal(criterion(modules)(a, targets), criterion(modules)(b, targets))
    assert_equal(modules.post.postprocess_open_vocabulary(a, captions, image_size=64),
                 modules.post.postprocess_open_vocabulary(b, captions, image_size=64))


def test_default_mode_is_dynamic(modules):
    implicit = make_model(modules, None).eval()
    explicit = make_model(modules, 'dynamic').eval()
    assert implicit.query_mode == 'dynamic'
    assert_equal(implicit.state_dict(), explicit.state_dict())
    assert not any('learned_queries' in k for k in implicit.state_dict())


def test_shared_encoder_initialization_unchanged_except_removed_objectness(modules):
    dynamic = make_model(modules, 'dynamic')
    learned = make_model(modules, 'learned')
    for key, value in dynamic.state_dict().items():
        if not key.startswith('decoder.') and not key.startswith('proposal_head.objectness.'):
            assert_equal(value, learned.state_dict()[key])
    assert not any('objectness' in k for k in learned.state_dict())
    samples, captions, _ = batch()
    a, b = dynamic.forward_encoder(samples, captions), learned.forward_encoder(samples, captions)
    del a['encoder_outputs']['pred_objectness']
    assert_equal(a, b)


@pytest.mark.parametrize('phase_name', ['encoder_pretrain', 'decoder_handoff', 'joint'])
def test_phase_trainability_and_reference_gradients(modules, phase_name):
    model = make_model(modules, 'learned')
    phase = modules.trainer.build_training_phase({}, phase_name)
    base = modules.trainer._capture_base_trainability(model)
    modules.trainer._set_phase_trainability(model, phase, base)
    queries = list(model.decoder.learned_queries.parameters())
    assert all(p.requires_grad == phase.decoder_trainable for p in queries)
    samples, captions, targets = batch()
    outputs = model(samples, captions, encoder_only=not phase.run_decoder)
    scales = modules.trainer._phase_loss_scales(phase, 0)
    loss = criterion(modules, 'learned')(outputs, targets, loss_scales=scales)['loss_total']
    loss.backward()
    encoder_params = [p for name, p in model.named_parameters() if not name.startswith('decoder.')]
    if phase_name == 'decoder_handoff':
        assert all(p.grad is None for p in encoder_params)
    else:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder_params)
    if phase.run_decoder:
        before = [p.detach().clone() for p in queries]
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in queries)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        optimizer.step()
        assert all(not torch.equal(a, b) for a, b in zip(before, queries))
        assert all(modules.trainer._parameter_side(name) == 'decoder'
                   for name, _ in model.named_parameters() if 'learned_queries' in name)
    else:
        assert all(p.grad is None for p in queries)


def test_learned_output_does_not_depend_on_proposal_ranking(modules, monkeypatch):
    model = make_model(modules, 'learned').eval()
    samples, captions, _ = batch()
    a = model(samples, captions)
    def perturb(memory, coordinates):
        return memory.new_full(memory.shape[:2], -100.), memory.new_full((*memory.shape[:2], 4), .8)
    monkeypatch.setattr(model.proposal_head, 'forward', perturb)
    monkeypatch.setattr(model.query_selector, 'forward', lambda **kw: pytest.fail('Selector must not run'))
    b = model(samples, captions)
    assert_equal(a['pred_boxes'], b['pred_boxes'])
    assert_equal(a['pred_token_logits'], b['pred_token_logits'])


def test_postprocess_learned_has_no_fake_objectness(modules):
    model = make_model(modules, 'learned').eval()
    samples, captions, _ = batch()
    predictions = modules.post.postprocess_open_vocabulary(model(samples, captions), captions, image_size=64)
    assert len(predictions) == 2 and all(len(p) == 100 for p in predictions)
    assert all(p['objectness'] is None and p['token_scores'] for image in predictions for p in image)


def checkpoint_of(model, phase='encoder_pretrain', legacy=False):
    return dict(model=deepcopy(model.state_dict()), phase=phase,
                config={} if legacy else {'model': {'query_mode': model.query_mode}})


@pytest.mark.parametrize('mode', ['dynamic', 'learned'])
def test_checkpoint_roundtrip(modules, mode, tmp_path):
    model = make_model(modules, mode)
    checkpoint = checkpoint_of(model, phase='decoder_handoff')
    path = tmp_path/'checkpoint.pt'
    torch.save(checkpoint, path)
    target = make_model(modules, mode, seed=7)
    modules.checkpoint.load_query_model_state(target, torch.load(path, weights_only=True))
    assert_equal(model.state_dict(), target.state_dict())


def test_legacy_dynamic_checkpoint_still_loads(modules):
    model = make_model(modules, 'dynamic')
    target = make_model(modules, 'dynamic', seed=8)
    modules.checkpoint.load_query_model_state(target, checkpoint_of(model, legacy=True))
    assert_equal(model.state_dict(), target.state_dict())


@pytest.mark.parametrize('source_mode,target_mode', [('dynamic', 'learned')])
def test_phase1_handoff_is_narrow_and_strict(modules, source_mode, target_mode):
    source = make_model(modules, source_mode)
    target = make_model(modules, target_mode, seed=8)
    fresh = {k: v.clone() for k, v in target.state_dict().items()
             if k.startswith('decoder.') or k.startswith('proposal_head.objectness.')}
    checkpoint = checkpoint_of(source)
    modules.checkpoint.load_query_model_state(target, checkpoint, allow_phase1_handoff=True)
    for k, v in target.state_dict().items():
        assert_equal(v, fresh[k] if k in fresh else source.state_dict()[k])
    broken = deepcopy(checkpoint)
    broken['model'].pop('proposal_head.box.layers.0.weight')
    with pytest.raises(ValueError, match='beyond decoder/objectness'):
        modules.checkpoint.load_query_model_state(target, broken, allow_phase1_handoff=True)


@pytest.mark.parametrize('phase,allow', [('encoder_pretrain', False), ('decoder_handoff', False),
                                        ('decoder_handoff', True), ('joint', True)])
def test_trained_mode_mixing_is_rejected(modules, phase, allow):
    checkpoint = checkpoint_of(make_model(modules, 'dynamic'), phase=phase)
    target = make_model(modules, 'learned')
    with pytest.raises(ValueError, match='query_mode'):
        modules.checkpoint.load_query_model_state(target, checkpoint, allow_phase1_handoff=allow)


@pytest.mark.parametrize('bad_mode', ['mdetr', 'detr', 'foo', None])
def test_invalid_modes_rejected(modules, bad_mode):
    with pytest.raises(modules.config.ConfigError, match='query_mode'):
        modules.config.validate_config({'data': {'dataset_type': 'dota', 'image_size': 704},
                                        'model': {'query_mode': bad_mode}})


def test_build_model_mode_and_common_criterion(modules, monkeypatch):
    captured = {}
    monkeypatch.setattr(modules.build, 'MDETRGv2', lambda **kwargs: captured.update(kwargs))
    modules.build.build_model({'model': {'query_mode': 'learned'}})
    assert captured['query_mode'] == 'learned'
    assert 'num_classes' not in captured and 'class_phrases' not in captured
    dynamic = modules.build.build_criterion({})
    learned = modules.build.build_criterion({'model': {'query_mode': 'learned'}})
    assert type(dynamic) is type(learned)
    assert dynamic.gamma == learned.gamma == -3. and dynamic.kappa == learned.kappa == 16.
    assert dynamic.decoder_gsiou_weight == learned.decoder_gsiou_weight == 2.
    assert dynamic.encoder_objectness_enabled and not learned.encoder_objectness_enabled


def test_phase1_selection_retained_phase2_selects_AP(modules):
    t = modules.trainer
    phase1 = t.build_training_phase({}, 'encoder_pretrain')
    assert t._primary_metric({'seed_grounded_recall@500': .7, 'val_loss': 2.}, phase1, [100, 500]) == ('seed_grounded_recall@500', .7)
    phase2 = t.build_training_phase({}, 'decoder_handoff')
    assert t._primary_metric({'AP': .16, 'decoder_grounded_recall': .72}, phase2, [500]) == ('AP', .16)
    joint = t.build_training_phase({}, 'joint')
    assert t._primary_metric({'AP': .2}, joint, [500]) == ('AP', .2)


@pytest.mark.parametrize('mode', ['dynamic', 'learned'])
def test_training_diagnostics_are_mode_appropriate(modules, mode):
    t = modules.trainer
    samples, captions, targets = batch()
    outputs = make_model(modules, mode).eval()(samples, captions)
    losses = criterion(modules, mode)(outputs, targets, return_matches=True)
    accumulator = t._MetricAccumulator()
    t._collect_batch_metrics(accumulator, outputs=outputs, targets=targets, criterion=criterion(modules, mode),
        topk_values=[100, 500], iou_threshold=.5,
        phase=t.build_training_phase({}, 'decoder_handoff'), matches=losses['_matches'])
    metrics = dict(accumulator.means(), AP=.2, val_loss=1.)
    assert 'decoder_span_mass' in metrics and 'decoder_box_iou' in metrics
    assert ('decoder_box_iou_gain' in metrics) == (mode == 'dynamic')
    reported = t._reported_metrics(metrics, t.build_training_phase({}, 'decoder_handoff'), [500])
    assert reported['AP'] == .2
    assert ('decoder_span_mass' in reported) == (mode == 'learned')
    lines = t._phase_metric_lines(metrics, t.build_training_phase({}, 'decoder_handoff'), [500])
    assert 'AP=0.2000' in '\n'.join(lines)
    assert ('seed_box_iou' in '\n'.join(lines)) is False


def test_phase2_validation_computes_AP_without_second_model_pass(modules, monkeypatch):
    t = modules.trainer
    calls = []
    class FakeCOCO:
        def __init__(self, **kwargs): pass
        def update(self, **kwargs): calls.append(kwargs['outputs'])
        def compute(self, **kwargs): return {'AP': .123, 'AP50': .3}
    monkeypatch.setattr(t, 'CocoHBBAccumulator', FakeCOCO, raising=False)
    samples, captions, targets = batch()
    phase = t.build_training_phase({}, 'decoder_handoff')
    metrics = t.validation_summary(make_model(modules, 'learned'), criterion(modules, 'learned'),
        [(samples, targets, captions)], torch.device('cpu'), 'fp32', phase, phase.loss_scales,
        topk_values=[500], iou_threshold=.5, image_size=64, ontology_classes=('ship', 'large vehicle'))
    assert len(calls) == 1 and calls[0]['pred_boxes'].shape[1] == 100
    assert metrics['AP'] == .123
    reported = t._reported_metrics(metrics, phase, [500])
    assert 'AP' in reported and 'AP50' not in reported


def test_diagnostic_phrase_scoring_does_not_require_seed_objectness(modules):
    d = modules.diagnostic
    stage = dict(phrase=torch.tensor([.3, .8]), no_object=torch.tensor([.6, .1]), objectness=None)
    assert np.allclose(d.score_values(stage, 'phrase'), [.3, .8])
    assert np.allclose(d.score_values(stage, 'foreground'), [.4, .9])
    for mode in ['product', 'objectness']:
        with pytest.raises(ValueError, match='no encoder-seed objectness'):
            d.score_values(stage, mode)


def test_optional_real_coco_evaluation(modules):
    pytest.importorskip('pycocotools')
    d = modules.diagnostic
    gt = dict(images=[dict(id=1, width=64, height=64)], categories=[dict(id=1, name='ship')],
              annotations=[dict(id=1, image_id=1, category_id=1, bbox=[10, 10, 20, 20],
                                area=400, iscrowd=0)])
    summary, classes, _ = d.coco_eval(gt, d.perfect_predictions(gt))
    assert summary['AP'] > .999 and classes[0]['AP'] > .999


def _diagnostic_imports(modules, monkeypatch):
    """Provide importable test doubles; COCO accumulation/scoring is NOT claimed real."""
    def caption_masks(caption, classes, offsets, valid):
        result = {}
        for cid, phrase in enumerate(classes):
            start = caption.find(phrase)
            if start >= 0:
                spans = torch.tensor([[start, start + len(phrase)]], device=offsets.device)
                result[cid] = modules.common['char_spans_to_token_mask'](spans, offsets, valid).any(0)
        return result

    class FakeCOCO:
        def __init__(self, image_size, ontology_classes, **kwargs):
            self.size, self.classes = image_size, ontology_classes
            self.ground_truth = dict(images=[], annotations=[], categories=[
                dict(id=i+1, name=c) for i, c in enumerate(ontology_classes)])
            self.predictions = []

        def update(self, *, outputs, targets, captions):
            boxes = modules.common['normalized_cxcywh_to_absolute_xyxy'](
                outputs['pred_boxes'], self.size).clamp(0, self.size - 1)
            probability = outputs['pred_token_logits'].float().softmax(-1)
            for b, target in enumerate(targets):
                iid = int(target['image_id'])
                self.ground_truth['images'].append(dict(id=iid, width=self.size, height=self.size))
                for box, label in zip(target['boxes_abs'], target['labels']):
                    xywh = modules.diagnostic.xywh(box)
                    self.ground_truth['annotations'].append(dict(id=len(self.ground_truth['annotations'])+1,
                        image_id=iid, category_id=int(label)+1, bbox=xywh, area=xywh[2]*xywh[3], iscrowd=0))
                masks = caption_masks(captions[b], self.classes,
                                      outputs['text_offsets'][b], outputs['valid_token_mask'][b])
                class_ids = list(masks)
                for q in torch.nonzero(outputs['query_mask'][b]).flatten():
                    scores = torch.stack([probability[b, q, :-1][mask].sum() for mask in masks.values()])
                    value, label = scores.max(0)
                    self.predictions.append(dict(image_id=iid, category_id=class_ids[int(label)]+1,
                        bbox=modules.diagnostic.xywh(boxes[b, q]), score=float(value)))

        def compute(self, **kwargs):
            return dict(AP=.1, AP50=.2, AP75=.05)

    imports = {
        'src.engine.evaluator': dict(CocoHBBAccumulator=FakeCOCO, build_caption_class_token_masks=caption_masks),
        'src.data.phrase_token_targets': dict(char_spans_to_token_mask=modules.common['char_spans_to_token_mask']),
        'src.losses.box_ops': dict(normalized_cxcywh_to_absolute_xyxy=modules.common['normalized_cxcywh_to_absolute_xyxy']),
        'src.utils': dict(move_targets_to_device=lambda targets, device: targets),
    }
    for name, values in imports.items():
        module = ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)


def _toy_collected_cache(modules, monkeypatch, tmp_path, mode):
    _diagnostic_imports(modules, monkeypatch)
    samples, captions, targets = batch()
    records = []
    for i, target in enumerate(targets):
        image_path, annotation_path = tmp_path/f'image_{i}.png', tmp_path/f'image_{i}.txt'
        Image.new('RGB', (64, 64), (120, 120, 120)).save(image_path)
        annotation_path.write_text('toy annotation, not read by the collector\n')
        target.update(image_id=torch.tensor(i), file_name=image_path.name,
                      labels=torch.tensor([0, 1]), difficulty=torch.zeros(2, dtype=torch.long),
                      boxes_abs=modules.common['normalized_cxcywh_to_absolute_xyxy'](target['boxes'], 64))
        records.append(SimpleNamespace(image_id=i, image_path=image_path, annotation_path=annotation_path))
    dataset = SimpleNamespace(ontology=SimpleNamespace(classes=('ship', 'large vehicle')),
                              image_size=64, records=records)
    d = modules.diagnostic
    monkeypatch.setattr(d, 'loader_for', lambda *args: [(samples, targets, captions)])
    # Only the oracle scoring step is stubbed; conversion equality is really checked.
    monkeypatch.setattr(d, 'coco_eval', lambda *args: (dict(AP=1., AP50=1., AP75=1.), [], None))
    cache = d.collect_pass(make_model(modules, mode), dataset, torch.device('cpu'), 'fp32', 2)
    cache['provenance'] = {'query_mode': mode, 'diagnostic_only': True}
    return cache


@pytest.mark.parametrize('mode', ['dynamic', 'learned'])
def test_diagnostic_collect_audit_recall_and_visualize(modules, monkeypatch, tmp_path, mode):
    d = modules.diagnostic
    cache = _toy_collected_cache(modules, monkeypatch, tmp_path, mode)
    assert cache['query_mode'] == mode
    for record in cache['records']:
        assert ('selected_seeds' in record['stages']) == (mode == 'dynamic')
        assert (record['stages']['decoder']['objectness'] is None) == (mode == 'learned')
        assert record['active_queries'] == (100 if mode == 'learned' else 10)
    exported = d.export_predictions(cache['records'], mode='phrase')
    assert len(exported) == 2 * (100 if mode == 'learned' else 10)
    stage_rows, per_class, ceilings = d.recall_tables(cache)
    assert len(per_class) == (2 if mode == 'learned' else 6) and stage_rows and ceilings
    if mode == 'learned':
        assert all(r['stage'] == 'decoder' and r['K'] in (100, 'all') for r in stage_rows)
    rows, counts, confidence = d.prediction_audit(cache)
    assert len(rows) == len(exported) and len(counts) == 2
    assert all((r['objectness'] is None) == (mode == 'learned') for r in rows)
    if mode == 'learned':
        assert all(r['objectness_median'] is None for r in confidence)
    path = tmp_path/'cache.pt'
    torch.save(cache, path)
    d.cmd_visualize(SimpleNamespace(cache=path, out=tmp_path/'visuals', count=2, topk=3, seed=42))
    assert len(list((tmp_path/'visuals').glob('*.jpg'))) == 2


def test_learned_analysis_skips_only_unavailable_objectness_tests(modules, monkeypatch, tmp_path):
    import json
    d = modules.diagnostic
    cache = _toy_collected_cache(modules, monkeypatch, tmp_path, 'learned')
    path = tmp_path/'cache.pt'
    torch.save(cache, path)
    calls = []
    def fake_coco(gt, predictions, cap):
        calls.append(len(predictions))
        # Last call is the direct ground-truth oracle, not a detector result.
        perfect = len(predictions) == len(gt['annotations']) and all(p['score'] == 1. for p in predictions)
        result = dict(AP=1., AP50=1., AP75=1.) if perfect else dict(AP=.1, AP50=.2, AP75=.05)
        classes = [dict(class_id=i, **{'class': c}, **result) for i, c in enumerate(cache['classes'])]
        return result, classes, SimpleNamespace(_gts={})
    monkeypatch.setattr(d, 'coco_eval', fake_coco)
    d.cmd_analyze(SimpleNamespace(cache=path, out=tmp_path/'analysis'))
    summary = json.loads((tmp_path/'analysis'/'summary.json').read_text())
    assert summary['skipped_variants'] == ['legacy_product', 'objectness_only', 'current_maxDets300']
    assert len(summary['score_sweep']) == 6
    assert all('R300_global' not in r and 'R500_global' not in r for r in summary['per_class'])
    assert all(r['score'] not in {'objectness', 'product'} for r in summary['score_sweep'])
    assert (tmp_path/'analysis'/'per_class.csv').exists()


@pytest.mark.parametrize('position_mode', ['reference_rope', 'sine_2d'])
def test_2d_point_refinement_is_not_box_refinement(modules, position_mode):
    model = make_model(modules, 'learned', decoder_layers=3, position_mode=position_mode).eval()
    samples, captions, targets = batch()
    captures, hooks = [], []
    for layer in model.decoder.layers:
        def capture(_module, _args, kwargs):
            captures.append(kwargs['reference_points'])
        hooks.append(layer.cross_attention.register_forward_pre_hook(capture, with_kwargs=True))
    for head in model.decoder.refine_heads:
        with torch.no_grad():
            head.bias.copy_(torch.tensor([.2, -.3]))
    out = model(samples, captions)
    assert len(captures) == 3
    assert all(r.shape == (2, 100, 3, 2) for r in captures)
    first = out['initial_reference_points']
    expected = first
    for ref in captures:
        assert torch.allclose(ref[:, :, 0], expected)
        expected = (torch.logit(expected) + torch.tensor([.2, -.3])).sigmoid()
    # Separate full-box head; changing it must not move attention reference points.
    captures.clear()
    with torch.no_grad():
        model.decoder.box_heads[0].layers[-1].bias.add_(1.)
    changed = model(samples, captions)
    assert torch.equal(changed['initial_reference_points'], first)
    assert not torch.equal(out['pred_boxes'], changed['pred_boxes'])
    expected = first
    for ref in captures:
        assert torch.allclose(ref[:, :, 0], expected)
        expected = (torch.logit(expected) + torch.tensor([.2, -.3])).sigmoid()
    loss = criterion(modules, 'learned')(changed, targets)['loss_total']
    loss.backward()
    parameters = [model.decoder.learned_queries.query_pos.weight,
                  model.decoder.ref_point_head.weight, *[h.weight for h in model.decoder.refine_heads]]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in parameters)
    for hook in hooks:
        hook.remove()


def test_zero_targets_positional_queries_and_padding_ratios(modules):
    model = make_model(modules, 'learned').eval()
    samples, captions, _ = batch()
    state = model._encode(samples, captions)
    queries = model.decoder.learned_queries(state['memory'])
    assert torch.count_nonzero(queries.content) == 0
    capture = {}
    def self_hook(_module, args, kwargs):
        capture['q'], capture['k'], capture['v'] = args[0], args[1], kwargs['value']
    def cross_hook(_module, args, kwargs):
        capture['references'] = kwargs['reference_points']
    a = model.decoder.layers[0].self_attention.register_forward_pre_hook(self_hook, with_kwargs=True)
    b = model.decoder.layers[0].cross_attention.register_forward_pre_hook(cross_hook, with_kwargs=True)
    scales = torch.tensor([[[.75, .5], [1., 1.], [.5, .25]]]).expand(2, -1, -1)
    output = model.decoder(queries.content, queries.query_pos, queries.query_mask,
        memory=state['memory'], memory_padding_mask=state['multiscale'].padding_mask,
        spatial_shapes=state['multiscale'].spatial_shapes,
        level_start_index=state['multiscale'].level_start_index, valid_ratios=scales,
        text_tokens=state['text'].token_features, valid_token_mask=state['text'].valid_token_mask)
    assert torch.equal(capture['q'], queries.query_pos)
    assert torch.equal(capture['k'], queries.query_pos)
    assert torch.count_nonzero(capture['v']) == 0
    assert torch.allclose(capture['references'], output.initial_reference_points[:, :, None] * scales[:, None])
    assert len(output.boxes) == 2 and all(box.shape == (2, 100, 4) for box in output.boxes)
    a.remove(); b.remove()


def test_learned_phase1_removes_objectness_seed_recalls_and_selects_loss(modules):
    t = modules.trainer
    model = make_model(modules, 'learned')
    samples, captions, targets = batch()
    outputs = model(samples, captions, encoder_only=True)
    crit = criterion(modules, 'learned')
    losses = crit(outputs, targets, loss_scales={'encoder': 1., 'decoder': 0.}, return_matches=True)
    assert 'encoder_objectness' not in losses
    acc = t._MetricAccumulator()
    phase = t.build_training_phase({}, 'encoder_pretrain')
    t._add_loss_metrics(acc, losses)
    t._collect_batch_metrics(acc, outputs=outputs, targets=targets, criterion=crit,
        topk_values=[100, 200, 300, 500], iou_threshold=.5, phase=phase, matches=losses['_matches'])
    metrics = acc.means()
    metrics['val_loss'] = metrics['val_loss_total']
    assert not any('objectness' in k or 'recall@' in k for k in metrics)
    report = t._reported_metrics(metrics, phase, [100, 500])
    assert {'val_encoder_token', 'val_encoder_l1', 'val_encoder_gsiou'} <= report.keys()
    assert t._primary_metric(metrics, phase, [100, 500], query_mode='learned') == ('negative_val_loss', -metrics['val_loss'])
    text = '\n'.join(t._phase_metric_lines(metrics, phase, [100, 500]))
    assert 'Recall' not in text and 'recall@' not in text and 'objectness' not in text


def test_learned_keeps_no_object_and_box_losses_with_empty_ground_truth(modules):
    model = make_model(modules, 'learned')
    samples, captions, _ = batch()
    targets = [dict(boxes=torch.empty(0, 4), phrase_spans=torch.empty(0, 2, dtype=torch.long)) for _ in captions]
    out = model(samples, captions)
    losses = criterion(modules, 'learned')(out, targets)
    assert losses['decoder_l1'] == 0 and losses['decoder_gsiou'] == 0
    assert losses['decoder_token'] > 0 and 'encoder_objectness' not in losses
    losses['loss_total'].backward()
    assert model.decoder.layers[-1].grounding_fusion.no_object.weight.grad.abs().sum() > 0


def test_legacy_4d_learned_checkpoint_cannot_resume_2d(modules):
    model = make_model(modules, 'learned')
    checkpoint = checkpoint_of(model, phase='decoder_handoff')
    checkpoint['model']['decoder.learned_queries.reference_logits.weight'] = torch.zeros(100, 4)
    with pytest.raises(ValueError, match='Old 4D'):
        modules.checkpoint.load_query_model_state(model, checkpoint)


def test_learned_same_design_missing_weight_rejected(modules):
    model = make_model(modules, 'learned')
    checkpoint = checkpoint_of(model)
    checkpoint['model'].pop('encoder.layers.0.visual_query.weight')
    with pytest.raises(RuntimeError, match='Missing key'):
        modules.checkpoint.load_query_model_state(model, checkpoint, allow_phase1_handoff=True)


def test_learned_one_layer_has_no_unused_refinement_head(modules):
    model = make_model(modules, 'learned', decoder_layers=1)
    assert len(model.decoder.refine_heads) == 0
    samples, captions, targets = batch()
    out = model(samples, captions)
    assert out['aux_outputs'] == []
    criterion(modules, 'learned')(out, targets)['loss_total'].backward()
    assert model.decoder.ref_point_head.weight.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Real CUDA/MMCV backend not available')
def test_real_cuda_rope_point_decoder_smoke():
    pytest.importorskip('mmcv.ops.multi_scale_deform_attn')
    from src.models.transformer.point_decoder import LearnedPointDecoder
    decoder = LearnedPointDecoder(d_model=32, num_heads=4, num_levels=3, cross_points=2,
        num_layers=2, dim_feedforward=64, dropout=0., position_mode='reference_rope',
        rope_base=100., rope_scale=8.).cuda()
    memory = torch.randn(2, 21, 32, device='cuda', requires_grad=True)
    q = decoder.learned_queries(memory)
    out = decoder(q.content, q.query_pos, q.query_mask, memory=memory,
        memory_padding_mask=torch.zeros(2, 21, dtype=torch.bool, device='cuda'),
        spatial_shapes=torch.tensor([[4,4],[2,2],[1,1]], device='cuda'),
        level_start_index=torch.tensor([0,16,20], device='cuda'),
        valid_ratios=torch.ones(2,3,2,device='cuda'),
        text_tokens=torch.randn(2,5,32,device='cuda'),
        valid_token_mask=torch.ones(2,5,dtype=torch.bool,device='cuda'))
    loss = sum(box.square().mean() + logits.log_softmax(-1)[..., 0].neg().mean()
               for box, logits in zip(out.boxes, out.grounding_logits))
    assert torch.isfinite(loss)
    loss.backward()
    for p in [decoder.learned_queries.query_pos.weight, decoder.ref_point_head.weight,
              decoder.refine_heads[0].weight, memory]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_no_objectness_phase1_cannot_feed_dynamic_phase2(modules):
    source = make_model(modules, 'learned')
    target = make_model(modules, 'dynamic')
    with pytest.raises(ValueError, match='no trained encoder objectness'):
        modules.checkpoint.load_query_model_state(target, checkpoint_of(source), allow_phase1_handoff=True)


def test_point_revision_dynamic_losses_identical_to_original_criterion(modules):
    result = subprocess.run(['git', 'cat-file', 'blob', 'e93ec237fb0b25ea9158e79fcbd55c69cdd4eeea'],
                            cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        pytest.skip('Baseline criterion blob unavailable; use a Git checkout.')
    legacy = source_module('src/losses/criterion.py', modules.common,
                           source=result.stdout, tag='original_criterion')
    samples, captions, targets = batch()
    outputs = make_model(modules, 'dynamic').eval()(samples, captions)
    old = legacy.SetCriterion(modules.common['HungarianMatcher'](image_size=64), image_size=64)
    new = criterion(modules)
    assert_equal(old(outputs, targets), new(outputs, targets))
