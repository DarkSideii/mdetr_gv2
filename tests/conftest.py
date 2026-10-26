"""CPU fixtures: actual source, with explicit substitutes for pretrained/compiled modules."""
from __future__ import annotations

import ast
from copy import deepcopy
import importlib.util
from pathlib import Path
import re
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
    name = '_learned_test_' + (tag or relative.replace('/', '_').replace('.', '_'))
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

    def forward(self, *, query, value, reference_points, **kwargs):
        assert reference_points.shape[-1] == 2
        xy = reference_points.mean(2)
        coordinates = xy.repeat(1, 1, query.shape[-1] // 2)
        return self.projection(query + value.mean(1, keepdim=True) + coordinates)


@pytest.fixture(scope='module')
def modules():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    common = {}
    for path in ['src/losses/box_ops.py', 'src/losses/gsiou.py',
                 'src/data/phrase_token_targets.py', 'src/losses/matcher.py',
                 'src/losses/criterion.py', 'src/models/heads.py',
                 'src/models/grounding.py', 'src/models/position/reference_position.py',
                 'src/models/queries/learned_queries.py']:
        common.update(symbols(source_module(path, common)))
    common.update(OfficialMultiScaleDeformableAttention=FakeAttention,
                  RoPEKeyAwareMultiScaleDeformableAttention=FakeAttention)
    decoder = source_module('src/models/transformer/point_decoder.py', common)
    common.update(symbols(decoder))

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
    def check_split(checkpoint, expected):
        if checkpoint.get('data_split') != expected:
            raise ValueError('Checkpoint and current train/validation split differ.')

    def caption_spans(caption, phrase):
        return [(m.start(), m.end()) for m in re.finditer(re.escape(phrase), caption)]

    common.update(move_targets_to_device=lambda targets, device: targets,
                  check_checkpoint_split=check_split,
                  training_split_metadata=lambda train, val: train.split_metadata,
                  get_ontology=lambda name: SimpleNamespace(classes=('ship', 'large vehicle')),
                  find_phrase_spans=caption_spans)
    evaluator = source_module('src/engine/evaluator.py', common)
    common.update(symbols(evaluator))
    optim = source_module('src/engine/optim.py', common)
    common.update(symbols(optim))
    trainer = source_module('src/engine/trainer.py', common)
    post = source_module('src/postprocess.py', common)
    build = source_module('src/build.py', common)
    diagnostic = source_module('tools/diagnostic_testing.py')
    yield SimpleNamespace(common=common, model=model, config=config, evaluator=evaluator,
                          trainer=trainer, optim=optim, post=post, build=build, diagnostic=diagnostic)
    torch.set_num_threads(old_threads)


def make_model(m, seed=42, cls=None, **extra):
    torch.manual_seed(seed)
    kwargs = dict(backbone_name='fake', backbone_pretrained=False, clip_model_name='fake',
                  clip_local_files_only=True, clip_frozen=True, d_model=32, num_heads=4,
                  num_feature_levels=3, neck_blocks=1, encoder_layers=3, decoder_layers=2,
                  encoder_points=2, decoder_cross_points=2, dim_feedforward=64, dropout=0.,
                  position_mode='reference_rope', rope_base=100., rope_scale=8.,
                  num_queries=100)
    kwargs.update(extra)
    return (cls or m.model.MDETRGv2)(**kwargs)


def batch():
    torch.manual_seed(93)
    samples = Samples(torch.randn(2, 3, 32, 32), torch.zeros(2, 32, 32, dtype=torch.bool))
    captions = ['ship near large vehicle', 'ship near large vehicle']
    targets = [dict(boxes=torch.tensor([[.3, .4, .2, .15], [.7, .6, .15, .1]]),
                    phrase_spans=torch.tensor([[0, 4], [10, 23]])) for _ in captions]
    return samples, captions, targets


def criterion(m):
    return m.common['SetCriterion'](m.common['HungarianMatcher'](image_size=64), image_size=64)

