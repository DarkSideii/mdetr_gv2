"""Configuration, CLI and checkpoint contracts for the learned-query count."""
from types import SimpleNamespace

import pytest
import torch
import yaml

from conftest import ROOT, make_model, source_module


def config(**settings):
    return {'data': {'dataset_type': 'dota', 'image_size': 704},
            'model': {'d_model': 32, 'num_heads': 4, 'dim_feedforward': 64,
                      'dropout': 0., 'decoder': {'layers': 2}, **settings}}


@pytest.mark.parametrize('count', [1, 17, 100, 200, 300])
def test_yaml_cli_to_model(modules, tmp_path, count):
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(config(num_queries=50)))
    cfg = modules.config.load_config(path, [f'model.num_queries={count}'])
    model = modules.build.build_model(cfg)
    assert model.decoder.learned_queries.num_queries == count
    assert model.decoder.learned_queries.query_pos.weight.shape == (count, 32)


@pytest.mark.parametrize('bad', [0, -1, True, False, 1.5, 100.0, '100', None, [], {}])
def test_invalid_counts_rejected(modules, bad):
    with pytest.raises(modules.config.ConfigError, match='model.num_queries'):
        modules.config.validate_config(config(num_queries=bad))
    with pytest.raises(ValueError, match='num_queries'):
        modules.common['LearnedQueryInitializer'](32, num_queries=bad)
    with pytest.raises(ValueError, match='num_queries'):
        modules.build.build_model(config(num_queries=bad))


def test_default_matches_explicit_100(modules):
    a = make_model(modules)
    b = make_model(modules, num_queries=100)
    assert a.decoder.learned_queries.num_queries == 100
    for key, value in a.state_dict().items():
        torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)


@pytest.mark.parametrize('key', ['model.query_mode', 'model.dynamic_queries',
                                 'loss.weights.encoder_objectness', 'training.metrics.seed_topk'])
def test_removed_options_fail_clearly(modules, tmp_path, key):
    path = tmp_path/'config.yaml'; path.write_text(yaml.safe_dump(config()))
    with pytest.raises(modules.config.ConfigError, match='Remove'):
        modules.config.load_config(path, [f'{key}={{}}'])


@pytest.mark.parametrize('path', ['configs/generic_dota.yaml', 'configs/generic_fair1m.yaml'])
def test_templates_define_complete_learned_recipe(modules, path):
    cfg = modules.config.load_config(ROOT/path)
    assert cfg['model']['num_queries'] == 100
    assert cfg['training']['precision'] == 'fp32'
    assert cfg['scheduler']['type'] == 'step' and cfg['scheduler']['warmup_fraction'] == 0.
    assert cfg['training']['phases']['joint']['epochs'] == 100
    assert modules.build.build_criterion(cfg) is not None


def test_explicit_query_cli_overrides_yaml_override(modules):
    train = source_module('train.py', modules.common)
    evaluation = source_module('evaluate.py', modules.common)
    args = SimpleNamespace(set=['model.num_queries=100'], num_queries=200,
                           encoder_layers=None, decoder_layers=None, encoder_points=None,
                           decoder_cross_points=None, position_mode=None, lr_text_encoder=None,
                           train_text_encoder=False, freeze_text_encoder=False)
    for helper in (train._append_explicit_overrides, evaluation._append_architecture_overrides):
        assert helper(args)[-1] == 'model.num_queries=200'
