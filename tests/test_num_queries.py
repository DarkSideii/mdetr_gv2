"""CPU tests for the learned-query count hyperparameter.

Exercise the actual config loader, builder, model constructor, initializer and
point-decoder loop. Optional backbone/text/attention components are replaced by
small explicit test doubles; these tests do not validate CUDA/MMCV kernels.
"""
from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _source(relative, dependencies=None):
    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.level
    )]
    name = "_num_queries_test_" + relative.replace("/", "_").replace(".", "_")
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__dict__.update(dependencies or {})
    sys.modules[name] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


class _Block(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.out_channels = [4, 4, 4]
        self.weight = nn.Parameter(torch.randn(1))


class _DynamicDecoder(_Block):
    def __init__(self, **kwargs):
        assert "num_queries" not in kwargs
        super().__init__()


class _Selector(nn.Module):
    def __init__(self, *, max_queries, min_queries, **kwargs):
        super().__init__()
        self.max_queries, self.min_queries = max_queries, min_queries


class _MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        widths = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths, widths[1:]))

    def forward(self, value):
        for i, layer in enumerate(self.layers):
            value = layer(value)
            if i + 1 < len(self.layers):
                value = torch.relu(value)
        return value


class _PointLayer(nn.Module):
    def __init__(self, *, d_model, **kwargs):
        super().__init__()
        self.projection = nn.Linear(d_model, d_model)

    def forward(self, query, query_pos, *, reference_points, text_tokens, memory, **kwargs):
        assert reference_points.shape == (*query.shape[:2], 2)
        direction = torch.arange(query.shape[-1], device=query.device, dtype=query.dtype)
        hidden = query + self.projection(query_pos + memory.mean(1, keepdim=True))
        hidden = hidden + reference_points[..., :1] * direction
        token_logits = hidden @ text_tokens.transpose(1, 2)
        return hidden, torch.cat((token_logits, hidden[..., :1]), -1)


@pytest.fixture(scope="module")
def modules():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    config = _source("src/config.py")
    query = _source("src/models/queries/learned_queries.py")
    point = _source("src/models/transformer/point_decoder.py", {
        "LearnedQueryInitializer": query.LearnedQueryInitializer,
        "MLP": _MLP,
        "inverse_sigmoid": lambda value: torch.logit(value.clamp(1e-5, 1 - 1e-5)),
    })
    point.PointDecoderLayer = _PointLayer
    model = _source("src/models/mdetr_gv2.py", {
        "CSPDarknetBackbone": _Block, "FrozenCLIPTextEncoder": _Block,
        "VisualPAN": _Block, "DeformableMultimodalEncoder": _Block,
        "EncoderProposalHead": _Block, "DynamicQuerySelector": _Selector,
        "LearnedPointDecoder": point.LearnedPointDecoder,
        "DeformableDecoder": _DynamicDecoder,
    })
    build = _source("src/build.py", {"get": config.get, "MDETRGv2": model.MDETRGv2})
    yield SimpleNamespace(config=config, query=query, point=point, model=model, build=build)
    torch.set_num_threads(threads)


def _config(mode="learned", **model_settings):
    return {
        "data": {"dataset_type": "dota", "image_size": 704},
        "model": {
            "query_mode": mode, "d_model": 16, "num_heads": 4,
            "dim_feedforward": 32, "dropout": 0.0,
            "decoder": {"layers": 2},
            "dynamic_queries": {"max_queries": 23, "min_queries": 5},
            **model_settings,
        },
    }


@pytest.mark.parametrize("count", [1, 17, 100, 200, 300])
def test_count_flows_from_yaml_override_through_decoder(modules, tmp_path, count):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_config()), encoding="utf-8")
    config = modules.config.load_config(path, [f"model.num_queries={count}"])
    model = modules.build.build_model(config)
    initializer = model.decoder.learned_queries
    assert initializer.num_queries == count
    assert initializer.query_pos.weight.shape == (count, 16)
    memory = torch.randn(2, 21, 16)
    queries = initializer(memory)
    assert queries.content.shape == queries.query_pos.shape == (2, count, 16)
    assert queries.query_mask.shape == (2, count) and queries.query_mask.all()
    assert torch.count_nonzero(queries.content) == 0
    output = model.decoder(
        queries.content, queries.query_pos, queries.query_mask,
        memory=memory, memory_padding_mask=torch.zeros(2, 21, dtype=torch.bool),
        spatial_shapes=torch.tensor([[4, 4], [2, 2], [1, 1]]),
        level_start_index=torch.tensor([0, 16, 20]), valid_ratios=torch.ones(2, 3, 2),
        text_tokens=torch.randn(2, 5, 16), valid_token_mask=torch.ones(2, 5, dtype=torch.bool),
    )
    assert output.initial_reference_points.shape == (2, count, 2)
    assert all(value.shape == (2, count, 2) for value in output.reference_points)
    assert all(value.shape == (2, count, 4) for value in output.boxes)
    assert all(value.shape == (2, count, 6) for value in output.grounding_logits)
    sum(value.square().mean() for value in output.boxes + output.grounding_logits).backward()
    grad = initializer.query_pos.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert config["model"]["num_queries"] == count


@pytest.mark.parametrize("bad", [0, -1, True, False, 1.5, 100.0, "100", None, [], {}])
def test_invalid_counts_are_rejected_without_coercion(modules, bad):
    with pytest.raises(modules.config.ConfigError, match="model.num_queries"):
        modules.config.validate_config(_config(num_queries=bad))
    with pytest.raises(ValueError, match="num_queries"):
        modules.query.LearnedQueryInitializer(16, num_queries=bad)
    with pytest.raises(ValueError, match="num_queries"):
        modules.build.build_model(_config(num_queries=bad))


def test_default_is_100_and_matches_explicit_default(modules):
    torch.manual_seed(7)
    default = modules.build.build_model(_config())
    torch.manual_seed(7)
    explicit = modules.build.build_model(_config(num_queries=100))
    assert default.decoder.learned_queries.num_queries == 100
    assert default.state_dict().keys() == explicit.state_dict().keys()
    for name, value in default.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[name], rtol=0, atol=0)


def test_yaml_value_and_cli_override(modules, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_config(num_queries=200)), encoding="utf-8")
    config = modules.config.load_config(path)
    assert modules.build.build_model(config).decoder.learned_queries.num_queries == 200
    config = modules.config.load_config(path, ["model.num_queries=300"])
    assert modules.build.build_model(config).decoder.learned_queries.num_queries == 300


def test_num_queries_does_not_change_dynamic_model(modules):
    torch.manual_seed(12)
    original = modules.build.build_model(_config("dynamic"))
    torch.manual_seed(12)
    configured = modules.build.build_model(_config("dynamic", num_queries=300))
    assert configured.query_selector.max_queries == 23
    assert configured.query_selector.min_queries == 5
    assert not hasattr(configured.decoder, "learned_queries")
    assert original.state_dict().keys() == configured.state_dict().keys()
    for name, value in original.state_dict().items():
        torch.testing.assert_close(value, configured.state_dict()[name], rtol=0, atol=0)


def test_nondefault_count_checkpoint_round_trip(modules, tmp_path):
    config = _config(num_queries=200)
    model = modules.build.build_model(config)
    path = tmp_path / "checkpoint.pt"
    torch.save({"config": config, "model": model.state_dict()}, path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored = modules.build.build_model(saved["config"])
    restored.load_state_dict(saved["model"], strict=True)
    assert restored.decoder.learned_queries.query_pos.num_embeddings == 200
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
