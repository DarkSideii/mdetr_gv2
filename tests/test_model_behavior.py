# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

import re
import sys
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from src.data.collate import nested_tensor_from_list
from src.data.phrase_token_targets import build_span_targets, pool_spans
from src.engine.trainer import (
    _capture_base_trainability,
    _set_phase_trainability,
    build_training_phase,
)
from src.losses.criterion import LossScales, SetCriterion
from src.losses.matcher import HungarianMatcher
from src.models.fusion.pan_neck import PANNeck
from src.models.mdetr_gv2 import MDETRGv2
from src.models.transformer.multiscale import flatten_multiscale
from src.postprocess import postprocess_detections


class _TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Conv2d(3, 16, 3, stride=8, padding=1),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
        ])
        self.feature_info = SimpleNamespace(
            reduction=lambda: [8, 16, 32], channels=lambda: [16, 32, 64],
        )

    def forward(self, images):
        features = []
        for layer in self.stages:
            images = torch.nn.functional.silu(layer(images))
            features.append(images)
        return features


class _TinyTokenizer:
    is_fast = True

    def __init__(self):
        self.vocabulary = {}

    def __call__(self, captions, *, max_length, **kwargs):
        rows = []
        for caption in captions:
            words = list(re.finditer(r"\w+|[^\w\s]", caption))[:max_length - 2]
            ids = [self.vocabulary.setdefault(word.group().lower(), len(self.vocabulary) + 3)
                   for word in words]
            rows.append(([1, *ids, 2], [(0, 0), *(word.span() for word in words), (0, 0)]))
        length = max(len(ids) for ids, _ in rows)
        input_ids = torch.zeros(len(rows), length, dtype=torch.long)
        attention = torch.zeros_like(input_ids)
        special = torch.ones_like(input_ids)
        offsets = torch.zeros(len(rows), length, 2, dtype=torch.long)
        for index, (ids, spans) in enumerate(rows):
            input_ids[index, :len(ids)] = torch.tensor(ids)
            attention[index, :len(ids)] = 1
            special[index, 1:len(ids) - 1] = 0
            offsets[index, :len(ids)] = torch.tensor(spans)
        return {"input_ids": input_ids, "attention_mask": attention,
                "special_tokens_mask": special, "offset_mapping": offsets}


class _TinyCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=32)
        self.embedding = nn.Embedding(64, 32)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def _model(**overrides):
    options = {
        "backbone_name": "cspdarknet53", "backbone_pretrained": False,
        "clip_model_name": "openai/clip-vit-base-patch32", "clip_local_files_only": True,
        "clip_frozen": True, "d_model": 32, "num_heads": 2, "num_feature_levels": 3,
        "neck_blocks": 1, "encoder_layers": 2, "decoder_layers": 2,
        "encoder_points": 2, "decoder_cross_points": 2, "dim_feedforward": 64,
        "dropout": 0.0, "num_queries": 7, "max_candidate_spans": 4,
        "min_span_confidence": 0.25,
    }
    return MDETRGv2(**(options | overrides))


@pytest.fixture
def model_factory(monkeypatch, cpu_deformable):
    # Replace pretrained loading; cpu_deformable supplies the test-only attention operator.
    timm = ModuleType("timm")
    timm.create_model = lambda *args, **kwargs: _TinyVision()
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *args, **kwargs: _TinyTokenizer())
    transformers.CLIPTextModel = SimpleNamespace(from_pretrained=lambda *args, **kwargs: _TinyCLIP())
    monkeypatch.setitem(sys.modules, "timm", timm)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    torch.manual_seed(19)
    return _model


@pytest.fixture
def example_batch():
    torch.manual_seed(7)
    samples = nested_tensor_from_list([torch.rand(3, 64, 64), torch.rand(3, 48, 64)])
    captions = ["A blue crate near a cart.", "A crane."]
    phrases = [["blue crate", "cart"], ["crane"]]
    boxes = [[[0.3, 0.4, 0.2, 0.25], [0.7, 0.6, 0.15, 0.2]], [[0.5, 0.5, 0.3, 0.4]]]
    targets = [{
        "caption": caption, "boxes": torch.tensor(box),
        "phrase_spans": torch.tensor([(caption.index(name), caption.index(name) + len(name))
                                      for name in names]),
    } for caption, names, box in zip(captions, phrases, boxes)]
    return samples, targets, captions


def _criterion():
    return SetCriterion(HungarianMatcher(image_size=64), image_size=64)


def _assert_gradient(module):
    gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert sum(gradient.abs().sum().item() for gradient in gradients) > 0


def _fit_span_head(model, targets, captions):
    with torch.no_grad():
        text = model.text(captions, torch.device("cpu"))
        labels, _ = build_span_targets(targets, text.offsets, text.valid_token_mask)
        features = text.token_features[text.valid_token_mask]
        features = torch.cat((features, torch.ones(len(features), 1)), dim=-1)
        desired = torch.nn.functional.one_hot(labels[text.valid_token_mask], 3).float() * 8
        solution = torch.linalg.lstsq(features.double(), desired.double()).solution.float()
        model.span_predictor.classifier.weight.copy_(solution[:-1].T)
        model.span_predictor.classifier.bias.copy_(solution[-1])


def test_pan_uses_valid_phrases_and_ignores_masked_phrases():
    torch.manual_seed(13)
    neck = PANNeck([16, 32, 64], 32, num_blocks=1)
    visual = [torch.randn(2, channels, size, size, requires_grad=True)
              for channels, size in [(16, 8), (32, 4), (64, 2)]]
    phrases = torch.randn(2, 3, 32, requires_grad=True)
    mask = torch.tensor([[True, False, False], [True, True, False]])
    projected = neck.project(visual)
    outputs = neck(projected, phrases, mask)
    changed = phrases.detach().clone()
    changed[~mask] = 100 * torch.randn_like(changed[~mask])
    ignored = neck(projected, changed, mask)
    changed[mask] = -4 * changed[mask]
    conditioned = neck(projected, changed, mask)
    for output, unchanged, different, size in zip(outputs, ignored, conditioned, [8, 4, 2]):
        assert output.shape == (2, 32, size, size)
        torch.testing.assert_close(output, unchanged, rtol=0, atol=0)
        assert not torch.allclose(output, different)
    sum(output.square().mean() for output in outputs).backward()
    assert all(feature.grad is not None and feature.grad.abs().sum() > 0 for feature in visual)
    assert torch.count_nonzero(phrases.grad[~mask]) == 0
    assert phrases.grad[mask].abs().sum() > 0
    for name in ("top_down_p4", "top_down_p3", "bottom_up_p4", "bottom_up_p5"):
        _assert_gradient(getattr(neck, name).phrase_projection)


def test_pan_no_phrases_is_neutral_for_each_image():
    torch.manual_seed(17)
    neck = PANNeck([32, 32, 32], 32, num_blocks=1)
    features = [torch.randn(2, 32, size, size) for size in (8, 4, 2)]
    phrases = torch.randn(2, 2, 32, requires_grad=True)
    mask = torch.tensor([[True, True], [False, False]])
    mixed = neck(features, phrases, mask)
    empty = neck(features, phrases[:, :0], mask[:, :0])
    for guided, neutral in zip(mixed, empty):
        torch.testing.assert_close(guided[1], neutral[1], rtol=0, atol=0)
        assert not torch.allclose(guided[0], neutral[0])
    sum(output[1].square().mean() for output in mixed).backward()
    assert torch.isfinite(phrases.grad).all()
    assert torch.count_nonzero(phrases.grad) == 0


@pytest.mark.parametrize("frozen", [True, False])
def test_phase_one_loss_trains_visual_pan_and_spans_not_decoder(model_factory, example_batch, frozen):
    model = model_factory(clip_frozen=frozen)
    samples, targets, captions = example_batch
    base = _capture_base_trainability(model)
    phase = build_training_phase({}, "encoder_pretrain")
    _set_phase_trainability(model, phase, base)
    outputs = model.forward_encoder(samples, captions, phrase_spans=[t["phrase_spans"] for t in targets])
    losses = _criterion()(outputs, targets, loss_scales=phase.loss_scales)
    assert torch.isfinite(losses["loss_total"]) and losses["loss_total"] > 0
    assert "pred_boxes" not in outputs
    assert set(losses) == {"encoder_span", "pan_region_text", "loss_encoder_total",
                           "loss_decoder_total", "loss_total"}
    losses["loss_total"].backward()
    for module in (model.backbone, model.encoder, model.pan_neck, model.text.projection,
                   model.text.norm, model.span_predictor):
        _assert_gradient(module)
    assert model.region_text_logit_scale.grad.abs() > 0
    assert all(parameter.grad is None and not parameter.requires_grad
               for parameter in model.decoder.parameters())
    assert model.text.clip.training is not frozen
    if frozen:
        assert all(parameter.grad is None and not parameter.requires_grad
                   for parameter in model.text.clip.parameters())
    else:
        _assert_gradient(model.text.clip)
    torch.optim.SGD(model.parameters(), lr=1e-5).step()
    updated = model.forward_encoder(samples, captions, phrase_spans=[t["phrase_spans"] for t in targets])
    updated_loss = _criterion()(updated, targets, loss_scales=phase.loss_scales)["loss_total"]
    assert updated_loss < losses["loss_total"].detach()
    _set_phase_trainability(model, build_training_phase({}, "joint"), base)
    assert all(parameter.requires_grad for parameter in model.decoder.parameters())
    assert all(parameter.requires_grad is not frozen for parameter in model.text.clip.parameters())


def test_phase_one_fuses_annotation_spans_but_evaluation_uses_predictions(model_factory, example_batch):
    model = model_factory()
    samples, targets, captions = example_batch
    with torch.no_grad():
        model.span_predictor.classifier.weight.zero_()
        model.span_predictor.classifier.bias.copy_(torch.tensor([10.0, -10.0, -10.0]))
    fused = []
    handle = model.pan_neck.register_forward_pre_hook(lambda module, args: fused.append(args[1:]))
    outputs = model.forward_encoder(samples, captions, phrase_spans=[t["phrase_spans"] for t in targets])
    _, spans = build_span_targets(targets, outputs["text_offsets"], outputs["valid_token_mask"])
    expected, mask = pool_spans(outputs["text_features"], spans)
    torch.testing.assert_close(fused[0][0], expected)
    assert torch.equal(fused[0][1], mask)
    assert all(not len(candidates) for candidates in outputs["candidate_spans"])
    model.eval()
    model.forward_encoder(samples, captions)
    assert not fused[1][1].any()
    assert torch.count_nonzero(fused[1][0]) == 0
    handle.remove()


@pytest.mark.parametrize("training,encoder_only", [(False, True), (True, False), (False, False)])
def test_annotated_spans_cannot_leak_into_evaluation_or_joint(model_factory, example_batch, training, encoder_only):
    model = model_factory().train(training)
    samples, targets, captions = example_batch
    with pytest.raises(ValueError, match="only accepted during Phase 1 training"):
        model(samples, captions, encoder_only=encoder_only,
              phrase_spans=[target["phrase_spans"] for target in targets])


def test_joint_uses_fused_memory_and_all_losses_backpropagate(model_factory, example_batch):
    model = model_factory()
    samples, targets, captions = example_batch
    _fit_span_head(model, targets, captions)
    captured = {}
    def capture_decoder(module, args, kwargs):
        captured.update(kwargs)
    handle = model.decoder.register_forward_pre_hook(capture_decoder, with_kwargs=True)
    outputs = model(samples, captions)
    handle.remove()
    pan = outputs["pan_outputs"]["features"]
    metadata = flatten_multiscale(pan, samples.mask)
    torch.testing.assert_close(captured["memory"], metadata.memory.masked_fill(
        metadata.padding_mask.unsqueeze(-1), 0.0), rtol=0, atol=0)
    phrases, mask = pool_spans(outputs["text_features"], outputs["candidate_spans"])
    torch.testing.assert_close(captured["phrase_features"], phrases)
    assert torch.equal(captured["phrase_mask"], mask)
    assert outputs["pred_boxes"].shape == (2, 7, 4)
    assert ((outputs["pred_boxes"] > 0) & (outputs["pred_boxes"] < 1)).all()
    assert len(outputs["aux_outputs"]) == 1
    losses = _criterion()(outputs, targets, loss_scales=LossScales(encoder=0.5), return_matches=True)
    assert all((indices >= 0).all() for indices in losses["_phrase_targets"])
    assert all(torch.isfinite(value) for name, value in losses.items() if not name.startswith("_"))
    losses["loss_total"].backward()
    for module in (model.backbone, model.encoder, model.pan_neck, model.text.projection,
                   model.span_predictor, model.decoder.learned_queries, model.decoder.ref_point_head):
        _assert_gradient(module)
    for layer, box_head, phrase_head in zip(model.decoder.layers, model.decoder.box_heads,
                                           model.decoder.phrase_heads):
        _assert_gradient(layer.cross_attention)
        _assert_gradient(box_head.layers[-1])
        _assert_gradient(phrase_head)
    assert all(parameter.grad is None for parameter in model.text.clip.parameters())


@pytest.mark.parametrize("queries", [3, 137])
def test_inference_keeps_configured_query_count_and_phrase_scores(model_factory, example_batch, queries):
    model = model_factory(num_queries=queries).eval()
    samples, targets, captions = example_batch
    _fit_span_head(model, targets, captions)
    with torch.no_grad():
        outputs = model(samples, captions)
    predictions = postprocess_detections(outputs, image_size=64)
    scores = outputs["pred_phrase_logits"].sigmoid().masked_fill(~outputs["phrase_mask"][:, None], -1)
    for index, detections in enumerate(predictions):
        assert len(detections) == queries
        assert {detection["query_index"] for detection in detections} == set(range(queries))
        assert [detection["score"] for detection in detections] == sorted(
            (detection["score"] for detection in detections), reverse=True)
        for detection in detections:
            assert set(detection) == {"query_index", "box_xyxy", "score", "phrase_index"}
            query = detection["query_index"]
            assert detection["score"] == pytest.approx(scores[index, query].max().item())
            assert outputs["phrase_mask"][index, detection["phrase_index"]]
            assert all(0 <= value <= 63 for value in detection["box_xyxy"])


def test_no_candidate_spans_do_not_create_caption_or_detection_fallback(model_factory, example_batch):
    model = model_factory().eval()
    samples, targets, captions = example_batch
    with torch.no_grad():
        model.span_predictor.classifier.weight.zero_()
        model.span_predictor.classifier.bias.copy_(torch.tensor([10.0, -10.0, -10.0]))
        outputs = model(samples, captions)
    assert not outputs["phrase_mask"].any()
    assert all(not len(spans) for spans in outputs["candidate_spans"])
    assert torch.isfinite(outputs["pred_boxes"]).all()
    assert postprocess_detections(outputs, image_size=64) == [[], []]
    losses = _criterion()(outputs, targets)
    assert losses["decoder_phrase"] == 0
    assert losses["decoder_l1"] > 0 and losses["decoder_giou"] > 0
    assert torch.isfinite(losses["loss_total"])


def test_phase_one_transfer_keeps_fresh_decoder_and_all_encoder_weights(model_factory):
    source, destination = model_factory(num_queries=3), model_factory(num_queries=11)
    fresh = {name: value.clone() for name, value in destination.decoder.state_dict().items()}
    checkpoint = {"phase": "encoder_pretrain", "model": source.state_dict()}
    destination.load_checkpoint_weights(checkpoint, allow_encoder_pretrain=True)
    for name, value in destination.state_dict().items():
        expected = fresh[name.removeprefix("decoder.")] if name.startswith("decoder.") else checkpoint["model"][name]
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="size mismatch"):
        destination.load_checkpoint_weights(checkpoint)


def test_checkpoint_keeps_position_and_official_attention_parameter_hierarchy(model_factory):
    """These names must stay stable for previously trained checkpoints."""
    model = model_factory()
    state = model.state_dict()
    for layer in range(2):
        for index in (0, 2):
            assert state[f"encoder.layers.{layer}.position.sine.projection.{index}.weight"].shape == (32, 32)
            assert state[f"decoder.layers.{layer}.sine_position.projection.{index}.weight"].shape == (32, 32)
        for prefix in (f"encoder.layers.{layer}.self_attention.attention",
                       f"decoder.layers.{layer}.cross_attention.attention"):
            assert state[prefix + ".sampling_offsets.weight"].shape == (24, 32)
            assert state[prefix + ".attention_weights.weight"].shape == (12, 32)
            assert state[prefix + ".value_proj.weight"].shape == (32, 32)
            assert state[prefix + ".output_proj.weight"].shape == (32, 32)


@pytest.mark.parametrize("corruption", ["missing", "unexpected", "shape"])
def test_phase_one_transfer_rejects_incompatible_encoder(model_factory, corruption):
    source, destination = model_factory(), model_factory()
    state = dict(source.state_dict())
    key = "text.projection.weight"
    if corruption == "missing":
        del state[key]
    elif corruption == "unexpected":
        state["encoder.unexpected.weight"] = torch.ones(1)
    else:
        state[key] = state[key][:-1]
    with pytest.raises(RuntimeError, match="Phase 1 encoder"):
        destination.load_checkpoint_weights({"phase": "encoder_pretrain", "model": state},
                                            allow_encoder_pretrain=True)


def test_full_model_with_cached_clip_and_real_cuda_backend(example_batch):
    for package in ("mmcv", "timm", "transformers"):
        if find_spec(package) is None:
            pytest.skip(f"{package} is not installed")
        import_module("mmcv.ops" if package == "mmcv" else package)
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the production MMCV integration test")
    from huggingface_hub import try_to_load_from_cache

    clip_model = "openai/clip-vit-base-patch32"
    def cached(filename):
        return isinstance(try_to_load_from_cache(clip_model, filename), str)
    tokenizer_cached = cached("tokenizer.json") or (cached("vocab.json") and cached("merges.txt"))
    weights_cached = cached("model.safetensors") or cached("pytorch_model.bin")
    if not (cached("config.json") and tokenizer_cached and weights_cached):
        pytest.skip("The default CLIP configuration, tokenizer, or weights are not cached locally")
    model = _model(clip_model_name=clip_model).cuda().train()
    samples, targets, captions = example_batch
    samples = samples.to("cuda")
    targets = [{key: value.cuda() if torch.is_tensor(value) else value for key, value in target.items()}
               for target in targets]
    outputs = model(samples, captions)
    loss = _criterion().cuda()(outputs, targets)["loss_total"]
    assert torch.isfinite(loss)
    loss.backward()
    for module in (model.backbone, model.encoder, model.pan_neck, model.text.projection,
                   model.decoder.box_heads[-1]):
        _assert_gradient(module)
