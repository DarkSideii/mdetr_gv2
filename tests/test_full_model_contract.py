"""Test assembled model interfaces and gradient flow with small test doubles. Preserve the image-
and-caption-only detector contract.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from src.config import ConfigError, load_config
from src.data.collate import NestedTensor
from src.losses.criterion import SetCriterion
from src.losses.matcher import HungarianMatcher
from src.models.fusion.visual_pan import VisualPAN
from src.models.mdetr_gv2 import MDETRGv2
from src.models.text.frozen_clip_text import TextBatch
from src.postprocess import postprocess_open_vocabulary


class FakeBackbone(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.out_channels = [16, 32, 64]
        self.p3 = nn.Conv2d(3, 16, 3, stride=8, padding=1)
        self.p4 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.p5 = nn.Conv2d(32, 64, 3, stride=2, padding=1)

    def forward(self, images):
        p3 = self.p3(images)
        p4 = self.p4(p3)
        p5 = self.p5(p4)
        return [p3, p4, p5]


class FakeText(nn.Module):
    def __init__(self, _model_name, d_model, **kwargs):
        super().__init__()
        self.embedding = nn.Embedding(16, d_model)

    def forward(self, captions, device):
        batch = len(captions)
        input_ids = torch.arange(6, device=device).unsqueeze(0).repeat(batch, 1)
        token_features = self.embedding(input_ids)
        attention_mask = torch.ones(batch, 6, dtype=torch.bool, device=device)
        valid = torch.tensor(
            [[False, True, True, True, True, False]],
            dtype=torch.bool,
            device=device,
        ).repeat(batch, 1)
        offsets = torch.tensor(
            [[[0, 0], [0, 4], [5, 9], [10, 14], [15, 19], [0, 0]]],
            dtype=torch.int64,
            device=device,
        ).repeat(batch, 1, 1)
        return TextBatch(token_features, attention_mask, valid, offsets, input_ids)


class FakeDeformableAttention(nn.Module):
    def __init__(self, *, d_model, **kwargs):
        super().__init__()
        self.projection = nn.Linear(d_model, d_model)

    def forward(self, *, query, value, **kwargs):
        return self.projection(query + value.mean(dim=1, keepdim=True))


def test_full_open_vocabulary_forward_loss_and_backward(monkeypatch):
    import src.models.mdetr_gv2 as model_module
    import src.models.transformer.decoder as decoder_module
    import src.models.transformer.encoder as encoder_module

    monkeypatch.setattr(model_module, "CSPDarknetBackbone", FakeBackbone)
    monkeypatch.setattr(model_module, "FrozenCLIPTextEncoder", FakeText)
    monkeypatch.setattr(
        encoder_module,
        "RoPEKeyAwareMultiScaleDeformableAttention",
        FakeDeformableAttention,
    )
    monkeypatch.setattr(
        decoder_module,
        "RoPEKeyAwareMultiScaleDeformableAttention",
        FakeDeformableAttention,
    )

    model = model_module.MDETRGv2(
        backbone_name="fake",
        backbone_pretrained=False,
        clip_model_name="fake",
        clip_local_files_only=True,
        clip_frozen=True,
        d_model=32,
        num_heads=4,
        num_feature_levels=3,
        neck_blocks=1,
        encoder_layers=3,
        decoder_layers=2,
        encoder_points=2,
        decoder_cross_points=2,
        dim_feedforward=64,
        dropout=0.0,
        position_mode="reference_rope",
        rope_base=100.0,
        rope_scale=8.0,
        max_queries=10,
        min_queries=3,
        query_threshold=0.0,
        per_token_seed=1,
    )

    samples = NestedTensor(
        tensors=torch.randn(2, 3, 64, 64),
        mask=torch.zeros(2, 64, 64, dtype=torch.bool),
    )
    outputs = model(samples, ["ship near water", "vehicle near road"])

    assert outputs["pred_boxes"].shape == (2, 10, 4)
    assert outputs["pred_token_logits"].shape == (2, 10, 7)
    assert outputs["encoder_outputs"]["pred_token_logits"].shape[:2] == (2, 84)
    assert len(outputs["encoder_grounding_aux"]) == 2
    assert len(outputs["aux_outputs"]) == 1
    assert outputs["query_mask"].sum(dim=1).min() >= 3

    targets = [
        {"boxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]), "phrase_spans": torch.tensor([[0, 4]])},
        {"boxes": torch.tensor([[0.4, 0.4, 0.2, 0.2]]), "phrase_spans": torch.tensor([[0, 4]])},
    ]
    criterion = SetCriterion(
        HungarianMatcher(image_size=64),
        image_size=64,
        token_negative_ratio=1.0,
    )
    losses = criterion(outputs, targets)
    assert torch.isfinite(losses["loss_total"])
    losses["loss_total"].backward()

    assert model.proposal_head.objectness.weight.grad is not None
    assert model.encoder.layers[0].grounding_fusion.visual_query.weight.grad is not None
    assert model.decoder.layers[0].self_attention.in_proj_weight.grad is not None


def test_open_vocabulary_and_config_contracts(tmp_path: Path):
    parameters = inspect.signature(MDETRGv2.forward).parameters
    assert list(parameters)[:3] == ["self", "samples", "captions"]
    assert parameters["encoder_only"].default is False
    assert list(inspect.signature(VisualPAN.forward).parameters) == ["self", "features"]
    assert "targets" not in inspect.signature(postprocess_open_vocabulary).parameters
    assert "classes" not in inspect.signature(postprocess_open_vocabulary).parameters

    config = {
        "data": {"dataset_type": "dota", "image_size": 704},
        "model": {
            "d_model": 256,
            "num_heads": 8,
            "num_feature_levels": 3,
            "use_p2": False,
            "deformable_backend": "mmcv",
            "neck": {"num_blocks": 2},
            "position": {"mode": "sine_2d"},
            "encoder": {"layers": 3, "num_points": 4},
            "decoder": {"layers": 6, "cross_num_points": 4},
            "text": {"frozen": False},
        },
        "optimizer": {"lr_text_encoder": 1e-6},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    loaded = load_config(
        path,
        [
            "model.encoder.layers=4",
            "model.decoder.layers=5",
            "model.encoder.num_points=6",
            "model.decoder.cross_num_points=8",
            "model.position.mode=reference_rope",
        ],
    )
    assert loaded["model"]["encoder"]["layers"] == 4
    assert loaded["model"]["decoder"]["layers"] == 5
    assert loaded["model"]["position"]["mode"] == "reference_rope"

    config["model"]["class_phrases"] = ["ship"]
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ConfigError, match="full caption token sequence"):
        load_config(path)


def test_training_cli_forwards_only_supported_checkpoint_arguments(monkeypatch):
    import sys
    from types import SimpleNamespace
    import train as entry
    import src.data.synthetic as synthetic
    from src.engine.trainer import train as run_training

    cfg = {"training": {"output_dir": "unused"}}
    loader = SimpleNamespace(dataset=SimpleNamespace())
    monkeypatch.setattr(entry, "load_config", lambda *args: cfg)
    monkeypatch.setattr(entry, "build_dataloaders", lambda config: (loader, loader))
    monkeypatch.setattr(synthetic, "attach_synthetic_data", lambda c, t, v, **k: (t, v))
    monkeypatch.setattr(entry, "build_model", lambda config: nn.Linear(2, 2))
    monkeypatch.setattr(entry, "build_criterion", lambda config: nn.Identity())
    forwarded = {}

    def capture(**kwargs):
        inspect.signature(run_training).bind(**kwargs)
        forwarded.update(kwargs)

    monkeypatch.setattr(entry, "train", capture)
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", "example.yaml",
                                     "--phase", "joint", "--init-checkpoint", "phase2.pt"])
    assert entry.main() == 0
    assert forwarded["init_checkpoint"] == "phase2.pt"
    assert "init_weights_only" not in forwarded
