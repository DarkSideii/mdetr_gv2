from pathlib import Path

import pytest
import yaml

from mdetr_gv2.config import ConfigError, load_config


def minimal_config():
    return {
        "data": {"dataset_type": "dota", "image_size": 704},
        "model": {
            "num_feature_levels": 3,
            "use_p2": False,
            "deformable_backend": "mmcv",
            "position": {"mode": "sine_2d"},
            "encoder": {"layers": 3},
            "decoder": {"layers": 6},
        },
    }


def test_p2_is_rejected(tmp_path: Path):
    config = minimal_config()
    config["model"]["use_p2"] = True
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ConfigError, match="P2"):
        load_config(path)


def test_architecture_overrides_are_accepted(tmp_path: Path):
    config = minimal_config()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    loaded = load_config(
        path,
        [
            "model.encoder.layers=4",
            "model.decoder.layers=5",
            "model.encoder.num_points=6",
            "model.decoder.self_num_points=3",
            "model.decoder.cross_num_points=8",
            "model.position.mode=reference_rope",
        ],
    )
    assert loaded["model"]["encoder"]["layers"] == 4
    assert loaded["model"]["decoder"]["layers"] == 5
    assert loaded["model"]["encoder"]["num_points"] == 6
    assert loaded["model"]["decoder"]["self_num_points"] == 3
    assert loaded["model"]["decoder"]["cross_num_points"] == 8
    assert loaded["model"]["position"]["mode"] == "reference_rope"


def test_trainable_text_encoder_requires_positive_lr(tmp_path: Path):
    config = minimal_config()
    config["model"]["text"] = {"frozen": False}
    config["optimizer"] = {"lr_text_encoder": 0.0}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ConfigError, match="lr_text_encoder"):
        load_config(path)
