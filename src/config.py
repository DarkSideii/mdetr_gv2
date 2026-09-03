from __future__ import annotations

import ast
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

import yaml


class ConfigError(ValueError):
    """Raised when a configuration is missing a required field or has an invalid value."""


def _parse_override(value: str) -> Any:
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        lowered = value.casefold()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        if lowered in {"none", "null"}:
            return None
        return value


def _set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cursor = config
    for part in parts[:-1]:
        existing = cursor.get(part)
        if existing is None:
            cursor[part] = {}
        elif not isinstance(existing, dict):
            raise ConfigError(f"Cannot override '{dotted_key}': '{part}' is not a mapping.")
        cursor = cursor[part]
    cursor[parts[-1]] = value


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration does not exist: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise ConfigError("The YAML root must be a mapping.")

    config = deepcopy(loaded)
    for override in overrides or ():
        if "=" not in override:
            raise ConfigError(f"Override must be KEY=VALUE, got: {override}")
        key, raw_value = override.split("=", 1)
        _set_nested(config, key.strip(), _parse_override(raw_value.strip()))

    config["_config_path"] = str(config_path)
    validate_config(config)
    return config


def require(config: dict[str, Any], dotted_key: str) -> Any:
    cursor: Any = config
    for part in dotted_key.split("."):
        if not isinstance(cursor, dict) or part not in cursor:
            raise ConfigError(f"Missing required configuration key: {dotted_key}")
        cursor = cursor[part]
    return cursor


def get(config: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    cursor: Any = config
    for part in dotted_key.split("."):
        if not isinstance(cursor, dict) or part not in cursor:
            return default
        cursor = cursor[part]
    return cursor


def validate_config(config: dict[str, Any]) -> None:
    dataset_type = str(require(config, "data.dataset_type")).casefold()
    if dataset_type not in {"dota", "fair1m"}:
        raise ConfigError("data.dataset_type must be 'dota' or 'fair1m'.")

    image_size = int(require(config, "data.image_size"))
    if image_size != 704:
        raise ConfigError("This starter is intentionally fixed to 704-pixel chips.")

    feature_levels = int(get(config, "model.num_feature_levels", 3))
    if feature_levels != 3:
        raise ConfigError("MDETR-Gv2 uses exactly P3, P4 and P5; num_feature_levels must be 3.")

    if bool(get(config, "model.use_p2", False)):
        raise ConfigError("P2 is not supported by the MDETR-Gv2 design.")

    encoder_layers = int(get(config, "model.encoder.layers", 3))
    decoder_layers = int(get(config, "model.decoder.layers", 6))
    if encoder_layers < 1 or decoder_layers < 1:
        raise ConfigError("Encoder and decoder layer counts must be positive.")


    encoder_points = int(get(config, "model.encoder.num_points", 4))
    decoder_self_points = int(get(config, "model.decoder.self_num_points", 4))
    decoder_cross_points = int(get(config, "model.decoder.cross_num_points", 4))
    if min(encoder_points, decoder_self_points, decoder_cross_points) < 1:
        raise ConfigError("All deformable sampling-point counts must be positive.")

    text_frozen = bool(get(config, "model.text.frozen", True))
    text_lr = float(get(config, "optimizer.lr_text_encoder", 1e-6))
    if not text_frozen and text_lr <= 0:
        raise ConfigError(
            "optimizer.lr_text_encoder must be positive when model.text.frozen=false."
        )

    mode = str(get(config, "model.position.mode", "reference_rope")).casefold()
    if mode not in {"reference_rope", "sine_2d"}:
        raise ConfigError("model.position.mode must be reference_rope or sine_2d.")

    backend = str(get(config, "model.deformable_backend", "mmcv")).casefold()
    if backend != "mmcv":
        raise ConfigError(
            "Only the official MMCV MultiScaleDeformableAttention backend is allowed."
        )
