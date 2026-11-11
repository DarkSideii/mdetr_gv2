"""Load and validate YAML configuration and command-line overrides."""
from __future__ import annotations

import ast
import math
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

    for key in ("model.query_mode", "model.dynamic_queries", "training.metrics.seed_topk"):
        if get(config, key) is not None:
            raise ConfigError(f"Remove {key}; this branch uses learned queries only.")
    num_queries = get(config, "model.num_queries", 100)
    if isinstance(num_queries, bool) or not isinstance(num_queries, int) or num_queries < 1:
        raise ConfigError("model.num_queries must be a positive integer.")

    fraction = float(get(config, "data.holdout.fraction", 0.10))
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ConfigError("data.holdout.fraction must be between 0 and 1.")
    split_seed = get(config, "data.holdout.seed", 42)
    if isinstance(split_seed, bool) or not isinstance(split_seed, int) or split_seed < 0:
        raise ConfigError("data.holdout.seed must be a non-negative integer.")

    image_size = int(require(config, "data.image_size"))
    if image_size != 704:
        raise ConfigError("This starter is intentionally fixed to 704-pixel chips.")

    feature_levels = int(get(config, "model.num_feature_levels", 3))
    if feature_levels != 3:
        raise ConfigError("MDETR-Gv2 uses exactly P3, P4 and P5; num_feature_levels must be 3.")

    d_model = int(get(config, "model.d_model", 256))
    num_heads = int(get(config, "model.num_heads", 8))
    if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
        raise ConfigError("model.d_model must be positive and divisible by model.num_heads.")

    if bool(get(config, "model.use_p2", False)):
        raise ConfigError("P2 is not supported by the MDETR-Gv2 design.")

    # A predefined vocabulary must never be an architectural model input.
    for forbidden_key in ("model.class_phrases", "model.selected_classes", "model.vocabulary"):
        if get(config, forbidden_key) is not None:
            raise ConfigError(
                f"{forbidden_key} is not allowed; phrase prompts are extracted from captions."
            )

    neck_blocks = int(get(config, "model.neck.num_blocks", 2))
    encoder_layers = int(get(config, "model.encoder.layers", 3))
    decoder_layers = int(get(config, "model.decoder.layers", 6))
    if min(neck_blocks, encoder_layers, decoder_layers) < 1:
        raise ConfigError("Neck, encoder, and decoder depths must be positive.")

    encoder_points = int(get(config, "model.encoder.num_points", 4))
    decoder_cross_points = int(get(config, "model.decoder.cross_num_points", 4))
    if min(encoder_points, decoder_cross_points) < 1:
        raise ConfigError("Deformable encoder/cross-attention sampling points must be positive.")
    if get(config, "model.decoder.self_num_points") is not None:
        raise ConfigError(
            "model.decoder.self_num_points is obsolete; decoder query self-attention is standard MHA."
        )

    text_frozen = bool(get(config, "model.text.frozen", True))
    text_lr = float(get(config, "optimizer.lr_text_encoder", 1e-6))
    if not text_frozen and text_lr <= 0:
        raise ConfigError(
            "optimizer.lr_text_encoder must be positive when model.text.frozen=false."
        )
    max_spans = get(config, "model.text.max_candidate_spans", 8)
    if isinstance(max_spans, bool) or not isinstance(max_spans, int) or max_spans < 1:
        raise ConfigError("model.text.max_candidate_spans must be a positive integer.")
    confidence = get(config, "model.text.min_span_confidence", 0.25)
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence) or not 0 <= confidence <= 1):
        raise ConfigError("model.text.min_span_confidence must be between 0 and 1.")

    mode = str(get(config, "model.position.mode", "reference_rope")).casefold()
    if mode not in {"reference_rope", "sine_2d"}:
        raise ConfigError("model.position.mode must be reference_rope or sine_2d.")
    if mode == "reference_rope" and (d_model // num_heads) % 4 != 0:
        raise ConfigError(
            "reference_rope requires the per-head dimension to be divisible by 4."
        )
    rope_base = float(get(config, "model.position.rope_base", 100.0))
    rope_scale = float(get(config, "model.position.rope_scale", 88.0))
    if rope_base <= 1.0 or rope_scale <= 0:
        raise ConfigError("RoPE base must be > 1 and RoPE scale must be positive.")

    loss_sections = {
        "loss": {"matcher", "weights", "focal", "gsiou"},
        "loss.matcher": {"phrase", "l1", "gsiou"},
        "loss.weights": {"encoder_span", "pan_region_text", "decoder_phrase",
                         "decoder_l1", "decoder_gsiou", "decoder_auxiliary"},
        "loss.focal": {"alpha", "gamma"},
        "loss.gsiou": {"gamma", "kappa"},
    }
    for section, allowed in loss_sections.items():
        values = get(config, section, {})
        if not isinstance(values, dict):
            raise ConfigError(f"{section} must be a mapping.")
        unknown = values.keys() - allowed
        if unknown:
            raise ConfigError(f"Unsupported {section} keys: {', '.join(sorted(unknown))}.")
    for section in ("loss.matcher", "loss.weights"):
        for key, value in get(config, section, {}).items():
            try:
                valid = not isinstance(value, bool) and math.isfinite(float(value)) and float(value) >= 0
            except (TypeError, ValueError):
                valid = False
            if not valid:
                raise ConfigError(f"{section}.{key} must be a finite non-negative number.")
    for key, default in (("alpha", 0.25), ("gamma", 2.0)):
        value = get(config, f"loss.focal.{key}", default)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0 or (key == "alpha" and value > 1)):
            raise ConfigError(f"Invalid loss.focal.{key}: {value!r}.")

    if get(config, "training.epochs") is not None:
        raise ConfigError(
            "training.epochs is obsolete; each phase has its own independent epoch count."
        )

    phase_defaults = {
        "encoder_pretrain": 200,
        "joint": 100,
        "localization": 10,
    }
    phases = get(config, "training.phases", {})
    if not isinstance(phases, dict):
        raise ConfigError("training.phases must be a mapping.")
    unknown = set(phases) - set(phase_defaults)
    if unknown:
        raise ConfigError(
            f"Unsupported training phases: {', '.join(sorted(map(str, unknown)))}. "
            "Use encoder_pretrain, joint, and optional localization."
        )
    for name, default in phase_defaults.items():
        values = phases.get(name, {})
        if not isinstance(values, dict):
            raise ConfigError(f"training.phases.{name} must be a mapping.")
        for key in ("auxiliary_start", "auxiliary_end"):
            if key in values:
                raise ConfigError(f"Remove training.phases.{name}.{key}; auxiliary weights are fixed.")
        epochs = values.get("epochs", default)
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ConfigError(f"training.phases.{name}.epochs must be a positive integer.")

    scheduler = get(config, "scheduler", {})
    if not isinstance(scheduler, dict):
        raise ConfigError("scheduler must be a mapping.")
    if str(scheduler.get("type", "step")).casefold() not in {"constant", "cosine", "step"}:
        raise ConfigError("scheduler.type must be 'constant', 'cosine' or 'step'.")
    for key, default, lower, upper, strict_upper in (
        ("warmup_fraction", 0.0, 0.0, 1.0, True),
        ("min_lr_ratio", 0.01, 0.0, 1.0, False),
        ("step_gamma", 0.1, 0.0, 1.0, True),
    ):
        raw_value = scheduler.get(key, default)
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"scheduler.{key} must be a finite number.") from exc
        invalid = (
            isinstance(raw_value, bool) or not math.isfinite(value) or value < lower
            or (value >= upper if strict_upper else value > upper)
            or (key == "step_gamma" and value == 0)
        )
        if invalid:
            raise ConfigError(f"Invalid scheduler.{key}: {raw_value!r}.")
    last_epochs = scheduler.get("step_drop_last_epochs", 1)
    if isinstance(last_epochs, bool) or not isinstance(last_epochs, int) or last_epochs < 1:
        raise ConfigError("scheduler.step_drop_last_epochs must be a positive integer.")
    # An omitted tail defaults to max(1, epochs // 10) for the selected phase.
    # build_scheduler() validates it against that phase's epoch count.

    phase_scale_keys = (
        "training.phases.encoder_pretrain.encoder_lr_scale",
        "training.phases.joint.encoder_lr_scale",
        "training.phases.joint.decoder_lr_scale",
        "training.phases.joint.encoder_loss_scale",
        "training.phases.joint.auxiliary_scale",
        "training.phases.localization.encoder_lr_scale",
        "training.phases.localization.decoder_lr_scale",
        "training.phases.localization.encoder_loss_scale",
        "training.phases.localization.decoder_l1_scale",
        "training.phases.localization.decoder_gsiou_scale",
        "training.phases.localization.auxiliary_scale",
    )
    for key in phase_scale_keys:
        value = get(config, key)
        if value is not None:
            try:
                valid = not isinstance(value, bool) and math.isfinite(float(value)) and float(value) >= 0
            except (TypeError, ValueError):
                valid = False
            if not valid:
                raise ConfigError(f"{key} must be a finite non-negative number.")

    iou_threshold = float(get(config, "training.metrics.iou_threshold", 0.5))
    if not 0 < iou_threshold <= 1:
        raise ConfigError("training.metrics.iou_threshold must be in (0, 1].")

    backend = str(get(config, "model.deformable_backend", "mmcv")).casefold()
    if backend != "mmcv":
        raise ConfigError(
            "MMCV is required for official multi-scale deformable value aggregation."
        )
