"""Strict query-design loading, with encoder-only cross-design Phase 1 handoff."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any

from torch import nn

from ..config import get


_OBJECTNESS_KEYS = frozenset({"proposal_head.objectness.weight", "proposal_head.objectness.bias"})


def _saved_design(checkpoint: dict[str, Any]) -> str:
    mode = get(checkpoint.get("config", {}), "model.query_mode", "dynamic")
    if mode not in {"dynamic", "learned"}:
        raise ValueError("Checkpoint query_mode must be dynamic or learned.")
    if mode == "dynamic":
        return "dynamic"
    state = checkpoint["model"]
    if "decoder.learned_queries.reference_logits.weight" in state:
        return "learned_4d_v1"
    if "decoder.learned_queries.query_pos.weight" in state and "decoder.ref_point_head.weight" in state:
        return "mdetr_g_2d_v2"
    raise ValueError("Unrecognized learned checkpoint design; refusing partial loading.")


def load_query_model_state(
    model: nn.Module, checkpoint: dict[str, Any], *, allow_phase1_handoff: bool = False,
) -> None:
    """Resume/evaluate exactly. Cross-design handoff transfers the encoder ONLY.

    The 2D decoder has different positional queries, point-refinement heads and
    shared full-box readout. It cannot reuse the old 4D learned decoder weights.
    For an explicit encoder_pretrain -> decoder_handoff initialization, ignore
    source decoder weights and the obsolete binary objectness head, load every
    shared encoder-side key strictly, and retain the entire fresh target decoder.
    """
    mode = getattr(model, "query_mode", "dynamic")
    if mode not in {"dynamic", "learned"}:
        raise ValueError("Model query_mode must be dynamic or learned.")
    current_design = "mdetr_g_2d_v2" if mode == "learned" else "dynamic"
    saved_design = _saved_design(checkpoint)
    state = checkpoint["model"]
    if current_design == saved_design:
        model.load_state_dict(state, strict=True)
        return
    if not allow_phase1_handoff or checkpoint.get("phase") != "encoder_pretrain":
        raise ValueError(
            f"Incompatible query_mode/design: {saved_design} -> {current_design}. "
            "Old 4D learned checkpoints cannot resume/evaluate as 2D. Only a "
            "Phase 1 encoder checkpoint may initialize a fresh Phase 2 across designs."
        )
    if current_design == "dynamic" and saved_design == "mdetr_g_2d_v2":
        raise ValueError(
            "A 2D learned Phase 1 checkpoint has no trained encoder objectness head. "
            "It cannot initialize frozen-encoder dynamic Phase 2; use a dynamic Phase 1 checkpoint."
        )
    if saved_design in {"dynamic", "learned_4d_v1"} and not _OBJECTNESS_KEYS.issubset(state):
        raise ValueError("Phase 1 source is missing its encoder objectness weights.")
    expected = model.state_dict()
    def shared(key: str) -> bool:
        return not key.startswith("decoder.") and key not in _OBJECTNESS_KEYS
    source_keys = {k for k in state if shared(k)}
    target_keys = {k for k in expected if shared(k)}
    if source_keys != target_keys:
        raise ValueError(
            "Phase 1 handoff differs beyond decoder/objectness: "
            f"missing={sorted(target_keys-source_keys)}, unexpected={sorted(source_keys-target_keys)}."
        )
    bad_shapes = [k for k in target_keys if state[k].shape != expected[k].shape]
    if bad_shapes:
        raise ValueError(f"Phase 1 shared encoder shape mismatch: {sorted(bad_shapes)}")
    # Validate before altering the model; strict=True checks the final full state.
    adapted = OrderedDict((k, state[k] if shared(k) else value) for k, value in expected.items())
    if hasattr(expected, "_metadata"):
        adapted._metadata = expected._metadata
    model.load_state_dict(adapted, strict=True)
    print(f"Phase 1 handoff: {saved_design} -> {current_design}; "
          "shared encoder weights loaded strictly; target decoder freshly initialized.")
