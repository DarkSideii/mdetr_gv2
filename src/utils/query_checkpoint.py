"""Strict query-mode-aware loading with one narrow Phase 1 handoff exception."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any

from torch import nn

from ..config import get


_LEARNED_KEYS = frozenset({
    "decoder.learned_queries.content.weight",
    "decoder.learned_queries.reference_logits.weight",
})


def load_query_model_state(
    model: nn.Module, checkpoint: dict[str, Any], *, allow_phase1_handoff: bool = False,
) -> None:
    """Preserve strict loading; never silently mix trained query architectures.

    For an explicit Phase 1 -> Phase 2 initialization only, the two learned
    initializer tensors may be added/removed when changing query mode. All
    common model weights (including the never-trained Phase 1 decoder) are
    loaded strictly. A Phase 2/3 checkpoint cannot use this exception, and
    resume/evaluation call this with allow_phase1_handoff=False.
    """
    saved_mode = get(checkpoint.get("config", {}), "model.query_mode", "dynamic")
    current_mode = getattr(model, "query_mode", "dynamic")
    if saved_mode not in {"dynamic", "learned"} or current_mode not in {"dynamic", "learned"}:
        raise ValueError("Checkpoint/model query_mode must be dynamic or learned.")
    state = checkpoint["model"]
    if saved_mode == current_mode:
        model.load_state_dict(state, strict=True)
        return
    if not allow_phase1_handoff or checkpoint.get("phase") != "encoder_pretrain":
        raise ValueError(
            f"Checkpoint query_mode={saved_mode}, model query_mode={current_mode}. "
            "Use matching modes for resume/evaluation. Only an encoder_pretrain "
            "checkpoint may initialize decoder_handoff across query modes."
        )
    # Check all keys BEFORE loading anything, rather than a broad strict=False.
    expected = model.state_dict()
    missing = set(expected) - set(state)
    unexpected = set(state) - set(expected)
    allowed_missing = set(_LEARNED_KEYS) if current_mode == "learned" else set()
    allowed_unexpected = set(_LEARNED_KEYS) if saved_mode == "learned" else set()
    if missing != allowed_missing or unexpected != allowed_unexpected:
        raise ValueError(
            "Phase 1 handoff differs beyond query initializer tensors: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}."
        )
    adapted = OrderedDict((key, value) for key, value in state.items() if key not in unexpected)
    if hasattr(state, "_metadata"):
        adapted._metadata = state._metadata
    for key in missing:
        adapted[key] = expected[key]
    model.load_state_dict(adapted, strict=True)
    print(f"Phase 1 handoff: {saved_mode} -> {current_mode}; shared weights loaded strictly. "
          "Learned query parameters are newly initialized when added.")
