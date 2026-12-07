# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Normalize dataset class spellings and validate ontology membership. Preserve the hyphenated
convention used by preprocessing tools.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

ALIASES = {
    "motor boat": "motorboat",
    "motorboat": "motorboat",
    "smallcar": "small car",
    "small car": "small car",
    "cargotruck": "cargo truck",
    "cargo truck": "cargo truck",
    "dumptruck": "dump truck",
    "dump truck": "dump truck",
    "drycargoship": "dry cargo ship",
    "dry cargo ship": "dry cargo ship",
    "liquidcargoship": "liquid cargo ship",
    "liquid cargo ship": "liquid cargo ship",
    "smallvehicle": "small vehicle",
    "small vehicle": "small vehicle",
    "largevehicle": "large vehicle",
    "large vehicle": "large vehicle",
    "storagetank": "storage tank",
    "storage tank": "storage tank",
    "othervehicle": "other vehicle",
    "other vehicle": "other vehicle",
}


def normalize_label(label: str) -> str:
    """Normalize annotation spelling without changing the caption text."""
    normalized = label.strip().casefold().replace("-", " ").replace("_", " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    compact = normalized.replace(" ", "")
    return ALIASES.get(normalized, ALIASES.get(compact, normalized))


def validate_label(label: str, allowed_classes: Iterable[str]) -> str:
    normalized = normalize_label(label)
    allowed = set(allowed_classes)
    if normalized not in allowed:
        raise ValueError(f"Unknown class '{label}' after normalization to '{normalized}'.")
    return normalized


HBB_LABEL_ALIASES = {
    key.replace(" ", "-"): value.replace(" ", "-")
    for key, value in ALIASES.items()
}


def canonicalize_hbb_label(label: str) -> str:
    """Preserve preprocessing's hyphenated spelling and accepted aliases."""
    normalized = label.strip().casefold().replace("_", "-")
    normalized = re.sub(r"\s+", "-", normalized)
    normalized = re.sub(r"-+", "-", normalized).strip("-")
    return HBB_LABEL_ALIASES.get(normalized, normalized)
