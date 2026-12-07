# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Define separate dataset class vocabularies and annotation directories. Export the same
vocabularies for preprocessing and model evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Ontology:
    name: str
    classes: tuple[str, ...]
    annotation_dir: str

    @property
    def class_to_id(self) -> dict[str, int]:
        return {name: index for index, name in enumerate(self.classes)}

    @property
    def id_to_class(self) -> dict[int, str]:
        return dict(enumerate(self.classes))


DOTA = Ontology(
    name="dota",
    classes=(
        "plane",
        "ship",
        "small vehicle",
        "large vehicle",
        "storage tank",
        "helicopter",
    ),
    annotation_dir="annotations",
)

FAIR1M = Ontology(
    name="fair1m",
    classes=(
        "dry cargo ship",
        "liquid cargo ship",
        "motorboat",
        "small car",
        "van",
        "dump truck",
        "cargo truck",
        "other vehicle",
        "bus",
    ),
    annotation_dir="labels",
)


def get_ontology(name: str) -> Ontology:
    key = name.strip().casefold()
    if key == "dota":
        return DOTA
    if key == "fair1m":
        return FAIR1M
    raise KeyError(f"Unknown ontology: {name}")


HBB_CLASSES = {
    ontology.name: frozenset(name.replace(" ", "-") for name in ontology.classes)
    for ontology in (DOTA, FAIR1M)
}
