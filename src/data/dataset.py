# Copyright 2026 Nicholas W. Harvey
# SPDX-License-Identifier: Apache-2.0

"""Load annotated image chips and select one caption per sample. Build phrase spans and transform
images together with their boxes.
"""
from __future__ import annotations

import hashlib
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

from .box_format import parse_hbb_annotation, xyxy_to_cxcywh
from .captions import captions_for_image, find_object_phrase_spans, load_caption_table
from .ontologies import Ontology, get_ontology
from .transforms import GroundingTransforms

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp")


@dataclass(frozen=True)
class Record:
    image_path: Path
    annotation_path: Path
    captions: tuple[str, ...]
    image_id: int


def _stable_image_id(path: Path) -> int:
    digest = hashlib.blake2b(path.as_posix().encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


class GroundingChipDataset(Dataset):
    """DOTA-style HBB chips plus cleaned five-caption CSVs."""

    def __init__(
        self,
        *,
        root: str | Path,
        split: str,
        dataset_type: str,
        caption_csv: str | Path,
        image_size: int = 704,
        annotation_dir: str | None = None,
        caption_policy: str = "random",
        strict_caption_phrases: bool = True,
        transforms: GroundingTransforms | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.ontology: Ontology = get_ontology(dataset_type)
        self.image_size = int(image_size)
        self.caption_policy = caption_policy
        self.strict_caption_phrases = strict_caption_phrases
        self.transforms = transforms or GroundingTransforms(image_size=image_size, train=False)
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.role = split
        self.split_metadata: dict[str, Any] | None = None

        split_root = self.root / split
        self.image_dir = split_root / "images"
        self.annotation_dir = split_root / (annotation_dir or self.ontology.annotation_dir)
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {self.image_dir}")
        if not self.annotation_dir.is_dir():
            raise FileNotFoundError(f"Annotation directory does not exist: {self.annotation_dir}")

        caption_path = Path(caption_csv)
        if not caption_path.is_absolute():
            caption_path = self.root / caption_path
        caption_table = load_caption_table(caption_path)

        image_index: dict[str, Path] = {}
        for extension in IMAGE_EXTENSIONS:
            for image_path in self.image_dir.rglob(f"*{extension}"):
                key = image_path.stem.casefold()
                if key in image_index and image_index[key] != image_path:
                    raise ValueError(f"Ambiguous image stem {key!r}: {image_index[key]} and {image_path}")
                image_index[key] = image_path

        records: list[Record] = []
        missing_captions: list[str] = []
        missing_images: list[str] = []
        for annotation_path in sorted(self.annotation_dir.rglob("*.txt")):
            image_path = image_index.get(annotation_path.stem.casefold())
            if image_path is None:
                missing_images.append(annotation_path.name)
                continue
            captions = captions_for_image(caption_table, image_path)
            if not captions:
                missing_captions.append(image_path.name)
                continue
            records.append(
                Record(
                    image_path=image_path,
                    annotation_path=annotation_path,
                    captions=tuple(captions),
                    image_id=_stable_image_id(image_path.relative_to(self.root)),
                )
            )

        if missing_images:
            preview = ", ".join(missing_images[:5])
            raise ValueError(f"{len(missing_images)} annotations have no matching image: {preview}")
        if missing_captions:
            preview = ", ".join(missing_captions[:5])
            raise ValueError(f"{len(missing_captions)} images have no matching caption row: {preview}")
        if not records:
            raise ValueError(f"No image/annotation/caption triplets found under {split_root}.")

        self.records = records
        self.class_to_id = self.ontology.class_to_id

    @property
    def epoch(self) -> int:
        return int(self._epoch.item())

    def set_epoch(self, epoch: int) -> None:
        # Persistent DataLoader workers must see the parent's updated caption epoch.
        self._epoch.fill_(int(epoch))

    def subset(
        self, indices: list[int], *, role: str,
        transforms: GroundingTransforms, caption_policy: str,
        split_metadata: dict[str, Any],
    ) -> "GroundingChipDataset":
        view = copy(self)
        view.records = [self.records[index] for index in indices]
        view.role = role
        view.transforms = transforms
        view.caption_policy = caption_policy
        view._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        view.split_metadata = split_metadata
        return view

    def __len__(self) -> int:
        return len(self.records)

    def _select_caption(self, record: Record, index: int) -> str:
        if self.caption_policy == "first" or len(record.captions) == 1:
            return record.captions[0]
        if self.caption_policy == "cycle":
            return record.captions[(self.epoch + index) % len(record.captions)]
        if self.caption_policy != "random":
            raise ValueError(f"Unknown caption policy: {self.caption_policy}")

        # Deterministic across workers and changes each epoch.
        seed = (record.image_id * 1000003 + self.epoch * 9176 + index) & 0xFFFFFFFF
        generator = torch.Generator().manual_seed(seed)
        choice = int(torch.randint(len(record.captions), (1,), generator=generator))
        return record.captions[choice]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        record = self.records[index]
        with Image.open(record.image_path) as opened:
            image = opened.convert("RGB")
        if image.size != (self.image_size, self.image_size):
            raise ValueError(f"{record.image_path} is {image.size}, expected {self.image_size}x{self.image_size}.")

        boxes_abs, class_names, difficulty = parse_hbb_annotation(
            record.annotation_path,
            allowed_classes=self.ontology.classes,
            image_size=image.size,
        )
        if boxes_abs.numel() == 0:
            raise ValueError(f"Empty annotation file should not be in the training set: {record.annotation_path}")

        caption = self._select_caption(record, index)
        phrase_spans = find_object_phrase_spans(
            caption,
            class_names,
            strict=self.strict_caption_phrases,
        )

        image_tensor, boxes_abs = self.transforms(image, boxes_abs, epoch=self.epoch)
        boxes = xyxy_to_cxcywh(boxes_abs) / float(self.image_size)
        labels = torch.tensor([self.class_to_id[name] for name in class_names], dtype=torch.int64)

        target: dict[str, Any] = {
            "image_id": torch.tensor(record.image_id, dtype=torch.int64),
            "boxes": boxes,
            "boxes_abs": boxes_abs,
            "labels": labels,
            "class_names": class_names,
            "difficulty": difficulty,
            "phrase_spans": torch.tensor(phrase_spans, dtype=torch.int64),
            "caption": caption,
            "file_name": record.image_path.name,
            "size": torch.tensor([self.image_size, self.image_size], dtype=torch.int64),
            "orig_size": torch.tensor([self.image_size, self.image_size], dtype=torch.int64),
        }
        return image_tensor, target
