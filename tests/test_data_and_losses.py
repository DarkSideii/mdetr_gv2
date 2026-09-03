from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.data.box_format import parse_hbb_annotation
from src.data.label_normalization import normalize_label, validate_label
from src.losses.gsiou import aligned_gsiou_loss, pairwise_gsiou


def test_hbb_and_label_contract(tmp_path: Path):
    label = tmp_path / "sample.txt"
    label.write_text("10 20 30 20 30 40 10 40 small-car 0\n", encoding="utf-8")
    boxes, names, difficulty = parse_hbb_annotation(
        label,
        allowed_classes={"small car"},
        image_size=(704, 704),
    )
    assert torch.equal(boxes, torch.tensor([[10.0, 20.0, 30.0, 40.0]]))
    assert names == ["small car"]
    assert difficulty.tolist() == [0]
    assert normalize_label(" SmallVehicle ") == "small vehicle"
    with pytest.raises(ValueError):
        validate_label("new-class", {"ship"})

    label.write_text("10 20 30 10 40 30 20 40 ship 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-HBB"):
        parse_hbb_annotation(
            label,
            allowed_classes={"ship"},
            image_size=(704, 704),
        )


def test_gsiou_basic_contract():
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert torch.allclose(aligned_gsiou_loss(boxes, boxes), torch.zeros(1), atol=1e-6)

    other = torch.tensor([[0.0, 0.0, 4.0, 4.0], [12.0, 12.0, 16.0, 16.0]])
    scores = pairwise_gsiou(boxes, other)
    assert scores.shape == (1, 2)
    assert torch.isfinite(scores).all()
