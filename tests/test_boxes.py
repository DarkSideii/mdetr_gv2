from pathlib import Path

import pytest
import torch

from mdetr_gv2.data.box_format import parse_hbb_annotation


def test_hbb_parser(tmp_path: Path):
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


def test_obb_is_rejected(tmp_path: Path):
    label = tmp_path / "sample.txt"
    label.write_text("10 20 30 10 40 30 20 40 ship 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-HBB"):
        parse_hbb_annotation(
            label,
            allowed_classes={"ship"},
            image_size=(704, 704),
        )
