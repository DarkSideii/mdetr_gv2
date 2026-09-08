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


def _split_fixture(tmp_path, dataset_type="dota"):
    import csv
    from PIL import Image

    root = tmp_path / "data"
    annotation_dir = "annotations" if dataset_type == "dota" else "labels"
    label = "ship" if dataset_type == "dota" else "motorboat"
    images = root / "train" / "images"
    annotations = root / "train" / annotation_dir
    images.mkdir(parents=True)
    annotations.mkdir()
    captions = root / "train" / "captions.csv"
    with captions.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "caption_1", "caption_2"])
        for source in range(10):
            for chip in range(1, 4):
                stem = f"P{source:04d}_{chip}" if dataset_type == "dota" else f"t_{source}_{chip}"
                Image.new("RGB", (16, 16), (source * 20, chip * 30, 20)).save(images / f"{stem}.png")
                (annotations / f"{stem}.txt").write_text(
                    f"2 2 8 2 8 8 2 8 {label} 0\n", encoding="utf-8"
                )
                writer.writerow([f"{stem}.png", f"A {label} is visible.", f"The {label} is here."])
    return {
        "data": {
            "dataset_type": dataset_type, "root": str(root), "image_size": 16,
            "splits": {
                "train": {"directory": "train", "annotation_dir": annotation_dir,
                          "captions": "train/captions.csv", "caption_policy": "cycle"},
                "val": {"directory": "val", "annotation_dir": annotation_dir,
                        "captions": "val/captions.csv"},
            },
            "augmentation": {"horizontal_flip": 1.0},
        },
        "training": {"output_dir": str(tmp_path / "output"), "workers": 0,
                     "batch_size": 2, "seed": 42},
    }


@pytest.mark.parametrize("dataset_type", ["dota", "fair1m"])
def test_holdout_groups_captions_and_transforms_without_reading_test(tmp_path, dataset_type):
    from copy import deepcopy
    from src.build import build_dataloaders
    from src.data.holdout import source_from_chip_name

    config = _split_fixture(tmp_path, dataset_type)
    train_loader, val_loader = build_dataloaders(config)
    training, validation = train_loader.dataset, val_loader.dataset
    assert len(training) == 27 and len(validation) == 3
    assert not (Path(config["data"]["root"]) / "val").exists()
    assert training.transforms.train and not validation.transforms.train
    assert validation.caption_policy == "first"
    train_sources = {source_from_chip_name(r.image_path.name, dataset_type) for r in training.records}
    val_sources = {source_from_chip_name(r.image_path.name, dataset_type) for r in validation.records}
    assert not train_sources & val_sources
    assert len(train_sources | val_sources) == 10
    assert all(len(r.captions) == 2 for r in training.records + validation.records)
    assert all("train" in r.image_path.parts for r in validation.records)

    first_image, first_target = validation[0]
    training.set_epoch(7)
    validation.set_epoch(8)
    next_image, next_target = validation[0]
    assert torch.equal(first_image, next_image)
    assert first_target["caption"] == next_target["caption"]
    assert torch.equal(first_target["boxes_abs"], torch.tensor([[2., 2., 8., 8.]]))
    _, augmented = training[0]
    assert torch.equal(augmented["boxes_abs"], torch.tensor([[7., 2., 13., 8.]]))
    training._epoch.fill_(9)
    assert training.epoch == 9
    if dataset_type == "dota":
        from src.data.collate import collate_grounding_batch
        worker_loader = torch.utils.data.DataLoader(
            training, batch_size=2, num_workers=1, persistent_workers=True,
            collate_fn=collate_grounding_batch,
        )
        try:
            training.set_epoch(0)
            epoch0 = {t["file_name"]: t["caption"] for _, ts, _ in worker_loader for t in ts}
            training.set_epoch(1)
            epoch1 = {t["file_name"]: t["caption"] for _, ts, _ in worker_loader for t in ts}
            assert epoch0.keys() == epoch1.keys()
            assert all(epoch0[key] != epoch1[key] for key in epoch0)
        finally:
            if worker_loader._iterator is not None:
                worker_loader._iterator._shutdown_workers()

    # The split is repeatable and does not change with model random seed/output path.
    other = deepcopy(config)
    other["training"].update(seed=99, output_dir=str(tmp_path / "repeat"))
    train2, val2 = build_dataloaders(other)
    assert training.split_metadata == train2.dataset.split_metadata
    assert [r.image_path for r in validation.records] == [r.image_path for r in val2.dataset.records]
    build_dataloaders(config)  # reuse the saved split rather than silently reshuffling
    config["data"]["holdout"] = {"seed": 123}
    with pytest.raises(ValueError, match="saved training holdout differs"):
        build_dataloaders(config)


def test_duplicate_pixels_stay_together_and_changed_inventory_is_rejected(tmp_path):
    from shutil import copyfile
    from src.build import build_dataloaders
    from src.data.holdout import source_from_chip_name

    config = _split_fixture(tmp_path)
    image_dir = Path(config["data"]["root"]) / "train" / "images"
    copyfile(image_dir / "P0000_1.png", image_dir / "P0001_1.png")
    train_loader, val_loader = build_dataloaders(config)
    assignment = {
        source_from_chip_name(record.image_path.name, "dota"): role
        for role, ds in (("train", train_loader.dataset), ("val", val_loader.dataset))
        for record in ds.records
    }
    assert assignment["p0000"] == assignment["p0001"]
    metadata = train_loader.dataset.split_metadata
    assert metadata["train_groups"] + metadata["val_groups"] == 9
    # Even edits to labels/captions change the checkpoint/manifest fingerprint.
    annotation = Path(config["data"]["root"]) / "train" / "annotations" / "P0000_1.txt"
    annotation.write_text("3 3 8 3 8 8 3 8 ship 0\n")
    with pytest.raises(ValueError, match="saved training holdout differs"):
        build_dataloaders(config)


def test_source_manifest_override_unknown_names_and_atomic_group_sizes(tmp_path):
    from PIL import Image
    from src.data.dataset import Record
    from src.data.holdout import partition_training_records, source_from_chip_name

    assert source_from_chip_name("P0020_10.png", "dota") == "p0020"
    assert source_from_chip_name("t_10074_1.png", "fair1m") == "t_10074"
    assert source_from_chip_name("scene__aabb0123__x000000_y000528.png", "dota") == "scene"
    with pytest.raises(ValueError, match="Cannot identify"):
        source_from_chip_name("mystery_123.png", "dota")
    records = []
    for i in range(12):
        image = tmp_path / f"opaque_{i}.png"
        label = tmp_path / f"opaque_{i}.txt"
        Image.new("RGB", (2, 2), (i, 20, 30)).save(image)
        label.write_text("0 0 1 0 1 1 0 1 ship 0\n")
        records.append(Record(image, label, ("A ship.",), i))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("image,source_image\n" + "".join(
        f"opaque_{i}.png,scene_{i // 4}.tif\n" for i in range(12)
    ))
    a, b, meta = partition_training_records(
        records, root=tmp_path, dataset_type="dota", manifest_path=tmp_path / "split.json"
    )
    assert len(a) == 8 and len(b) == 4  # nearest possible; never break a 4-chip source
    assert len({i // 4 for i in b}) == 1
    a2, b2, meta2 = partition_training_records(
        list(reversed(records)), root=tmp_path, dataset_type="dota", manifest_path=tmp_path / "split2.json"
    )
    assert meta2 == meta
    assert {records[i].image_path for i in b} == {list(reversed(records))[i].image_path for i in b2}
    # An explicit area/scene map overrides filenames and groups geographically
    # overlapping images even if their source-image IDs are different.
    override = tmp_path / "groups.csv"
    override.write_text("image,group\n" + "".join(
        f"opaque_{i}.png,area_{i // 6}\n" for i in range(12)
    ))
    a3, b3, _ = partition_training_records(
        records, root=tmp_path, dataset_type="dota", manifest_path=tmp_path / "split3.json",
        source_groups_csv=override,
    )
    assert len(a3) == len(b3) == 6


@pytest.mark.parametrize("dataset_type", ["dota", "fair1m"])
def test_final_test_is_explicit_disjoint_and_does_not_need_training_images(tmp_path, dataset_type):
    import csv
    from PIL import Image
    from shutil import copyfile
    from src.build import build_dataloaders, build_evaluation_loader

    config = _split_fixture(tmp_path, dataset_type)
    training, _ = build_dataloaders(config)
    metadata = training.dataset.split_metadata
    root = Path(config["data"]["root"])
    annotation_dir = "annotations" if dataset_type == "dota" else "labels"
    label = "ship" if dataset_type == "dota" else "motorboat"
    (root / "val" / "images").mkdir(parents=True)
    (root / "val" / annotation_dir).mkdir()
    stem = "P9000_1" if dataset_type == "dota" else "v_9000_1"
    image = root / "val" / "images" / f"{stem}.png"
    Image.new("RGB", (16, 16), (255, 250, 200)).save(image)
    (root / "val" / annotation_dir / f"{stem}.txt").write_text(f"2 2 8 2 8 8 2 8 {label} 0\n")
    with (root / "val" / "captions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "caption"])
        writer.writerow([image.name, f"A {label} is visible."])
    with pytest.raises(ValueError, match="requires the checkpoint"):
        build_evaluation_loader(config, split="test")
    test = build_evaluation_loader(config, split="test", training_split=metadata)
    assert test.dataset.role == "test" and len(test.dataset) == 1
    assert not test.dataset.transforms.train
    copyfile(training.dataset.records[0].image_path, image)
    with pytest.raises(ValueError, match="duplicates an image"):
        build_evaluation_loader(config, split="test", training_split=metadata)
    Image.new("RGB", (16, 16), (255, 250, 200)).save(image)
    from copy import deepcopy
    bad_metadata = deepcopy(metadata)
    bad_metadata["source_groups"].append(stem.rsplit("_", 1)[0].casefold())
    with pytest.raises(ValueError, match="source overlap"):
        build_evaluation_loader(config, split="test", training_split=bad_metadata)
    # Only final-test data and checkpoint provenance are needed for final testing.
    (root / "train").rename(root / "training_offline")
    test = build_evaluation_loader(config, split="test", training_split=metadata)
    assert len(list(test)) == 1
