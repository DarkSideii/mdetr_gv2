"""Test caption parsing, label normalization, split provenance, and loss contracts. Use portable
fixtures plus optional local-dataset checks.
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

import pytest
import torch
import yaml

from src.data.box_format import parse_hbb_annotation
from src.data.captions import captions_for_image, load_caption_table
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


def _require_real_data_config(config_name: str):
    """Use local ignored YAMLs when present; make absence fatal only when requested."""
    required = os.environ.get("MDETR_GV2_REQUIRE_REAL_DATA_TESTS") == "1"
    config_path = Path(__file__).resolve().parents[1] / "configs" / config_name
    if not config_path.is_file():
        message = f"Local config is unavailable: {config_path}"
        if required:
            pytest.fail(message)
        pytest.skip(message)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = Path(config["data"]["root"]).expanduser().resolve()
    if not root.is_dir():
        message = f"Dataset root is unavailable: {root}"
        if required:
            pytest.fail(message)
        pytest.skip(message)
    return config, root


def test_numbered_caption_parser_and_supported_layouts(tmp_path):
    """Portable parser regression; no external fixture file is required."""
    expected = [
        "A ship is visible beside several small-vehicles.",
        "Several small-vehicles are near a ship.",
        "A ship and small-vehicles are present.",
        "Small-vehicles appear close to a ship.",
        "The scene contains a ship and several small-vehicles.",
    ]
    numbered = " ".join(f"{i}) {caption}" for i, caption in enumerate(expected, 1))
    path = tmp_path / "captions.csv"

    cells = [
        numbered,
        "\n".join(f"{i}) {caption}" for i, caption in enumerate(expected, 1)),
        " ".join(f"{i}. {caption}" for i, caption in enumerate(expected, 1)),
        json.dumps(expected),
        " || ".join(expected),
    ]
    for raw in cells:
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "set", "captions"])
            writer.writerow(["sample.png", "train", raw])
        parsed = captions_for_image(load_caption_table(path), Path("sample.png"))
        assert parsed == expected
        assert all(not re.search(r"(?:^|\s)[1-5][.)](?=\s|$)", caption) for caption in parsed)

    # Five separate columns and one-caption-per-row remain supported.
    for multi_column in (True, False):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if multi_column:
                writer.writerow(["image", *[f"caption_{i}" for i in range(1, 6)]])
                writer.writerow(["sample.png", *expected])
            else:
                writer.writerow(["image", "caption"])
                writer.writerows(["sample.png", caption] for caption in expected)
        assert captions_for_image(load_caption_table(path), Path("sample.png")) == expected

    ordinary = "A B737-800 plane is near gate 2. A ship is 1.5 m away."
    bad_cells = [
        "1) A ship. 3) Another ship.",
        "1) A ship. 2)",
        "1) A ship. 2) Another ship. 2) A third ship.",
        '["A ship.", 2]',
        '["A ship.",',
        "A ship. || || Another ship.",
    ]
    for cell in [ordinary, json.dumps(ordinary), *bad_cells]:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "captions"])
            writer.writerow(["sample.png", cell])
        if cell in bad_cells:
            with pytest.raises(ValueError, match="row 2.*sample.png.*captions"):
                load_caption_table(path)
        else:
            assert captions_for_image(load_caption_table(path), Path("sample.png")) == [ordinary]


@pytest.mark.parametrize("config_name", ["gv2_dota.yaml", "gv2_fair1m.yaml"])
def test_real_caption_csvs_parse_every_row_to_five_clean_alternatives(config_name):
    """Integration regression against the actual DOTA/FAIR1M CSVs named by local YAML."""
    config, root = _require_real_data_config(config_name)

    for split_name in ("train", "test"):
        split = config["data"]["splits"][split_name]
        csv_path = Path(split["captions"])
        if not csv_path.is_absolute():
            csv_path = root / csv_path
        if not csv_path.is_file():
            required = os.environ.get("MDETR_GV2_REQUIRE_REAL_DATA_TESTS") == "1"
            message = f"Caption CSV is unavailable: {csv_path}"
            if required:
                pytest.fail(message)
            pytest.skip(message)

        table = load_caption_table(csv_path)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert rows, f"No caption rows in {csv_path}"

        for row_number, row in enumerate(rows, start=2):
            image = row.get("image", "").strip()
            raw = row.get("captions", "")
            assert image, f"Missing image at {csv_path}:{row_number}"

            # Independently verify the real CSV cell itself contains five numbered alternatives.
            numbers = re.findall(r"(?<!\S)([1-5])[.)](?=\s|$)", raw)
            assert numbers == ["1", "2", "3", "4", "5"], (
                f"Expected five numbered captions at {csv_path}:{row_number}, got {numbers}"
            )

            parsed = captions_for_image(table, Path(image))
            assert len(parsed) == 5, (
                f"{csv_path}:{row_number} ({image}) parsed to {len(parsed)} captions"
            )
            assert all(parsed)
            assert all(
                not re.search(r"(?:^|\s)[1-5][.)](?=\s|$)", caption)
                for caption in parsed
            ), f"List numbering survived parsing at {csv_path}:{row_number}"


def _split_fixture(tmp_path, dataset_type="dota"):
    import csv

    from PIL import Image

    root = tmp_path / "data"
    annotation_dir = "annotations" if dataset_type == "dota" else "labels"
    from src.data.ontologies import get_ontology
    classes = get_ontology(dataset_type).classes
    label = " and ".join(classes)
    images = root / "train" / "images"
    annotations = root / "train" / annotation_dir
    images.mkdir(parents=True)
    annotations.mkdir()
    captions = root / "train" / "captions.csv"
    with captions.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "set", "captions"])
        for source in range(10):
            for chip in range(1, 4):
                stem = f"P{source:04d}_{chip}" if dataset_type == "dota" else f"t_{source}_{chip}"
                Image.new("RGB", (16, 16), (source * 20, chip * 30, 20)).save(images / f"{stem}.png")
                (annotations / f"{stem}.txt").write_text(
                    "".join(f"2 2 8 2 8 8 2 8 {name} 0\n" for name in classes), encoding="utf-8"
                )
                alternatives = [f"A {label} is visible.", f"The {label} is here.",
                                f"Near the shore is a {label}.", f"A {label} rests on the water.",
                                f"On the water, a {label} is present."]
                writer.writerow([f"{stem}.png", "train", "\n".join(
                    f"{i}) {caption}" for i, caption in enumerate(alternatives, 1)
                )])
    return {
        "data": {
            "dataset_type": dataset_type, "root": str(root), "image_size": 16,
            "splits": {
                "train": {"directory": "train", "annotation_dir": annotation_dir,
                          "captions": "train/captions.csv", "caption_policy": "random"},
                "val": {"directory": "val", "annotation_dir": annotation_dir,
                        "captions": "val/captions.csv"},
            },
            "augmentation": {"horizontal_flip": 1.0},
        },
        "training": {"output_dir": str(tmp_path / "output"), "workers": 0,
                     "batch_size": 2, "seed": 42},
    }


@pytest.mark.parametrize("dataset_type", ["dota", "fair1m"])
def test_holdout_groups_captions_and_transforms_without_reading_test(tmp_path, dataset_type, monkeypatch):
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
    assert all(len(r.captions) == 5 for r in training.records + validation.records)
    assert all("train" in r.image_path.parts for r in validation.records)

    first_image, first_target = validation[0]
    training.set_epoch(7)
    validation.set_epoch(8)
    next_image, next_target = validation[0]
    assert torch.equal(first_image, next_image)
    assert first_target["caption"] == next_target["caption"] == validation.records[0].captions[0]
    assert torch.equal(first_target["boxes_abs"], torch.tensor([[2., 2., 8., 8.]]).repeat(len(validation.ontology.classes), 1))
    _, augmented = training[0]
    assert torch.equal(augmented["boxes_abs"], torch.tensor([[7., 2., 13., 8.]]).repeat(len(training.ontology.classes), 1))
    training._epoch.fill_(9)
    assert training.epoch == 9
    # Verify that random selection draws an index over all five alternatives.
    # This tests the mechanism, not a flaky "exactly 20% in ten epochs" assertion.
    record = training.records[0]
    assert training.caption_policy == "random"
    sampled = []
    seeds = []
    for choice in range(5):
        def draw(high, size, *, generator, selected=choice):
            assert high == 5 and size == (1,)
            seeds.append(generator.initial_seed())
            return torch.tensor([selected])
        with monkeypatch.context() as patch:
            patch.setattr(torch, "randint", draw)
            training.set_epoch(choice)
            sampled.append(training._select_caption(record, 0))
    assert sampled == list(record.captions)
    assert len(set(seeds)) == 5
    training.set_epoch(3)
    chosen = training._select_caption(record, 0)
    assert chosen == training._select_caption(record, 0)

    # The split is repeatable and does not change with model random seed/output path.
    other = deepcopy(config)
    other["training"].update(seed=99, output_dir=str(tmp_path / "repeat"))
    train2, val2 = build_dataloaders(other)
    assert training.split_metadata == train2.dataset.split_metadata
    assert [r.image_path for r in validation.records] == [r.image_path for r in val2.dataset.records]
    build_dataloaders(config)  # reuse the saved split rather than silently reshuffling
    config["data"]["holdout"] = {"seed": 123}
    with pytest.raises(ValueError, match="[Ss]aved split differs"):
        build_dataloaders(config)


def test_caption_epoch_updates_reach_persistent_workers(tmp_path):
    import socket

    from src.build import build_dataloaders
    from src.data.collate import collate_grounding_batch

    try:
        socket.socket(socket.AF_UNIX).close()
    except PermissionError:
        pytest.skip("DataLoader tensor IPC requires local sockets unavailable in this sandbox.")
    training = build_dataloaders(_split_fixture(tmp_path))[0].dataset
    loader = torch.utils.data.DataLoader(
        training, batch_size=2, num_workers=1, persistent_workers=True,
        collate_fn=collate_grounding_batch, multiprocessing_context="spawn", timeout=30,
    )
    try:
        training.set_epoch(0)
        epoch0 = {t["file_name"]: t["caption"] for _, targets, _ in loader for t in targets}
        training.set_epoch(1)
        epoch1 = {t["file_name"]: t["caption"] for _, targets, _ in loader for t in targets}
        assert epoch0.keys() == epoch1.keys()
        assert any(epoch0[key] != epoch1[key] for key in epoch0)
        assert epoch1 == {record.image_path.name: training._select_caption(record, index)
                          for index, record in enumerate(training.records)}
    finally:
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()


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
    with pytest.raises(ValueError, match="[Ss]aved split differs"):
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
        from src.data.ontologies import get_ontology
        label.write_text("".join(f"0 0 1 0 1 1 0 1 {c} 0\n" for c in get_ontology("dota").classes))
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
    _, b2, meta2 = partition_training_records(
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
    from shutil import copyfile

    from PIL import Image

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
        writer.writerow(["image", "set", "captions"])
        first_caption = f"A {label} is visible."
        writer.writerow([image.name, "val", "\n".join(
            [f"1) {first_caption}"] + [f"{i}) The {label} is near dock {i}." for i in range(2, 6)]
        )])
    with pytest.raises(ValueError, match="requires the checkpoint"):
        build_evaluation_loader(config, split="test")
    test = build_evaluation_loader(config, split="test", training_split=metadata)
    assert test.dataset.role == "test" and len(test.dataset) == 1
    assert not test.dataset.transforms.train
    assert test.dataset.caption_policy == "first"
    assert len(test.dataset.records[0].captions) == 5
    for epoch in (0, 1, 20):
        test.dataset.set_epoch(epoch)
        assert test.dataset[0][1]["caption"] == first_caption
    copyfile(training.dataset.records[0].image_path, image)
    with pytest.raises(ValueError, match="duplicates"):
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


def test_caption_fix_keeps_membership_but_invalidates_old_caption_fingerprint(tmp_path):
    """Never silently pair fixed captions with an old run's manifest/checkpoint."""
    from dataclasses import replace

    from src.build import _raw_dataset
    from src.data.holdout import check_checkpoint_split, partition_training_records

    config = _split_fixture(tmp_path)
    dataset = _raw_dataset(config)
    old_records = [replace(r, captions=(" ".join(
        f"{i}) {caption}" for i, caption in enumerate(r.captions, 1)
    ),)) for r in dataset.records]
    old_path, new_path = tmp_path / "old.json", tmp_path / "new.json"
    kwargs = {"root": dataset.root, "dataset_type": "dota", "fraction": 0.1, "seed": 42}
    old_train, old_val, old_meta = partition_training_records(
        old_records, manifest_path=old_path, **kwargs
    )
    new_train, new_val, new_meta = partition_training_records(
        dataset.records, manifest_path=new_path, **kwargs
    )
    assert (old_train, old_val) == (new_train, new_val)
    assert old_meta["fingerprint"] != new_meta["fingerprint"]
    with pytest.raises(ValueError, match="[Ss]aved split differs"):
        partition_training_records(dataset.records, manifest_path=old_path, **kwargs)
    with pytest.raises(ValueError, match="Checkpoint and current train/validation split differ"):
        check_checkpoint_split({"data_split": old_meta}, new_meta)


@pytest.mark.parametrize("dataset_type", ["dota", "fair1m"])
def test_preprocessing_uses_shared_ontology_and_label_spelling(dataset_type):
    from src.data import chips, overlay
    from src.data.ontologies import HBB_CLASSES, get_ontology

    expected = {label.replace(" ", "-") for label in get_ontology(dataset_type).classes}
    assert HBB_CLASSES[dataset_type] == expected
    assert getattr(chips, dataset_type.upper() + "_CLASSES") == expected
    assert getattr(overlay, dataset_type.upper() + "_CLASSES") == expected
    for label in expected:
        spelling = "  " + label.upper().replace("-", "__") + "  "
        assert chips.canonicalize_label(spelling) == overlay.canonicalize_label(spelling) == label


@pytest.mark.parametrize("dataset_type", ["dota", "fair1m"])
def test_synthetic_sources_share_online_training_transforms(tmp_path, dataset_type, monkeypatch):
    from PIL import Image

    from src.build import build_dataloaders
    from src.data.synthetic import attach_synthetic_data

    config = _split_fixture(tmp_path, dataset_type)
    training, validation = build_dataloaders(config)
    parent = training.dataset.records[0]
    for kind, name, color in (("cp", "composite.png", (250, 12, 88)),
                              ("os", parent.image_path.name, (251, 13, 89))):
        root = tmp_path / kind
        (root / "images").mkdir(parents=True)
        (root / "annotations").mkdir()
        Image.new("RGB", (16, 16), color).save(root / "images" / name)
        (root / "annotations" / (Path(name).stem + ".txt")).write_bytes(
            parent.annotation_path.read_bytes())
    captions = tmp_path / "cp" / "captions.csv"
    with captions.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "caption"])
        writer.writerow(["composite.png", parent.captions[0]])
    config["data"]["synthetic"] = {"root": str(tmp_path / "cp"),
                                   "oversample_root": str(tmp_path / "os")}
    combined, actual_validation = attach_synthetic_data(
        config, training, validation, phase_name="joint")
    assert actual_validation is validation
    assert not actual_validation.dataset.transforms.train
    assert len(combined.dataset.datasets) == 3
    for dataset in combined.dataset.datasets:
        assert dataset.transforms.train
        assert dataset.transforms == training.dataset.transforms
    assert combined.dataset.datasets[-1].records[0].captions == parent.captions
    _, target = combined.dataset.datasets[-1][0]
    assert torch.equal(target["boxes_abs"], torch.tensor([[7., 2., 13., 8.]]).repeat(
        len(training.dataset.ontology.classes), 1))

    from types import SimpleNamespace

    from tools import diagnostic_testing as diagnostic

    monkeypatch.setattr(diagnostic, "load_inputs", lambda args, out: (
        {}, config, training, validation, {"test_fixture": True}))
    args = SimpleNamespace(out=tmp_path / "previews", seed=42, count=1, repeats=1,
                           synthetic_root=tmp_path / "cp", synthetic_captions=captions,
                           oversample_root=tmp_path / "os")
    diagnostic.cmd_samples(args)
    assert (args.out / "samples.csv").is_file()
    assert len(list(args.out.glob("oversample_*.jpg"))) == 1


@pytest.mark.parametrize("dataset_type", ["dota", "fair1m"])
def test_generic_templates_build_current_losses_and_two_phases(dataset_type):
    from src.build import build_criterion
    from src.config import load_config
    from src.engine.trainer import build_training_phases

    config = load_config(Path(__file__).resolve().parents[1] / "configs" / f"generic_{dataset_type}.yaml")
    criterion = build_criterion(config)
    for name, weight in config["loss"]["weights"].items():
        assert getattr(criterion, name + "_weight") == weight
    assert criterion.matcher.weights.phrase == config["loss"]["matcher"]["phrase"]
    assert criterion.focal_alpha == criterion.matcher.focal_alpha == config["loss"]["focal"]["alpha"]
    assert criterion.gamma == criterion.matcher.gamma == config["loss"]["gsiou"]["gamma"]
    first, joint = build_training_phases(config)
    assert [first.name, joint.name] == ["encoder_pretrain", "joint"]
    assert first.encoder_trainable and not first.decoder_trainable and not first.run_decoder
    assert first.loss_scales.encoder == 1 and first.loss_scales.decoder == 0
    assert joint.encoder_trainable and joint.decoder_trainable and joint.run_decoder and joint.coco_eval
    for phase in (first, joint):
        assert phase.epochs == config["training"]["phases"][phase.name]["epochs"]


def _scheduler(kind, *, epochs=50, tail=5, warmup=0):
    from src.engine.optim import build_scheduler

    optimizer = torch.optim.SGD([
        {"params": [torch.nn.Parameter(torch.ones(1))], "lr": 0.01,
         "base_lr": 0.01, "side": "encoder"},
        {"params": [torch.nn.Parameter(torch.ones(1))], "lr": 0.02,
         "base_lr": 0.02, "side": "decoder"},
    ])
    scheduler = build_scheduler(optimizer, total_steps=epochs * 3, warmup_steps=warmup,
                                scheduler_type=kind, steps_per_epoch=3,
                                step_drop_last_epochs=tail, step_gamma=0.1)
    scheduler.set_phase_scales(encoder=0.25, decoder=1)
    return optimizer, scheduler


@pytest.mark.parametrize("warmup", [0, 3])
def test_constant_scheduler_and_resume_keep_per_group_learning_rates(warmup):
    optimizer, scheduler = _scheduler("constant", warmup=warmup)
    for update in range(160):
        factor = min(1, (update + 1) / warmup) if warmup else 1
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
            [0.0025 * factor, 0.02 * factor])
        scheduler.step()
    restored_optimizer, restored = _scheduler("constant", warmup=warmup)
    restored.load_state_dict(scheduler.state_dict())
    assert restored.step_count == scheduler.step_count
    assert [group["lr"] for group in restored_optimizer.param_groups] == pytest.approx([0.0025, 0.02])
    restored.step()
    assert [group["lr"] for group in restored_optimizer.param_groups] == pytest.approx([0.0025, 0.02])


@pytest.mark.parametrize("epochs,tail", [(50, 5), (200, 20), (7, 2)])
def test_step_scheduler_drops_once_at_first_update_of_tail_epochs(epochs, tail):
    optimizer, scheduler = _scheduler("step", epochs=epochs, tail=tail)
    drop = (epochs - tail) * 3
    for update in range(epochs * 3 + 6):
        factor = 1 if update < drop else 0.1
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
            [0.0025 * factor, 0.02 * factor])
        scheduler.step()
    restored_optimizer, restored = _scheduler("step", epochs=epochs + 10, tail=tail)
    restored.load_state_dict(scheduler.state_dict())
    assert restored.drop_step == drop
    restored.step()
    assert [group["lr"] for group in restored_optimizer.param_groups] == pytest.approx([0.00025, 0.002])


def test_cli_overrides_control_queries_schedule_and_fixed_split(tmp_path):
    from src.config import load_config
    from src.engine.trainer import build_training_phase

    manifest = tmp_path / "fixed_split.json"
    path = Path(__file__).resolve().parents[1] / "configs" / "generic_dota.yaml"
    config = load_config(path, [
        "model.num_queries=17", "training.phases.joint.epochs=11", "scheduler.type=constant",
        f"data.holdout.manifest_path={manifest}", "data.synthetic.root=null",
        "data.synthetic.oversample_root=null",
    ])
    assert config["model"]["num_queries"] == 17
    assert build_training_phase(config, "joint").epochs == 11
    assert config["scheduler"]["type"] == "constant"
    assert config["data"]["holdout"]["manifest_path"] == str(manifest)
    assert config["data"]["synthetic"]["root"] is None
    assert config["data"]["synthetic"]["oversample_root"] is None

