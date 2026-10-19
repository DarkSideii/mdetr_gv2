"""Test caption parsing, label normalization, split provenance, and loss contracts. Use portable
fixtures plus optional local-dataset checks.
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

import yaml

import pytest
import torch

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
            assert any(epoch0[key] != epoch1[key] for key in epoch0)
            # The parent's current epoch gives the exact same choices as workers.
            assert epoch1 == {r.image_path.name: training._select_caption(r, i)
                              for i, r in enumerate(training.records)}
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
    with pytest.raises(ValueError, match="[Ss]aved split differs"):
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
    kwargs = dict(root=dataset.root, dataset_type="dota", fraction=0.1, seed=42)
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


def test_encoder_auxiliary_weight_config_and_legacy_key_rejection():
    """The YAML and --set key must reach the criterion without silent fallback."""
    from copy import deepcopy
    from src.build import build_criterion
    from src.config import ConfigError, load_config, validate_config

    root = Path(__file__).resolve().parents[1]
    # Only templates are required in a fresh clone; local configs are Git-ignored.
    for name in ("generic_dota.yaml", "generic_fair1m.yaml", "gv2_dota.yaml", "gv2_fair1m.yaml"):
        path = root / "configs" / name
        if name.startswith("gv2_") and not path.is_file():
            continue
        config = load_config(path)
        weights = config["loss"]["weights"]
        assert "encoder_intermediate_token_total" not in weights
        criterion = build_criterion(config)
        assert criterion.encoder_intermediate_token_weight == float(weights["encoder_intermediate_token"])
        overridden = load_config(path, ["loss.weights.encoder_intermediate_token=0.4"])
        assert build_criterion(overridden).encoder_intermediate_token_weight == 0.4
        # Reject the old key even when both keys are supplied; never reinterpret it.
        old = deepcopy(config)
        old["loss"]["weights"]["encoder_intermediate_token_total"] = 1.0
        for check in (validate_config, build_criterion):
            with pytest.raises(ConfigError, match="encoder_intermediate_token"):
                check(old)
        with pytest.raises(ConfigError, match="encoder_intermediate_token.*non-negative"):
            load_config(path, ["loss.weights.encoder_intermediate_token=-0.1"])


@pytest.mark.parametrize("encoder_layers", [1, 3, 4, 6])
def test_encoder_auxiliary_token_losses_and_gradients_are_per_layer(encoder_layers):
    """Exact loss/gradient check, including zero auxiliaries and disabled weighting."""
    from src.build import build_criterion
    from src.losses.criterion import LossScales

    # One exact box and one supervised token give an unambiguous Hungarian match.
    def token_logits(value):
        return torch.tensor([[[-100.0, value, -100.0, 0.0]]], requires_grad=True)

    final_logits = token_logits(0.7)
    intermediate_logits = [token_logits(0.2 * i) for i in range(encoder_layers - 1)]
    query_mask = torch.tensor([[True]])
    outputs = {
        "encoder_outputs": {
            "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2]]], requires_grad=True),
            "pred_token_logits": final_logits,
            "pred_objectness": torch.tensor([[-0.3]], requires_grad=True),
            "query_mask": query_mask,
        },
        "encoder_grounding_aux": [
            {"pred_token_logits": logits, "query_mask": query_mask}
            for logits in intermediate_logits
        ],
        "text_offsets": torch.tensor([[[0, 0], [0, 4], [0, 0]]]),
        "valid_token_mask": torch.tensor([[False, True, False]]),
    }
    targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
                "phrase_spans": torch.tensor([[0, 4]])}]
    phase_scale = 0.5
    for weight in (0.0, 0.4, 1.0):
        criterion = build_criterion({"loss": {"weights": {
            "encoder_intermediate_token": weight, "encoder_objectness": 2.0,
        }}})
        losses = criterion(outputs, targets, loss_scales=LossScales(
            encoder=phase_scale, decoder=0.0, auxiliary=0.25,
        ))
        # Compute expected CE independently, rather than reuse criterion._token_loss.
        final_ce = -final_logits.log_softmax(-1)[0, 0, 1]
        auxiliary_ce = sum(-logits.log_softmax(-1)[0, 0, 1] for logits in intermediate_logits)
        expected = phase_scale * (
            2.0 * final_ce + weight * auxiliary_ce
            + 2.0 * losses["encoder_objectness"]
            + 2.5 * losses["encoder_l1"] + losses["encoder_gsiou"]
        )
        torch.testing.assert_close(losses["loss_total"], expected)
        assert losses["loss_decoder_total"].item() == 0.0
        assert sum(k.startswith("encoder_layer_") for k in losses) == encoder_layers - 1
        # No depth normalization of any intermediate logit's gradient.
        all_logits = [final_logits, *intermediate_logits]
        gradients = torch.autograd.grad(losses["loss_total"], all_logits)
        for logits, gradient, coefficient in zip(
            all_logits, gradients, [2.0, *([weight] * (encoder_layers - 1))],
        ):
            expected_gradient = logits.detach().softmax(-1)
            expected_gradient[0, 0, 1] -= 1.0
            expected_gradient *= phase_scale * coefficient
            torch.testing.assert_close(gradient, expected_gradient)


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
