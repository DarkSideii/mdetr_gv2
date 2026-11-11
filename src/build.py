"""Construct datasets, transforms, models, and losses from configuration. Dataset ontologies stay
outside the detector forward path.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from .config import get
from .data.collate import collate_grounding_batch
from .data.dataset import GroundingChipDataset
from .data.holdout import assert_test_disjoint, check_checkpoint_split, partition_training_records
from .data.transforms import GroundingTransforms
from .losses import HungarianMatcher, SetCriterion
from .models import MDETRGv2


def _make_transforms(config: dict[str, Any], train: bool) -> GroundingTransforms:
    augmentation = get(config, "data.augmentation", {}) if train else {}
    return GroundingTransforms(
        image_size=int(get(config, "data.image_size", 704)), train=train,
        horizontal_flip=float(augmentation.get("horizontal_flip", 0.0)),
        vertical_flip=float(augmentation.get("vertical_flip", 0.0)),
        rotate90=float(augmentation.get("rotate90", 0.0)),
        color_jitter=float(augmentation.get("color_jitter", 0.0)),
        blur=float(augmentation.get("blur", 0.0)),
        noise_std=float(augmentation.get("noise_std", 0.0)),
        zoom_crop_probability=float(augmentation.get("zoom_crop_probability", 0.0)),
        zoom_crop_sizes=tuple(augmentation.get("zoom_crop_sizes", ())),
        zoom_anneal_epochs=int(augmentation.get("zoom_anneal_epochs", 0)),
    )


def _raw_dataset(config: dict[str, Any], *, test: bool = False) -> GroundingChipDataset:
    key = "test" if test and get(config, "data.splits.test") is not None else ("val" if test else "train")
    split_config = get(config, f"data.splits.{key}")
    if not isinstance(split_config, dict):
        raise ValueError(f"Missing data.splits.{key} configuration.")
    directory = str(split_config.get("directory", key))
    if test:
        root = Path(get(config, "data.root")).expanduser().resolve()
        train_dir = root / str(get(config, "data.splits.train.directory", "train"))
        if (root / directory).resolve() == train_dir.resolve():
            raise ValueError("Test and original training directories must be different.")
    return GroundingChipDataset(
        root=get(config, "data.root"), split=directory,
        dataset_type=str(get(config, "data.dataset_type")), caption_csv=split_config["captions"],
        image_size=int(get(config, "data.image_size", 704)),
        annotation_dir=split_config.get("annotation_dir"),
        caption_policy="first" if test else str(split_config.get("caption_policy", "random")),
        strict_caption_phrases=bool(get(config, "data.strict_caption_phrases", True)),
        transforms=_make_transforms(config, train=not test),
    )


def _training_datasets(config: dict[str, Any]) -> tuple[GroundingChipDataset, GroundingChipDataset]:
    full = _raw_dataset(config)
    manifest_path = get(config, "data.holdout.manifest_path")
    if manifest_path is None:
        manifest_path = Path(get(config, "training.output_dir", "outputs/run")) / "train_val_split.json"
    manifest_path = Path(manifest_path).expanduser().resolve()
    print("Preparing proportional source-grouped holdout from real train/ only...", flush=True)
    train_indices, val_indices, metadata = partition_training_records(
        full.records, root=full.root, dataset_type=full.ontology.name, manifest_path=manifest_path,
        fraction=float(get(config, "data.holdout.fraction", 0.10)),
        seed=get(config, "data.holdout.seed", 42),
        source_groups_csv=get(config, "data.holdout.source_groups_csv"),
    )
    training = full.subset(
        train_indices, role="train", transforms=_make_transforms(config, train=True),
        caption_policy=full.caption_policy, split_metadata=metadata,
    )
    validation = full.subset(
        val_indices, role="val", transforms=_make_transforms(config, train=False),
        caption_policy="first", split_metadata=metadata,
    )
    print(f"Split: train={len(training)} chips/{metadata['train_groups']} groups; "
          f"validation={len(validation)} chips/{metadata['val_groups']} groups "
          f"({len(validation) / len(full):.2%} of train/). Original val/ remains final test only.")
    print(f"Fixed split: {manifest_path}")
    return training, validation


def build_dataset(
    config: dict[str, Any], split: str, *, training_split: dict[str, Any] | None = None,
) -> GroundingChipDataset:
    if split in {"train", "val"}:
        datasets = _training_datasets(config)
        result = datasets[0 if split == "train" else 1]
        if training_split is not None:
            check_checkpoint_split({"data_split": training_split}, result.split_metadata)
        return result
    if split != "test":
        raise ValueError("split must be train, val (internal holdout), or test (original val/).")
    if training_split is None:
        raise ValueError("Final testing requires the checkpoint's split metadata.")
    result = _raw_dataset(config, test=True)
    assert_test_disjoint(
        result.records, root=result.root, dataset_type=result.ontology.name,
        training_split=training_split, source_groups_csv=get(config, "data.holdout.source_groups_csv"),
    )
    result.role, result.split_metadata = "test", training_split
    print(f"Final test: {len(result)} chips from {result.image_dir}; no training performed.")
    return result


def _loader(config: dict[str, Any], dataset: GroundingChipDataset, *, train: bool) -> DataLoader:
    workers = int(get(config, "training.workers", 4))
    batch_size = int(get(config, "training.batch_size", 2))
    if train and len(dataset) < batch_size:
        raise ValueError(f"Training subset has {len(dataset)} chips, less than batch_size={batch_size}.")
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=train, num_workers=workers,
        pin_memory=True, drop_last=train, persistent_workers=workers > 0,
        collate_fn=collate_grounding_batch,
    )


def build_dataloaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    training, validation = _training_datasets(config)
    return _loader(config, training, train=True), _loader(config, validation, train=False)


def build_evaluation_loader(
    config: dict[str, Any], *, split: str = "val", training_split: dict[str, Any] | None = None,
) -> DataLoader:
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test.")
    return _loader(config, build_dataset(config, split, training_split=training_split), train=False)


def build_model(config: dict[str, Any]) -> MDETRGv2:
    return MDETRGv2(
        num_queries=get(config, "model.num_queries", 100),
        backbone_name=str(get(config, "model.backbone.name", "cspdarknet53")),
        backbone_pretrained=bool(get(config, "model.backbone.pretrained", True)),
        clip_model_name=str(get(config, "model.text.model_name", "openai/clip-vit-base-patch32")),
        clip_local_files_only=bool(get(config, "model.text.local_files_only", False)),
        clip_frozen=bool(get(config, "model.text.frozen", True)),
        d_model=int(get(config, "model.d_model", 256)), num_heads=int(get(config, "model.num_heads", 8)),
        num_feature_levels=int(get(config, "model.num_feature_levels", 3)),
        neck_blocks=int(get(config, "model.neck.num_blocks", 2)),
        encoder_layers=int(get(config, "model.encoder.layers", 3)),
        decoder_layers=int(get(config, "model.decoder.layers", 6)),
        encoder_points=int(get(config, "model.encoder.num_points", 4)),
        decoder_cross_points=int(get(config, "model.decoder.cross_num_points", 4)),
        dim_feedforward=int(get(config, "model.dim_feedforward", 1024)),
        dropout=float(get(config, "model.dropout", 0.1)),
        position_mode=str(get(config, "model.position.mode", "reference_rope")),
        rope_base=float(get(config, "model.position.rope_base", 100.0)),
        rope_scale=float(get(config, "model.position.rope_scale", 88.0)),
        max_candidate_spans=get(config, "model.text.max_candidate_spans", 8),
        min_span_confidence=float(get(config, "model.text.min_span_confidence", 0.25)),
    )


def build_criterion(config: dict[str, Any]) -> SetCriterion:
    image_size = int(get(config, "data.image_size", 704))
    gamma, kappa = float(get(config, "loss.gsiou.gamma", -3.0)), float(get(config, "loss.gsiou.kappa", 16.0))
    focal_alpha = float(get(config, "loss.focal.alpha", 0.25))
    focal_gamma = float(get(config, "loss.focal.gamma", 2.0))
    matcher = HungarianMatcher(
        image_size=image_size, phrase_cost=float(get(config, "loss.matcher.phrase", 1.0)),
        l1_cost=float(get(config, "loss.matcher.l1", 5.0)),
        gsiou_cost=float(get(config, "loss.matcher.gsiou", 2.0)), gsiou_gamma=gamma, gsiou_kappa=kappa,
        focal_alpha=focal_alpha, focal_gamma=focal_gamma,
    )
    return SetCriterion(
        matcher, image_size=image_size,
        encoder_span_weight=float(get(config, "loss.weights.encoder_span", 1.0)),
        pan_region_text_weight=float(get(config, "loss.weights.pan_region_text", 1.0)),
        decoder_phrase_weight=float(get(config, "loss.weights.decoder_phrase", 1.0)),
        decoder_l1_weight=float(get(config, "loss.weights.decoder_l1", 5.0)),
        decoder_gsiou_weight=float(get(config, "loss.weights.decoder_gsiou", 2.0)),
        decoder_auxiliary_weight=float(get(config, "loss.weights.decoder_auxiliary", 1.0)),
        focal_alpha=focal_alpha, focal_gamma=focal_gamma,
        gsiou_gamma=gamma, gsiou_kappa=kappa,
    )
