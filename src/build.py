from __future__ import annotations

from typing import Any

from torch.utils.data import DataLoader

from .config import get
from .data.collate import collate_grounding_batch
from .data.dataset import GroundingChipDataset
from .data.transforms import GroundingTransforms
from .losses import HungarianMatcher, SetCriterion
from .models import MDETRGv2


def _make_transforms(config: dict[str, Any], train: bool) -> GroundingTransforms:
    augmentation = get(config, "data.augmentation", {}) if train else {}
    return GroundingTransforms(
        image_size=int(get(config, "data.image_size", 704)),
        train=train,
        horizontal_flip=float(augmentation.get("horizontal_flip", 0.0)),
        vertical_flip=float(augmentation.get("vertical_flip", 0.0)),
        rotate90=float(augmentation.get("rotate90", 0.0)),
        color_jitter=float(augmentation.get("color_jitter", 0.0)),
        blur=float(augmentation.get("blur", 0.0)),
        noise_std=float(augmentation.get("noise_std", 0.0)),
    )


def build_dataset(config: dict[str, Any], split: str) -> GroundingChipDataset:
    dataset_type = str(get(config, "data.dataset_type"))
    split_config = get(config, f"data.splits.{split}")
    if not isinstance(split_config, dict):
        raise ValueError(f"Missing data.splits.{split} configuration.")

    return GroundingChipDataset(
        root=get(config, "data.root"),
        split=str(split_config.get("directory", split)),
        dataset_type=dataset_type,
        caption_csv=split_config["captions"],
        image_size=int(get(config, "data.image_size", 704)),
        annotation_dir=split_config.get("annotation_dir"),
        caption_policy=str(
            split_config.get("caption_policy", "random" if split == "train" else "first")
        ),
        strict_caption_phrases=bool(get(config, "data.strict_caption_phrases", True)),
        transforms=_make_transforms(config, train=split == "train"),
    )


def build_dataloaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    train_dataset = build_dataset(config, "train")
    val_dataset = build_dataset(config, "val")
    workers = int(get(config, "training.workers", 4))
    batch_size = int(get(config, "training.batch_size", 2))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=workers > 0,
        collate_fn=collate_grounding_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=workers > 0,
        collate_fn=collate_grounding_batch,
    )
    return train_loader, val_loader


def build_model(config: dict[str, Any]) -> MDETRGv2:
    return MDETRGv2(
        backbone_name=str(get(config, "model.backbone.name", "cspdarknet53")),
        backbone_pretrained=bool(get(config, "model.backbone.pretrained", True)),
        clip_model_name=str(get(config, "model.text.model_name", "openai/clip-vit-base-patch32")),
        clip_local_files_only=bool(get(config, "model.text.local_files_only", False)),
        clip_frozen=bool(get(config, "model.text.frozen", True)),
        d_model=int(get(config, "model.d_model", 256)),
        num_heads=int(get(config, "model.num_heads", 8)),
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
        max_queries=int(get(config, "model.dynamic_queries.max_queries", 300)),
        min_queries=int(get(config, "model.dynamic_queries.min_queries", 50)),
        query_threshold=float(get(config, "model.dynamic_queries.score_threshold", 0.05)),
        per_token_seed=int(get(config, "model.dynamic_queries.per_token_seed", 1)),
    )


def build_criterion(config: dict[str, Any]) -> SetCriterion:
    image_size = int(get(config, "data.image_size", 704))
    gamma = float(get(config, "loss.gsiou.gamma", -3.0))
    kappa = float(get(config, "loss.gsiou.kappa", 16.0))
    matcher = HungarianMatcher(
        image_size=image_size,
        token_cost=float(get(config, "loss.matcher.token", 1.0)),
        l1_cost=float(get(config, "loss.matcher.l1", 5.0)),
        gsiou_cost=float(get(config, "loss.matcher.gsiou", 2.0)),
        gsiou_gamma=gamma,
        gsiou_kappa=kappa,
    )
    return SetCriterion(
        matcher,
        image_size=image_size,
        encoder_token_weight=float(get(config, "loss.weights.encoder_token", 2.0)),
        encoder_intermediate_token_total_weight=float(
            get(config, "loss.weights.encoder_intermediate_token_total", 1.0)
        ),
        encoder_objectness_weight=float(
            get(config, "loss.weights.encoder_objectness", 1.0)
        ),
        encoder_l1_weight=float(get(config, "loss.weights.encoder_l1", 2.5)),
        encoder_gsiou_weight=float(get(config, "loss.weights.encoder_gsiou", 1.0)),
        decoder_token_weight=float(get(config, "loss.weights.decoder_token", 1.0)),
        decoder_l1_weight=float(get(config, "loss.weights.decoder_l1", 5.0)),
        decoder_gsiou_weight=float(get(config, "loss.weights.decoder_gsiou", 2.0)),
        decoder_auxiliary_weight=float(
            get(config, "loss.weights.decoder_auxiliary", 1.0)
        ),
        no_object_weight=float(get(config, "loss.no_object_weight", 0.1)),
        token_negative_ratio=float(
            get(config, "loss.encoder_token_negative_ratio", 3.0)
        ),
        gsiou_gamma=gamma,
        gsiou_kappa=kappa,
    )
