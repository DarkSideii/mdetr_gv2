# MDETR-Gv2 starter

This directory adds a new, isolated Gv2 implementation to the existing
`DarkSideii/mdetr_g` repository. The upstream MDETR-G code is left intact for
matched baseline experiments.

## Implemented design

- 704 x 704 HBB inputs.
- Separate DOTA-v1.5 and FAIR1M configurations; datasets are never mixed.
- CSPDarknet P3/P4/P5 backbone. P2 is rejected by configuration validation.
- CLIP text tower frozen by default; it can be explicitly unfrozen with its own learning rate.
- RepVL-PAN-inspired text-guided P3/P4/P5 fusion.
- Three-layer multimodal encoder with official MMCV multi-scale deformable
  self-attention and encoder soft-token supervision.
- Dynamic decoder queries selected from encoder candidates.
- Six decoder layers with official MMCV deformable cross-attention and an
  official-MMCV-based sparse-grid deformable query self-attention adapter.
- L1 plus GSIoU localization loss.
- Reference-point 2D RoPE with a DETR/MDETR 2D sine fallback.

The data preparation, chipping, overlay, caption-cleaning, and audit scripts are
not duplicated here.

## Installation

MMCV must match the installed PyTorch and CUDA build:

```bash
cd gv2
python -m pip install -U pip openmim
mim install "mmcv>=2.1,<3"
python -m pip install -e .
```

The code intentionally has no local deformable-attention fallback. If the MMCV
CUDA extension cannot load, installation must be corrected rather than silently
switching operators.

## Verify data paths

The supplied configurations already contain the current roots:

```text
/home/halox6000/Desktop/dotav15_chips_704
/home/halox6000/Desktop/FAIR1M_chips_704
```

Expected files:

```text
DOTA/train/images
DOTA/train/annotations
DOTA/train/dotav1.5_train_captions.csv
DOTA/val/images
DOTA/val/annotations
DOTA/val/dotav1.5_val_captions.csv

FAIR1M/train/images
FAIR1M/train/labels
FAIR1M/train/fair1m_train_captions.csv
FAIR1M/val/images
FAIR1M/val/labels
FAIR1M/val/fair1m_val_captions.csv
```

## Run tests

```bash
pytest
```

Tests that require the compiled MMCV operator or a downloaded CLIP checkpoint
skip automatically when those dependencies are unavailable.

## Train

FAIR1M:

```bash
python train.py --config configs/gv2_fair1m.yaml
```

DOTA-v1.5:

```bash
python train.py --config configs/gv2_dota.yaml
```

Override a setting without editing YAML:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --set training.batch_size=1 \
  --set training.accumulation_steps=32
```

## Evaluate

```bash
python evaluate.py \
  --config configs/gv2_fair1m.yaml \
  --checkpoint outputs/gv2_fair1m/checkpoint_best.pt
```

## Position modes

The architecture configuration defaults to:

```yaml
model:
  position:
    mode: reference_rope
```

Use the controlled fallback with:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --set model.position.mode=sine_2d
```

Read `docs/DEFORMABLE_POSITION_DECISION.md` before interpreting this ablation.

## Current scope

This is a serious starter implementation, not a claim that the redesign has
already converged. First run the unit tests, a one-batch forward/backward smoke
test, and a small data subset before launching the full 60-epoch schedule.

## Direct architecture arguments

The most common architecture ablations can be changed from the CLI without
editing YAML:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --encoder-layers 4 \
  --decoder-layers 5 \
  --encoder-points 6 \
  --decoder-self-points 4 \
  --decoder-cross-points 8 \
  --position-mode sine_2d
```

The same architecture flags are available in `evaluate.py`.

The generic `--set KEY=VALUE` interface remains available for every YAML key.

## Optional CLIP fine-tuning

CLIP remains frozen by default. To fine-tune the text tower:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --train-text-encoder \
  --lr-text-encoder 1e-6
```

The CLIP tower and the external CLIP projection use separate optimizer learning
rates:

```yaml
optimizer:
  lr_text_encoder: 1.0e-6
  lr_text_projection: 5.0e-5
```

Use `--freeze-text-encoder` to explicitly force the default frozen behavior.
