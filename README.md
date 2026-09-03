# MDETR-Gv2

MDETR-Gv2 is the follow-up to **MDETR-G (Modulated Detection Transformer–Geospatial)**, a phrase-grounding detector developed for remote-sensing imagery and presented at IEEE IGARSS 2026. MDETR-G takes an aerial image and a natural-language caption and localizes the objects described by phrases in that caption.

Gv2 keeps the same end-to-end phrase-grounded horizontal bounding-box objective, but redesigns the visual backbone, image-text fusion, encoder supervision, positional encoding, and decoder query construction. The goals are better localization, lower memory use, and faster inference than MDETR-G while preserving direct phrase-to-object grounding.

## Datasets and preprocessing

DOTA-v1.5 and FAIR1M are trained as **separate model variants**. Their samples and class ontologies are never mixed.

### Selected classes

**DOTA-v1.5**

```text
plane, ship, small-vehicle, large-vehicle, storage-tank, helicopter
```

**FAIR1M**

```text
dry-cargo-ship, liquid-cargo-ship, motorboat, small-car, van,
dump-truck, cargo-truck, other-vehicle, bus
```

### Chips, labels, and captions

The source images were divided into **704 × 704 chips** with **25% overlap**, giving a 528-pixel stride. Source polygons were clipped to each chip and converted to validated chip-local **horizontal bounding boxes (HBBs)**:

```text
x1 y1 x2 y1 x2 y2 x1 y2 class difficulty
```
The final DOTA and FAIR1M annotations were audited to confirm that all retained boxes are HBBs.

For caption generation, an overlay was created for every chip by drawing the HBBs and class names on the image. The overlay and the object classes present in the chip were sent to **Gemma 4**, which generated five semantically related captions per image.

Annotation labels are normalized in the data loader before class lookup and CLIP span construction. DOTA and FAIR1M retain separate class-to-ID tables.

Expected dataset layout:

```text
DOTA_ROOT/
├── train/
│   ├── images/
│   ├── annotations/
│   └── dotav1.5_train_captions.csv
└── val/
    ├── images/
    ├── annotations/
    └── dotav1.5_val_captions.csv

FAIR1M_ROOT/
├── train/
│   ├── images/
│   ├── labels/
│   └── fair1m_train_captions.csv
└── val/
    ├── images/
    ├── labels/
    └── fair1m_val_captions.csv
```

The supplied YAML files currently point to:

```text
/home/halox6000/Desktop/dotav15_chips_704
/home/halox6000/Desktop/FAIR1M_chips_704
```

## Architecture

The model processes an image chip and one caption:

1. **CSPDarknet backbone** extracts P3, P4, and P5 visual features at strides 8, 16, and 32.
2. A **CLIP text encoder** produces token-level caption features. CLIP is frozen by default, with a trainable projection into the detector dimension; optional CLIP fine-tuning is supported with a separate learning rate.
3. A **RepVL-PAN-inspired fusion path** performs top-down and bottom-up feature exchange while injecting caption information into the P3–P5 visual pyramid.
4. The default **three-layer encoder** uses official MMCV multi-scale deformable self-attention. It predicts phrase-token scores, objectness, and coarse HBB candidate seeds, so phrase alignment is learned before decoding.
5. High-scoring encoder candidates become **dynamic decoder queries**. There is no fixed learned query set in the encoder.
6. The default **six-layer decoder** uses official MMCV deformable query self-attention and deformable cross-attention over the fused encoder memory. Each layer iteratively refines normalized `cxcywh` boxes.
7. The final output is a set of caption-grounded HBB predictions.


### Deformable attention and position encoding

All deformable-attention paths use:

```python
mmcv.ops.MultiScaleDeformableAttention
```

The repository does not include a local replacement kernel. MMCV therefore must be installed for the active PyTorch and CUDA versions.

The default positional mode is **reference-point 2D RoPE**, which conditions deformable queries using their normalized spatial reference coordinates. The official MMCV operator still performs the deformable sampling and aggregation. A standard DETR/MDETR **2D sine-cosine** mode is retained as a controlled fallback and ablation.

```yaml
model:
  position:
    mode: reference_rope   # or sine_2d
```

## Matching and losses

Predictions are assigned to targets with Hungarian matching using:

```text
1.0 × phrase-token cost
5.0 × L1 box cost
2.0 × GSIoU cost
```

The default `1.0 / 5.0 / 2.0` matcher weights are provisional starting values adapted from the DETR-family balance between classification, L1, and IoU costs. MDETR-Gv2 replaces classification cost with phrase-token cost and GIoU with GSIoU. These values are configurable in YAML. Matcher weights control prediction-to-target assignment and are separate from the final training-loss weights.

Training uses:

- encoder soft-token cross-entropy for phrase alignment;
- encoder objectness loss using focal loss or weighted BCE;
- encoder coarse-box L1 and GSIoU losses;
- decoder auxiliary L1 and GSIoU losses at each refinement layer.

L1 regression uses normalized `cxcywh`; the scale term in GSIoU uses absolute chip-pixel box dimensions.

## Configuration

Training and evaluation are controlled by dataset-specific YAML files:

```text
configs/gv2_dota.yaml
configs/gv2_fair1m.yaml
```

The YAML files define:

- dataset roots, annotation folders, caption CSVs, and classes;
- encoder/decoder depth and deformable sample points;
- positional encoding and dynamic-query settings;
- loss and Hungarian-matching weights;
- optimizer parameter groups and learning rates;
- scheduler, epochs, precision, batch size, accumulation, and output paths.

Any YAML value can be changed from the command line:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --set training.batch_size=1 \
  --set training.accumulation_steps=32
```

Common architecture controls also have direct arguments:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --encoder-layers 3 \
  --decoder-layers 6 \
  --encoder-points 4 \
  --decoder-self-points 4 \
  --decoder-cross-points 4 \
  --position-mode reference_rope
```

CLIP remains frozen unless explicitly enabled:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --train-text-encoder \
  --lr-text-encoder 1e-6
```

## Installation

Install a PyTorch build compatible with the machine's CUDA version, then install the compiled MMCV package and project dependencies:

```bash
cd mdetr_gv2

python -m pip install -U pip openmim
mim install "mmcv>=2.1,<3"

python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Verify the official deformable operator:

```bash
python - <<'PY'
from mmcv.ops import MultiScaleDeformableAttention
print("MMCV MultiScaleDeformableAttention is available.")
PY
```

## Required files

Training requires:

- the repository source and selected YAML configuration;
- the corresponding train and validation image directories;
- matching HBB annotation files;
- the caption CSVs;
- an available CLIP checkpoint;
- a working PyTorch/CUDA/MMCV environment.

Evaluation requires the same configuration and validation data plus a trained checkpoint.

## Tests

```bash
pytest -q
```

Tests that require unavailable external weights or compiled CUDA operators may be skipped, but the real training environment should pass an MMCV forward/backward smoke test before a full run.

## Training

FAIR1M:

```bash
python train.py --config configs/gv2_fair1m.yaml
```

DOTA-v1.5:

```bash
python train.py --config configs/gv2_dota.yaml
```

The two commands train independent model variants.

### Training phases

Training uses three phases and is run independently for DOTA-v1.5 and FAIR1M:

1. **Encoder alignment warmup:** stabilize text-guided fusion, encoder phrase alignment, objectness, and coarse HBB seeds while gradually increasing the decoder auxiliary-loss weight.
2. **Joint training:** train the fusion path, encoder, dynamic-query selection, and decoder together. Cleaned captions permit flips and 90-degree rotations without invalidating the text.
3. **Localization fine-tuning:** continue training at the low end of the cosine learning-rate schedule to improve final localization. The GSIoU weight may be increased only after a stable baseline is available.

CLIP follows the freeze setting in the YAML configuration and remains frozen by default.

## Evaluation

```bash
python evaluate.py \
  --config configs/gv2_fair1m.yaml \
  --checkpoint outputs/gv2_fair1m/checkpoint_best.pt
```

Evaluation reports COCO-style HBB metrics, including AP, AP50, AP75, AP for small/medium/large objects, and per-class AP. Encoder seed recall can also be monitored to determine whether dynamic-query selection is limiting decoder performance.

