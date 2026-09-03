# MDETR-Gv2

MDETR-Gv2 is the follow-up to **MDETR-G (Modulated Detection Transformer–Geospatial)**. It keeps end-to-end open-vocabulary phrase grounding: the detector receives only an image and a natural-language caption, predicts which caption tokens describe each object, and localizes those objects with horizontal bounding boxes.

DOTA-v1.5 and FAIR1M are trained as separate model variants. Dataset ontologies are used by the data loader for annotation filtering and by the evaluator for fixed-category metrics; they are **not architectural inputs to the detector**.

## Data

The source imagery was chipped to **704 × 704** with **25% overlap** (528-pixel stride). Accepted source polygons were clipped to each chip and converted to chip-local HBB annotations:

```text
x1 y1 x2 y1 x2 y2 x1 y2 class difficulty
```

Class-labeled HBB overlays and the classes present in each chip were sent to **Gemma 4** to generate five captions per chip. Captions were cleaned to remove orientation-dependent wording before geometric augmentation. The final DOTA and FAIR1M labels were audited as HBB-only.

Expected data:

```text
DOTA_ROOT/train/images
DOTA_ROOT/train/annotations
DOTA_ROOT/train/dotav1.5_train_captions.csv
DOTA_ROOT/val/images
DOTA_ROOT/val/annotations
DOTA_ROOT/val/dotav1.5_val_captions.csv

FAIR1M_ROOT/train/images
FAIR1M_ROOT/train/labels
FAIR1M_ROOT/train/fair1m_train_captions.csv
FAIR1M_ROOT/val/images
FAIR1M_ROOT/val/labels
FAIR1M_ROOT/val/fair1m_val_captions.csv
```

## Architecture

```text
image
→ CSPDarknet P3/P4/P5
→ visual-only PAN neck
→ multimodal deformable encoder ↔ full CLIP token sequence
→ predicted token distribution
→ predicted phrase embedding injected back into each encoder layer
→ dense grounding + objectness + coarse HBBs
→ dynamic query selection
→ standard decoder query self-attention
→ deformable RoPE image cross-attention
→ decoder grounding refinement + iterative HBB refinement
```

### Visual path

CSPDarknet produces P3, P4, and P5 features. A visual-only top-down/bottom-up PAN neck exchanges spatial detail and semantic context across the three levels. P2 is not used. The neck receives no caption, class list, phrase guide, or ground-truth span.

### Text and encoder-side grounding

CLIP supplies the full caption token sequence. CLIP is frozen by default, while its detector projection remains trainable; optional CLIP fine-tuning uses a separate learning rate.

Every encoder layer performs multi-scale deformable visual self-attention, then predicts a soft distribution over all valid caption token positions plus no-object. The token distribution forms a differentiable phrase representation:

```text
predicted_phrase = Σ token_probability × caption_token_embedding
```

A gated residual injects that **predicted** phrase representation into the corresponding visual candidate. The next encoder layer therefore refines both the multimodal feature and its predicted phrase location. Ground-truth caption spans supervise these predictions only through the loss; they are never supplied to the model forward path.

The final dense encoder candidates predict:

```text
token/span grounding
objectness
coarse normalized cxcywh box
```

### Dynamic queries and decoder

Candidates are ranked using objectness multiplied by predicted grounding confidence. The selected encoder features and coarse boxes become image-dependent decoder queries; no fixed learned query table is used.

Each decoder layer uses:

1. standard multi-head self-attention between active object queries, using the current reference box as an additive query position;
2. deformable RoPE cross-attention to encoded P3–P5 image memory;
3. a fresh prediction over the full caption tokens and predicted-phrase fusion;
4. a feed-forward network;
5. iterative box refinement.

Inactive padded dynamic queries are masked. Decoder phrase grounding is recomputed rather than copied unchanged from the encoder.

### Deformable Q/K RoPE

In `reference_rope` mode, the custom attention path preserves the corrected design:

- Q is rotated at the query/reference coordinate;
- projected K is sampled at the actual deformable sampling coordinate;
- sampled K is rotated at that coordinate;
- attention weights use the RoPE Q·K score plus the learned deformable bias;
- MMCV performs the weighted deformable value aggregation.

The standard `sine_2d` fallback uses the official MMCV `MultiScaleDeformableAttention` module directly. There is no local replacement for the MMCV value-aggregation operator.

## Matching and losses

Dense encoder matching happens before dynamic top-k selection and uses grounding plus box geometry:

```text
1.0 × token/span cost
5.0 × L1 cost
2.0 × GSIoU cost
```

These are provisional DETR-family starting weights. They are configurable and are not assumed to be optimal for Gv2. Objectness is intentionally excluded from Hungarian matching.

After dense matching:

```text
matched candidates        → objectness target 1
unmatched valid candidates → objectness target 0
```

The base loss weights deliberately prioritize encoder grounding during its standalone phase:

```text
encoder final token/span       2.0
encoder intermediate spans     1.0 total across all earlier layers
encoder objectness             1.0
encoder coarse-box L1          2.5
encoder coarse-box GSIoU       1.0
decoder token/span             1.0
decoder L1                     5.0
decoder GSIoU                  2.0
```

The encoder still receives coarse-box losses because its boxes initialize the dynamic decoder queries, but those localization weights are reduced so phrase-location learning remains the Phase 1 priority. L1 uses normalized `cxcywh`; GSIoU uses absolute 704-pixel box dimensions.

## Configuration

Dataset paths, model depth, deformable sample points, position mode, dynamic-query settings, losses, learning rates, and training options are controlled by:

```text
configs/gv2_dota.yaml
configs/gv2_fair1m.yaml
```

Common overrides:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --phase joint \
  --encoder-layers 3 \
  --decoder-layers 6 \
  --encoder-points 4 \
  --decoder-cross-points 4 \
  --position-mode reference_rope
```

Decoder query self-attention is standard MHA, so `decoder.self_num_points` and `--decoder-self-points` no longer exist.

Any YAML key can also be overridden:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --phase joint \
  --set training.batch_size=1 \
  --set training.accumulation_steps=32
```

Optional CLIP fine-tuning:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --phase joint \
  --train-text-encoder \
  --lr-text-encoder 1e-6
```

## Installation

```bash
python -m pip install -U pip openmim
mim install "mmcv>=2.1,<3"
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Verify MMCV:

```bash
python - <<'PY'
from mmcv.ops import MultiScaleDeformableAttention
print("MMCV MultiScaleDeformableAttention is available.")
PY
```

## Train and evaluate

Each phase is run separately and uses its own epoch count, optimizer/scheduler
run, checkpoints, and `metrics.csv`. Later phases automatically initialize from
the previous phase's best checkpoint.

```bash
python train.py --config configs/gv2_fair1m.yaml --phase encoder_pretrain
python train.py --config configs/gv2_fair1m.yaml --phase decoder_handoff
python train.py --config configs/gv2_fair1m.yaml --phase joint
python train.py --config configs/gv2_fair1m.yaml --phase localization
```

Use `--init-checkpoint` to override the automatic handoff, or `--resume` to
continue an interrupted run within the same phase. Outputs are separated as:

```text
outputs/gv2_fair1m/encoder_pretrain/
outputs/gv2_fair1m/decoder_handoff/
outputs/gv2_fair1m/joint/
outputs/gv2_fair1m/localization/
```

Standalone evaluation remains:

```bash
python evaluate.py \
  --config configs/gv2_fair1m.yaml \
  --checkpoint outputs/gv2_fair1m/joint/checkpoint_best.pt
```

The detector forward path requires only images and captions. Dataset-specific
category conversion remains outside the detector in evaluation/postprocessing.

## Phase metrics

Each phase prints the training loss, validation loss, and only the metrics most
useful for that phase.

**Phase 1 — encoder pretraining** reports:

- `encoder_span_mass`: probability placed on the correct caption span;
- `encoder_coarse_iou`: mean IoU of the encoder's initial boxes;
- `seed_grounded_recall@300`: fraction of GT objects recovered in the top 300
  encoder seeds with both correct grounding and IoU at the configured threshold.

`Coarse` means the encoder's approximate box before decoder refinement. It is
the reference box used to initialize a dynamic decoder query.

**Phase 2 — decoder handoff** reports:

- `decoder_box_iou`: final mean box IoU after decoder refinement;
- `decoder_box_iou_gain`: final IoU minus encoder-seed IoU;
- `decoder_span_mass_gain`: final correct-span probability minus seed span
  probability;
- `decoder_grounded_recall`: final recall requiring both correct grounding and
  sufficient box overlap.

**Phase 3 — joint training** retains encoder/decoder safeguards and reports COCO
HBB `AP`, `AP50`, `AP75`, `APS`, `APM`, and `APL` every epoch.

**Phase 4 — localization fine-tuning** emphasizes final localization and COCO
HBB metrics while retaining minimal grounding safeguards.

The best checkpoint uses grounded seed Recall@300 in Phase 1, final grounded
decoder recall in Phase 2, COCO AP in Phase 3, and COCO AP75 in Phase 4.

## Tests

```bash
pytest -q
```

Before a full run, verify a real CUDA forward/backward pass through the MMCV operator on a small data subset.
