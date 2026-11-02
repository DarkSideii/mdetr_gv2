# MDETR-Gv2 — learned queries

Class-agnostic horizontal-box detection with CSPDarknet/PAN, a CLIP text tower,
a multimodal deformable encoder, and a learned-query deformable RoPE decoder.
This branch is learned-query-only. The dynamic-query baseline remains on `main`.

## Architecture

- `model.num_queries` learned positional embeddings (default 100); zero initial content.
- 2D reference points refined by each decoder layer's predicted box center.
- Encoder deformable attention and FFNs predict spatial caption-token guides before PAN fusion.
- `pan_neck.py` fuses those soft guides inside the top-down and bottom-up CSP blocks.
- Pre-PAN and post-PAN token supervision use annotated regions; no encoder box regression.
- The decoder reads only the fused spatial pyramid and predicts boxes and binary objectness.
- Decoder Hungarian matching uses objectness, L1 and GSIoU, including auxiliary layers.

There is no proposal selection, decoder text path, or box-to-phrase lookup.
Detections contain boxes and objectness scores; caption-token supervision stays
in the encoder/PAN.

## Configuration

Copy `configs/generic_dota.yaml` to `configs/gv2_dota_learned.yaml` (or use the
FAIR1M template) and set the dataset/caption paths. Local `gv2_*.yaml` files are
Git-ignored. Install `pyproject.toml` dependencies with PyTorch and MMCV built
for the target CUDA version.

```yaml
model:
  num_queries: 100
```

Both entrypoints accept `--num-queries 200` or `--set model.num_queries=200`.
Keep this positive integer consistent for training, resume and evaluation.
Ground-truth class lists are not model inputs.

Remove obsolete `model.query_mode`, `model.dynamic_queries`,
`loss.weights.encoder_objectness`, and `training.metrics.seed_topk` settings.
Also remove `training.phases.decoder_handoff`, encoder L1/GSIoU weights and any
`auxiliary_start`/`auxiliary_end` keys. Remove the old global
`scheduler.step_drop_last_epochs` to use the per-run 10% default, or explicitly
set it for the phase being launched. Other data and optimizer settings remain.
Replace `loss.matcher.token` with `loss.matcher.objectness` and
`loss.weights.decoder_token` with `loss.weights.decoder_objectness` (both 1.0).
Remove `training.phases.localization.decoder_token_scale` if present.
Checkpoints from the previous architecture cannot initialize or resume this design.

## Training

Phase 1 trains the backbone, encoder, PAN and text projection through spatial
caption-token supervision. The main token weight averages pre-PAN and post-PAN
losses; intermediate encoder token losses retain their existing weight.
Phase 2 trains the encoder and learned-query decoder jointly; localization
remains an optional third phase.

| Phase | CLI name | Epochs | LR × 0.1 | Best checkpoint |
|---|---|---:|---|---|
| 1 — Encoder token pretraining | `encoder_pretrain` | 200 | 181–200 | Lowest validation token loss |
| 2 — Joint training | `joint` | 100 | 91–100 | Highest class-agnostic validation AP |
| 3 — Optional localization | `localization` | 10 | 10 | Highest class-agnostic validation AP75 |

Use the original train/holdout split throughout. Joint training can initialize
from `encoder_pretrain/checkpoint_best.pt`; encoder weights must match the
current architecture, and the decoder starts fresh. Encoder token losses remain
active during joint training (scale 0.5), alongside decoder supervision. The encoder LR multiplier
is 0.25 and the decoder LR multiplier is 1.0.
CLIP remains frozen by default.

Decoder objectness/L1/GSIoU coefficients are **1/5/2**; no-object is **0.1**.
Every intermediate decoder output receives the same 1/5/2 supervision at fixed
auxiliary weight **1.0**, without a ramp or division by decoder depth. Token-loss
normalization and GSIoU remain Gv2's, not exact copies of original MDETR's loss.

Templates use FP32, a step scheduler and no warmup. An omitted
`scheduler.step_drop_last_epochs` defaults to `max(1, epochs // 10)` for the
selected phase. Each phase gets a fresh optimizer/scheduler; `--resume` restores
an interrupted run instead. Optional localization runs only when selected.

```bash
python -u train.py --config configs/gv2_dota_learned.yaml \
  --phase encoder_pretrain --output-dir outputs/gv2_dota_learned \
  --set data.holdout.manifest_path=outputs/train_val_split.json \
  --set 'data.synthetic={}' --set scheduler.step_drop_last_epochs=20

python -u train.py --config configs/gv2_dota_learned.yaml \
  --phase joint --output-dir outputs/gv2_dota_learned \
  --init-checkpoint outputs/gv2_dota_learned/encoder_pretrain/checkpoint_best.pt \
  --set data.holdout.manifest_path=outputs/train_val_split.json \
  --set scheduler.step_drop_last_epochs=10
```

Copy-Paste and oversampling remain optional. Joint training can
attach approved training-only images via `--synthetic-root`,
`--synthetic-captions` and `--set data.synthetic.oversample_root=...`.
Validation remains real-only. Review visual distribution and blending before
choosing a synthetic mix; semantic placement is not changed by this update.
Use `--check-data-only` to validate loaders without constructing the model.

## Evaluation

```bash
python -u evaluate.py --config configs/gv2_dota_learned.yaml \
  --checkpoint outputs/gv2_dota_learned/joint/checkpoint_best.pt --split val
```

`val` is the fixed internal holdout. `test` is the original dataset `val/`,
reserved for final evaluation. Test loading checks checkpoint split provenance;
it does not recreate a training split. Class-agnostic evaluation treats every
annotated object as one foreground category and ranks boxes by objectness,
without phrase assignment or NMS. COCO AP keeps its standard maxDets=100;
custom Recall@Q uses the actual decoder query count and class-agnostic, one-to-one
matching at the configured IoU threshold (default 0.5), not COCO AR.
Encoder spatial metrics, `pan_span_mass`, and `pan_spatial_pointing` remain;
decoder IoU and box recall measure localization. Joint checkpoints are selected
by `class_agnostic_AP`; class-aware AP checkpoints cannot resume with this metric.

`tools/diagnostic_testing.py` supports checkpoint snapshots, collection, cached
analysis, class-agnostic evaluation, visualization, augmentation inspection and small training
probes. Diagnostic caches contain final decoder predictions only.

