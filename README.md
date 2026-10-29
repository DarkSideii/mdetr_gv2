# MDETR-Gv2 — learned queries

Open-vocabulary horizontal-box detection with CSPDarknet/PAN, a CLIP text tower,
a multimodal deformable encoder, and a learned-query deformable RoPE decoder.
This branch is learned-query-only. The dynamic-query baseline remains on `main`.

## Architecture

- `model.num_queries` learned positional embeddings (default 100); zero initial content.
- 2D reference points derived from query positions and refined between decoder layers.
- Independent 4D box predictions and full-caption token grounding, including no-object.
- One-to-one Hungarian matching with token-span, L1 and GSIoU costs.
- Encoder grounding/coarse-box supervision and auxiliary decoder supervision.

There is no query-mode switch, proposal ranking, binary objectness head or
objectness loss. The encoder still supplies image-conditioned multimodal memory.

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
For the two-phase plan, also remove `training.phases.decoder_handoff` and any
`auxiliary_start`/`auxiliary_end` keys. Remove the old global
`scheduler.step_drop_last_epochs` to use the per-run 10% default, or explicitly
set it for the phase being launched. Other data and optimizer settings remain.

## Training

The main plan has **two phases**. The former joint stage is now Phase 2; there
is no decoder-only handoff. The former Phase 4 remains optional Phase 3.

| Phase | CLI name | Epochs | LR × 0.1 | Best checkpoint |
|---|---|---:|---|---|
| 1 — Encoder pretraining | `encoder_pretrain` | 200 | 181–200 | Lowest validation encoder loss |
| 2 — Joint training | `joint` | 100 | 91–100 | Highest validation AP |
| 3 — Optional localization | `localization` | 10 | 10 | Highest validation AP75 |

Use the same real train/holdout split throughout. Joint training loads
`encoder_pretrain/checkpoint_best.pt` directly and updates both encoder and
decoder from its first epoch. The encoder LR multiplier is 0.25, its auxiliary
training objective has multiplier 0.5, and the decoder LR multiplier is 1.0.
CLIP remains frozen by default.

Decoder token/L1/GSIoU coefficients are **1/5/2**; no-object is **0.1**.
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
  --set 'data.synthetic={}'

python -u train.py --config configs/gv2_dota_learned.yaml \
  --phase joint --output-dir outputs/gv2_dota_learned \
  --init-checkpoint outputs/gv2_dota_learned/encoder_pretrain/checkpoint_best.pt \
  --set 'data.synthetic={}'
```

Existing learned Phase 1 checkpoints remain compatible; no repeat pretraining is
required. Old decoder-handoff results are not deleted or loaded automatically.

Copy-Paste and oversampling remain optional and unchanged. Joint training can
attach approved training-only images via `--synthetic-root`,
`--synthetic-captions` and `--set data.synthetic.oversample_root=...`.
Validation remains real-only. Review visual distribution and blending before
choosing a synthetic mix; semantic placement is not changed by this update.
Use `--check-data-only` to validate loaders without constructing the model.
See [training details](docs/training.md) for supervision and checkpoints.

## Evaluation

```bash
python -u evaluate.py --config configs/gv2_dota_learned.yaml \
  --checkpoint outputs/gv2_dota_learned/joint/checkpoint_best.pt --split val
```

`val` is the fixed internal holdout. `test` is the original dataset `val/`,
reserved for final evaluation. Test loading checks checkpoint split provenance;
it does not recreate a training split. Scoring uses decoder phrase probabilities
without NMS. COCO AP keeps maxDets=100; custom Recall@100 is global, one-to-one
recall at IoU 0.5, not COCO AR.

`tools/diagnostic_testing.py` supports checkpoint snapshots, collection, cached
analysis, per-class AP, visualization, augmentation inspection and small training
probes. Diagnostic caches contain final decoder predictions only.

## Tests

```bash
python -m pytest -q tests/test_training_plan.py tests/test_model_smoke.py tests/test_learned_queries.py
python -m pytest -q
```

CPU tests use explicit substitutes for pretrained components and compiled
attention where needed. Real-data, COCO and CUDA/MMCV tests require their
respective environment; passing substitute tests does not establish GPU
correctness, convergence or an AP improvement.
