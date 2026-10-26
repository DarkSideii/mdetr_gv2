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

Copy `configs/generic_dota.yaml` or `configs/generic_fair1m.yaml` to a local YAML
and set the dataset/caption paths. Local `gv2_*.yaml` files remain Git-ignored.
The training environment needs PyTorch and MMCV built for its CUDA version;
install the project dependencies from `pyproject.toml` in that environment.

```yaml
model:
  num_queries: 100
```

Both entrypoints accept `--num-queries 200` or `--set model.num_queries=200`.
The count must be a positive integer. Keep it consistent for training, resume
and evaluation. Ground-truth class lists are not model inputs.

Remove these obsolete settings from older local YAMLs:
`model.query_mode`, `model.dynamic_queries`, `loss.weights.encoder_objectness`,
and `training.metrics.seed_topk`. Validation rejects them rather than silently
running a different model. Other data, optimizer and loss settings are retained.

## Training

Use a separate output root and the same real train/holdout split throughout.
Each phase has a fresh optimizer/scheduler and loads the previous phase's best
checkpoint unless `--init-checkpoint` is specified. `--resume` restores an
interrupted phase instead.

| Phase | Epochs | LR × 0.1 | Best checkpoint |
|---|---:|---|---|
| `encoder_pretrain` | 200 | 181–200 | Lowest validation encoder loss |
| `decoder_handoff` | 30 | 28–30 | Highest validation AP |
| `joint` | 100 | 91–100 | Highest validation AP |

Templates use FP32 and a single step drop with no warmup. The global
`step_drop_last_epochs` setting must be 20, 3 and 10 for the respective phases.
For example:

```bash
python -u train.py --config configs/gv2_dota.yaml \
  --phase encoder_pretrain --output-dir outputs/learned_dota \
  --set 'data.synthetic={}' --set scheduler.step_drop_last_epochs=20

python -u train.py --config configs/gv2_dota.yaml \
  --phase decoder_handoff --output-dir outputs/learned_dota \
  --set 'data.synthetic={}' --set scheduler.step_drop_last_epochs=3
```

Joint training can attach approved training-only synthetic images via
`--synthetic-root`, `--synthetic-captions` and
`--set data.synthetic.oversample_root=...`. Validation remains real-only.
Use `--check-data-only` to validate loaders without constructing the model.
See [training details](docs/training.md) for metrics and checkpoints.

## Evaluation

```bash
python -u evaluate.py --config configs/gv2_dota.yaml \
  --checkpoint outputs/learned_dota/joint/checkpoint_best.pt --split val
```

`val` is the fixed internal holdout. `test` is the original dataset `val/`,
reserved for final evaluation. Test loading checks the checkpoint's saved
split provenance; it does not recreate a training split. Scoring uses decoder
phrase probabilities without NMS. COCO AP keeps its standard maxDets=100;
custom Recall@100 is global, one-to-one recall at IoU 0.5, not COCO AR.

`tools/diagnostic_testing.py` supports checkpoint snapshots, collection, cached
analysis, per-class AP, visualization, augmentation inspection and small training
probes. Diagnostic caches contain final decoder predictions only.

## Tests

```bash
python -m pytest -q
```

CPU tests use explicit substitutes for pretrained components and compiled
attention where needed. Real-data, COCO and CUDA/MMCV tests require their
respective environment; passing substitute tests does not establish GPU
correctness, convergence or an AP improvement.
