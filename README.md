# MDETR-Gv2 — learned queries

Phrase-scored horizontal-box detection with CSPDarknet, a visual deformable
encoder, caption-phrase-guided PAN, and a learned-query deformable RoPE decoder.
This branch is learned-query-only. The dynamic-query baseline remains on `main`.

## Architecture

- `model.num_queries` learned positional embeddings (default 100); zero initial content.
- Learned 2D initial references, then 4D box-relative attention with per-layer box and text-similarity heads.
- A BIO token classifier extracts object phrases from contextual CLIP caption embeddings.
- Configurable confidence and count limits retain candidate spans beyond greedy BIO decoding.
- Only tokens inside selected spans are mean-pooled into a variable-length phrase set.
- The visual encoder refines P3/P4/P5 through deformable attention and FFNs.
- `pan_neck.py` fuses the phrase set inside its top-down and bottom-up CSP blocks
  with YOLO-World-inspired max-sigmoid guidance. An empty phrase set leaves the gate neutral.
- Ground-truth regions supervise PAN region-text alignment; no encoder box regression.
- Decoder attention reads only the fused spatial pyramid; prediction heads compare object embeddings with candidate phrase embeddings.
- Decoder Hungarian matching uses phrase similarity, L1 and GSIoU, including auxiliary layers.

There is no proposal selection or decoder text cross-attention. Each query emits
one box with its best candidate phrase and similarity score. CLIP contextualizes
the caption, but PAN and decoder heads receive only pooled selected spans, not
an all-token mixture. An empty candidate set emits no scored detections.

## Configuration

Copy `configs/generic_dota.yaml` to `configs/gv2_dota_learned.yaml` (or use the
FAIR1M template) and set the dataset/caption paths. Local `gv2_*.yaml` files are
Git-ignored. Install `pyproject.toml` dependencies with PyTorch and MMCV built
for the target CUDA version.

```yaml
model:
  num_queries: 100
  text:
    max_candidate_spans: 8
    min_span_confidence: 0.25
```

Both entrypoints accept `--num-queries 200` or `--set model.num_queries=200`.
Keep this positive integer consistent for training, resume and evaluation.
Ground-truth class lists are not model inputs.

`max_candidate_spans` limits phrases per caption, not object instances; multiple
queries may match the same phrase. `min_span_confidence` filters candidate BIO
span scores. Both are configurable through the existing `--set` argument.
Decoder phrase weights use `loss.matcher.phrase` and
`loss.weights.decoder_phrase`. Focal parameters use `loss.focal.alpha` and
`loss.focal.gamma`. Encoder weights remain `encoder_span` and `pan_region_text`.

## Training

Phase 1 trains caption-span prediction with BIO cross-entropy and trains the
backbone, visual encoder, PAN and text projection with region-text contrastive
loss. Regions are pooled from fused PAN features using annotated boxes and
compared with annotated phrase embeddings. These boxes are loss targets only;
they are not predictions or decoder proposals.

Phase 1 training uses annotated phrases as PAN prompts while the span predictor
learns. Validation always uses predicted candidate spans. Phase 2 uses predicted
candidates for both training and validation, retaining the span and region-text losses.
No annotated spans are accepted as model inputs during validation or joint training.
Matched objects whose annotated span is absent from the candidates receive box
supervision but no phrase loss. Unmatched queries are negative for every valid
candidate. No-candidate batches still receive box supervision.

The template defaults below remain configurable per run:

| Phase | CLI name | Epochs | LR × 0.1 | Best checkpoint |
|---|---|---:|---|---|
| 1 — Span and PAN pretraining | `encoder_pretrain` | 200 | 181–200 | Lowest combined validation loss |
| 2 — Joint training | `joint` | 100 | 91–100 | Highest class-agnostic validation AP |

Use the original train/holdout split throughout. Joint training can initialize
from `encoder_pretrain/checkpoint_best.pt`; encoder weights must match the
current architecture, and the decoder starts fresh. Span and region-text losses remain
active during joint training (scale 0.5), alongside decoder supervision. The encoder LR multiplier
is 0.25 and the decoder LR multiplier is 1.0.
CLIP remains frozen by default.

Decoder phrase/L1/GSIoU coefficients are **1/5/2**; sigmoid focal loss uses
alpha **0.25** and gamma **2.0** by default.
Every intermediate decoder output receives the same 1/5/2 supervision at fixed
auxiliary weight **1.0**, without a ramp or division by decoder depth. GSIoU remains
Gv2's, not an exact copy of original MDETR's box loss.

Templates use FP32, a step scheduler and no warmup. An omitted
`scheduler.step_drop_last_epochs` defaults to `max(1, epochs // 10)` for the
selected phase. Each phase gets a fresh optimizer/scheduler; `--resume` restores
an interrupted run instead.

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
annotated object as one foreground category and ranks each box by its highest
valid phrase score, ignoring phrase identity for AP. No NMS is applied.
COCO AP keeps its standard maxDets=100;
custom Recall@Q uses the actual decoder query count and class-agnostic, one-to-one
matching at the configured IoU threshold (default 0.5), not COCO AR.
Encoder metrics are exact-span precision, recall and F1; `span_exact_accuracy`
requires the complete predicted phrase set to match a caption's annotated set.
These metrics use greedy BIO predictions. `candidate_span_recall` measures the
fraction of unique annotated spans retained in the candidate set.
`pan_region_text_accuracy` measures top-1 phrase retrieval from pooled annotated
regions against the batch phrase set; it is not box IoU or a pointing metric.
Decoder IoU and box recall still measure localization. `decoder_phrase_accuracy`
measures correct top-1 phrase selection among matched objects whose annotated
span is available; missing candidates affect candidate recall, not this denominator.
It is omitted when no matched object has an available phrase. Joint checkpoints are
selected by `class_agnostic_AP`.

`tools/diagnostic_testing.py` supports checkpoint snapshots, collection, cached
analysis, class-agnostic evaluation, visualization, augmentation inspection and small training
probes. Diagnostic caches contain final decoder predictions only.

