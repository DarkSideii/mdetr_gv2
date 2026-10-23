# Dynamic versus 100 learned queries (Option A)

This is an optional query-initialization experiment, not a replacement of
MDETR-Gv2 with a closed-vocabulary DETR. The only architecture switch is:

```yaml
model:
  query_mode: dynamic  # default; or learned
```

The same override is accepted by the existing CLI:

```bash
--set model.query_mode=learned
```

## What changes and what does not

| Component | `dynamic` | `learned` |
|---|---|---|
| Decoder content | Selected encoder features | Exactly 100 learned content vectors |
| Initial reference boxes | Selected encoder predictions | Exactly 100 learned normalized cxcywh boxes |
| Active queries | Existing score-dependent count and masks | All 100 active |
| Encoder proposal ranking | Used for decoder initialization | Not used for decoder initialization |
| Decoder | Existing deformable decoder | The same deformable decoder |
| Grounding | Full caption-token distribution plus no-object | The same full-caption prediction |
| Hungarian matching | Token-span cost + L1 + GSIoU | The same matcher |
| Losses | Existing encoder/decoder token, no-object, auxiliary and box losses | Identical loss implementation |
| Final scoring | Decoder phrase/token probability, without encoder objectness | Identical scoring |

No fixed-class classifier, standard-attention replacement decoder, GIoU
substitution, separate matching mode, NMS addition, or GRPO is introduced.
The backbone, PAN, CLIP, multimodal encoder, decoder attention, predicted-phrase
fusion and iterative box-refinement implementations remain unchanged.

The fixed query count is 100; there is no extra learned-query-count setting.
Existing `model.dynamic_queries` settings apply only to the dynamic selector.
The parameterless selector may still be constructed in learned mode, but its
forward path is bypassed completely.

## Learned initialization

`src/models/queries/learned_queries.py` provides two embedding tables:

* 100 x d_model query-content vectors;
* 100 x 4 unconstrained reference logits, transformed by sigmoid into cxcywh.

At initialization, reference centers are sampled uniformly between 0.05 and
0.95; width and height are 0.1 in normalized coordinates. These are starting
values, not fixed anchors. Both tables are trainable. They add 26,000 parameters
when d_model=256. The references are not detached before decoder layer 1;
the existing between-layer reference-detachment policy is retained.

The same initial content/boxes are expanded across images. The decoder then
produces image- and caption-dependent features, boxes and grounding by attending
to the multimodal encoder memory and caption tokens. A learned slot is not tied
to a named class.

The initializer is registered as `decoder.learned_queries`, so the existing
phase trainability and optimizer grouping correctly treat it as decoder-side.
It is constructed after the shared modules, with CPU RNG state restored, to
avoid changing shared model initialization or the subsequent random stream.

This is Option A: learned queries with MDETR-Gv2's deformable decoder, not a
claim to reproduce original DETR's entire query/decoder implementation.

## Three-phase training and checkpoint selection

| Phase | Updates | Selection metric |
|---|---|---|
| Phase 1: encoder pretraining | Existing encoder-side grounding, objectness and coarse boxes; decoder and learned queries frozen/off | Existing grounded seed Recall@500 |
| Phase 2: decoder handoff | Encoder-side modules frozen; decoder and learned initializer train | Validation COCO AP |
| Phase 3: joint training | Encoder-side modules and decoder train together; CLIP freeze setting unchanged | Validation COCO AP |

The Phase 1 criterion has **not** been changed to token loss or total loss.
Token-span learning remains its central training objective, with its existing
spatial and objectness supervision and metrics. Encoder proposal diagnostics
remain available even though learned decoder initialization does not select
those proposals.

The Phase 2 AP update already present on the base branch is retained. Dynamic
mode keeps its existing printed metrics plus AP. Learned mode reports final
`decoder_box_iou`, `decoder_span_mass`, `decoder_grounded_recall`, and AP;
seed-relative IoU/span gains are unavailable and are not fabricated.

Real-only Phase 1/2 and real-plus-approved-synthetic Phase 3 remain the plan.
Validation remains the original real-only holdout. Reuse the same saved split
and verified synthetic parents; do not create a new split for this comparison.

## Scheduler recipe

Scheduler code and generic template defaults are deliberately not changed by
this architecture experiment. Keep the agreed schedule explicit in the local
configuration/launch arguments for **both** modes:

| Phase | Total epochs | Normal LR | 0.1 x LR | `scheduler.step_drop_last_epochs` |
|---|---|---|---|---|
| Encoder pretraining | 200 | 1-180 | 181-200 | 20 |
| Decoder handoff | 30 | 1-27 | 28-30 | 3 |
| Joint | 100 | 1-90 | 91-100 | 10 |

Use `scheduler.type=step`, `scheduler.warmup_fraction=0.0`,
`scheduler.step_gamma=0.1`, and FP32. The scheduler's final-epoch setting is
global, so override it for each phase; it is not the absolute epoch number.
The generic template may still specify cosine/BF16/38 joint epochs. Use your
reviewed local YAML and the explicit overrides below rather than relying on
those template defaults.

## Safe Phase 1 checkpoint handoff

A Phase 1 checkpoint can initialize either mode in Phase 2 through the existing
`--init-checkpoint` argument. When the modes differ, the loader permits only the
two learned initializer tensors to be absent/present. All common model weights,
including the untrained Phase 1 decoder, load strictly. Newly added learned
initializer tensors keep their fresh values. This isolates query initialization
while starting both branches from the exact same encoder and common decoder.

This exception applies only to `encoder_pretrain` -> `decoder_handoff`
initialization. Trained Phase 2/3 checkpoints cannot be silently converted.
Resume and evaluation require the same query mode. Old checkpoints with no
`model.query_mode` are treated as dynamic. Missing/unexpected unrelated model
weights are errors, not silently ignored.

Do not resume an old Phase 2 run whose saved `best_value` was grounded recall;
its value cannot be compared with AP. Start a fresh Phase 2 experiment from the
chosen Phase 1 checkpoint instead. Existing dynamic checkpoints remain loadable
for evaluation with the matching mode.

## Example: reuse the completed Phase 1 encoder

Use a separate checkout/worktree so an ongoing dynamic training process is not
changed. Copy your ignored machine-specific YAML into that checkout if needed.
The following assumes the new checkout is `/home/halox6000/mdetr_gv2_learned`
and the completed dynamic Phase 1 lives at the path shown. These commands start
a fresh learned Phase 2, not a resume of a dynamic Phase 2.

```bash
cd /home/halox6000/mdetr_gv2_learned
source /home/halox6000/mdetrgv2-env/bin/activate

cp /home/halox6000/mdetr_gv2/configs/gv2_dota.yaml configs/gv2_dota.yaml
mkdir -p outputs/learned_queries
cp /home/halox6000/mdetr_gv2/outputs/train_val_split.json \
   outputs/learned_queries/train_val_split.json

python -u train.py \
  --config configs/gv2_dota.yaml \
  --phase decoder_handoff \
  --output-dir outputs/learned_queries \
  --init-checkpoint /home/halox6000/mdetr_gv2/outputs/encoder_pretrain/checkpoint_best.pt \
  --set model.query_mode=learned \
  --set 'data.synthetic={}' \
  --set training.precision=fp32 \
  --set training.phases.decoder_handoff.epochs=30 \
  --set scheduler.type=step \
  --set scheduler.warmup_fraction=0.0 \
  --set scheduler.step_gamma=0.1 \
  --set scheduler.step_drop_last_epochs=3
```

Use a fresh output root; never overwrite an already trained learned run. To
restart from Phase 1 instead, use `--phase encoder_pretrain`, omit
`--init-checkpoint`, set 200 epochs and a final-epoch count of 20. Learned
query parameters stay frozen until Phase 2. Phase 2 then initializes from that
output root's `encoder_pretrain/checkpoint_best.pt` normally.

Phase 3 starts from the learned Phase 2 checkpoint in the same output root.
Use 100 joint epochs and `scheduler.step_drop_last_epochs=10`, retaining the
same approved synthetic paths and real holdout as the dynamic comparison.

To evaluate learned checkpoints with the standard evaluator, pass
`--set model.query_mode=learned` and the matching output root/split. Training
checkpoint configuration records the chosen mode. The diagnostic collector
already constructs the model from that saved configuration.

## Diagnostics and compatibility

`evaluate.py` continues using the existing caption-phrase evaluator. The
`collect`, `analyze`, and `visualize` diagnostic commands work in both modes.
For learned mode:

* Dense encoder stages are diagnostics, not selected decoder seeds.
* `selected_seeds` and seed-relative gains are absent.
* Decoder seed objectness is absent; open-vocabulary postprocessing returns
  `objectness: None`. Final scores still come from decoder grounding.
* Legacy objectness-product and objectness-only scoring variants are skipped,
  with their names recorded in `summary.json` as unavailable.
* With only 100 decoder outputs, Recall@300 and Recall@500 cannot reveal
  additional predictions beyond Recall@100. They may remain in report schemas
  for compatibility, but are not extra query budgets for the learned model.

Existing dynamic output keys, values, state-dict names, and losses are retained.
No placeholder encoder indices or scores are synthesized for learned queries.

## Tests and comparison limits

Run:

```bash
python -m pytest -q tests/test_query_modes.py
python -m pytest -q
```

The focused suite tests actual query initialization, decoder layers, grounding,
Hungarian matching, GSIoU and criterion code with explicit small substitutes for
backbone, CLIP, encoder attention and the MMCV backend. It also exercises
phase freezing, query/reference gradients, strict checkpoint handoff, phase
metrics, postprocessing, and diagnostic collection/analysis/visualization.

The dynamic regression loads the pinned original model blob from Git and checks
bitwise-identical common weights, deterministic outputs and losses in those CPU
tests. Use a real Git checkout to run that regression (it skips in a source ZIP
without the baseline blob). The optional real COCO test skips if pycocotools is
unavailable; mocked-COCO tests do not claim real AP validation.

These tests do not establish DGX/MMCV CUDA correctness, training convergence,
or an AP improvement. Run the full repository suite and an FP32 GPU smoke test
on the actual training environment before beginning a full experiment.

Compare AP, AP75, per-class AP and Recall@100 on the same real holdout. Report
the different query budgets and measure actual latency/memory rather than
assuming equal cost: learned uses 100 active slots, while dynamic pads to its
configured maximum. Retain the original baseline and checkpoints until a
repeatable comparison justifies changing the default.
