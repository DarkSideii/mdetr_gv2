# Learned positional queries and 2D references (MDETR-G query design)

The experimental branch now follows the query/reference convention in
`DarkSideii/mdetr_g`, `mdetr/models/transformer.py` at
`7b69eb26768b4836a71d7aa4bbf56a015ca05580` (decoder lines 291-352).
It retains Gv2's multimodal encoder, deformable RoPE, predicted-phrase fusion,
open-vocabulary token supervision and L1/GSIoU matching and box losses.
It does not replace the model with original DETR's global-attention decoder.

There is still one architecture-mode switch, plus a query-count hyperparameter:

```yaml
model:
  query_mode: learned  # dynamic remains the default when omitted
  num_queries: 100     # positive integer; learned mode only
```

The CLI accepts the same settings:

```bash
--set model.query_mode=learned --set model.num_queries=200
```

`model.num_queries` defaults to 100. It sets the number of learned positional
embeddings and active decoder slots; all query masks, 2D references, boxes and
auxiliary outputs follow this count. For example, 100, 200 and 300 are supported
without source changes. Zero, negative, fractional and boolean values are rejected.
A query is not a class: increasing this setting changes detection capacity, not
the open-vocabulary token distribution. It also increases decoder computation.
Dynamic mode ignores this value and retains its existing
`model.dynamic_queries.min_queries` / `max_queries` / threshold settings.
No matching-mode or reference-dimension flag is introduced.

## What changed from the first experimental commit

| Component | `dynamic` (unchanged) | `learned` (revised) |
|---|---|---|
| Active decoder queries | Existing variable count, padded to configured cap | `model.num_queries` (default 100) |
| Starting content | Selected encoder features | Zeros |
| Query positions | Existing reference-position path | Configured number of learned positional embeddings |
| Starting spatial references | Selected 4D proposal boxes | `sigmoid(ref_point_head(query_pos))`, 2D XY |
| Inter-layer references | Iteratively refined full boxes | Differentiably refined XY points |
| Output boxes | Existing reference-relative box heads | Shared full `cxcywh` head, sigmoid, separate from XY |
| Encoder binary objectness head/loss | Retained | Removed |
| Encoder token/span and coarse-box supervision | Retained | Retained |
| Decoder token-span plus no-object output | Retained | Retained |
| Matcher | Token spans + L1 + GSIoU | Same matcher; objectness was never a matching cost |

The old learned content table and separate 100-by-4 reference-logit table are
removed. This revision changes query initialization AND reference/refinement
semantics, and removes an encoder training objective. It is no longer a pure
query-source ablation; report those differences and the actual query budgets.

## Decoder flow

`LearnedQueryInitializer` holds `query_pos = nn.Embedding(num_queries, d_model)`.
It expands those positions across the batch and supplies `zeros_like(query_pos)`
as target content. The initial XY references come from a learned linear map of
query positions followed by sigmoid. They are not predicted encoder proposals.

Each `PointDecoderLayer` performs:

1. Self-attention with `Q=K=content+query_pos`, `V=content`.
2. Multi-scale deformable image cross-attention with 2D references. The existing
   RoPE operator rotates Q/K using reference/sample XY coordinates. Width and
   height never scale the learned-mode attention sampling offsets. The existing
   `sine_2d` fallback remains supported with 2D sine reference conditioning.
3. Gv2 full-caption grounding and differentiable predicted-phrase fusion,
   including its no-object probability and foreground gate.
4. Feed-forward transformation, residuals and normalization.

As in MDETR-G, a shared MLP predicts full normalized `cxcywh` boxes from normalized
layer outputs. A separate linear head predicts `delta_xy` for the next layer:

```python
next_xy = sigmoid(inverse_sigmoid(current_xy) + delta_xy)
```

There is no inter-layer point detachment, matching the original MDETR-G path.
Only the `num_layers - 1` transitions have refinement heads: an update after the
last layer would not be consumed. The shared box readout remains in the
`decoder.box_heads` namespace to retain the configured box-head learning rate.
Every intermediate output retains the existing token/L1/GSIoU auxiliary losses
and its own Hungarian assignment. All query, point and decoder parameters are
under `decoder.*`, so Phase 2 freezes the encoder but trains these parameters.

This preserves the original query/reference convention, not every MDETR-G
component: Gv2's GELU FFN and predicted-phrase fusion remain, rather than replacing
them with MDETR-G's optional separate text cross-attention.

## Objectness versus no-object

Learned mode has no `proposal_head.objectness` parameters or encoder
`pred_objectness` output, and no binary focal objectness loss. The existing YAML
objectness weight applies only to dynamic mode; the query-mode switch determines
whether that objective exists. There is no extra user-facing toggle.

The caption distribution's no-object prediction and loss remain in BOTH encoder
and decoder grounding. They supervise background/unused slots and gate phrase
fusion; removing binary objectness does not remove these functions.
Encoder coarse-box heads remain for spatially grounded Phase 1 matching and
L1/GSIoU supervision, but are not used to select decoder queries.

## Training and checkpoint selection

| Phase | Learned-mode updates | Best checkpoint |
|---|---|---|
| 1: encoder pretraining | Encoder token/span and coarse-box objectives; decoder off | Lowest validation encoder total loss |
| 2: decoder handoff | Encoder frozen; positional queries, point heads and decoder train | Highest validation COCO AP |
| 3: joint | Encoder and decoder train together; configured CLIP freeze retained | Highest validation COCO AP |

Phase 1 records the maximization-compatible key `negative_val_loss` (minus the
validation encoder loss). Its fixed-weight objective includes final and
intermediate span supervision plus L1/GSIoU; no binary objectness term remains.
The total is a practical checkpoint criterion, not proof of optimal downstream AP.

Learned Phase 1 reports validation loss, encoder span mass, coarse IoU and
individual encoder validation loss components. It no longer computes/reports
encoder proposal Recall@K or objectness diagnostics. Phase 2 retains final box
IoU, span mass, grounded recall and AP plus total train/validation losses.
Phase 3 retains detection AP/AP50/AP75/size AP and the grounding/localization
loss diagnostics. Seed-relative gains are not applicable and are absent.

Dynamic reporting and selection are unchanged: Phase 1 still uses grounded seed
Recall@500 (or the configured maximum K), and Phases 2/3 use AP.
Learned-mode reporting retains final detection Recall@100, not Recall@300/@500.
This is custom IoU-0.5 one-to-one recall, NOT COCO AR. Increasing num_queries does
not change that reporting budget or COCO AP's standard maxDets=100 setting.
When num_queries exceeds 100, Recall@100 measures the top 100 scored predictions,
not every output slot. Encoder proposal Recall@K is not a learned-model
checkpoint criterion. Per-class AP remains in the separate diagnostic analysis,
not automatically in the main training CSV. No new COCO AR field is introduced.

## Scheduler and data (unchanged)

Use the agreed local configuration/CLI overrides for both modes:

| Phase | Epochs | Normal LR | 0.1 x LR | `scheduler.step_drop_last_epochs` |
|---|---|---|---|---|
| Encoder | 200 | 1-180 | 181-200 | 20 |
| Decoder | 30 | 1-27 | 28-30 | 3 |
| Joint | 100 | 1-90 | 91-100 | 10 |

`scheduler.type=step`, `warmup_fraction=0.0`, `step_gamma=0.1`, FP32.
Scheduler code and generic template defaults were not changed. The last-epoch
setting is global, so set it separately for each phase. Real-only Phase 1/2;
real plus verified training-only Copy-Paste/oversampling in Phase 3. Reuse the
real holdout and keep final test images out of training/selection.

## Checkpoint compatibility

Old dynamic checkpoints still load strictly in dynamic mode. New 2D learned
checkpoints load strictly in learned mode.

An explicit `--init-checkpoint` from `encoder_pretrain` into a fresh
`decoder_handoff` can transfer encoder weights across designs. It loads ALL
shared non-decoder weights strictly, drops only the source binary objectness
head, and keeps the ENTIRE target decoder freshly initialized. It no longer
claims to transfer a common decoder, because the decoder designs now differ.
Unrelated missing keys or mismatched encoder shapes fail before loading.

The reverse 2D-learned Phase 1 -> dynamic Phase 2 handoff is rejected: dynamic
Phase 2 freezes its encoder and would otherwise receive an untrained objectness
head. Trained Phase 2/3 checkpoints cannot use the cross-design exception.

For the clean objectness-free experiment, start a fresh learned Phase 1. Reusing
a dynamic Phase 1 is supported as a controlled warm start, but its encoder HAS
previously received objectness supervision; disclose that in the comparison.
Use a separate output directory.

## Diagnostics

The existing `collect`, `analyze` and `visualize` commands support both modes.
Learned caches contain final decoder predictions, not fabricated dense ranked
encoder stages or selected seeds. `objectness` is absent/None. Legacy product
and objectness-only scoring tests and maxDets300 tests remain skipped
and recorded as unavailable. Learned per-class reports retain R100 only.
Scoring remains decoder phrase probability with no-object in the denominator;
no NMS is added to standard evaluation. NMS remains a diagnostic-only probe.

## Tests

```bash
python -m pytest -q tests/test_num_queries.py tests/test_query_modes.py
python -m pytest -q
```

The query-count tests cover the YAML/CLI-to-decoder path, defaults, invalid values,
custom-count shapes and gradients, dynamic-mode isolation and a nondefault-count
checkpoint round trip, using explicit lightweight substitutes for heavy modules.

The focused suite exercises actual query, point-decoder, phrase-fusion,
Hungarian/GSIoU/loss, checkpoint and reporting code with explicit small backbone,
text and attention substitutes. It checks 2D shapes, zero starting content,
learned query positions, valid-ratio handling, point/position gradients,
independence of box outputs from attention references, absence of binary
objectness, retained no-object supervision, strict checkpoint handoff, and
learned diagnostics/visualizations. Dynamic regressions compare the pinned
prebranch model and criterion blobs bitwise in a Git checkout.

A real CUDA/MMCV decoder forward/backward smoke test is included and skips when
CUDA/MMCV is unavailable. A real COCO oracle test skips without pycocotools.
CPU tests with substitutes do NOT establish GPU kernel correctness, convergence
or improved AP. Run the full suite and GPU smoke test in the target environment
before training. Compare both variants on the same real holdout and preserve
all baseline code/checkpoints until repeatable results justify replacing it.
