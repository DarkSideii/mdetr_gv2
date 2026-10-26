# Learned-query training

## Model

`model.num_queries` controls the learned positional-query count; the default is
100. Target content starts at zero. Each decoder layer uses query self-attention,
2D-reference deformable RoPE image attention, predicted-phrase fusion and an FFN.
A shared head predicts full `cxcywh` boxes; separate heads refine XY attention
references. Token-span, no-object, L1/GSIoU and auxiliary supervision are retained.

The encoder keeps its caption grounding and coarse-box objectives. Its boxes
support spatial matching, not decoder query selection. There is no binary
objectness objective. No-object remains part of the caption distribution.

## Phases and reporting

| Phase | Trainable components | Selection |
|---|---|---|
| Encoder pretraining | Encoder-side modules; decoder off | Lowest validation total loss |
| Decoder handoff | Queries and decoder; encoder frozen | Highest validation AP |
| Joint | Both sides, respecting CLIP's configured freeze | Highest validation AP |

Phase 1 reports span mass, coarse-box IoU and encoder token/L1/GSIoU loss
components. Checkpoint metadata stores `negative_val_loss` for maximization.
Phase 2 reports decoder IoU, span mass, grounded coverage and AP, alongside total
train/validation loss. Phase 3 reports the component losses, grounding metrics,
AP/AP50/AP75/size AP and final Recall@100. Proposal recall and seed-relative gains
do not apply. Per-class AP comes from separate diagnostic analysis.

The Phase 2 auxiliary multiplier retains its configured schedule; changing
weights means total losses across epochs need not have a constant scale.

## Scheduler recipe

Use step scheduling, no warmup and `step_gamma=0.1`:

| Phase | Total epochs | Normal LR | Reduced LR | `step_drop_last_epochs` |
|---|---:|---|---|---:|
| Encoder | 200 | 1–180 | 181–200 | 20 |
| Decoder | 30 | 1–27 | 28–30 | 3 |
| Joint | 100 | 1–90 | 91–100 | 10 |

The scheduler implementation is unchanged. Set the final-epoch count per launch;
it is not the epoch number at which to drop. Templates set Phase 1's count.

## Data and checkpoints

Phase 1/2 use real training images; Phase 3 may add approved Copy-Paste and
oversampling from the same training groups. Reuse the split and keep validation
real-only. Original `val/` is final test, never used for checkpoint selection.

Checkpoints load strictly. Use `--init-checkpoint` for a fresh phase and
`--resume` for a saved phase's model/optimizer/scheduler. Query count and model
shapes must match. Cross-architecture conversion is not implemented here.

Outputs live under `<output-dir>/<phase>/`. Existing runs are not overwritten.
The baseline implementation and its checkpoints are independent of this branch.

## Configuration migration

Use the updated templates. Remove `model.query_mode`, `model.dynamic_queries`,
`loss.weights.encoder_objectness`, and `training.metrics.seed_topk` from older
local YAMLs. Keep `model.num_queries`, the agreed precision/epoch/scheduler
settings, dataset paths and other hyperparameters. No matching-mode flag exists.
