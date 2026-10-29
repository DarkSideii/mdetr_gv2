# Two-phase learned-query training

## Model and supervision

The architecture is unchanged: learned positional queries, zero starting
content, 2D-reference deformable RoPE attention, predicted-phrase fusion and
independent full `cxcywh` boxes. Matching remains token spans + L1 + GSIoU.
No binary objectness or dynamic proposal selection is introduced.

| Phase | Trainable components | Epochs | Best checkpoint |
|---|---|---:|---|
| 1: `encoder_pretrain` | Encoder-side modules; decoder off | 200 | Lowest validation encoder loss |
| 2: `joint` | Encoder and decoder, respecting CLIP's freeze | 100 | Highest validation COCO AP |
| 3: `localization` (optional) | Both sides at reduced learning rates | 10 | Highest validation AP75 |

The former Phase 3 is folded into Phase 2. The decoder-only handoff and its
auxiliary ramp are removed. The former Phase 4 is retained as optional Phase 3,
not part of the default two-phase plan. Its existing localization objectives
remain configurable; this change does not implement GRPO.

Phase 1 keeps all existing encoder objectives and loss coefficients. Phase 2
uses the previous joint-stage defaults: encoder LR scale 0.25, decoder LR scale
1.0, and encoder objective scale 0.5. Decoder gradients also update the encoder.
The frozen CLIP tower stays frozen; its trainable projection follows encoder LR.

For each decoder output:

```text
L_layer = 1 * L_token + 5 * L_L1 + 2 * L_GSIoU
L_joint = 0.5 * L_encoder + L_final + sum(L_auxiliary_layer)
```

All five auxiliaries in a six-layer decoder have weight 1.0 from the first
update to the last. There is no epoch ramp or averaging over decoder layers.
Each layer retains its own Hungarian assignment. No-object weight remains 0.1.
These are DETR/MDETR-style detection coefficients, with GSIoU retained in place
of GIoU. The current span-mass token objective and weighted-query normalization
are unchanged; this is not an exact MDETR soft-token/contrastive loss replica.

Optional localization keeps its previous fixed scales: encoder loss 0.25,
decoder token 0.5, L1/GSIoU 1.0, and auxiliary 0.5. Those constants do not ramp.
Its encoder/decoder LR scales remain 0.1/1.0. Run this stage only after evaluation.

## Scheduler

Defaults are step scheduling, no warmup, and `step_gamma=0.1`.

| Phase | Normal LR epochs | Reduced LR epochs | Default tail |
|---|---|---|---:|
| Encoder | 1–180 | 181–200 | 20 |
| Joint | 1–90 | 91–100 | 10 |
| Optional localization | 1–9 | 10 | 1 |

With `scheduler.step_drop_last_epochs` omitted, the tail is
`max(1, phase.epochs // 10)`. A supplied YAML/CLI value overrides it for the
selected run and must be smaller than its epoch count. Remove an old global
20-epoch tail before launching joint training, or explicitly override it to 10.
Cosine remains available via `scheduler.type=cosine`. Resume restores the saved
scheduler curve and does not restart LR. Optional localization has its own
fresh scheduler; it is not an automatic continuation of the joint LR curve.

## Checkpoints, data and diagnostics

Automatic initialization is now:

```text
encoder_pretrain/checkpoint_best.pt -> joint/checkpoint_best.pt
                                  -> optional localization/checkpoint_best.pt
```

The optional stage loads the joint best, not the encoder best. Use
`--init-checkpoint` for an explicit weight initialization and `--resume` only
within the same phase. No model shapes or state-dict keys changed, so completed
learned Phase 1 checkpoints load strictly. Old handoff checkpoints/results are
left untouched; joint training no longer selects them automatically.

Outputs remain `<output-dir>/<phase>/`. Reuse the existing split; it is checked
against the checkpoint fingerprint. Do not overwrite an existing joint run.
The baseline on `main` and its checkpoints are independent of this branch.

Phase 2 reports encoder/decoder grounding and localization, total and individual
validation losses (including auxiliaries), COCO AP/AP50/AP75/size AP, and final
Recall@100. Phase 1 still selects `negative_val_loss`. Per-class AP remains in
separate diagnostic analysis. The optional stage selects AP75 as before.

Real-only training is the default. Synthetic loading/generation and placement
are unchanged and opt-in. Audit real-versus-composite appearance and blending
before choosing the Phase 2 synthetic mix. Validation stays real-only; the
original `val/` remains final test, not a tuning set.

## Local YAML migration

Keep dataset paths, model settings, loss coefficients and optimizer settings.
In `configs/gv2_dota_learned.yaml`:

- Delete `training.phases.decoder_handoff` and all `auxiliary_start`/`auxiliary_end` keys.
- Keep `joint` at 100 epochs, LR scales 0.25/1.0, encoder loss 0.5, auxiliary 1.0.
- Keep the optional `localization` block; it is now Phase 3.
- Remove `scheduler.step_drop_last_epochs` for automatic tails, or override per run.

Old phase/ramp settings are rejected rather than silently ignored. Local
`gv2_*.yaml` files are Git-ignored; pulling this branch cannot edit them.

## Appearance-only Copy-Paste refinement (experimental)

The original Copy-Paste generator and approved dataset remain unchanged. For
an offline A/B comparison, `refine` replays the EXISTING pasted objects into
their original real recipients, using a bounding-box-tight crop, conservative
RGB background matching (per-channel shift capped at 12), a <=2-pixel alpha
feather, **and** OpenCV Poisson (NORMAL_CLONE) gradient-domain blending.

To avoid washing out satellite targets, Poisson is limited to boxes at least
24 pixels on their shorter side, and its contribution is capped at 50% of the
final result. Boxes 10–23 pixels use the original tight RGB/feather method;
smaller boxes keep the original donor crop without new blending. Since only
horizontal bounding boxes are available (not segmentation masks), some
background inside the box remains and the Poisson method can alter object
appearance. Inspect the results and DINOv3 distance before adopting it.

The output is a new sibling `imagev2/` next to `images/`, using the SAME PNG
filenames. Original `images/`, `annotations/` and `captions.csv` remain
untouched. Overlap between existing and pasted bounding boxes is rejected.
No manifest is needed. The original recipient is recovered by matching exact
unchanged pixels and original annotation prefixes. Ambiguous matches abort
the process; a partial `imagev2/` directory is never published.

Seed 42 is used only for deterministic recipient-matching probes. Objects,
donors, placements, scales and captions are replayed, never sampled again.

```bash
source /home/halox6000/mdetrgv2-env/bin/activate
python -m pip install --no-deps opencv-python-headless==4.10.0.84

cd /home/halox6000/mdetr_gv2
# If imagev2 already exists, back it up first; this command will not overwrite.
CP=/home/halox6000/Desktop/synthetic_data/dota_copy_paste
if [ -d "$CP/imagev2" ]; then mv "$CP/imagev2" "$CP/imagev2_pre_poisson_$(date +%Y%m%d_%H%M%S)"; fi

python -m tools.copy_paste refine \
  --real-root /home/halox6000/Desktop/dotav15_chips_704 \
  --cp-root "$CP" --out-name imagev2 \
  --seed 42 --feather 2 --max-color-shift 12 \
  --min-refine-side 10 --poisson-strength 0.5 --poisson-min-side 24
```

For the independent DINOv3 audit, activate the DINOv3 environment and set
`--cp-root` to `$CP/imagev2`. The audit finds the shared
`$CP/annotations/` without changing them. Use a NEW `--out` directory
so original Copy-Paste results remain available for comparison.

This remains experimental; once accepted, integrate the successful
blending into `generate` and remove the temporary `refine` code.
