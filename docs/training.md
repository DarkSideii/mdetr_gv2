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

Real-only training is the default. Synthetic generation and loading are opt-in.
Validation stays real-only; the original `val/` remains the held-out final test. Validation stays real-only; the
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

## Copy-Paste composition

`python -m tools.copy_paste` uses the existing seeded donor selection,
resize, safe placement, review and approval workflow. Its output images blend
only the annotation-aligned object support into recipient pixels:

- Objects below 10 pixels on their shorter HBB side retain the previous
  feathered crop, avoiding loss of fine detail.
- Objects from 10 to 23 pixels use tight HBB pixels, local RGB offset correction
  (maximum 12 intensity levels per channel) and up to 2 pixels of inward
  alpha feathering.
- Objects at least 24 pixels additionally use OpenCV `NORMAL_CLONE` Poisson
  blending at 50% strength, combined with the feathered result.

Donor extraction keeps its original safety envelope for scale calculation,
placement checks and collision avoidance; only the tight object area is
composited for eligible boxes. Thus existing random sampling and box
coordinates remain stable when the original seed, source inventory, and
generation arguments are identical. The generator continues to reject overlap
of the entire candidate crop with existing boxes and other pastes.

The output manifest records the compositor settings. File-name generation
and all sampling CLI arguments are unchanged. No captions are generated,
rewritten or altered; ensure the selected objects match the existing verified
captions before associating captions with newly generated images. Existing
composites, annotations, captions and approved datasets are not modified
by changing the generator.

Run `python -m tools.copy_paste` to generate images; `approve` and `sheets`
remain subcommands. Install the project dependencies, including OpenCV,
in the MDETR environment. Check `python -m tools.copy_paste --help` for
standard generation arguments.
