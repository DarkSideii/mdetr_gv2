# MDETR-Gv2

MDETR-Gv2 is the follow-up to **MDETR-G (Modulated Detection Transformer–Geospatial)**. It takes an image and a natural-language caption, extracts candidate object phrases, fuses their embeddings with multiscale visual features, and predicts horizontal bounding boxes with learned queries. Phrase scores use the caption's candidates rather than a fixed dataset-class classifier.

## Data

Images are **704 × 704** chips. The chipping utilities support **25% overlap** (528-pixel stride), clip source polygons to each chip, and convert accepted objects to chip-local HBB annotations:

```text
x1 y1 x2 y1 x2 y2 x1 y2 class difficulty
```

Caption CSVs associate each chip with one or more captions. Annotation labels are used to identify the ground-truth object phrases in those captions; dataset ontologies are not model inputs.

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

Training uses a fixed, source-grouped holdout from `train/` (approximately 90% training, 10% validation). The split approximates the per-class object proportions and requires every configured class on both sides; otherwise it fails. Chips from the same source image and exact duplicate images stay together. The physical `val/` directory remains reserved for final testing.

Set `data.holdout.manifest_path` to the existing split file when continuing an experiment or changing its output directory. Both phases must reuse that split. DOTA and FAIR1M use separate manifests.

### Optional caption judging

`tools/llm_judge.py` can review captions using annotated overlays and object classes/counts from matching annotation files. It saves a separate judged CSV without changing the original.

Save a judging prompt in `prompts/caption_judge.txt`, requesting `{"captions": ["..."]}` in input order. Replace `YOUR_MODEL_ID` and the example paths; `--api-key` prompts privately.

```bash
python -m pip install openai tqdm

python tools/llm_judge.py \
  --api-key \
  --model YOUR_MODEL_ID \
  --prompt @prompts/caption_judge.txt \
  --captions-csv /path/to/dota/train/dotav1.5_train_captions.csv \
  --image-dir /path/to/dota/train/overlays \
  --annotations-dir /path/to/dota/train/annotations \
  --max-retries 3
```

For FAIR1M, use its caption CSV, overlays, and `labels/` directory.

## Architecture

```text
image → CSPDarknet P3/P4/P5 → channel projection → deformable visual encoder
caption → CLIP token features → BIO span prediction → candidate phrase embeddings
encoded P3/P4/P5 + candidate phrases → text-guided PAN neck
fused P3/P4/P5 → learned-query decoder → iterative boxes + phrase-similarity scores
```

### Visual path

CSPDarknet produces P3, P4, and P5 features. Channel projections map them to the detector dimension, and the visual encoder exchanges information across levels using deformable self-attention. P2 is not used.

The text-guided `pan_neck.py` then performs top-down and bottom-up fusion. Its CSP blocks use max-sigmoid attention over selected phrase embeddings to modulate spatial features. The fused maps preserve their P3/P4/P5 spatial layouts and become the decoder's image memory.

### Text and encoder-side grounding

CLIP supplies caption-token features for sequences up to 77 tokens. Special and padding tokens are excluded from span supervision. CLIP is frozen by default; its projection and the BIO span predictor remain trainable.

BIO means **Begin, Inside, Outside** an object phrase. The predictor labels caption tokens, and candidate selection retains nonoverlapping spans using boundary-aware confidence. `model.text.max_candidate_spans` and `model.text.min_span_confidence` control selection. Each phrase embedding pools only its selected tokens; the entire caption is not pooled into a phrase.

Phase 1 trains the span predictor with annotated spans and trains the visual backbone, encoder, and PAN through region-text alignment. Annotated phrase embeddings guide the PAN during Phase 1 training. Validation, Phase 2 training, and inference use predicted candidates. If no candidate survives, the PAN text gate is neutral; it does not inject the whole caption.

### Learned queries and decoder

The decoder uses a configurable number of learned positional queries with zero initial content. It does not select encoder proposals or receive encoder-predicted boxes.

Each decoder layer uses:

1. standard multi-head query self-attention;
2. deformable cross-attention to the fused P3/P4/P5 memory;
3. a feed-forward network;
4. its own box-refinement and phrase-similarity heads.

Initial 2D reference centers are predicted from learned query positions. The first box head predicts center offsets and width/height; later layers refine all four coordinates in inverse-sigmoid space. Detached boxes become the next layer's 4D attention references, so sampling offsets scale with the current box dimensions.

A text-similarity head compares each query feature with the selected phrase embeddings. There is no binary objectness head, full-caption token head, or text cross-attention inside the decoder. Unmatched queries are trained to score low for every valid candidate. Inference keeps one box per query, scored by its highest-scoring phrase, without NMS.

### Deformable Q/K RoPE

In `reference_rope` mode:

- Q is rotated at the query/reference center;
- projected K is sampled at the deformable sampling locations;
- sampled K is rotated at those locations;
- attention weights combine the rotary Q·K score and learned deformable bias;
- MMCV performs weighted value aggregation.

RoPE coordinates account for feature-level valid ratios so padding does not change the positional frame. Both encoder self-attention and decoder image cross-attention use this path. Decoder query self-attention remains standard MHA. The `sine_2d` alternative uses the official MMCV deformable-attention module.


### Optional FP32 inference optimization

The original reference implementation is the default and remains the training
path. For the validated DGX Spark (GB10, CUDA, FP32, TF32 disabled, batch 1,
704 × 704, 300 decoder queries), select an optimized path before importing
the model:

```bash
export MDETR_GV2_ROPE_IMPL=fused_key_qk
```

- `native`: original reference implementation (default).
- `fused_rope`: optional compiled real-valued rotary dot product and consolidated
  shape metadata reads.
- `fused_key_qk`: optional Triton fused bilinear key sampling and rotary dot
  product, avoiding the materialized sampled-key tensor. MMCV value aggregation,
  geometric bias, softmax, projections, query count and all learned weights are
  unchanged. Requires compatible Triton (validated with 3.8.0). No retraining or
  checkpoint conversion is required.

The optimized paths are guarded for eval/no-grad execution on GB10, FP32
operands without autocast or TF32, and the audited workload. Unsupported modes
of execution use the original reference path; kernel execution errors are
not silently suppressed. For timing, disable TF32 for both matmul and cuDNN
and use `torch.set_float32_matmul_precision("highest")`. Inspect
`src.ops.rope_ms_deform_attn.rope_inference_stats()` to confirm nine optimized
attention calls per full forward and zero fallbacks. Set the mode back to
`native` to obtain reference predictions.

The pre-integration paired evaluation used all 1,024 DOTA-v1.5 and 1,834 FAIR1M
test chips at FP32. All reported COCO AP metrics were unchanged at one
decimal percentage point, and helicopter/bus recall at 1/10/100/300 was
unchanged. The Triton path is numerically non-bitwise-equivalent; strict
box/logit tolerances were exceeded on some chips. The largest AP change was
less than 0.00022 percentage points. The final native integration must be
rechecked on the target GPU before using its timing in publication.

Run the focused regression tests with:

```bash
python -m pytest tests/test_rope_attention.py tests/test_rope_inference.py
```

## Matching and losses

Phase 1 uses two encoder-side objectives:

- `encoder_span`: BIO cross-entropy over valid caption tokens;
- `pan_region_text`: contrastive alignment between PAN features pooled from annotated object regions and their phrase embeddings.

No encoder coarse-box or objectness losses are used.

Phase 2 adds one-to-one Hungarian matching with:

```text
1.0 × phrase classification cost
5.0 × L1 box cost
2.0 × GSIoU box cost
```

The default base loss weights are:

```text
encoder BIO span                         1.0
PAN region-text alignment                1.0
decoder phrase focal loss               1.0
decoder L1                              5.0
decoder GSIoU                           2.0
decoder auxiliary-layer scale           1.0
```

Phrase supervision uses sigmoid focal loss with configurable alpha and gamma. Invalid phrases and inactive queries are masked. A target missing from the predicted phrase candidates still receives box supervision; it does not acquire an invented phrase target. L1 uses normalized cxcywh, while GSIoU uses absolute image-space dimensions. Each auxiliary decoder layer receives its own matching and losses.

During joint training, encoder-side losses are scaled by 0.5 and encoder learning rates by 0.25; decoder learning rates and auxiliary supervision retain scale 1.0. These values are configurable.

## Configuration

The repository provides generic templates:

```text
configs/generic_dota.yaml
configs/generic_fair1m.yaml
```

Create local configurations and edit dataset paths, caption filenames, and the split-manifest path:

```bash
cp configs/generic_dota.yaml configs/gv2_dota.yaml
cp configs/generic_fair1m.yaml configs/gv2_fair1m.yaml
```

These local configuration filenames are ignored by Git. Templates expose model depth, sample counts, query count, span candidates, losses, learning rates, and augmentation without embedding a dataset vocabulary. They use 300 queries, 50 Phase 1 epochs, and 200 joint-training epochs; these are configurable starting settings, not fixed model requirements.

Common overrides:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --phase joint \
  --num-queries 300 \
  --encoder-layers 3 \
  --decoder-layers 6 \
  --encoder-points 4 \
  --decoder-cross-points 4 \
  --position-mode reference_rope
```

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

Online augmentation keeps images and boxes synchronized. Optional zoom is controlled by `zoom_crop_probability`, sorted `zoom_crop_sizes`, and `zoom_anneal_epochs` under `data.augmentation`. It crops only when every annotated box fits and resizes the crop back to 704 × 704, preserving objects and caption targets. Annealing progressively removes smaller crop sizes; include 704 as the final size to end at the original view. Validation and inference do not use random augmentation.

## Installation

These commands target a DGX Spark environment: Ubuntu 24.04, Python 3.12,
NVIDIA GB10, CUDA 13.0, PyTorch 2.14.0, and torchvision 0.29.0. Install the CUDA
PyTorch build before compiling MMCV. Project dependencies and optional test/build
tools are defined in `pyproject.toml`.

### 1. System packages and Python environment

```bash
sudo apt update
sudo apt install -y python3.12-dev python3.12-venv build-essential git

cd ~/mdetr_gv2
# Create the environment only when it does not already exist.
if [ ! -d "$HOME/mdetrgv2-env" ]; then
  python3.12 -m venv "$HOME/mdetrgv2-env"
fi
source ~/mdetrgv2-env/bin/activate
python -m pip install --upgrade pip
```

`python3.12-dev` provides `Python.h`, which is needed to compile the extension.
The CUDA 13.0 development toolkit must also be installed; `nvcc --version`
should report CUDA 13.0.

### 2. PyTorch and project dependencies

Install the CUDA build before the project. Skip the PyTorch command when these
exact CUDA builds are already installed and the GPU tensor check has passed.

```bash
python -m pip install \
  'torch==2.14.0+cu130' \
  'torchvision==0.29.0+cu130' \
  --index-url https://download.pytorch.org/whl/cu130

python -m pip install -e '.[dev,build]'
```

The `dev` extra installs the test tools, including pytest. The `build` extra
installs setuptools, wheel, Ninja, and psutil for compiling MMCV. It keeps
setuptools in `>=77.0.3,<82` because this MMCV build uses `pkg_resources`.

### 3. Build MMCV

Run from the repository root. Keep an existing `mmcv/` checkout and its build
patches; clone it only when the directory is absent.

```bash
cd ~/mdetr_gv2
if [ ! -d mmcv ]; then
  git clone --depth 1 https://github.com/open-mmlab/mmcv.git mmcv
fi

# PyTorch 2.14 requires C++20 for this extension build.
# Repeating this substitution is safe when it has already been applied.
sed -i 's/-std=c++17/-std=c++20/g' mmcv/setup.py

export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export FORCE_CUDA=1
export MMCV_WITH_OPS=1
export TORCH_CUDA_ARCH_LIST="12.1"
export MAX_JOBS=8

python -m pip uninstall -y mmcv mmcv-lite
set -o pipefail
python -m pip install -v ./mmcv --no-build-isolation \
  2>&1 | tee mmcv_build.log
```

Rebuild and reinstall MMCV whenever the installed PyTorch or CUDA build changes.

### 4. Verify the installation

This verifies the MMCV imports and runs a small FP32 CUDA forward/backward pass through the deformable-attention module.

```bash
cd ~/mdetr_gv2

python - <<'PY'
from importlib.metadata import version

import torch
import mmcv
import mmcv._ext

from mmcv.ops import MultiScaleDeformableAttention

assert torch.cuda.is_available(), "PyTorch cannot access the GPU."

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("Capability:", torch.cuda.get_device_capability(0))
print("MMCV:", version("mmcv"))
print("MMCV compiled extension: OK")

attention = MultiScaleDeformableAttention(
    embed_dims=32,
    num_heads=4,
    num_levels=2,
    num_points=4,
    batch_first=True,
    dropout=0.0,
).cuda()

query = torch.randn(
    1, 3, 32,
    device="cuda",
    requires_grad=True,
)

value = torch.randn(
    1, 20, 32,
    device="cuda",
    requires_grad=True,
)

output = attention(
    query=query,
    value=value,
    reference_points=torch.rand(
        1, 3, 2, 2,
        device="cuda",
    ),
    spatial_shapes=torch.tensor(
        [[4, 4], [2, 2]],
        dtype=torch.long,
        device="cuda",
    ),
    level_start_index=torch.tensor(
        [0, 16],
        dtype=torch.long,
        device="cuda",
    ),
)

assert torch.isfinite(output).all()

output.square().mean().backward()
torch.cuda.synchronize()

assert query.grad is not None
assert value.grad is not None
assert torch.isfinite(query.grad).all()
assert torch.isfinite(value.grad).all()

print("Output shape:", tuple(output.shape))
print("MMCV CUDA forward/backward: OK")
PY

python -m pytest -q
```

## Train and evaluate

The workflow has two phases. Each has its own optimizer, scheduler, checkpoints, and `metrics.csv`. Phase 2 initializes encoder-side weights from the Phase 1 best checkpoint and starts its decoder fresh.

### Phase 1: caption spans and PAN pretraining

After editing the local config, run:

```bash
python -u train.py \
  --config configs/gv2_dota.yaml \
  --phase encoder_pretrain \
  --set data.synthetic.root=null \
  --set data.synthetic.oversample_root=null
```

The template uses a constant learning rate with no warmup. The decoder is disabled; the backbone, visual encoder, PAN, text projection, and span predictor train together. The CLIP tower remains frozen unless explicitly enabled.

### Phase 2: joint training

```bash
python -u train.py \
  --config configs/gv2_dota.yaml \
  --phase joint \
  --init-checkpoint outputs/gv2_dota/encoder_pretrain/checkpoint_best.pt \
  --set scheduler.type=step
```

With the template's 200 epochs and `step_drop_last_epochs=20`, the step scheduler reduces learning rates once by 0.1 at epoch 181. To keep them constant instead, use `--set scheduler.type=constant`. `cosine` is also supported.

For FAIR1M, the equivalent commands are:

```bash
python -u train.py \
  --config configs/gv2_fair1m.yaml \
  --phase encoder_pretrain \
  --set data.synthetic.root=null \
  --set data.synthetic.oversample_root=null

python -u train.py \
  --config configs/gv2_fair1m.yaml \
  --phase joint \
  --init-checkpoint outputs/gv2_fair1m/encoder_pretrain/checkpoint_best.pt \
  --set scheduler.type=step
```

Approved Copy-Paste and oversampled training data can be added to Phase 2 through `data.synthetic.root`, `data.synthetic.captions`, and `data.synthetic.oversample_root`. Leave roots null to use real data only. Synthetic donors and recipients must come from the real training groups; validation remains real-only.

Use `--resume` only to continue the same phase with its saved optimizer and scheduler:

```bash
python -u train.py \
  --config configs/gv2_dota.yaml \
  --phase joint \
  --resume outputs/gv2_dota/joint/checkpoint_last.pt \
  --set scheduler.type=step
```

Do not combine `--resume` and `--init-checkpoint`. Keep the resumed run's architecture, split, and data settings unchanged. Outputs are:

```text
outputs/gv2_dota/encoder_pretrain/
outputs/gv2_dota/joint/
```

### Evaluation

Evaluate the internal holdout with `--split val`; use `--split test` for the original final-test directory:

```bash
python evaluate.py \
  --config configs/gv2_dota.yaml \
  --checkpoint outputs/gv2_dota/joint/checkpoint_best.pt \
  --split test
```

Use the same architecture and query count as the checkpoint. The evaluator reports class-agnostic COCO HBB metrics: category identities are collapsed for evaluation, although training and detection scores use phrase similarity. Standard COCO AP retains its 100-detection cap. The separate `detection_recall@Q` uses the configured query count.

### Single-image inference

This uses the checkpoint's configuration and requires only a 704 × 704 image and its caption. Replace the image path and caption:

```bash
python - outputs/gv2_dota/joint/checkpoint_best.pt /path/to/chip.png \
  "A ship is docked beside the harbor." <<'PY'
import json
import sys

import torch
from PIL import Image

from src.build import build_model
from src.data.collate import nested_tensor_from_list
from src.data.transforms import GroundingTransforms
from src.postprocess import postprocess_detections

checkpoint_path, image_path, caption = sys.argv[1:]
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
config = checkpoint["config"]
config["model"]["backbone"]["pretrained"] = False
device = torch.device(config["training"]["device"])
model = build_model(config).to(device).eval()
model.load_checkpoint_weights(checkpoint)

size = int(config["data"]["image_size"])
with Image.open(image_path) as image:
    tensor, _ = GroundingTransforms(image_size=size, train=False)(
        image, torch.empty((0, 4))
    )

with torch.inference_mode():
    outputs = model(nested_tensor_from_list([tensor]).to(device), [caption])
    detections = postprocess_detections(
        outputs, image_size=size, score_threshold=0.25
    )[0]

offsets = outputs["text_offsets"][0]
for detection in detections:
    start, end = outputs["candidate_spans"][0][detection["phrase_index"]].tolist()
    char_start = int(offsets[start, 0])
    char_end = int(offsets[end - 1, 1])
    detection["phrase"] = caption[char_start:char_end]

print(json.dumps(detections, indent=2))
PY
```

Each detection contains a query index, absolute `box_xyxy`, score, candidate-phrase index, and reconstructed phrase. The threshold filters displayed detections only. No candidate phrases means no phrase-scored detections; inference does not substitute the full caption.

## Phase metrics

Metrics describe behavior without supplying dataset classes to the model.

**Phase 1 — caption spans and PAN pretraining** reports:

- `span_precision`, `span_recall`, and `span_f1`: exact predicted-span agreement with annotated spans;
- `span_exact_accuracy`: fraction of captions with the complete predicted span set correct;
- `candidate_span_recall`: fraction of annotated spans retained in the candidate set;
- `pan_region_text_accuracy`: correct region-to-phrase association;
- `val_encoder_span`, `val_pan_region_text`, and total `val_loss`.

**Phase 2 — joint training** retains those metrics and adds:

- `decoder_box_iou`: mean IoU of matched decoder boxes;
- `decoder_box_recall`: fraction of ground-truth objects covered by a decoder box at the configured IoU threshold;
- `decoder_phrase_accuracy`: correct candidate-phrase predictions for matched objects with an available phrase target;
- class-agnostic COCO `AP`, `AP50`, `AP75`, `APS`, `APM`, and `APL`;
- `detection_recall@Q`: score-ranked, one-to-one, class-agnostic recall at the configured query count and IoU threshold.

The best checkpoint minimizes total validation loss in Phase 1 and maximizes class-agnostic COCO AP in Phase 2. The last checkpoint is saved separately for resuming.

## Tests

```bash
python -m pytest -q
```

Behavioral tests use small synthetic tensors and temporary data, not a particular dataset. They check loss values and gradients, span/ground-truth alignment, phrase-guided PAN behavior, rotary attention geometry and masking, iterative box refinement, phase handoff, and end-to-end forward/backward behavior.

CPU model tests replace only pretrained loading and MMCV value aggregation with offline fixtures; the production span, PAN, encoder, attention, decoder, and loss logic still runs. Separate tests use the real MMCV backend and CUDA when installed and available. Missing compiled/CUDA prerequisites and optional uncached CLIP tokenizers are reported as skips, not GPU validation. The installation check above remains the explicit CUDA smoke test.


