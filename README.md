# MDETR-Gv2

MDETR-Gv2 is the follow-up to **MDETR-G (Modulated Detection Transformer–Geospatial)**. It keeps end-to-end open-vocabulary phrase grounding: the detector receives only an image and a natural-language caption, predicts which caption tokens describe each object, and localizes those objects with horizontal bounding boxes.

## Data

The source imagery was chipped to **704 × 704** with **25% overlap** (528-pixel stride). Accepted source polygons were clipped to each chip and converted to chip-local HBB annotations:

```text
x1 y1 x2 y1 x2 y2 x1 y2 class difficulty
```

Class-labeled HBB overlays and the object classes present in each chip were sent to Gemma 4 to generate five captions per chip. The captions were then cleaned to remove directional and annotation-related wording while preserving the required object phrases.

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
Training uses a fixed, source-grouped holdout from `train/` (approximately 90% training, 10% validation). The split approximates the original per-class object proportions and requires every configured class on both sides; otherwise it fails. Chips from the same source image and exact duplicate images stay together. The physical `val/` directory remains reserved for final testing.

### Optional Phase 3 caption judging

For Phase 3, `tools/llm_judge.py` can review and correct captions using annotated overlays and object classes/counts from matching annotation files. It saves a separate judged CSV without changing the original.

Save your judging prompt in `prompts/caption_judge.txt`, requesting `{"captions": ["..."]}` in input order. Replace `YOUR_MODEL_ID` and the example paths; `--api-key` prompts privately.

```bash
python -m pip install openai tqdm

# DOTA example
python tools/llm_judge.py \
  --api-key \
  --model YOUR_MODEL_ID \
  --prompt @prompts/caption_judge.txt \
  --captions-csv /path/to/dota/train/dotav1.5_train_captions.csv \
  --image-dir /path/to/dota/train/overlays \
  --annotations-dir /path/to/dota/train/annotations \
  --max-retries 3

# FAIR1M example
python tools/llm_judge.py \
  --api-key \
  --model YOUR_MODEL_ID \
  --prompt @prompts/caption_judge.txt \
  --captions-csv /path/to/fair1m/train/fair1m_train_captions.csv \
  --image-dir /path/to/fair1m/train/overlays \
  --annotations-dir /path/to/fair1m/train/labels \
  --max-retries 3
```

## Architecture

```text
image
→ CSPDarknet P3/P4/P5
→ visual-only PAN neck
→ multimodal deformable encoder ↔ full CLIP token sequence
→ predicted token distribution
→ predicted phrase embedding injected back into each encoder layer
→ dense grounding + objectness + coarse HBBs
→ dynamic query selection
→ standard decoder query self-attention
→ deformable RoPE image cross-attention
→ decoder grounding refinement + iterative HBB refinement
```

### Visual path

CSPDarknet produces P3, P4, and P5 features. A visual-only top-down/bottom-up PAN neck exchanges spatial detail and semantic context across the three levels. P2 is not used. The neck receives no caption, class list, phrase guide, or ground-truth span.

### Text and encoder-side grounding

CLIP supplies token-level caption features for sequences up to 77 tokens. Special and padding tokens are masked from grounding. CLIP is frozen by default, while its detector projection remains trainable; optional CLIP fine-tuning uses a separate learning rate.

Every encoder layer performs multi-scale deformable visual self-attention, then predicts grounding logits over all valid caption token positions plus no-object. A soft distribution over the valid caption tokens forms a differentiable predicted phrase representation:

```text
predicted_phrase = Σ token_probability × projected_caption_token_feature
```
The predicted no-object probability separately attenuates the phrase-fusion gate.

A gated residual injects that **predicted** phrase representation into the corresponding visual candidate. The next encoder layer therefore refines both the multimodal feature and its predicted phrase location. Ground-truth caption spans supervise these predictions only through the loss; they are never supplied to the model forward path.

The final dense encoder candidates predict:

```text
token/span grounding
objectness
coarse normalized cxcywh box
```

### Dynamic queries and decoder

Candidates are ranked using objectness multiplied by predicted grounding confidence. The selected encoder features and coarse boxes become image-dependent decoder queries; no fixed learned query table is used.

The default selector uses a maximum of 500 query slots, a minimum of 50 active queries, a score threshold of 0.05, and one diversity seed per predicted caption token before filling remaining slots from the global ranking. Query tensors are padded to the configured maximum, and inactive slots are masked during decoder processing.

Each decoder layer uses:

1. standard multi-head self-attention between active object queries, using the current reference box as an additive query position;
2. deformable RoPE cross-attention to encoded P3–P5 image memory;
3. a fresh prediction over the full caption tokens and predicted-phrase fusion;
4. a feed-forward network;
5. iterative box refinement.

Inactive padded dynamic queries are masked. Decoder phrase grounding is recomputed rather than copied unchanged from the encoder. Encoder objectness ranks candidate seeds; final detections use decoder grounding confidence without multiplying encoder objectness, and no NMS is applied.

### Deformable Q/K RoPE

In `reference_rope` mode, the custom attention path preserves the corrected design:

- Q is rotated at the query/reference coordinate;
- projected K is sampled at the actual deformable sampling coordinate;
- sampled K is rotated at that coordinate;
- attention weights use the RoPE Q·K score plus the learned deformable bias;
- MMCV performs the weighted deformable value aggregation.

The standard `sine_2d` fallback uses the official MMCV `MultiScaleDeformableAttention` module directly.

## Matching and losses

Dense encoder matching is performed over all valid encoder candidates and uses grounding plus box geometry:

```text
1.0 × token/span cost
5.0 × L1 cost
2.0 × GSIoU cost
```

Objectness is intentionally excluded from Hungarian matching.
After dense matching:

```text
matched candidates         → objectness target 1
unmatched valid candidates → objectness target 0
```

The base loss weights deliberately prioritize encoder grounding during its standalone phase:

```text
encoder final token/span                2.0
encoder intermediate token/span         0.5 per earlier encoder layer
encoder objectness                      2.0
encoder coarse-box L1                   2.5
encoder coarse-box GSIoU                1.0
decoder token/span                      1.0
decoder L1                              5.0
decoder GSIoU                           2.0
```
`encoder_intermediate_token` is applied independently to every non-final encoder layer. With the default three-layer encoder, each of the two earlier layers receives a token/span loss weight of 0.5. These intermediate grounding losses are summed and are not averaged or divided by encoder depth.

The encoder still receives coarse-box losses because its boxes initialize the dynamic decoder queries, but those localization weights are reduced so phrase-location learning remains the Phase 1 priority. L1 uses normalized cxcywh; GSIoU uses absolute 704-pixel box dimensions. Decoder token loss supervises every active unmatched query as no-object (weight 0.1), including auxiliary layers; padding is excluded. The encoder retains hard-negative mining.

## Configuration

The repository provides generic YAML configuration templates.

```text
configs/generic_dota.yaml
configs/generic_fair1m.yaml
```
Create local training configurations from the templates that indicate dataset paths, model depth, deformable sample points, position mode, dynamic-query settings, losses, learning rates, and training options. 

```bash
cp configs/generic_dota.yaml configs/gv2_dota.yaml
cp configs/generic_fair1m.yaml configs/gv2_fair1m.yaml
```
Then edit the data.root path in each local file for the dataset location on the current machine. The local gv2_dota.yaml and gv2_fair1m.yaml files are ignored by Git so machine-specific paths and experimental changes are not committed.


Common overrides:

```bash
python train.py \
  --config configs/gv2_fair1m.yaml \
  --phase joint \
  --encoder-layers 3 \
  --decoder-layers 6 \
  --encoder-points 4 \
  --decoder-cross-points 4 \
  --position-mode reference_rope
```

Decoder query self-attention is standard MHA, so `decoder.self_num_points` and `--decoder-self-points` no longer exist.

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

## Installation

These commands target the DGX Spark setup used here: Ubuntu 24.04, Python 3.12,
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

The C++20 setting follows the [PyTorch 2.14 build requirements](https://pytorch.org/blog/pytorch-2-14-release-blog/).
Compiler prerequisites are described in the [MMCV build guide](https://mmcv.readthedocs.io/en/latest/get_started/build.html).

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

Each phase is run separately and uses its own epoch count, optimizer/scheduler
run, checkpoints, and `metrics.csv`. Later phases automatically initialize from
the previous phase's best checkpoint.

LLM caption judging is optional for Phase 3 and runs separately from `train.py`. Phase 3 can also train with approved Copy-Paste and oversampled chips; both receive the same online augmentations as real training images. Synthetic data must come from the training split, while validation remains real-only.

```bash
python train.py --config configs/gv2_fair1m.yaml --phase encoder_pretrain
python train.py --config configs/gv2_fair1m.yaml --phase decoder_handoff
python train.py --config configs/gv2_fair1m.yaml --phase joint
python train.py --config configs/gv2_fair1m.yaml --phase localization
```

Use `--init-checkpoint` to override the automatic handoff, or `--resume` to
continue an interrupted run within the same phase. Outputs are separated as:

```text
outputs/gv2_fair1m/encoder_pretrain/
outputs/gv2_fair1m/decoder_handoff/
outputs/gv2_fair1m/joint/
outputs/gv2_fair1m/localization/
```

Standalone evaluation remains:

```bash
python evaluate.py \
  --config configs/gv2_fair1m.yaml \
  --checkpoint outputs/gv2_fair1m/localization/checkpoint_best.pt \
  --split test
```

The detector forward path requires only images and captions. No dataset class
list or ground-truth phrase spans are supplied to the detector.

`postprocess_open_vocabulary()` returns each active decoder prediction with:

- absolute `xyxy` box coordinates;
- objectness;
- grounding confidence;
- decoder grounding score;
- no-object probability;
- the highest-scoring caption token and character offset;
- scores for all valid caption tokens.

`top_token_text` represents the highest-scoring individual token substring and
should not be interpreted as an automatically reconstructed multi-token phrase.
COCO scoring sums probabilities over each known class phrase; vocabulary-free postprocessing uses the highest-scoring caption token instead. Neither multiplies final scores by encoder objectness.

## Phase metrics

Each phase prints the training loss, internal-holdout validation loss, and only the metrics most
useful for that phase.

**Phase 1 — encoder pretraining** trains encoder-side grounding, objectness, and coarse boxes with the decoder disabled. It reports:

- `encoder_span_mass`: probability placed on the correct caption span;
- `encoder_coarse_iou`: mean IoU of dense encoder boxes matched to ground-truth objects;
- `seed_grounded_recall@100/200/300/500`: fraction of GT objects covered by the top-K ranked encoder candidates with correct phrase grounding and IoU ≥ 0.5.

`Coarse` means an encoder box before decoder refinement. Selected coarse boxes
initialize dynamic decoder queries; the dense encoder average is not the selected-seed average.

**Phase 2 — decoder handoff** keeps encoder-side modules frozen and trains the decoder to refine the selected encoder seeds. It reports:

- `decoder_box_iou`: mean IoU of matched final decoder boxes;
- `decoder_box_iou_gain`: mean IoU improvement from each matched prediction's own selected encoder seed to its final box;
- `decoder_span_mass_gain`: mean correct-span probability change from each matched prediction's own selected encoder seed to its final prediction;
- `decoder_grounded_recall`: fraction of GT objects covered by any active decoder query with correct phrase grounding and IoU ≥ 0.5 (not confidence-ranked or one-to-one).

**Phase 3 — joint training** retains encoder/decoder safeguards and reports COCO
HBB `AP`, `AP50`, `AP75`, `APS`, `APM`, and `APL` every epoch, plus score-ranked, class-aware, one-to-one final detection Recall@100/300/500 (IoU ≥ 0.5). COCO AP still uses up to 100 detections per image.

**Phase 4 — localization fine-tuning** emphasizes final localization and COCO
HBB metrics while retaining minimal grounding safeguards.

The best checkpoint uses grounded seed Recall@500 in Phase 1, final grounded
decoder recall in Phase 2, COCO AP in Phase 3, and COCO AP75 in Phase 4.

## Tests

```bash
python -m pytest -q
```

The test suite includes CPU-friendly model smoke tests that replace the pretrained backbone, CLIP path, and deformable-attention implementation with test doubles. These tests validate model interfaces and training logic but do not by themselves validate the real MMCV CUDA path.