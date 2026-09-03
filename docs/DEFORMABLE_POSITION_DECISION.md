# Deformable position decision

## Why a custom path is needed

Standard RoPE rotates query and key matrices before their dot product. Official
multi-scale deformable attention instead predicts sparse sampling locations and
weights from the query, then samples and aggregates values. Its normal module
therefore does not expose sampled key matrices for a direct RoPE Q/K product.

No peer-reviewed drop-in operator was identified that combines full 2D RoPE Q/K
scoring with the unchanged Deformable DETR attention module. MDETR-Gv2 therefore
uses a small custom Python wrapper while preserving MMCV's official deformable
value aggregation.

## `reference_rope` implementation

`src/ops/rope_ms_deform_attn.py` performs the following:

1. Predicts multi-level sampling offsets using Deformable DETR/MMCV reference
   geometry and radial offset initialization.
2. Projects the image memory into separate key and value matrices.
3. Samples projected keys at the actual deformable sampling coordinates.
4. Applies axial 2D RoPE to Q at the query/reference coordinate.
5. Applies the same 2D RoPE formulation to each sampled K at its own sampling
   coordinate.
6. Computes scaled RoPE `Q·K` logits and adds a learned deformable geometric
   bias.
7. Uses those normalized weights with MMCV's official deformable-attention
   function to sample and aggregate V.

The CUDA/C++ value-sampling kernel is not reimplemented locally. On CUDA, value
aggregation calls MMCV's compiled `MultiScaleDeformableAttnFunction`; on CPU it
uses MMCV's official PyTorch reference function. The extra sampled-key path is
implemented with PyTorch `grid_sample`, so it adds cost compared with the
standard operator.

This combines established 2D RoPE, key-aware deformable weighting, and official
MMCV value aggregation, but the exact combination remains an MDETR-Gv2 design
that must be evaluated experimentally.

## `sine_2d` fallback

`model.position.mode: sine_2d` applies DETR-style 2D sine-cosine reference
encoding and calls the official MMCV `MultiScaleDeformableAttention` module
directly. It is the controlled stability and speed baseline for the custom
`reference_rope` path.

## Sources used for the design

- Deformable DETR: multi-scale reference points, learned offsets, and sparse
  sampling.
- Lite DETR: key-aware deformable attention for more reliable sampled-feature
  weighting.
- RoFormer and RoPE-ViT: rotary position embedding and axial 2D rotary
  construction.
- DAB-DETR: box/reference coordinates as decoder positional information.
- MMCV: official multi-scale deformable value aggregation used by this project.
