"""Optional FP32 fused sampled-key rotary scoring for Gv2 inference.

The kernel and launch configuration below are unchanged from the stage-5
trial validated on the DOTA-v1.5 and FAIR1M test sets (GB10, Triton 3.8.0).
This module is imported lazily by the attention implementation; no backward
kernel is provided. The MMCV value aggregation is unchanged.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _sample_key_qk_kernel(
    KEY, QUERY, SHAPES, STARTS, LOC, QCOORD, KCOORD, FREQ, OUT,
    Q: tl.constexpr, S: tl.constexpr, B: tl.constexpr, SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One row per (batch, query, head, level, point), 16 rotary pairs.
    # The feature map is [B,S,8,32]; coordinates are (x,y).
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < B * Q * 8 * 3 * 4
    level = (row // 4) % 3
    head = (row // 12) % 8
    query = (row // 96) % Q
    batch = row // (Q * 96)
    h = tl.load(SHAPES + 2 * level, mask=live, other=1).to(tl.int32)
    w = tl.load(SHAPES + 2 * level + 1, mask=live, other=1).to(tl.int32)
    start = tl.load(STARTS + level, mask=live, other=0).to(tl.int32)
    loc_x = tl.load(LOC + 2 * row, mask=live, other=0.0)
    loc_y = tl.load(LOC + 2 * row + 1, mask=live, other=0.0)
    # Match the native grid_sample path's *two* coordinate conversions.
    # Do not simplify to loc*size-0.5: that can change FP32 rounding.
    gx = 2.0 * loc_x - 1.0
    gy = 2.0 * loc_y - 1.0
    x = ((gx + 1.0) * w.to(tl.float32) - 1.0) * 0.5
    y = ((gy + 1.0) * h.to(tl.float32) - 1.0) * 0.5
    x0f = tl.floor(x)
    y0f = tl.floor(y)
    dx = x - x0f
    dy = y - y0f
    # Clamp integer conversion for extreme but finite coordinates; any such
    # position has all four bilinear corners outside the feature map.
    x0 = tl.maximum(-2.0, tl.minimum(x0f, w.to(tl.float32) + 1.0)).to(tl.int32)
    y0 = tl.maximum(-2.0, tl.minimum(y0f, h.to(tl.float32) + 1.0)).to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx0 = x0f + 1.0 - x
    wy0 = y0f + 1.0 - y
    # grid_sample uses weights from the unrounded floating point pixel
    # coordinates; the masks implement zero padding including partial overlap.
    d = tl.arange(0, 32)
    base = ((batch * S + start) * 8 + head) * 32
    okx0 = (x0 >= 0) & (x0 < w)
    okx1 = (x1 >= 0) & (x1 < w)
    oky0 = (y0 >= 0) & (y0 < h)
    oky1 = (y1 >= 0) & (y1 < h)
    v00 = tl.load(KEY + (base + (y0 * w + x0) * 256)[:, None] + d[None, :],
                  mask=(live & okx0 & oky0)[:, None], other=0.0)
    v01 = tl.load(KEY + (base + (y0 * w + x1) * 256)[:, None] + d[None, :],
                  mask=(live & okx1 & oky0)[:, None], other=0.0)
    v10 = tl.load(KEY + (base + (y1 * w + x0) * 256)[:, None] + d[None, :],
                  mask=(live & okx0 & oky1)[:, None], other=0.0)
    v11 = tl.load(KEY + (base + (y1 * w + x1) * 256)[:, None] + d[None, :],
                  mask=(live & okx1 & oky1)[:, None], other=0.0)
    key = (v00 * (wx0 * wy0)[:, None] + v01 * (dx * wy0)[:, None]
           + v10 * (wx0 * dy)[:, None] + v11 * (dx * dy)[:, None])
    qvec = tl.load(QUERY + (((batch * Q + query) * 8 + head) * 32)[:, None] + d[None, :],
                   mask=live[:, None], other=0.0)
    # Pairwise real/imaginary channels, x frequencies then y frequencies.
    kr, ki = tl.split(tl.reshape(key, (BLOCK, 16, 2)))
    qr, qi = tl.split(tl.reshape(qvec, (BLOCK, 16, 2)))
    pair = tl.arange(0, 16)
    f = tl.load(FREQ + pair % 8)
    qi_base = ((batch * Q + query) * 3 + level) * 2
    qx = tl.load(QCOORD + qi_base, mask=live, other=0.0)
    qy = tl.load(QCOORD + qi_base + 1, mask=live, other=0.0)
    kx = tl.load(KCOORD + 2 * row, mask=live, other=0.0)
    ky = tl.load(KCOORD + 2 * row + 1, mask=live, other=0.0)
    qphase = (tl.where(pair[None, :] < 8, qx[:, None], qy[:, None]) * SCALE) * f[None, :]
    kphase = (tl.where(pair[None, :] < 8, kx[:, None], ky[:, None]) * SCALE) * f[None, :]
    qc, qs = libdevice.cos(qphase), libdevice.sin(qphase)
    kc, ks = libdevice.cos(kphase), libdevice.sin(kphase)
    qre, qim = qr * qc - qi * qs, qr * qs + qi * qc
    kre, kim = kr * kc - ki * ks, kr * ks + ki * kc
    # Output the unscaled QK score. Keep geometric bias, softmax and MMCV
    # value aggregation in the existing forward, with their original order.
    products = tl.reshape(tl.join(qre * kre, qim * kim), (BLOCK, 32))
    dot = tl.sum(products, axis=1)
    tl.store(OUT + row, dot, mask=live)


def sampled_key_dot(key, query, shapes, starts, locations, qcoords, kcoords, freq, scale):
    b, s, heads, d = key.shape
    q = query.shape[1]
    assert (heads, d) == (8, 32) and query.shape == (b, q, 8, 32)
    assert locations.shape == kcoords.shape == (b, q, 8, 3, 4, 2)
    assert qcoords.shape == (b, q, 3, 2) and freq.shape == (8,)
    assert shapes.shape == (3, 2) and starts.shape == (3,)
    assert b == 1 and q in (300, 10164) and s == 10164
    floats = (key, query, locations, qcoords, kcoords, freq)
    if any(t.dtype != torch.float32 or t.device != key.device for t in floats):
        raise RuntimeError('Fused key scoring requires FP32 operands on one GPU')
    if not key.is_cuda or shapes.device != key.device or starts.device != key.device:
        raise RuntimeError('Fused key scoring requires CUDA geometry')
    out = key.new_empty((b, q, 8, 3, 4))
    block = 16
    _sample_key_qk_kernel[(triton.cdiv(out.numel(), block),)](
        key.contiguous(), query.contiguous(), shapes.contiguous(), starts.contiguous(),
        locations.contiguous(), qcoords.contiguous(), kcoords.contiguous(), freq.contiguous(),
        out, q, s, b, float(scale), BLOCK=block, num_warps=4, enable_fp_fusion=False,
    )
    return out
