# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Fused Triton kernels for Flagship 4-stream Manifold-Constrained Hyper-Connections (mHC)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

_NUM_STREAMS = 4
_NUM_LOGITS = 24
_PAD_LOGITS = 32  # Padded for 16x16 Tensor Core tl.dot


if _HAS_TRITON:

    @triton.jit
    def _mhc_logits_kernel(
        s_ptr,
        w_hi_ptr,
        w_lo_ptr,
        bias_ptr,
        out_ptr,
        first_row,
        end_row,
        K: tl.constexpr,
        L: tl.constexpr,
        P: tl.constexpr,
        EPS: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Fused RMSNorm + FP32-accurate 2xBF16 Tensor-Core projection: `rms_norm(S[row]) @ W.T + bias`."""
        row = (first_row + tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
        ok = row < end_row
        col = tl.arange(0, P)
        kk = tl.arange(0, BK)

        acc = tl.zeros((BM, P), dtype=tl.float32)
        sq_sum = tl.zeros((BM,), dtype=tl.float32)

        for k0 in range(0, K // BK):
            at = k0 * BK + kk[None, :]
            x = tl.load(s_ptr + row[:, None] * K + at, mask=ok[:, None], other=0.0)
            w_hi = tl.load(w_hi_ptr + col[:, None] * K + at)
            w_lo = tl.load(w_lo_ptr + col[:, None] * K + at)
            acc = tl.dot(x, tl.trans(w_hi), acc, out_dtype=tl.float32)
            acc = tl.dot(x, tl.trans(w_lo), acc, out_dtype=tl.float32)
            xf = x.to(tl.float32)
            sq_sum += tl.sum(xf * xf, axis=1)

        inv_rms = tl.rsqrt(sq_sum / K + EPS)
        used = col < L
        b = tl.load(bias_ptr + col, mask=used, other=0.0)
        y = acc * inv_rms[:, None] + b[None, :]
        tl.store(out_ptr + row[:, None] * L + col[None, :], y, mask=ok[:, None] & used[None, :])

    @triton.jit
    def _mhc_pre_kernel(
        logits_ptr,
        s_ptr,
        h_post_ptr,
        h_res_ptr,
        mixed_ptr,
        C: tl.constexpr,
        L: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SINKHORN_ITERS: tl.constexpr,
        SINKHORN_EPS: tl.constexpr,
    ):
        """Fused per-token pre-branch gates, 20-iter row-softmax Sinkhorn-Knopp, and 4-stream combine."""
        row = tl.program_id(0).to(tl.int64)
        four = tl.arange(0, 4)
        col = tl.arange(0, BLOCK_C)
        cell = four[:, None] * 4 + four[None, :]
        base_l = logits_ptr + row * L

        pre_gate = tl.sigmoid(tl.load(base_l + four)).to(tl.bfloat16).to(tl.float32)
        post_gate = (2.0 * tl.sigmoid(tl.load(base_l + 4 + four))).to(tl.bfloat16)
        tl.store(h_post_ptr + row * 4 + four, post_gate)

        m = tl.load(base_l + 8 + cell)
        m = tl.exp(m - tl.max(m, axis=1)[:, None])
        m = m / tl.sum(m, axis=1)[:, None] + SINKHORN_EPS
        for _ in range(0, SINKHORN_ITERS):
            m = m / (tl.sum(m, axis=0)[None, :] + SINKHORN_EPS)
            m = m / (tl.sum(m, axis=1)[:, None] + SINKHORN_EPS)
        tl.store(h_res_ptr + row * 16 + cell, m.to(tl.bfloat16))

        s_row_base = s_ptr + row * (4 * C)
        out_row_base = mixed_ptr + row * C
        for b in range(0, C // BLOCK_C):
            c_off = b * BLOCK_C + col
            x = tl.load(s_row_base + four[:, None] * C + c_off[None, :]).to(tl.float32)
            mixed = tl.sum(x * pre_gate[:, None], axis=0).to(tl.bfloat16)
            tl.store(out_row_base + c_off, mixed)

    @triton.jit
    def _mhc_post_kernel(
        s_ptr,
        branch_ptr,
        h_post_ptr,
        h_res_ptr,
        out_ptr,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused 4-stream post residual mixing + branch addition (safe for in-place `out_ptr == s_ptr`)."""
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK_C)
        s_base = s_ptr + row * (4 * C)
        o_base = out_ptr + row * (4 * C)
        br_base = branch_ptr + row * C
        res_base = h_res_ptr + row * 16
        post_base = h_post_ptr + row * 4

        p0 = tl.load(post_base + 0).to(tl.float32)
        p1 = tl.load(post_base + 1).to(tl.float32)
        p2 = tl.load(post_base + 2).to(tl.float32)
        p3 = tl.load(post_base + 3).to(tl.float32)

        m00 = tl.load(res_base + 0).to(tl.float32)
        m01 = tl.load(res_base + 1).to(tl.float32)
        m02 = tl.load(res_base + 2).to(tl.float32)
        m03 = tl.load(res_base + 3).to(tl.float32)
        m10 = tl.load(res_base + 4).to(tl.float32)
        m11 = tl.load(res_base + 5).to(tl.float32)
        m12 = tl.load(res_base + 6).to(tl.float32)
        m13 = tl.load(res_base + 7).to(tl.float32)
        m20 = tl.load(res_base + 8).to(tl.float32)
        m21 = tl.load(res_base + 9).to(tl.float32)
        m22 = tl.load(res_base + 10).to(tl.float32)
        m23 = tl.load(res_base + 11).to(tl.float32)
        m30 = tl.load(res_base + 12).to(tl.float32)
        m31 = tl.load(res_base + 13).to(tl.float32)
        m32 = tl.load(res_base + 14).to(tl.float32)
        m33 = tl.load(res_base + 15).to(tl.float32)

        for b in range(0, C // BLOCK_C):
            at = b * BLOCK_C + col
            x0 = tl.load(s_base + at).to(tl.float32)
            x1 = tl.load(s_base + C + at).to(tl.float32)
            x2 = tl.load(s_base + 2 * C + at).to(tl.float32)
            x3 = tl.load(s_base + 3 * C + at).to(tl.float32)
            y = tl.load(br_base + at).to(tl.float32)

            o0 = y * p0 + x0 * m00 + x1 * m01 + x2 * m02 + x3 * m03
            o1 = y * p1 + x0 * m10 + x1 * m11 + x2 * m12 + x3 * m13
            o2 = y * p2 + x0 * m20 + x1 * m21 + x2 * m22 + x3 * m23
            o3 = y * p3 + x0 * m30 + x1 * m31 + x2 * m32 + x3 * m33

            tl.store(o_base + at, o0.to(tl.bfloat16))
            tl.store(o_base + C + at, o1.to(tl.bfloat16))
            tl.store(o_base + 2 * C + at, o2.to(tl.bfloat16))
            tl.store(o_base + 3 * C + at, o3.to(tl.bfloat16))


def can_use_triton_mhc(s: torch.Tensor, *others: torch.Tensor) -> bool:
    if not _HAS_TRITON or not s.is_cuda or torch.is_grad_enabled():
        return False
    if s.dtype != torch.bfloat16 or s.ndim != 3 or s.shape[1] != _NUM_STREAMS:
        return False
    if s.shape[0] <= 0 or (s.shape[2] % 256) != 0:
        return False
    if torch.cuda.get_device_capability(s.device)[0] < 8:
        return False
    if not s.is_contiguous():
        return False
    for t in others:
        if t.device != s.device or not t.is_contiguous():
            return False
    return True


def _split_fp32_to_bf16_pair(w_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose FP32 `[24, K]` weight into padded `(high_bf16, low_bf16)` `[32, K]` pair."""
    wf = F.pad(w_2d.float(), (0, 0, 0, _PAD_LOGITS - _NUM_LOGITS))
    hi = wf.bfloat16()
    lo = (wf - hi.float()).bfloat16()
    return hi.contiguous(), lo.contiguous()


def triton_flagship_mhc_pre(
    s: torch.Tensor,
    weight: Optional[torch.Tensor],
    modality_weights: Optional[list[torch.Tensor]],
    bias: torch.Tensor,
    sizes: list[int],
    num_modality: int,
    *,
    sinkhorn_iters: int = 20,
    sinkhorn_eps: float = 1e-12,
    rms_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton `FlagshipHyperConnection.pre` on CUDA BF16 `[T, 4, C]`."""
    rows, _, c = s.shape
    k_dim = _NUM_STREAMS * c
    logits = torch.empty((rows, _NUM_LOGITS), device=s.device, dtype=torch.float32)
    bias_f = bias.float().contiguous()

    if num_modality > 1:
        if modality_weights is not None:
            w_list = modality_weights
        else:
            assert weight is not None
            w_list = list(weight.view(num_modality, _NUM_LOGITS, k_dim))
        groups = list(sizes)
    else:
        w_list = [modality_weights[0] if modality_weights is not None else weight]
        groups = [rows]

    with torch.cuda.device(s.device):
        first = 0
        for w_m, sz in zip(w_list, groups):
            if sz > 0:
                assert w_m is not None
                w_hi, w_lo = _split_fp32_to_bf16_pair(w_m)
                _mhc_logits_kernel[((sz + 63) // 64,)](
                    s,
                    w_hi,
                    w_lo,
                    bias_f,
                    logits,
                    first,
                    first + sz,
                    K=k_dim,
                    L=_NUM_LOGITS,
                    P=_PAD_LOGITS,
                    EPS=rms_eps,
                    BM=64,
                    BK=64,
                    num_warps=4,
                    num_stages=3,
                )
            first += sz

        h_post = torch.empty((rows, _NUM_STREAMS), device=s.device, dtype=torch.bfloat16)
        h_res = torch.empty((rows, _NUM_STREAMS, _NUM_STREAMS), device=s.device, dtype=torch.bfloat16)
        mixed = torch.empty((rows, c), device=s.device, dtype=torch.bfloat16)
        _mhc_pre_kernel[(rows,)](
            logits,
            s,
            h_post,
            h_res,
            mixed,
            C=c,
            L=_NUM_LOGITS,
            BLOCK_C=256,
            SINKHORN_ITERS=int(sinkhorn_iters),
            SINKHORN_EPS=float(sinkhorn_eps),
            num_warps=4,
        )
    return h_post, h_res, mixed


def triton_flagship_mhc_post(
    s: torch.Tensor,
    branch: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Fused Triton `FlagshipHyperConnection.post` (supports true zero-alloc in-place overwrite of `s`)."""
    out = s if inplace else torch.empty_like(s)
    c = int(s.shape[2])
    block_c = 512 if (c % 512) == 0 else 256
    with torch.cuda.device(s.device):
        _mhc_post_kernel[(int(s.shape[0]),)](
            s,
            branch,
            h_post,
            h_res,
            out,
            C=c,
            BLOCK_C=block_c,
            num_warps=4,
        )
    return out
