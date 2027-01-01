# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""MAGI-2 Grouped-Query Attention with sigmoid output gating and per-head attention sinks."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from typing import Literal, Optional

import torch
from torch import nn
import torch.nn.functional as F

from ..config import Magi2Config
from .mhc import ForwardContext, GroupedLinear, ModalityRMSNorm, _slice_modality_sizes, run_linear_chunked_offload
from .rope import apply_rope

AttentionBackend = Literal["auto", "sage", "flash", "sdpa"]
_ATTENTION_BACKEND: AttentionBackend = "auto"

try:
    from sageattention import sageattn as _sageattn_fn
except Exception:
    _sageattn_fn = None


def set_attention_backend(backend: AttentionBackend) -> AttentionBackend:
    """Configure the active MAGI-2 attention backend (`auto`, `sage`, `flash`, `sdpa`)."""
    global _ATTENTION_BACKEND
    b = str(backend).strip().lower()
    if b not in ("auto", "sage", "flash", "sdpa"):
        raise ValueError(f"Unsupported attention_backend={backend!r} (expected 'auto', 'sage', 'flash', or 'sdpa')")
    _ATTENTION_BACKEND = b  # type: ignore[assignment]
    return _ATTENTION_BACKEND


def get_attention_backend() -> AttentionBackend:
    """Return active attention backend (env `MAGI2_ATTENTION_BACKEND` overrides module setting when set)."""
    env_b = os.environ.get("MAGI2_ATTENTION_BACKEND", "").strip().lower()
    if env_b in ("auto", "sage", "flash", "sdpa"):
        return env_b  # type: ignore[return-value]
    return _ATTENTION_BACKEND


def is_sageattention_available() -> bool:
    return _sageattn_fn is not None


def _should_use_sage(q: torch.Tensor) -> bool:
    if _sageattn_fn is None or not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
        return False
    backend = get_attention_backend()
    if backend not in ("auto", "sage"):
        return False
    head_dim = int(q.shape[-1])
    if head_dim not in (64, 96, 128):
        return False
    return torch.cuda.get_device_capability(q.device)[0] >= 8


def _try_sage_hnd(
    q_4d: torch.Tensor,
    k_4d: torch.Tensor,
    v_4d: torch.Tensor,
    *,
    return_lse: bool,
) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Execute SageAttention 2 in `HND` layout (`[1, Hq, Q, D]` vs `[1, Hkv, K, D]`) with native GQA."""
    if not _should_use_sage(q_4d):
        return None
    assert _sageattn_fn is not None
    q_len = int(q_4d.shape[2])
    k_len = int(k_4d.shape[2])
    if q_len <= 0 or k_len <= 0:
        return None
    head_dim = int(q_4d.shape[-1])
    try:
        qc = q_4d if q_4d.is_contiguous() else q_4d.contiguous()
        kc = k_4d if k_4d.is_contiguous() else k_4d.contiguous()
        vc = v_4d if v_4d.is_contiguous() else v_4d.contiguous()
        res = _sageattn_fn(
            qc,
            kc,
            vc,
            tensor_layout="HND",
            is_causal=False,
            sm_scale=head_dim ** -0.5,
            return_lse=return_lse,
            smooth_k=True,
        )
        if return_lse:
            out_s, lse_s = res
            return out_s, lse_s
        return res, None
    except (RuntimeError, NotImplementedError, AttributeError, TypeError) as exc:
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
        if get_attention_backend() == "sage":
            logging.warning("SageAttention call failed (%s); falling back to FlashAttention/SDPA", exc)
        return None


@dataclass(frozen=True)
class LocalAttnSpec:
    """Compact O(1)-mask-memory Refiner local-window specification (`frame_window`, `block_grid`, `block_scan`).

    Matches SandAI `Magi2RefinerDataProxy` (`gh_refiner_data_proxy.py`) and `calc_local_qk_range`:
      - `frame_window`: frame `i` attends to frames `[max(0, i-rf), min(T, i+rf+1))` + non-video tail.
      - `block_grid`: 3D blocks of `(bs_t, bs_h, bs_w)` attend to 3D neighbor cube `(±rt, ±rh, ±rw)` + non-video tail.
      - `block_scan`: 3D blocks attend to a sliding scan window of `win_size` contiguous blocks + non-video tail.
      - Non-video tokens `[num_video_tokens, valid)` always attend to all valid tokens `[0, valid)`.
    """

    num_video_tokens: int
    num_frames: int
    frame_receptive_field: int = 11
    mode: str = "frame_window"
    grid_thw: Optional[tuple[int, int, int]] = None
    block_sizes: tuple[int, int, int] = (8, 4, 4)
    block_radii: tuple[int, int, int] = (2, 2, 2)
    win_size: int = 384
    valid_tokens: Optional[int] = None


def _is_strict_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_local_attn_spec(spec: LocalAttnSpec, valid: int) -> None:
    """Strictly validate a `LocalAttnSpec` against `valid` sequence length, tuple arity, and parameter bounds."""
    if not isinstance(spec, LocalAttnSpec):
        raise ValueError(f"Expected LocalAttnSpec, got {type(spec).__name__}")
    if spec.mode not in ("frame_window", "block_grid", "block_scan"):
        raise ValueError(f"Unsupported Refiner local attention mode {spec.mode!r}")
    if not _is_strict_int(valid) or valid <= 0:
        raise ValueError(f"Local attention requires valid > 0 int, got {valid!r}")
    if spec.valid_tokens is not None:
        if not _is_strict_int(spec.valid_tokens) or spec.valid_tokens != valid:
            raise ValueError(f"LocalAttnSpec.valid_tokens={spec.valid_tokens!r} != actual valid={valid}")
    if not (_is_strict_int(spec.num_video_tokens) and _is_strict_int(spec.num_frames)):
        raise ValueError(
            f"LocalAttnSpec num_video_tokens/num_frames must be ints, got {spec.num_video_tokens!r}, {spec.num_frames!r}"
        )
    num_vid = spec.num_video_tokens
    num_frames = spec.num_frames
    if num_vid <= 0 or num_vid > valid or num_frames <= 0 or (num_vid % num_frames) != 0:
        raise ValueError(
            f"Invalid LocalAttnSpec video layout for valid={valid}: num_video_tokens={num_vid}, num_frames={num_frames}"
        )
    if spec.grid_thw is not None:
        if (
            not isinstance(spec.grid_thw, tuple)
            or len(spec.grid_thw) != 3
            or not all(_is_strict_int(d) for d in spec.grid_thw)
        ):
            raise ValueError(f"LocalAttnSpec.grid_thw must be a 3-tuple of ints, got {spec.grid_thw!r}")
        t_g, h_g, w_g = spec.grid_thw
        if t_g <= 0 or h_g <= 0 or w_g <= 0 or t_g != num_frames or (t_g * h_g * w_g) != num_vid:
            raise ValueError(
                f"Inconsistent LocalAttnSpec grid_thw={spec.grid_thw} vs num_video_tokens={num_vid}, num_frames={num_frames}"
            )
    if spec.mode == "frame_window":
        if not _is_strict_int(spec.frame_receptive_field) or spec.frame_receptive_field < 0:
            raise ValueError(f"frame_receptive_field must be a non-negative int, got {spec.frame_receptive_field!r}")
    else:
        if spec.grid_thw is None:
            raise ValueError(f"LocalAttnSpec mode={spec.mode!r} requires explicit grid_thw=(T, H, W)")
        if (
            not isinstance(spec.block_sizes, tuple)
            or len(spec.block_sizes) != 3
            or not all(_is_strict_int(b) and b > 0 for b in spec.block_sizes)
        ):
            raise ValueError(f"block_sizes must be a 3-tuple of positive ints, got {spec.block_sizes!r}")
        if spec.mode == "block_grid" and (
            not isinstance(spec.block_radii, tuple)
            or len(spec.block_radii) != 3
            or not all(_is_strict_int(r) and r >= 0 for r in spec.block_radii)
        ):
            raise ValueError(f"block_radii must be a 3-tuple of non-negative ints, got {spec.block_radii!r}")
        if spec.mode == "block_scan" and (not _is_strict_int(spec.win_size) or spec.win_size <= 0):
            raise ValueError(f"win_size must be a positive int, got {spec.win_size!r}")


def _build_refiner_block_order(
    patch_nums: tuple[int, int, int],
    block_sizes: tuple[int, int, int],
    valid: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], tuple[int, int, int]]:
    """Exact 3D block ordering matching SandAI `Magi2RefinerDataProxy._build_block_order`."""
    t_num, h_num, w_num = patch_nums
    bs_t, bs_h, bs_w = block_sizes
    video_token_num = t_num * h_num * w_num
    nt = math.ceil(t_num / bs_t)
    nh = math.ceil(h_num / bs_h)
    nw = math.ceil(w_num / bs_w)

    vid_idx = torch.arange(video_token_num, device=device, dtype=torch.long).view(t_num, h_num, w_num)
    pad_t, pad_h, pad_w = nt * bs_t, nh * bs_h, nw * bs_w
    padded = torch.full((pad_t, pad_h, pad_w), -1, device=device, dtype=torch.long)
    padded[:t_num, :h_num, :w_num] = vid_idx
    flat_ord = (
        padded.view(nt, bs_t, nh, bs_h, nw, bs_w)
        .permute(0, 2, 4, 1, 3, 5)
        .contiguous()
        .view(-1)
    )
    video_order = flat_ord[flat_ord >= 0]
    tail = torch.arange(video_token_num, valid, device=device, dtype=torch.long)
    token_order = torch.cat([video_order, tail], dim=0)
    restore = torch.empty_like(token_order)
    restore[token_order] = torch.arange(valid, device=device, dtype=torch.long)

    # Compute exact [start, end) ranges per 3D block in block-ordered coordinates.
    t_sz = [bs_t] * nt
    t_sz[-1] = t_num - bs_t * (nt - 1)
    h_sz = [bs_h] * nh
    h_sz[-1] = h_num - bs_h * (nh - 1)
    w_sz = [bs_w] * nw
    w_sz[-1] = w_num - bs_w * (nw - 1)
    ranges: list[tuple[int, int]] = []
    cur = 0
    for ts in t_sz:
        for hs in h_sz:
            for ws in w_sz:
                sz = ts * hs * ws
                ranges.append((cur, cur + sz))
                cur += sz
    return token_order, restore, ranges, (nt, nh, nw)


def _block_window_attention_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: int,
    spec: LocalAttnSpec,
) -> torch.Tensor:
    """Exact 3D block-window (`block_grid` / `block_scan`) Refiner SDPA with ZERO `[S, S]` mask allocation."""
    seq_len, h_q, head_dim = q.shape
    assert spec.grid_thw is not None
    token_order, restore, ranges, (nt, nh, nw) = _build_refiner_block_order(
        spec.grid_thw, spec.block_sizes, valid, q.device
    )
    num_vid = int(spec.num_video_tokens)
    num_blocks = len(ranges)
    group = h_q // k.shape[1]

    q_ord = q[:valid].index_select(0, token_order).transpose(0, 1).unsqueeze(0)
    k_ord = k[:valid].index_select(0, token_order).transpose(0, 1).unsqueeze(0)
    v_ord = v[:valid].index_select(0, token_order).transpose(0, 1).unsqueeze(0)
    if group > 1:
        k_ord = k_ord.repeat_interleave(group, dim=1)
        v_ord = v_ord.repeat_interleave(group, dim=1)

    out_ord = torch.empty((valid, h_q, head_dim), device=q.device, dtype=q.dtype)
    has_non_vid = num_vid < valid
    non_vid_k = k_ord[:, :, num_vid:valid] if has_non_vid else None
    non_vid_v = v_ord[:, :, num_vid:valid] if has_non_vid else None

    if spec.mode == "block_grid":
        rt, rh, rw = (int(spec.block_radii[0]), int(spec.block_radii[1]), int(spec.block_radii[2]))
        for bt in range(nt):
            kt0, kt1 = max(0, bt - rt), min(nt, bt + rt + 1)
            for bh in range(nh):
                kh0, kh1 = max(0, bh - rh), min(nh, bh + rh + 1)
                for bw in range(nw):
                    kw0, kw1 = max(0, bw - rw), min(nw, bw + rw + 1)
                    b_idx = bt * (nh * nw) + bh * nw + bw
                    q0, q1 = ranges[b_idx]
                    k_parts: list[torch.Tensor] = []
                    v_parts: list[torch.Tensor] = []
                    # Consecutive `kw` blocks inside each `(kt, kh)` row are contiguous in block order!
                    for kt in range(kt0, kt1):
                        for kh in range(kh0, kh1):
                            first_b = kt * (nh * nw) + kh * nw + kw0
                            last_b = kt * (nh * nw) + kh * nw + (kw1 - 1)
                            s0, s1 = ranges[first_b][0], ranges[last_b][1]
                            k_parts.append(k_ord[:, :, s0:s1])
                            v_parts.append(v_ord[:, :, s0:s1])
                    if has_non_vid and non_vid_k is not None and non_vid_v is not None:
                        k_parts.append(non_vid_k)
                        v_parts.append(non_vid_v)
                    ki = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
                    vi = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
                    out_ord[q0:q1] = (
                        F.scaled_dot_product_attention(q_ord[:, :, q0:q1], ki, vi).squeeze(0).transpose(0, 1)
                    )
    else:
        # `block_scan` matching SandAI `BlockLocalAttn`
        window_width = min(num_blocks, max(1, int(spec.win_size)))
        left_width = window_width // 2
        for b_idx in range(num_blocks):
            q0, q1 = ranges[b_idx]
            ws = max(0, min(num_blocks - window_width, b_idx - left_width))
            we = ws + window_width
            k0, k1 = ranges[ws][0], ranges[we - 1][1]
            if has_non_vid and non_vid_k is not None and non_vid_v is not None:
                ki = torch.cat([k_ord[:, :, k0:k1], non_vid_k], dim=2)
                vi = torch.cat([v_ord[:, :, k0:k1], non_vid_v], dim=2)
            else:
                ki = k_ord[:, :, k0:k1]
                vi = v_ord[:, :, k0:k1]
            out_ord[q0:q1] = (
                F.scaled_dot_product_attention(q_ord[:, :, q0:q1], ki, vi).squeeze(0).transpose(0, 1)
            )

    if has_non_vid:
        out_ord[num_vid:valid] = (
            F.scaled_dot_product_attention(q_ord[:, :, num_vid:valid], k_ord, v_ord).squeeze(0).transpose(0, 1)
        )

    out_valid = out_ord.index_select(0, restore)
    if valid == seq_len:
        return out_valid
    return torch.cat([out_valid, out_valid.new_zeros(seq_len - valid, h_q, head_dim)], dim=0)


def _local_range_attention_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: int,
    spec: LocalAttnSpec,
) -> torch.Tensor:
    """Exact range-based Refiner local attention via per-frame or 3D-block SDPA with ZERO `[S, S]` mask allocation."""
    seq_len, h_q, head_dim = q.shape
    if valid <= 0:
        return torch.zeros_like(q)
    validate_local_attn_spec(spec, valid)
    if spec.mode in ("block_grid", "block_scan"):
        return _block_window_attention_sdpa(q, k, v, valid, spec)

    num_vid = int(spec.num_video_tokens)
    num_frames = int(spec.num_frames)
    rf = int(spec.frame_receptive_field)
    tpf = num_vid // num_frames
    group = h_q // k.shape[1]

    # Prepare KV in [1, H_q, valid, D] layout for SDPA slicing without quadratic masks.
    kv_k = k[:valid].transpose(0, 1).unsqueeze(0)
    kv_v = v[:valid].transpose(0, 1).unsqueeze(0)
    if group > 1:
        kv_k = kv_k.repeat_interleave(group, dim=1)
        kv_v = kv_v.repeat_interleave(group, dim=1)
    q_all = q[:valid].transpose(0, 1).unsqueeze(0)
    out_valid = torch.empty((valid, h_q, head_dim), device=q.device, dtype=q.dtype)

    has_non_vid = num_vid < valid
    non_vid_k = kv_k[:, :, num_vid:valid] if has_non_vid else None
    non_vid_v = kv_v[:, :, num_vid:valid] if has_non_vid else None

    for i in range(num_frames):
        q0 = i * tpf
        q1 = q0 + tpf
        k0 = max(0, i - rf) * tpf
        k1 = min(num_frames, i + rf + 1) * tpf
        qi = q_all[:, :, q0:q1]
        if has_non_vid and non_vid_k is not None and non_vid_v is not None:
            ki = torch.cat([kv_k[:, :, k0:k1], non_vid_k], dim=2)
            vi = torch.cat([kv_v[:, :, k0:k1], non_vid_v], dim=2)
        else:
            ki = kv_k[:, :, k0:k1]
            vi = kv_v[:, :, k0:k1]
        out_valid[q0:q1] = F.scaled_dot_product_attention(qi, ki, vi).squeeze(0).transpose(0, 1)

    if has_non_vid:
        q_at = q_all[:, :, num_vid:valid]
        out_valid[num_vid:valid] = F.scaled_dot_product_attention(q_at, kv_k, kv_v).squeeze(0).transpose(0, 1)

    if valid == seq_len:
        return out_valid
    return torch.cat([out_valid, out_valid.new_zeros(seq_len - valid, h_q, head_dim)], dim=0)

try:
    from flash_attn import flash_attn_func as _flash_attn_func
except Exception:
    _flash_attn_func = None


def _chunked_attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: Optional[torch.Tensor],
    valid: int,
    *,
    q_chunk: int = 512,
    kv_chunk: int = 1024,
) -> torch.Tensor:
    """Memory-bounded online-softmax GQA with exact per-head sink rescaling (CPU & CUDA safe).

    Matches FlashAttention's `out * sigmoid(lse - sink)` identity mathematically without
    requiring compiled `flash_attn` wheels.
    """
    seq_len, h_q, head_dim = q.shape
    h_kv = k.shape[1]
    if valid < 0 or valid > seq_len:
        raise ValueError(f"attention_with_sinks received invalid valid={valid} for seq_len={seq_len}")
    if valid <= 0:
        return torch.zeros_like(q)
    scale = 1.0 / math.sqrt(head_dim)
    group = h_q // h_kv

    out_valid = torch.empty((valid, h_q, head_dim), device=q.device, dtype=q.dtype)
    sink_vec = None if sinks is None else sinks.to(device=q.device, dtype=torch.float32).reshape(1, h_q)

    for q0 in range(0, valid, q_chunk):
        q1 = min(q0 + q_chunk, valid)
        qc = q[q0:q1].float().transpose(0, 1)  # [H_q, Q, D]
        m_i = torch.full((h_q, q1 - q0), -float("inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((h_q, q1 - q0), device=q.device, dtype=torch.float32)
        acc = torch.zeros((h_q, q1 - q0, head_dim), device=q.device, dtype=torch.float32)

        for k0 in range(0, valid, kv_chunk):
            k1 = min(k0 + kv_chunk, valid)
            kc = k[k0:k1].float()
            vc = v[k0:k1].float()
            if group > 1:
                kc = kc.repeat_interleave(group, dim=1)
                vc = vc.repeat_interleave(group, dim=1)
            kc = kc.transpose(0, 1)  # [H_q, K, D]
            vc = vc.transpose(0, 1)  # [H_q, K, D]
            scores = torch.matmul(qc, kc.transpose(-1, -2)) * scale  # [H_q, Q, K]
            block_max = scores.amax(dim=-1)
            m_new = torch.maximum(m_i, block_max)
            alpha = torch.exp(m_i - m_new)
            p = torch.exp(scores - m_new.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(p, vc)
            m_i = m_new
            del kc, vc, scores, block_max, m_new, alpha, p

        lse = m_i + torch.log(l_i.clamp_min(1e-30))  # [H_q, Q]
        o_blk = (acc / l_i.clamp_min(1e-30).unsqueeze(-1)).transpose(0, 1)  # [Q, H_q, D]
        if sink_vec is not None:
            weight = torch.sigmoid(lse.transpose(0, 1) - sink_vec)  # [Q, H_q]
            o_blk = o_blk * weight.unsqueeze(-1)
        out_valid[q0:q1] = o_blk.to(q.dtype)
        del qc, m_i, l_i, acc, lse, o_blk

    if valid == seq_len:
        return out_valid
    pad = torch.zeros((seq_len - valid, h_q, head_dim), device=q.device, dtype=q.dtype)
    return torch.cat([out_valid, pad], dim=0)


def _try_external_flash_attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: Optional[torch.Tensor],
    valid: int,
) -> Optional[torch.Tensor]:
    if (
        _flash_attn_func is None
        or not q.is_cuda
        or q.dtype not in (torch.float16, torch.bfloat16)
        or valid <= 0
    ):
        return None
    seq_len, h_q, head_dim = q.shape
    out = lse = out_valid = None
    try:
        if sinks is not None:
            out, lse, _ = _flash_attn_func(
                q[None, :valid],
                k[None, :valid],
                v[None, :valid],
                softmax_scale=head_dim ** -0.5,
                return_attn_probs=True,
            )
            sink_vec = sinks.to(device=q.device, dtype=torch.float32).reshape(1, h_q)
            weight = torch.sigmoid(lse[0, :, :valid].float().T - sink_vec)
            out_valid = (out[0].float() * weight.unsqueeze(-1)).to(q.dtype)
        else:
            out_valid = _flash_attn_func(
                q[None, :valid],
                k[None, :valid],
                v[None, :valid],
                softmax_scale=head_dim ** -0.5,
            )[0]
        if valid == seq_len:
            return out_valid
        return torch.cat([out_valid, out_valid.new_zeros(seq_len - valid, h_q, head_dim)], dim=0)
    except (RuntimeError, NotImplementedError, AttributeError, TypeError) as exc:
        del out, lse, out_valid
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
        return None


def _try_native_flash_attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
) -> Optional[torch.Tensor]:
    seq_len, h_q, head_dim = q.shape
    if (
        not q.is_cuda
        or q.dtype not in (torch.float16, torch.bfloat16)
        or valid <= 0
        or head_dim > 256
        or torch.cuda.get_device_capability(q.device)[0] < 8
        or not hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    ):
        return None
    h_kv = k.shape[1]
    group = h_q // h_kv
    scale = head_dim ** -0.5
    sink_vec = sinks.to(device=q.device, dtype=torch.float32)
    k_b = v_b = q_b = fa_res = out_f = lse = out_valid = None
    try:
        k_b = k[:valid].transpose(0, 1).unsqueeze(0).contiguous()  # [1, H_kv, valid, D]
        v_b = v[:valid].transpose(0, 1).unsqueeze(0).contiguous()
        if group == 1:
            q_b = q[:valid].transpose(0, 1).unsqueeze(0).contiguous()
            fa_res = torch.ops.aten._scaled_dot_product_flash_attention(
                q_b, k_b, v_b, 0.0, False, False, scale=scale
            )
            out_f, lse = fa_res[0], fa_res[1]
            weight = torch.sigmoid(lse[0, :, :valid].float().transpose(0, 1) - sink_vec.reshape(1, h_q))
            out_valid = (out_f[0].transpose(0, 1).float() * weight.unsqueeze(-1)).to(q.dtype)
        else:
            # Exact zero-KV-expansion GQA: each stride-`group` query slice pairs 1:1 with the `h_kv` K/V heads,
            # saving 1.75+ GiB VRAM on Flagship 482B (`h_q=64, h_kv=8`) with bit-exact FlashAttention-2 math.
            out_valid = torch.empty((valid, h_q, head_dim), device=q.device, dtype=q.dtype)
            for g in range(group):
                q_b = q[:valid, g::group, :].transpose(0, 1).unsqueeze(0).contiguous()  # [1, H_kv, valid, D]
                fa_res = torch.ops.aten._scaled_dot_product_flash_attention(
                    q_b, k_b, v_b, 0.0, False, False, scale=scale
                )
                out_f, lse = fa_res[0], fa_res[1]
                w_g = torch.sigmoid(
                    lse[0, :, :valid].float().transpose(0, 1) - sink_vec[g::group].reshape(1, h_kv)
                )
                out_valid[:, g::group, :] = (out_f[0].transpose(0, 1).float() * w_g.unsqueeze(-1)).to(q.dtype)
                q_b = fa_res = out_f = lse = None
        if valid == seq_len:
            return out_valid
        return torch.cat([out_valid, out_valid.new_zeros(seq_len - valid, h_q, head_dim)], dim=0)
    except (RuntimeError, NotImplementedError, AttributeError, TypeError) as exc:
        del q_b, k_b, v_b, fa_res, out_f, lse, out_valid
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
        return None


def _chunked_attention_query_block(
    q: torch.Tensor,
    k_4d: torch.Tensor,
    v_4d: torch.Tensor,
    sinks: Optional[torch.Tensor],
    *,
    q_tile: int = 128,
    kv_tile: int = 512,
) -> torch.Tensor:
    """Bounded tiled FP32 online-softmax rectangular GQA (`q [B, Hq, D]` vs `k_4d/v_4d [1, Hkv, S, D]`)."""
    b_len, h_q, head_dim = q.shape
    h_kv = int(k_4d.shape[1])
    s_len = int(k_4d.shape[2])
    if b_len == 0 or s_len == 0:
        return torch.zeros_like(q)
    scale = 1.0 / math.sqrt(head_dim)
    group = h_q // h_kv
    out = torch.empty((b_len, h_q, head_dim), device=q.device, dtype=q.dtype)
    sink_vec = None if sinks is None else sinks.to(device=q.device, dtype=torch.float32).reshape(1, h_q)
    k_s = k_4d[0]  # [H_kv, S, D]
    v_s = v_4d[0]

    for q0 in range(0, b_len, q_tile):
        q1 = min(q0 + q_tile, b_len)
        qc = q[q0:q1].float().transpose(0, 1)  # [H_q, Q, D]
        m_i = torch.full((h_q, q1 - q0), -float("inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((h_q, q1 - q0), device=q.device, dtype=torch.float32)
        acc = torch.zeros((h_q, q1 - q0, head_dim), device=q.device, dtype=torch.float32)

        for k0 in range(0, s_len, kv_tile):
            k1 = min(k0 + kv_tile, s_len)
            kc = k_s[:, k0:k1, :].float()
            vc = v_s[:, k0:k1, :].float()
            if group > 1:
                kc = kc.repeat_interleave(group, dim=0)
                vc = vc.repeat_interleave(group, dim=0)
            scores = torch.matmul(qc, kc.transpose(-1, -2)) * scale
            block_max = scores.amax(dim=-1)
            m_new = torch.maximum(m_i, block_max)
            alpha = torch.exp(m_i - m_new)
            p = torch.exp(scores - m_new.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(p, vc)
            m_i = m_new
            del kc, vc, scores, block_max, m_new, alpha, p

        lse = m_i + torch.log(l_i.clamp_min(1e-30))
        o_blk = (acc / l_i.clamp_min(1e-30).unsqueeze(-1)).transpose(0, 1)
        if sink_vec is not None:
            weight = torch.sigmoid(lse.transpose(0, 1) - sink_vec)
            o_blk = o_blk * weight.unsqueeze(-1)
        out[q0:q1] = o_blk.to(q.dtype)
        del qc, m_i, l_i, acc, lse, o_blk
    return out


def attention_query_block(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: Optional[torch.Tensor] = None,
    *,
    q_tile: int = 128,
    kv_tile: int = 512,
) -> torch.Tensor:
    """Rectangular non-causal GQA over independent query/key lengths (`q [B, Hq, D]` vs `k,v [S, Hkv, D]` or `[1, Hkv, S, D]`).

    Uses zero-KV-expansion native PyTorch FlashAttention-2 with per-head FP32 sink correction on SM80+
    CUDA, falling back cleanly to bounded tiled online-softmax (`q_tile=128, kv_tile=512`) without ever
    allocating quadratic `[B, S]` score matrices or expanding full K/V tensors.
    """
    if q.ndim != 3:
        raise ValueError(f"attention_query_block expects 3D q [B, Hq, D], got {tuple(q.shape)}")
    b_len, h_q, head_dim = q.shape
    if k.ndim == 4:
        k_4d, v_4d = k, v
        h_kv = int(k_4d.shape[1])
        s_len = int(k_4d.shape[2])
    elif k.ndim == 3:
        s_len, h_kv, _ = k.shape
        k_4d = k.transpose(0, 1).unsqueeze(0).contiguous()
        v_4d = v.transpose(0, 1).unsqueeze(0).contiguous()
    else:
        raise ValueError(f"attention_query_block expects 3D or 4D k/v, got {tuple(k.shape)}")
    if h_kv <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"attention_query_block requires Hq ({h_q}) divisible by Hkv ({h_kv})")
    if b_len == 0 or s_len == 0:
        return torch.zeros_like(q)

    group = h_q // h_kv
    scale = head_dim ** -0.5

    # Fast native-GQA SageAttention 2 path (1 fused INT8-QK / FP16-PV CUDA call with zero KV expansion!)
    if _should_use_sage(q):
        q_4d = q.transpose(0, 1).unsqueeze(0).contiguous()
        sage_res = _try_sage_hnd(q_4d, k_4d, v_4d, return_lse=(sinks is not None))
        del q_4d
        if sage_res is not None:
            out_s, lse_s = sage_res
            if sinks is not None and lse_s is not None:
                sink_vec = sinks.to(device=q.device, dtype=torch.float32).reshape(1, h_q)
                w = torch.sigmoid(lse_s[0, :, :b_len].float().transpose(0, 1) - sink_vec)
                return (out_s[0].transpose(0, 1).float() * w.unsqueeze(-1)).to(q.dtype)
            return out_s[0].transpose(0, 1).to(q.dtype)

    # Fast zero-KV-expansion native ATen FlashAttention-2 path (PyTorch built-in SDPA Flash backend;
    # handles BOTH sinks != None and sinks is None across auto/flash/sdpa without Python FP32 fallback!)
    if (
        q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and head_dim <= 256
        and torch.cuda.get_device_capability(q.device)[0] >= 8
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    ):
        sink_vec = None if sinks is None else sinks.to(device=q.device, dtype=torch.float32)
        k_c = k_4d if k_4d.is_contiguous() else k_4d.contiguous()
        v_c = v_4d if v_4d.is_contiguous() else v_4d.contiguous()
        q_b = fa_res = out_f = lse = out = None
        try:
            if group == 1:
                q_b = q.transpose(0, 1).unsqueeze(0).contiguous()
                fa_res = torch.ops.aten._scaled_dot_product_flash_attention(
                    q_b, k_c, v_c, 0.0, False, False, scale=scale
                )
                out_f, lse = fa_res[0], fa_res[1]
                if sink_vec is not None:
                    w = torch.sigmoid(lse[0, :, :b_len].float().transpose(0, 1) - sink_vec.reshape(1, h_q))
                    out = (out_f[0].transpose(0, 1).float() * w.unsqueeze(-1)).to(q.dtype)
                else:
                    out = out_f[0].transpose(0, 1).to(q.dtype)
            else:
                out = torch.empty((b_len, h_q, head_dim), device=q.device, dtype=q.dtype)
                for g in range(group):
                    q_b = q[:, g::group, :].transpose(0, 1).unsqueeze(0).contiguous()
                    fa_res = torch.ops.aten._scaled_dot_product_flash_attention(
                        q_b, k_c, v_c, 0.0, False, False, scale=scale
                    )
                    out_f, lse = fa_res[0], fa_res[1]
                    if sink_vec is not None:
                        w_g = torch.sigmoid(
                            lse[0, :, :b_len].float().transpose(0, 1) - sink_vec[g::group].reshape(1, h_kv)
                        )
                        out[:, g::group, :] = (out_f[0].transpose(0, 1).float() * w_g.unsqueeze(-1)).to(q.dtype)
                    else:
                        out[:, g::group, :] = out_f[0].transpose(0, 1).to(q.dtype)
                    q_b = fa_res = out_f = lse = None
            return out
        except (RuntimeError, NotImplementedError, AttributeError, TypeError) as exc:
            q_b = fa_res = out_f = lse = out = None
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()

    return _chunked_attention_query_block(q, k_4d, v_4d, sinks, q_tile=q_tile, kv_tile=kv_tile)


def _chunked_attention_query_block_with_lse(
    q: torch.Tensor,
    k_4d: torch.Tensor,
    v_4d: torch.Tensor,
    *,
    q_tile: int = 128,
    kv_tile: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bounded tiled FP32 online-softmax returning `(out_fp32 [B, Hq, D], lse_fp32 [B, Hq])`."""
    b_len, h_q, head_dim = q.shape
    h_kv = int(k_4d.shape[1])
    s_len = int(k_4d.shape[2])
    if b_len == 0 or s_len == 0:
        return (
            torch.zeros((b_len, h_q, head_dim), device=q.device, dtype=torch.float32),
            torch.full((b_len, h_q), -float("inf"), device=q.device, dtype=torch.float32),
        )
    scale = 1.0 / math.sqrt(head_dim)
    group = h_q // h_kv
    out = torch.empty((b_len, h_q, head_dim), device=q.device, dtype=torch.float32)
    lse_out = torch.empty((b_len, h_q), device=q.device, dtype=torch.float32)
    k_s = k_4d[0]
    v_s = v_4d[0]
    for q0 in range(0, b_len, q_tile):
        q1 = min(q0 + q_tile, b_len)
        qc = q[q0:q1].float().transpose(0, 1)
        m_i = torch.full((h_q, q1 - q0), -float("inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((h_q, q1 - q0), device=q.device, dtype=torch.float32)
        acc = torch.zeros((h_q, q1 - q0, head_dim), device=q.device, dtype=torch.float32)
        for k0 in range(0, s_len, kv_tile):
            k1 = min(k0 + kv_tile, s_len)
            kc = k_s[:, k0:k1, :].float()
            vc = v_s[:, k0:k1, :].float()
            if group > 1:
                kc = kc.repeat_interleave(group, dim=0)
                vc = vc.repeat_interleave(group, dim=0)
            scores = torch.matmul(qc, kc.transpose(-1, -2)) * scale
            block_max = scores.amax(dim=-1)
            m_new = torch.maximum(m_i, block_max)
            alpha = torch.exp(m_i - m_new)
            p = torch.exp(scores - m_new.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(p, vc)
            m_i = m_new
            del kc, vc, scores, block_max, m_new, alpha, p
        lse = m_i + torch.log(l_i.clamp_min(1e-30))
        out[q0:q1] = (acc / l_i.clamp_min(1e-30).unsqueeze(-1)).transpose(0, 1)
        lse_out[q0:q1] = lse.transpose(0, 1)
        del qc, m_i, l_i, acc, lse
    return out, lse_out


def attention_query_block_with_lse(
    q: torch.Tensor,
    k_4d: torch.Tensor,
    v_4d: torch.Tensor,
    *,
    q_tile: int = 128,
    kv_tile: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(out_fp32 [B, Hq, D], lse_fp32 [B, Hq])` for exact multi-tile online-softmax merging."""
    b_len, h_q, head_dim = q.shape
    h_kv = int(k_4d.shape[1])
    s_len = int(k_4d.shape[2])
    if b_len == 0 or s_len == 0:
        return (
            torch.zeros((b_len, h_q, head_dim), device=q.device, dtype=torch.float32),
            torch.full((b_len, h_q), -float("inf"), device=q.device, dtype=torch.float32),
        )
    group = h_q // h_kv
    scale = head_dim ** -0.5
    if _should_use_sage(q):
        q_4d = q.transpose(0, 1).unsqueeze(0).contiguous()
        sage_res = _try_sage_hnd(q_4d, k_4d, v_4d, return_lse=True)
        del q_4d
        if sage_res is not None:
            out_s, lse_s = sage_res
            if lse_s is not None:
                return out_s[0].transpose(0, 1).float(), lse_s[0, :, :b_len].float().transpose(0, 1)
    if (
        q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and head_dim <= 256
        and torch.cuda.get_device_capability(q.device)[0] >= 8
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    ):
        k_c = k_4d if k_4d.is_contiguous() else k_4d.contiguous()
        v_c = v_4d if v_4d.is_contiguous() else v_4d.contiguous()
        q_b = fa_res = out_f = lse = out = lse_out = None
        try:
            if group == 1:
                q_b = q.transpose(0, 1).unsqueeze(0).contiguous()
                fa_res = torch.ops.aten._scaled_dot_product_flash_attention(
                    q_b, k_c, v_c, 0.0, False, False, scale=scale
                )
                out_f, lse = fa_res[0], fa_res[1]
                return out_f[0].transpose(0, 1).float(), lse[0, :, :b_len].float().transpose(0, 1)
            out = torch.empty((b_len, h_q, head_dim), device=q.device, dtype=torch.float32)
            lse_out = torch.empty((b_len, h_q), device=q.device, dtype=torch.float32)
            for g in range(group):
                q_b = q[:, g::group, :].transpose(0, 1).unsqueeze(0).contiguous()
                fa_res = torch.ops.aten._scaled_dot_product_flash_attention(
                    q_b, k_c, v_c, 0.0, False, False, scale=scale
                )
                out_f, lse = fa_res[0], fa_res[1]
                out[:, g::group, :] = out_f[0].transpose(0, 1).float()
                lse_out[:, g::group] = lse[0, :, :b_len].float().transpose(0, 1)
                q_b = fa_res = out_f = lse = None
            return out, lse_out
        except (RuntimeError, NotImplementedError, AttributeError, TypeError) as exc:
            q_b = fa_res = out_f = lse = out = lse_out = None
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
    return _chunked_attention_query_block_with_lse(q, k_4d, v_4d, q_tile=q_tile, kv_tile=kv_tile)


def attention_query_block_streamed_kv(
    q_dev: torch.Tensor,
    k_src_4d: torch.Tensor,
    v_src_4d: torch.Tensor,
    kv_ranges: list[tuple[int, int]],
    sinks_dev: Optional[torch.Tensor] = None,
    *,
    max_kv_tile_tokens: int = 8192,
    q_tile: int = 128,
    kv_tile: int = 512,
) -> torch.Tensor:
    """Exact online-softmax attention over one or more KV ranges (either GPU-resident or CPU-streamed).

    Never concatenates multi-range Refiner KV slices and bounds GPU KV tile size strictly to
    `max_kv_tile_tokens` even for ultra-long sequences (360k–1M+ tokens).
    """
    b_len, h_q, head_dim = q_dev.shape
    non_empty = [(int(s0), int(s1)) for s0, s1 in kv_ranges if int(s1) > int(s0)]
    if b_len == 0 or not non_empty:
        return torch.zeros_like(q_dev)

    # Fast single-range GPU-resident path (zero copy, zero merge overhead)
    if (
        k_src_4d.device == q_dev.device
        and len(non_empty) == 1
        and (non_empty[0][1] - non_empty[0][0]) <= max_kv_tile_tokens
    ):
        s0, s1 = non_empty[0]
        return attention_query_block(
            q_dev,
            k_src_4d[:, :, s0:s1, :],
            v_src_4d[:, :, s0:s1, :],
            sinks_dev,
            q_tile=q_tile,
            kv_tile=kv_tile,
        )

    dev = q_dev.device
    tile_lim = max(1, int(max_kv_tile_tokens))
    m_i = torch.full((b_len, h_q), -float("inf"), device=dev, dtype=torch.float32)
    l_i = torch.zeros((b_len, h_q), device=dev, dtype=torch.float32)
    acc = torch.zeros((b_len, h_q, head_dim), device=dev, dtype=torch.float32)

    for s0, s1 in non_empty:
        for t0 in range(s0, s1, tile_lim):
            t1 = min(t0 + tile_lim, s1)
            k_t = None
            v_t = None
            try:
                k_sl = k_src_4d[:, :, t0:t1, :]
                v_sl = v_src_4d[:, :, t0:t1, :]
                k_t = k_sl if (k_sl.device == dev and k_sl.is_contiguous()) else k_sl.contiguous().to(device=dev)
                v_t = v_sl if (v_sl.device == dev and v_sl.is_contiguous()) else v_sl.contiguous().to(device=dev)
                o_t, lse_t = attention_query_block_with_lse(q_dev, k_t, v_t, q_tile=q_tile, kv_tile=kv_tile)
            finally:
                k_t = None
                v_t = None
            m_new = torch.maximum(m_i, lse_t)
            valid_m = torch.isfinite(m_new)
            m_safe = torch.where(valid_m, m_new, torch.zeros_like(m_new))
            alpha = torch.where(valid_m, torch.exp(m_i - m_safe), torch.zeros_like(m_i))
            beta = torch.where(valid_m, torch.exp(lse_t - m_safe), torch.zeros_like(lse_t))
            acc = acc * alpha.unsqueeze(-1) + o_t * beta.unsqueeze(-1)
            l_i = l_i * alpha + beta
            m_i = m_new
            del o_t, lse_t, m_new, valid_m, m_safe, alpha, beta

    has_any = l_i > 0
    out_f = torch.where(has_any.unsqueeze(-1), acc / l_i.clamp_min(1e-30).unsqueeze(-1), torch.zeros_like(acc))
    if sinks_dev is not None:
        lse_tot = m_i + torch.log(l_i.clamp_min(1e-30))
        w = torch.sigmoid(lse_tot - sinks_dev.to(device=dev, dtype=torch.float32).reshape(1, h_q))
        out_f = out_f * w.unsqueeze(-1)
    return out_f.to(q_dev.dtype)


def attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: Optional[torch.Tensor],
    valid: int,
    *,
    local_attn_spec: Optional[LocalAttnSpec] = None,
) -> torch.Tensor:
    """Compute GQA over `[0..valid)` with optional FP32 per-head sinks or O(1)-memory Refiner local ranges."""
    seq_len, h_q, head_dim = q.shape
    if valid < 0 or valid > seq_len:
        raise ValueError(f"attention_with_sinks received invalid valid={valid} for seq_len={seq_len}")
    if local_attn_spec is not None:
        if sinks is not None:
            raise ValueError("Refiner local range attention does not support attention sinks")
        return _local_range_attention_sdpa(q, k, v, valid, local_attn_spec)
    if valid == 0:
        return torch.zeros_like(q)

    if _should_use_sage(q):
        q_4d = q[:valid].transpose(0, 1).unsqueeze(0).contiguous()
        k_4d = k[:valid].transpose(0, 1).unsqueeze(0).contiguous()
        v_4d = v[:valid].transpose(0, 1).unsqueeze(0).contiguous()
        sage_res = _try_sage_hnd(q_4d, k_4d, v_4d, return_lse=(sinks is not None))
        del q_4d, k_4d, v_4d
        if sage_res is not None:
            out_s, lse_s = sage_res
            if sinks is not None and lse_s is not None:
                sink_vec = sinks.to(device=q.device, dtype=torch.float32).reshape(1, h_q)
                w = torch.sigmoid(lse_s[0, :, :valid].float().transpose(0, 1) - sink_vec)
                out_valid = (out_s[0].transpose(0, 1).float() * w.unsqueeze(-1)).to(q.dtype)
            else:
                out_valid = out_s[0].transpose(0, 1).to(q.dtype)
            if valid == seq_len:
                return out_valid
            return torch.cat([out_valid, out_valid.new_zeros(seq_len - valid, h_q, head_dim)], dim=0)

    ext_out = _try_external_flash_attention_with_sinks(q, k, v, sinks, valid) if get_attention_backend() != "sdpa" else None
    if ext_out is not None:
        return ext_out

    if sinks is not None:
        nat_out = _try_native_flash_attention_with_sinks(q, k, v, sinks, valid)
        if nat_out is not None:
            return nat_out

    if sinks is None and valid > 0:
        qv = q[:valid].transpose(0, 1).unsqueeze(0)
        kv = k[:valid].transpose(0, 1).unsqueeze(0)
        vv = v[:valid].transpose(0, 1).unsqueeze(0)
        group = h_q // k.shape[1]
        if group > 1:
            try:
                out_valid = F.scaled_dot_product_attention(qv, kv, vv, enable_gqa=True).squeeze(0).transpose(0, 1)
            except TypeError:
                kv = kv.repeat_interleave(group, dim=1)
                vv = vv.repeat_interleave(group, dim=1)
                out_valid = F.scaled_dot_product_attention(qv, kv, vv).squeeze(0).transpose(0, 1)
        else:
            out_valid = F.scaled_dot_product_attention(qv, kv, vv).squeeze(0).transpose(0, 1)
        if valid == seq_len:
            return out_valid
        return torch.cat([out_valid, out_valid.new_zeros(seq_len - valid, h_q, head_dim)], dim=0)

    return _chunked_attention_with_sinks(q, k, v, sinks, valid)


class Magi2Attention(nn.Module):
    """MAGI-2 GQA with sigmoid output gating, per-head sinks, and optional Refiner temporal local-window masking."""

    def __init__(
        self,
        config: Magi2Config,
        num_modality: int,
        *,
        use_local_attn: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        d = config.head_dim
        self.num_heads_q = config.num_heads_q
        self.num_heads_kv = config.num_heads_kv
        self.head_dim = d
        self.q_size = self.num_heads_q * d
        self.kv_size = self.num_heads_kv * d
        self.use_local_attn = bool(use_local_attn)
        self.frame_receptive_field = int(config.frame_receptive_field)

        wb = config.rms_norm_weight_bias
        self.pre_norm = ModalityRMSNorm(hidden, num_modality, weight_bias=wb)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality, dtype=dtype)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality, dtype=dtype)
        if config.use_attn_sinks:
            self.sinks: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.num_heads_q, dtype=torch.float32))
        else:
            self.register_parameter("sinks", None)
        self.q_norm = ModalityRMSNorm(d, num_modality, out_dtype=torch.float32, weight_bias=wb)
        self.k_norm = ModalityRMSNorm(d, num_modality, out_dtype=torch.float32, weight_bias=wb)

    def forward_before_proj(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        *,
        local_attn_spec: Optional[LocalAttnSpec] = None,
        allow_unmasked_local: bool = False,
    ) -> torch.Tensor:
        """Compute attention output right before `self.linear_proj` (exact pre-projection activations)."""
        rows = x.shape[0]
        h_q, h_kv, d = self.num_heads_q, self.num_heads_kv, self.head_dim
        x_norm = self.pre_norm(x, ctx.sizes)
        g = self.linear_g(x_norm.to(self.linear_g.weight.dtype), ctx.sizes)
        qkv = self.linear_qkv(x_norm, ctx.sizes)
        del x_norm
        q_raw, k_raw, v_raw = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=1)

        if rows <= 8192:
            q = apply_rope(self.q_norm(q_raw.reshape(rows, h_q, d), ctx.sizes)[ctx.inv_perm], rope, out_dtype=x.dtype)
        else:
            q = torch.empty((rows, h_q, d), device=x.device, dtype=x.dtype)
            for r0 in range(0, rows, 8192):
                r1 = min(r0 + 8192, rows)
                blk_sizes = _slice_modality_sizes(ctx.sizes, r0, r1) if self.q_norm.num_modality > 1 else [r1 - r0]
                qn = self.q_norm(q_raw[r0:r1].reshape(r1 - r0, h_q, d), blk_sizes)
                orig_idx = ctx.perm[r0:r1]
                q.index_copy_(0, orig_idx, apply_rope(qn, rope[orig_idx], out_dtype=x.dtype))
                del qn, orig_idx
        k = apply_rope(self.k_norm(k_raw.reshape(rows, h_kv, d), ctx.sizes)[ctx.inv_perm], rope, out_dtype=x.dtype)
        v = v_raw.reshape(rows, h_kv, d)[ctx.inv_perm].contiguous()
        del qkv, q_raw, k_raw, v_raw

        if self.use_local_attn:
            if local_attn_spec is None:
                if not allow_unmasked_local:
                    raise ValueError(
                        "Local-attention layer requires a valid `local_attn_spec`; refusing silent fallback to global attention."
                    )
                spec = None
            else:
                validate_local_attn_spec(local_attn_spec, ctx.valid)
                spec = local_attn_spec
        else:
            spec = None
        out = attention_with_sinks(q, k, v, self.sinks, ctx.valid, local_attn_spec=spec)
        del q, k, v
        if rows <= 8192:
            gate = torch.sigmoid(g.float()).view(rows, h_q, 1)
            return (out[ctx.perm].float() * gate).reshape(rows, self.q_size).to(x.dtype)
        proj_in = torch.empty((rows, self.q_size), device=x.device, dtype=x.dtype)
        for r0 in range(0, rows, 8192):
            r1 = min(r0 + 8192, rows)
            gate_b = torch.sigmoid(g[r0:r1].float()).view(r1 - r0, h_q, 1)
            proj_in[r0:r1] = (out[ctx.perm[r0:r1]].float() * gate_b).reshape(r1 - r0, self.q_size).to(x.dtype)
            del gate_b
        del out
        return proj_in

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        *,
        local_attn_spec: Optional[LocalAttnSpec] = None,
        allow_unmasked_local: bool = False,
    ) -> torch.Tensor:
        proj_in = self.forward_before_proj(
            x, rope, ctx, local_attn_spec=local_attn_spec, allow_unmasked_local=allow_unmasked_local
        )
        return self.linear_proj(proj_in, ctx.sizes)

    def forward_activation_offload(
        self,
        x_cpu: torch.Tensor,
        rope_cpu: torch.Tensor,
        ctx: ForwardContext,
        exec_device: torch.device,
        *,
        local_attn_spec: Optional[LocalAttnSpec] = None,
        allow_unmasked_local: bool = False,
        proj_chunk_rows: int = 2048,
        flash_q_chunk_rows: int = 4096,
        online_q_tile: int = 128,
        online_kv_tile: int = 512,
        max_kv_vram_bytes: int = 512 << 20,
    ) -> torch.Tensor:
        """Activation-offloaded 2-pass Q-chunked GQA attention with bounded KV VRAM (`max_kv_vram_bytes`).

        - Keeps `K/V` GPU-resident when `2 * valid * H_kv * D * itemsize <= max_kv_vram_bytes`; otherwise
          stores `[1, H_kv, valid, D]` on CPU and runs exact online-softmax attention over streamed KV tiles.
        - For Refiner `block_grid` / `block_scan`, scatters directly into block order during Pass 1 so ZERO
          duplicate reordered KV buffer or concatenated window copy is ever allocated.
        """
        rows = int(x_cpu.shape[0])
        h_q, h_kv, d = self.num_heads_q, self.num_heads_kv, self.head_dim
        valid = int(ctx.valid)
        if valid < 0 or valid > rows:
            raise ValueError(f"Magi2Attention received invalid valid={valid} for rows={rows}")

        spec: Optional[LocalAttnSpec] = None
        if self.use_local_attn:
            if local_attn_spec is None:
                if not allow_unmasked_local:
                    raise ValueError(
                        "Local-attention layer requires a valid `local_attn_spec`; refusing silent fallback to global attention."
                    )
            else:
                validate_local_attn_spec(local_attn_spec, valid)
                spec = local_attn_spec
        if spec is not None and self.sinks is not None:
            raise ValueError("Refiner local range attention does not support attention sinks")
        if rows == 0 or valid == 0:
            return torch.zeros(
                (rows, self.linear_proj.out_features if hasattr(self.linear_proj, "out_features") else x_cpu.shape[1]),
                device="cpu",
                dtype=x_cpu.dtype,
            )

        perm_cpu = ctx.perm.detach().cpu()
        inv_perm_cpu = ctx.inv_perm.detach().cpu()
        out_dtype = x_cpu.dtype
        elem_bytes = 4 if out_dtype == torch.float32 else 2
        kv_bytes_per_tok = max(1, 2 * h_kv * d * elem_bytes)
        kv_total_bytes = valid * kv_bytes_per_tok
        kv_budget = max(kv_bytes_per_tok, int(max_kv_vram_bytes))
        kv_on_cpu = kv_total_bytes > kv_budget
        kv_storage_dev = torch.device("cpu") if kv_on_cpu else exec_device
        max_kv_tile_tokens = max(1, kv_budget // kv_bytes_per_tok) if kv_on_cpu else valid

        # Precompute Refiner 3D block ordering on CPU BEFORE Pass 1 so we scatter K/V directly into block order!
        block_order_info = None
        kv_scatter_map: Optional[torch.Tensor] = None
        if spec is not None and spec.mode in ("block_grid", "block_scan"):
            assert spec.grid_thw is not None
            token_order, restore, ranges, dims_blk = _build_refiner_block_order(
                spec.grid_thw, spec.block_sizes, valid, torch.device("cpu")
            )
            block_order_info = (token_order, ranges, dims_blk)
            kv_scatter_map = restore  # maps original idx [0..valid) -> block-ordered KV slot

        # Pass 1: Chunked pre_norm + linear_g + linear_qkv (1 modality at a time if mm_layer) + q/k_norm + RoPE.
        q_cpu = torch.empty((rows, h_q, d), device="cpu", dtype=out_dtype)
        g_cpu = torch.empty((rows, h_q), device="cpu", dtype=torch.float32)
        k_buf = None
        v_buf = None
        pre_norm_w = q_norm_w = k_norm_w = lin_g_w = None
        sinks_dev = None
        try:
            with torch.inference_mode(False), torch.no_grad():
                k_buf = torch.empty((1, h_kv, valid, d), device=kv_storage_dev, dtype=out_dtype)
                v_buf = torch.empty((1, h_kv, valid, d), device=kv_storage_dev, dtype=out_dtype)

                is_mm = isinstance(self.linear_qkv, GroupedLinear) and self.linear_qkv.num_modality > 1
                pre_norm_w = self.pre_norm.weight.detach().to(device=exec_device)
                q_norm_w = self.q_norm.weight.detach().to(device=exec_device)
                k_norm_w = self.k_norm.weight.detach().to(device=exec_device)
                lin_g_w = self.linear_g.weight.detach().to(device=exec_device)
                from ..loader.lora import get_active_lora_stack

                lora_stack = get_active_lora_stack()
                lin_g_lora_path = getattr(self.linear_g, "_lora_path", None)
                qkv_lora_path = getattr(self.linear_qkv, "_lora_path", None)

                def _run_qkv_range(
                    r0: int,
                    r1: int,
                    qkv_w_dev: Optional[torch.Tensor],
                    qkv_mod: Optional[nn.Module],
                    m_idx_single: Optional[int],
                    staged_qkv_lora: Optional[tuple[Any, ...]] = None,
                    staged_g_lora: Optional[tuple[Any, ...]] = None,
                ) -> None:
                    blk_sizes = _slice_modality_sizes(ctx.sizes, r0, r1)
                    xb = x_cpu[r0:r1].to(device=exec_device)
                    from .mhc import rms_norm as _rms_norm

                    xn = _rms_norm(
                        xb,
                        pre_norm_w,
                        blk_sizes if self.pre_norm.num_modality > 1 else [r1 - r0],
                        self.pre_norm.eps,
                        out_dtype,
                        weight_bias=self.pre_norm.weight_bias,
                    )
                    xn_g = xn.to(lin_g_w.dtype)
                    if self.linear_g.num_modality == 1:
                        gb = F.linear(xn_g, lin_g_w)
                        if lora_stack is not None and staged_g_lora:
                            lora_stack.apply_linear_inplace(gb, xn_g, lin_g_lora_path, staged_adapters=staged_g_lora)
                    else:
                        g_w3 = lin_g_w.view(self.linear_g.num_modality, self.linear_g.out_features, self.linear_g.in_features)
                        assert m_idx_single is not None
                        gb = F.linear(xn_g, g_w3[m_idx_single])
                        if lora_stack is not None and staged_g_lora:
                            lora_stack.apply_linear_inplace(
                                gb,
                                xn_g,
                                lin_g_lora_path,
                                modality_idx=m_idx_single,
                                num_modality=self.linear_g.num_modality,
                                staged_adapters=staged_g_lora,
                            )
                    del xn_g
                    g_cpu[r0:r1].copy_(gb.float().to("cpu"))
                    del gb

                    if qkv_w_dev is not None:
                        qkv_b = F.linear(xn, qkv_w_dev)
                        if lora_stack is not None and staged_qkv_lora:
                            lora_stack.apply_linear_inplace(
                                qkv_b,
                                xn,
                                qkv_lora_path,
                                modality_idx=m_idx_single,
                                num_modality=self.linear_qkv.num_modality if isinstance(self.linear_qkv, GroupedLinear) else 1,
                                staged_adapters=staged_qkv_lora,
                            )
                    else:
                        assert qkv_mod is not None
                        qkv_b = qkv_mod(xn)
                    del xb, xn
                    qb, kb, vb = qkv_b.split([self.q_size, self.kv_size, self.kv_size], dim=1)
                    del qkv_b

                    n_b = r1 - r0
                    orig_b = perm_cpu[r0:r1]
                    rope_b = rope_cpu[orig_b].to(device=exec_device)
                    qn_sizes = blk_sizes if self.q_norm.num_modality > 1 else [n_b]
                    kn_sizes = blk_sizes if self.k_norm.num_modality > 1 else [n_b]
                    qn = _rms_norm(
                        qb.reshape(n_b, h_q, d), q_norm_w, qn_sizes, self.q_norm.eps, torch.float32, weight_bias=self.q_norm.weight_bias
                    )
                    kn = _rms_norm(
                        kb.reshape(n_b, h_kv, d), k_norm_w, kn_sizes, self.k_norm.eps, torch.float32, weight_bias=self.k_norm.weight_bias
                    )
                    q_rot = apply_rope(qn, rope_b, out_dtype=out_dtype)
                    k_rot = apply_rope(kn, rope_b, out_dtype=out_dtype)
                    v_blk = vb.reshape(n_b, h_kv, d).to(out_dtype)
                    q_cpu[r0:r1].copy_(q_rot.to("cpu"))

                    valid_mask = orig_b < valid
                    if bool(valid_mask.any()):
                        rows_v = valid_mask.nonzero(as_tuple=False).flatten()
                        dst_idx_cpu = orig_b[rows_v]
                        if kv_scatter_map is not None:
                            dst_idx_cpu = kv_scatter_map[dst_idx_cpu]
                        rows_v_dev = rows_v.to(device=exec_device, dtype=torch.long)
                        k_sel = k_rot.index_select(0, rows_v_dev).transpose(0, 1)
                        v_sel = v_blk.index_select(0, rows_v_dev).transpose(0, 1)
                        if kv_on_cpu:
                            k_buf[0].index_copy_(1, dst_idx_cpu.to(dtype=torch.long), k_sel.to("cpu"))
                            v_buf[0].index_copy_(1, dst_idx_cpu.to(dtype=torch.long), v_sel.to("cpu"))
                        else:
                            dst_dev = dst_idx_cpu.to(device=exec_device, dtype=torch.long)
                            k_buf[0].index_copy_(1, dst_dev, k_sel)
                            v_buf[0].index_copy_(1, dst_dev, v_sel)
                        del k_sel, v_sel
                    del qb, kb, vb, rope_b, qn, kn, q_rot, k_rot, v_blk

                staged_g_ctx = (
                    lora_stack.stage_linear_on_device(lin_g_lora_path, exec_device)
                    if (lora_stack is not None and lin_g_lora_path)
                    else None
                )
                staged_g_lora = staged_g_ctx.__enter__() if staged_g_ctx is not None else None
                try:
                    if is_mm:
                        assert isinstance(self.linear_qkv, GroupedLinear)
                        qkv_w3 = None if self.linear_qkv.modality_weights is not None else self.linear_qkv.weight.detach().view(
                            self.linear_qkv.num_modality, self.linear_qkv.out_features, self.linear_qkv.in_features
                        )
                        staged_qkv_ctx = (
                            lora_stack.stage_linear_on_device(qkv_lora_path, exec_device)
                            if (lora_stack is not None and qkv_lora_path)
                            else None
                        )
                        staged_qkv_lora = staged_qkv_ctx.__enter__() if staged_qkv_ctx is not None else None
                        try:
                            cursor = 0
                            for m_idx, m_sz in enumerate(ctx.sizes):
                                if m_sz <= 0:
                                    continue
                                w_m = None
                                try:
                                    w_src = self.linear_qkv.modality_weights[m_idx] if self.linear_qkv.modality_weights is not None else qkv_w3[m_idx]
                                    w_m = w_src.detach().to(device=exec_device)
                                    for off in range(0, m_sz, proj_chunk_rows):
                                        r0 = cursor + off
                                        r1 = min(r0 + proj_chunk_rows, cursor + m_sz)
                                        _run_qkv_range(r0, r1, w_m, None, m_idx, staged_qkv_lora, staged_g_lora)
                                finally:
                                    w_m = None
                                cursor += m_sz
                        finally:
                            if staged_qkv_ctx is not None:
                                staged_qkv_ctx.__exit__(None, None, None)
                    elif isinstance(self.linear_qkv, (GroupedLinear, nn.Linear)) and not (
                        hasattr(self.linear_qkv.weight, "_qdata") and hasattr(self.linear_qkv.weight, "_params")
                    ):
                        qkv_w = None
                        staged_qkv_ctx = (
                            lora_stack.stage_linear_on_device(qkv_lora_path, exec_device)
                            if (lora_stack is not None and qkv_lora_path)
                            else None
                        )
                        staged_qkv_lora = staged_qkv_ctx.__enter__() if staged_qkv_ctx is not None else None
                        try:
                            qkv_w = self.linear_qkv.weight.detach().to(device=exec_device)
                            for r0 in range(0, rows, proj_chunk_rows):
                                r1 = min(r0 + proj_chunk_rows, rows)
                                _run_qkv_range(r0, r1, qkv_w, None, None, staged_qkv_lora, staged_g_lora)
                        finally:
                            qkv_w = None
                            if staged_qkv_ctx is not None:
                                staged_qkv_ctx.__exit__(None, None, None)
                    else:
                        orig_qkv_dev = None
                        try:
                            for t in list(self.linear_qkv.parameters()) + list(self.linear_qkv.buffers()):
                                if t is not None:
                                    orig_qkv_dev = t.device
                                    break
                            if orig_qkv_dev is None or orig_qkv_dev != exec_device:
                                self.linear_qkv.to(exec_device)
                            for r0 in range(0, rows, proj_chunk_rows):
                                r1 = min(r0 + proj_chunk_rows, rows)
                                _run_qkv_range(r0, r1, None, self.linear_qkv, None, None, staged_g_lora)
                        finally:
                            if orig_qkv_dev is not None and orig_qkv_dev != exec_device:
                                self.linear_qkv.to(orig_qkv_dev)
                finally:
                    if staged_g_ctx is not None:
                        staged_g_ctx.__exit__(None, None, None)

                # Release Pass 1 weights immediately before Pass 2!
                pre_norm_w = q_norm_w = k_norm_w = lin_g_w = None

                # Pass 2: Rectangular Q-chunked GQA Attention (GPU KV or CPU-tiled KV) + gating -> linear_proj!
                sinks_dev = None if self.sinks is None else self.sinks.detach().to(device=exec_device, dtype=torch.float32)

                if spec is None:
                    proj_in_cpu = q_cpu.view(rows, self.q_size)
                    full_range = [(0, valid)]
                    for r0 in range(0, rows, flash_q_chunk_rows):
                        r1 = min(r0 + flash_q_chunk_rows, rows)
                        orig_b = perm_cpu[r0:r1]
                        valid_mask = orig_b < valid
                        if not bool(valid_mask.any()):
                            proj_in_cpu[r0:r1].zero_()
                            continue
                        qb = (
                            q_cpu[r0:r1].clone()
                            if exec_device.type == "cpu"
                            else q_cpu[r0:r1].to(device=exec_device)
                        )
                        gb = g_cpu[r0:r1].to(device=exec_device)
                        if bool(valid_mask.all()):
                            attn_b = attention_query_block_streamed_kv(
                                qb,
                                k_buf,
                                v_buf,
                                full_range,
                                sinks_dev,
                                max_kv_tile_tokens=max_kv_tile_tokens,
                                q_tile=online_q_tile,
                                kv_tile=online_kv_tile,
                            )
                        else:
                            attn_b = torch.zeros_like(qb)
                            rows_v = valid_mask.nonzero(as_tuple=False).flatten().to(device=exec_device, dtype=torch.long)
                            attn_v = attention_query_block_streamed_kv(
                                qb.index_select(0, rows_v),
                                k_buf,
                                v_buf,
                                full_range,
                                sinks_dev,
                                max_kv_tile_tokens=max_kv_tile_tokens,
                                q_tile=online_q_tile,
                                kv_tile=online_kv_tile,
                            )
                            attn_b.index_copy_(0, rows_v, attn_v)
                            del attn_v
                        gate = torch.sigmoid(gb.float()).view(r1 - r0, h_q, 1)
                        gated = (attn_b.float() * gate).reshape(r1 - r0, self.q_size).to(out_dtype)
                        proj_in_cpu[r0:r1].copy_(gated.to("cpu"))
                        del qb, gb, attn_b, gate, gated
                else:
                    # Refiner local attention (frame_window, block_grid, block_scan) with ZERO duplicate KV copies!
                    proj_in_cpu = torch.zeros((rows, self.q_size), device="cpu", dtype=out_dtype)
                    num_vid = int(spec.num_video_tokens)
                    has_non_vid = num_vid < valid

                    def _attend_orig_ranges(orig_q_ids: torch.Tensor, kv_ranges: list[tuple[int, int]]) -> None:
                        n_q = int(orig_q_ids.numel())
                        if n_q == 0:
                            return
                        sorted_q = inv_perm_cpu[orig_q_ids]
                        for c0 in range(0, n_q, flash_q_chunk_rows):
                            c1 = min(c0 + flash_q_chunk_rows, n_q)
                            sq_blk = sorted_q[c0:c1]
                            qb = q_cpu[sq_blk].to(device=exec_device)
                            gb = g_cpu[sq_blk].to(device=exec_device)
                            ab = attention_query_block_streamed_kv(
                                qb,
                                k_buf,
                                v_buf,
                                kv_ranges,
                                None,
                                max_kv_tile_tokens=max_kv_tile_tokens,
                                q_tile=online_q_tile,
                                kv_tile=online_kv_tile,
                            )
                            gate = torch.sigmoid(gb.float()).view(c1 - c0, h_q, 1)
                            gated = (ab.float() * gate).reshape(c1 - c0, self.q_size).to(out_dtype)
                            proj_in_cpu[sq_blk] = gated.to("cpu")
                            del qb, gb, ab, gate, gated

                    if spec.mode == "frame_window":
                        num_frames = int(spec.num_frames)
                        rf = int(spec.frame_receptive_field)
                        tpf = num_vid // num_frames
                        for fi in range(num_frames):
                            q0, q1 = fi * tpf, (fi + 1) * tpf
                            k0, k1 = max(0, fi - rf) * tpf, min(num_frames, fi + rf + 1) * tpf
                            orig_q = torch.arange(q0, q1, dtype=torch.long)
                            kv_ranges_f = [(k0, k1)]
                            if has_non_vid:
                                kv_ranges_f.append((num_vid, valid))
                            _attend_orig_ranges(orig_q, kv_ranges_f)
                    else:
                        assert block_order_info is not None
                        token_order, ranges, (nt, nh, nw) = block_order_info
                        if spec.mode == "block_grid":
                            rt, rh, rw = (int(spec.block_radii[0]), int(spec.block_radii[1]), int(spec.block_radii[2]))
                            for bt in range(nt):
                                kt0, kt1 = max(0, bt - rt), min(nt, bt + rt + 1)
                                for bh in range(nh):
                                    kh0, kh1 = max(0, bh - rh), min(nh, bh + rh + 1)
                                    for bw in range(nw):
                                        kw0, kw1 = max(0, bw - rw), min(nw, bw + rw + 1)
                                        b_idx = bt * (nh * nw) + bh * nw + bw
                                        q0, q1 = ranges[b_idx]
                                        orig_q = token_order[q0:q1]
                                        kv_ranges_g: list[tuple[int, int]] = []
                                        for kt in range(kt0, kt1):
                                            for kh in range(kh0, kh1):
                                                first_b = kt * (nh * nw) + kh * nw + kw0
                                                last_b = kt * (nh * nw) + kh * nw + (kw1 - 1)
                                                kv_ranges_g.append((ranges[first_b][0], ranges[last_b][1]))
                                        if has_non_vid:
                                            kv_ranges_g.append((num_vid, valid))
                                        _attend_orig_ranges(orig_q, kv_ranges_g)
                        else:
                            num_blocks = len(ranges)
                            window_width = min(num_blocks, max(1, int(spec.win_size)))
                            left_width = window_width // 2
                            for b_idx in range(num_blocks):
                                q0, q1 = ranges[b_idx]
                                orig_q = token_order[q0:q1]
                                ws = max(0, min(num_blocks - window_width, b_idx - left_width))
                                we = ws + window_width
                                k0, k1 = ranges[ws][0], ranges[we - 1][1]
                                kv_ranges_s = [(k0, k1)]
                                if has_non_vid:
                                    kv_ranges_s.append((num_vid, valid))
                                _attend_orig_ranges(orig_q, kv_ranges_s)

                    if has_non_vid:
                        # Tail attends to ALL valid keys [0..valid) (permutation-invariant over block-ordered KV!).
                        _attend_orig_ranges(torch.arange(num_vid, valid, dtype=torch.long), [(0, valid)])

                # Free Q_cpu, G_cpu, K/V buffers BEFORE running linear_proj!
                k_buf = v_buf = sinks_dev = None
                del q_cpu, g_cpu
                attn_out_cpu = run_linear_chunked_offload(
                    self.linear_proj, proj_in_cpu, ctx.sizes, exec_device, chunk_rows=proj_chunk_rows
                )
                del proj_in_cpu
                return attn_out_cpu
        finally:
            k_buf = None
            v_buf = None
            pre_norm_w = None
            q_norm_w = None
            k_norm_w = None
            lin_g_w = None
            sinks_dev = None
