# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Triton Grouped INT8 GEMM (+ CPU/eager reference) for Zero-Centre FITQ 2.0 Multi-Head MoE."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import threading
from typing import Callable, Literal, Optional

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

TileConfig = tuple[int, int, int, int, int]  # (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)

LEGACY_GEMM_CONFIG: TileConfig = (64, 64, 64, 4, 2)
LEGACY_FUSED_SWIGLU_CONFIG: TileConfig = (64, 32, 64, 4, 2)

HIGH_VRAM_GEMM_CONFIGS: tuple[TileConfig, ...] = (
    (32, 64, 64, 4, 2),
    (32, 128, 64, 4, 3),
    (64, 64, 64, 4, 2),
    (64, 128, 64, 4, 3),
    (128, 64, 64, 4, 3),
    (128, 128, 64, 8, 3),
    (128, 128, 128, 8, 3),
)

HIGH_VRAM_FUSED_SWIGLU_CONFIGS: tuple[TileConfig, ...] = (
    (32, 32, 64, 4, 2),
    (64, 32, 64, 4, 2),
    (64, 64, 64, 4, 3),
    (64, 64, 64, 8, 3),
    (128, 32, 64, 8, 3),
    (128, 64, 64, 8, 3),
)

_AUTOTUNE_LOCK = threading.Lock()
_AUTOTUNE_TUNE_LOCK = threading.Lock()
_AUTOTUNE_CACHE: dict[str, TileConfig] = {}
_AUTOTUNE_CACHE_LOADED: bool = False
_AUTOTUNE_STATS: dict[str, int] = {"tune_runs": 0, "cache_hits": 0, "candidates_tested": 0, "fallbacks": 0}


def get_autotune_stats() -> dict[str, int]:
    with _AUTOTUNE_LOCK:
        return dict(_AUTOTUNE_STATS)


def reset_autotune_stats() -> None:
    with _AUTOTUNE_LOCK:
        for k in _AUTOTUNE_STATS:
            _AUTOTUNE_STATS[k] = 0


def _autotune_cache_path() -> Path:
    custom = os.environ.get("MAGI2_AUTOTUNE_CACHE", "").strip()
    if custom:
        return Path(custom)
    return Path.home() / ".cache/magi2_fitq/triton_autotune_v1.json"


def _load_autotune_cache_locked() -> None:
    global _AUTOTUNE_CACHE_LOADED
    if _AUTOTUNE_CACHE_LOADED:
        return
    _AUTOTUNE_CACHE_LOADED = True
    for p in (_autotune_cache_path(), Path("/tmp/magi2_fitq_triton_autotune_v1.json")):
        try:
            if p.is_file():
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    for k, v in doc.items():
                        if isinstance(v, list) and len(v) == 5 and all(isinstance(x, int) for x in v):
                            _AUTOTUNE_CACHE[str(k)] = (v[0], v[1], v[2], v[3], v[4])
                    return
        except Exception:
            continue


def _save_autotune_cache_locked() -> None:
    payload = json.dumps({k: list(v) for k, v in _AUTOTUNE_CACHE.items()}, indent=2, sort_keys=True)
    for p in (_autotune_cache_path(), Path("/tmp/magi2_fitq_triton_autotune_v1.json")):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, p)
            return
        except OSError:
            continue


def _routed_rows_bucket(t_total: int, num_experts: int) -> str:
    avg = float(t_total) / float(max(1, num_experts))
    if avg <= 16.0:
        return "le16"
    if avg <= 64.0:
        return "le64"
    if avg <= 256.0:
        return "le256"
    if avg <= 1024.0:
        return "le1024"
    return "gt1024"


def _experts_bucket(num_experts: int) -> str:
    if num_experts <= 1:
        return "e1"
    if num_experts <= 16:
        return "le16"
    if num_experts <= 64:
        return "le64"
    if num_experts <= 256:
        return "le256"
    return "gt256"


def _make_autotune_key(
    device: torch.device,
    proj_kind: str,
    n_out: int,
    k_in: int,
    num_experts: int,
    has_gather: bool,
    out_dtype: torch.dtype,
    t_total: int,
) -> str:
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    cc = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    triton_ver = getattr(triton, "__version__", "none") if _HAS_TRITON else "none"
    bucket = _routed_rows_bucket(t_total, num_experts)
    return "|".join(
        [
            gpu_name,
            f"sm{cc[0]}{cc[1]}",
            f"triton={triton_ver}",
            f"torch={torch.__version__}",
            proj_kind,
            f"N={n_out}",
            f"K={k_in}",
            f"Eb={_experts_bucket(num_experts)}",
            f"g={int(has_gather)}",
            str(out_dtype),
            bucket,
        ]
    )


def _build_tile_metadata(
    counts: torch.Tensor,
    block_m: int,
    t_total: int,
    num_experts: int,
    n_out: int,
    block_n: int,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Build exact `(cu_tiles, grid)` for a given `block_m` & `block_n` (prevents BLOCK_M tile mismatch!)."""
    tiles_per_expert = (counts + block_m - 1) // block_m
    cu_tiles = torch.zeros(num_experts + 1, device=counts.device, dtype=torch.int32)
    cu_tiles[1:] = torch.cumsum(tiles_per_expert, dim=0, dtype=torch.int32)
    max_m_tiles = (t_total + block_m - 1) // block_m + num_experts
    n_tiles = (n_out + block_n - 1) // block_n
    return cu_tiles, (int(max_m_tiles), int(n_tiles))


def _select_or_autotune_tile_config(
    *,
    device: torch.device,
    autotune: bool,
    proj_kind: str,
    legacy_cfg: TileConfig,
    candidates: tuple[TileConfig, ...],
    n_out: int,
    k_in: int,
    num_experts: int,
    has_gather: bool,
    out_dtype: torch.dtype,
    t_total: int,
    run_fn: Callable[[TileConfig], torch.Tensor],
) -> tuple[TileConfig, Optional[torch.Tensor]]:
    """Select tile config, running verified Python-wrapper autotuning ONLY when `autotune=True`."""
    if not autotune or device.type != "cuda":
        return legacy_cfg, None
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return legacy_cfg, None

    key = _make_autotune_key(device, proj_kind, n_out, k_in, num_experts, has_gather, out_dtype, t_total)
    with _AUTOTUNE_LOCK:
        _load_autotune_cache_locked()
        cached = _AUTOTUNE_CACHE.get(key)
        if cached is not None:
            _AUTOTUNE_STATS["cache_hits"] += 1
            return cached, None

    # Serialize one-time tuning per process so concurrent multi-GPU worker threads never
    # duplicate JIT compilation or race writing the same autotune key.
    with _AUTOTUNE_TUNE_LOCK:
        with _AUTOTUNE_LOCK:
            cached = _AUTOTUNE_CACHE.get(key)
            if cached is not None:
                _AUTOTUNE_STATS["cache_hits"] += 1
                return cached, None

        # Benchmark baseline `legacy_cfg` FIRST so we have exact reference output & latency floor!
        with torch.cuda.device(device):
            def _measure(cfg: TileConfig) -> tuple[float, torch.Tensor]:
                out_w = run_fn(cfg)
                ev_w = torch.cuda.Event()
                ev_w.record()
                ev_w.synchronize()
                times: list[float] = []
                for _ in range(3):
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    _ = run_fn(cfg)
                    ev1.record()
                    ev1.synchronize()
                    times.append(float(ev0.elapsed_time(ev1)))
                times.sort()
                return times[len(times) // 2], out_w

            best_cfg = legacy_cfg
            try:
                base_ms, ref_out = _measure(legacy_cfg)
            except Exception as exc:
                with _AUTOTUNE_LOCK:
                    _AUTOTUNE_STATS["fallbacks"] += 1
                logging.warning("Triton autotune baseline failed for %s (%s); keeping legacy config", proj_kind, exc)
                return legacy_cfg, None

            best_ms = base_ms
            ref_f32 = ref_out.float()
            tested = 1
            for cand in candidates:
                if cand == legacy_cfg:
                    continue
                tested += 1
                try:
                    cand_ms, cand_out = _measure(cand)
                    if not bool(torch.isfinite(cand_out).all()):
                        continue
                    if not torch.allclose(cand_out.float(), ref_f32, atol=5e-2, rtol=5e-2):
                        continue
                    # Require >=2% measured improvement over current best before replacing legacy
                    if cand_ms < best_ms * 0.98:
                        best_ms = cand_ms
                        best_cfg = cand
                except Exception:
                    continue

        with _AUTOTUNE_LOCK:
            _AUTOTUNE_CACHE[key] = best_cfg
            _AUTOTUNE_STATS["tune_runs"] += 1
            _AUTOTUNE_STATS["candidates_tested"] += tested
            _save_autotune_cache_locked()
        return best_cfg, ref_out


def route_head_tokens_chunked(
    x_h: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: Optional[torch.Tensor],
    *,
    top_k: int,
    route_scale: float,
    score_func: Literal["sigmoid", "softmax"] = "sigmoid",
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    stable_sort: bool = False,
    route_chunk_tokens: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bounded-VRAM chunked FP32 routing for one head (`x_h [S, D]`).

    Computes FP32 router logits and top-k selection in token chunks of `route_chunk_tokens`
    (keeping router logits peak bounded, e.g. <= 16 MiB at 16k tokens x 256 experts),
    accumulates expert counts via zero-sync `index_add_` (avoiding `torch.bincount`'s
    implicit CUDA->CPU sync), and sorts once globally with narrow int16/int32 radix keys.
    """
    if score_func not in ("sigmoid", "softmax"):
        raise ValueError(f"Unsupported routing score_func: {score_func!r}")
    s_len = int(x_h.shape[0])
    num_experts = int(router_weight.shape[0])
    k_val = int(top_k)
    if s_len == 0 or k_val <= 0:
        return (
            torch.empty((0,), device=x_h.device, dtype=torch.int32),
            torch.empty((0,), device=x_h.device, dtype=torch.float32),
            torch.zeros((num_experts + 1,), device=x_h.device, dtype=torch.int64),
        )

    chunk_size = max(1, int(route_chunk_tokens)) if int(route_chunk_tokens) > 0 else s_len
    sort_key_dtype = torch.int16 if num_experts <= 32767 else torch.int32
    total_routed = s_len * k_val
    all_sort_keys = torch.empty((total_routed,), device=x_h.device, dtype=sort_key_dtype)
    all_probs = torch.empty((total_routed,), device=x_h.device, dtype=torch.float32)
    counts_i32 = torch.zeros((num_experts,), device=x_h.device, dtype=torch.int32)
    one_scalar = torch.ones((1,), device=x_h.device, dtype=torch.int32)

    rw_f32_t = router_weight.float().t()
    eb_f32 = None if expert_bias is None else expert_bias.float().unsqueeze(0)
    scale_f = float(route_scale)

    for t0 in range(0, s_len, chunk_size):
        t1 = min(t0 + chunk_size, s_len)
        logits = torch.matmul(x_h[t0:t1].float(), rw_f32_t)  # [c_len, E]
        if score_func == "sigmoid":
            scores = torch.sigmoid(logits)
        else:
            scores = F.softmax(logits, dim=-1)
        choice_scores = scores + eb_f32 if eb_f32 is not None else scores
        topk_ids = torch.topk(choice_scores, k=k_val, dim=-1).indices  # [c_len, K] int64
        topk_probs = scores.gather(-1, topk_ids)
        if route_norm:
            denom = topk_probs.sum(dim=-1, keepdim=True).clamp_min(norm_eps)
            topk_probs = topk_probs / denom
        topk_probs = topk_probs * scale_f

        flat_chunk_ids = topk_ids.reshape(-1)
        counts_i32.index_add_(0, flat_chunk_ids, one_scalar.expand_as(flat_chunk_ids))
        r0 = t0 * k_val
        r1 = t1 * k_val
        all_sort_keys[r0:r1] = flat_chunk_ids.to(sort_key_dtype)
        all_probs[r0:r1] = topk_probs.reshape(-1).float()
        del logits, scores, choice_scores, topk_ids, topk_probs, flat_chunk_ids

    del rw_f32_t, eb_f32, one_scalar
    order = torch.argsort(all_sort_keys, stable=bool(stable_sort))
    del all_sort_keys
    gather_ids = torch.div(order, k_val, rounding_mode="floor").to(torch.int32)
    probs_sorted = all_probs[order].float()
    del order, all_probs
    offsets = torch.zeros((num_experts + 1,), device=x_h.device, dtype=torch.int64)
    offsets[1:] = counts_i32.to(torch.int64).cumsum(0)
    return gather_ids, probs_sorted, offsets


def route_head_tokens(
    x_h: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: Optional[torch.Tensor],
    *,
    top_k: int,
    route_scale: float,
    score_func: Literal["sigmoid", "softmax"] = "sigmoid",
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    stable_sort: bool = False,
    route_chunk_tokens: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 routing for one head (`x_h [S, D]`) returning `(gather_ids, probs_sorted, expert_offsets)`.

    Matches FlashInfer `multi_head_latent_moe` & SandAI MAGI-2:
    - `expert_bias` steers top-k selection only; routing weights use unbiased scores.
    - Supports `sigmoid` (default) or `softmax` scoring and optional L1 normalization (`route_norm`).
    - Automatically delegates to `route_head_tokens_chunked` for large sequences (`S > 32,768`) to
      bound router logits VRAM, and uses zero-sync `index_add_` + narrow int16/int32 sort keys.
    """
    if score_func not in ("sigmoid", "softmax"):
        raise ValueError(f"Unsupported routing score_func: {score_func!r}")
    s_len = int(x_h.shape[0])
    num_experts = int(router_weight.shape[0])
    k_val = int(top_k)
    if s_len == 0 or k_val <= 0:
        return (
            torch.empty((0,), device=x_h.device, dtype=torch.int32),
            torch.empty((0,), device=x_h.device, dtype=torch.float32),
            torch.zeros((num_experts + 1,), device=x_h.device, dtype=torch.int64),
        )
    chunk_lim = int(route_chunk_tokens)
    if chunk_lim > 0 and s_len > max(32768, chunk_lim):
        return route_head_tokens_chunked(
            x_h,
            router_weight,
            expert_bias,
            top_k=k_val,
            route_scale=route_scale,
            score_func=score_func,
            route_norm=route_norm,
            norm_eps=norm_eps,
            stable_sort=stable_sort,
            route_chunk_tokens=chunk_lim,
        )

    logits = torch.matmul(x_h.float(), router_weight.float().t())  # [S, E]
    if score_func == "sigmoid":
        scores = torch.sigmoid(logits)
    else:
        scores = F.softmax(logits, dim=-1)
    choice_scores = scores + expert_bias.float().unsqueeze(0) if expert_bias is not None else scores
    topk_ids = torch.topk(choice_scores, k=k_val, dim=-1).indices  # [S, K] int64
    topk_probs = scores.gather(-1, topk_ids)
    if route_norm:
        denom = topk_probs.sum(dim=-1, keepdim=True).clamp_min(norm_eps)
        topk_probs = topk_probs / denom
    topk_probs = topk_probs * float(route_scale)

    flat_ids = topk_ids.reshape(-1)  # [S*K] int64
    flat_probs = topk_probs.reshape(-1)
    del logits, scores, choice_scores, topk_ids, topk_probs

    ones = torch.ones((1,), device=x_h.device, dtype=torch.int32).expand_as(flat_ids)
    counts = torch.zeros((num_experts,), device=x_h.device, dtype=torch.int32).index_add_(0, flat_ids, ones).to(
        torch.int64
    )
    sort_keys = flat_ids.to(torch.int16 if num_experts <= 32767 else torch.int32)
    del flat_ids, ones
    order = torch.argsort(sort_keys, stable=bool(stable_sort))
    del sort_keys
    gather_ids = torch.div(order, k_val, rounding_mode="floor").to(torch.int32)
    probs_sorted = flat_probs[order].float()
    del order, flat_probs
    offsets = torch.zeros((num_experts + 1,), device=x_h.device, dtype=torch.int64)
    offsets[1:] = counts.cumsum(0)
    return gather_ids, probs_sorted, offsets


def route_head_tokens_with_order(
    x_h: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: Optional[torch.Tensor],
    *,
    top_k: int,
    route_scale: float,
    score_func: Literal["sigmoid", "softmax"] = "sigmoid",
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    stable_sort: bool = False,
    route_chunk_tokens: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same exact FP32 routing as `route_head_tokens`, also returning `(order, topk_probs [S, K])`
    for lock-free Triton weighted-sum scatter in Mode C."""
    if score_func not in ("sigmoid", "softmax"):
        raise ValueError(f"Unsupported routing score_func: {score_func!r}")
    s_len = int(x_h.shape[0])
    num_experts = int(router_weight.shape[0])
    k_val = int(top_k)
    if s_len == 0 or k_val <= 0:
        return (
            torch.empty((0,), device=x_h.device, dtype=torch.int32),
            torch.empty((0,), device=x_h.device, dtype=torch.float32),
            torch.zeros((num_experts + 1,), device=x_h.device, dtype=torch.int64),
            torch.empty((0,), device=x_h.device, dtype=torch.int64),
            torch.empty((0, max(0, k_val)), device=x_h.device, dtype=torch.float32),
        )
    chunk_lim = int(route_chunk_tokens)
    sort_key_dtype = torch.int16 if num_experts <= 32767 else torch.int32
    if chunk_lim > 0 and s_len > max(32768, chunk_lim):
        total_routed = s_len * k_val
        all_sort_keys = torch.empty((total_routed,), device=x_h.device, dtype=sort_key_dtype)
        all_probs = torch.empty((total_routed,), device=x_h.device, dtype=torch.float32)
        counts_i32 = torch.zeros((num_experts,), device=x_h.device, dtype=torch.int32)
        one_scalar = torch.ones((1,), device=x_h.device, dtype=torch.int32)
        rw_f32_t = router_weight.float().t()
        eb_f32 = None if expert_bias is None else expert_bias.float().unsqueeze(0)
        scale_f = float(route_scale)
        for t0 in range(0, s_len, chunk_lim):
            t1 = min(t0 + chunk_lim, s_len)
            logits = torch.matmul(x_h[t0:t1].float(), rw_f32_t)
            scores = torch.sigmoid(logits) if score_func == "sigmoid" else F.softmax(logits, dim=-1)
            choice_scores = scores + eb_f32 if eb_f32 is not None else scores
            topk_ids = torch.topk(choice_scores, k=k_val, dim=-1).indices
            tp = scores.gather(-1, topk_ids)
            if route_norm:
                tp = tp / tp.sum(dim=-1, keepdim=True).clamp_min(norm_eps)
            tp = tp * scale_f
            flat_chunk_ids = topk_ids.reshape(-1)
            counts_i32.index_add_(0, flat_chunk_ids, one_scalar.expand_as(flat_chunk_ids))
            r0, r1 = t0 * k_val, t1 * k_val
            all_sort_keys[r0:r1] = flat_chunk_ids.to(sort_key_dtype)
            all_probs[r0:r1] = tp.reshape(-1).float()
            del logits, scores, choice_scores, topk_ids, tp, flat_chunk_ids
        del rw_f32_t, eb_f32, one_scalar
        order = torch.argsort(all_sort_keys, stable=bool(stable_sort))
        del all_sort_keys
        gather_ids = torch.div(order, k_val, rounding_mode="floor").to(torch.int32)
        probs_sorted = all_probs[order].float()
        topk_probs_2d = all_probs.view(s_len, k_val)
        offsets = torch.zeros((num_experts + 1,), device=x_h.device, dtype=torch.int64)
        offsets[1:] = counts_i32.to(torch.int64).cumsum(0)
        return gather_ids, probs_sorted, offsets, order, topk_probs_2d

    logits = torch.matmul(x_h.float(), router_weight.float().t())
    scores = torch.sigmoid(logits) if score_func == "sigmoid" else F.softmax(logits, dim=-1)
    choice_scores = scores + expert_bias.float().unsqueeze(0) if expert_bias is not None else scores
    topk_ids = torch.topk(choice_scores, k=k_val, dim=-1).indices
    topk_probs = scores.gather(-1, topk_ids)
    if route_norm:
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(norm_eps)
    topk_probs = (topk_probs * float(route_scale)).contiguous().float()
    flat_ids = topk_ids.reshape(-1)
    flat_probs = topk_probs.reshape(-1)
    del logits, scores, choice_scores, topk_ids

    ones = torch.ones((1,), device=x_h.device, dtype=torch.int32).expand_as(flat_ids)
    counts = torch.zeros((num_experts,), device=x_h.device, dtype=torch.int32).index_add_(0, flat_ids, ones).to(
        torch.int64
    )
    sort_keys = flat_ids.to(sort_key_dtype)
    del flat_ids, ones
    order = torch.argsort(sort_keys, stable=bool(stable_sort))
    del sort_keys
    gather_ids = torch.div(order, k_val, rounding_mode="floor").to(torch.int32)
    probs_sorted = flat_probs[order].float()
    offsets = torch.zeros((num_experts + 1,), device=x_h.device, dtype=torch.int64)
    offsets[1:] = counts.cumsum(0)
    return gather_ids, probs_sorted, offsets, order, topk_probs


def grouped_int8_gemm_eager(
    a_i8: torch.Tensor,
    x_scale: torch.Tensor,
    w_s8: torch.Tensor,
    w_eff_scale: torch.Tensor,
    gather_ids: Optional[torch.Tensor],
    expert_offsets: torch.Tensor,
    *,
    rem_centre: float = 0.0,
    sum_a: Optional[torch.Tensor] = None,
    w_raw_eff_scale: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact reference Grouped INT8 GEMM (CPU & CUDA safe): `Y[t, n] = (A[src] @ W[e]^T) * x_scale[src] * w_scale[e, n]`.

    Args:
        a_i8: `[S_in, K]` int8 activations (indexed by `gather_ids` if provided, else already sorted `[T, K]`).
        x_scale: `[S_in]` float32 per-token activation scales.
        w_s8: `[E, N, K]` int8 decoded weights (zero-centre centered for 13/15 FITQ 2.0 codes).
        w_eff_scale: `[E, N]` float32 effective row scales (`s_row * unit * scale_mult`).
        gather_ids: optional `[T]` int32 row indices into `a_i8`/`x_scale`. If None, `a_i8` has length `T`.
        expert_offsets: `[E + 1]` int64 CSR offsets over `[0..T]`.
        rem_centre: non-zero only for `fq5`/`fq5p5` (`-0.5`); zero for all 13 zero-centre FITQ 2.0 codes.
    """
    t_total = int(expert_offsets[-1].item())
    num_experts, n_out, _ = w_s8.shape
    out = torch.empty((t_total, n_out), device=a_i8.device, dtype=out_dtype)
    if t_total == 0:
        return out

    counts = expert_offsets.diff().tolist()
    offsets = expert_offsets.tolist()
    use_rem = rem_centre != 0.0 and sum_a is not None
    raw_scale = w_eff_scale if w_raw_eff_scale is None else w_raw_eff_scale

    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        start = offsets[e]
        stop = start + cnt
        if gather_ids is not None:
            idx = gather_ids[start:stop].long()
            a_blk = a_i8.index_select(0, idx)
            xs_blk = x_scale.index_select(0, idx)
            sa_blk = sum_a.index_select(0, idx) if use_rem else None
        else:
            a_blk = a_i8[start:stop]
            xs_blk = x_scale[start:stop]
            sa_blk = sum_a[start:stop] if use_rem else None

        # Exact integer dot product in int32 -> float32 scaling (matches FORMAT.md §2.2).
        acc_f32 = torch.matmul(a_blk.to(torch.float32), w_s8[e].to(torch.float32).t())
        y_blk = acc_f32 * xs_blk[:, None] * w_eff_scale[e][None, :]
        if use_rem and sa_blk is not None:
            y_blk = y_blk - (float(rem_centre) * sa_blk.float() * xs_blk)[:, None] * raw_scale[e][None, :]
        out[start:stop] = y_blk.to(out_dtype)
    return out


if _HAS_TRITON:

    @triton.jit
    def _binary_search_expert(
        cu_tiles_ptr,
        tile_id,
        num_experts,
        LOG2_EXPERTS: tl.constexpr,
    ):
        lo = 0
        hi = num_experts
        for _ in tl.static_range(0, LOG2_EXPERTS + 1):
            mid = (lo + hi + 1) // 2
            below = tl.load(cu_tiles_ptr + mid) <= tile_id
            lo = tl.where(below, mid, lo)
            hi = tl.where(below, hi, mid - 1)
        return lo

    @triton.jit
    def _grouped_int8_gemm_kernel(
        a_ptr,
        xs_ptr,
        w_ptr,
        ws_ptr,
        out_ptr,
        gather_ptr,
        offsets_ptr,
        cu_tiles_ptr,
        stride_a_m,
        stride_a_k,
        stride_w_e,
        stride_w_n,
        stride_w_k,
        stride_ws_e,
        stride_ws_n,
        stride_out_m,
        stride_out_n,
        N,
        K,
        num_experts,
        HAS_GATHER: tl.constexpr,
        LOG2_EXPERTS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        total_m_tiles = tl.load(cu_tiles_ptr + num_experts)
        if pid_m >= total_m_tiles:
            return

        expert_id = _binary_search_expert(cu_tiles_ptr, pid_m, num_experts, LOG2_EXPERTS)
        expert_i64 = expert_id.to(tl.int64)
        tile_in_e = (pid_m - tl.load(cu_tiles_ptr + expert_id)).to(tl.int64)
        t_start = tl.load(offsets_ptr + expert_id).to(tl.int64) + tile_in_e * BLOCK_M
        t_end = tl.load(offsets_ptr + expert_id + 1).to(tl.int64)
        m_valid = tl.minimum(t_start + BLOCK_M, t_end) - t_start

        offs_m = tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < m_valid
        mask_n = offs_n < N

        out_row_idx = t_start + offs_m
        if HAS_GATHER:
            src_rows = tl.load(gather_ptr + out_row_idx, mask=mask_m, other=0).to(tl.int64)
        else:
            src_rows = out_row_idx.to(tl.int64)

        xs = tl.load(xs_ptr + src_rows, mask=mask_m, other=0.0).to(tl.float32)
        ws = tl.load(
            ws_ptr + expert_i64 * stride_ws_e + offs_n * stride_ws_n,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int32)
        for k0 in tl.range(0, K, BLOCK_K):
            k_offs = k0 + offs_k
            mask_k = k_offs < K
            a_blk = tl.load(
                a_ptr + src_rows[:, None] * stride_a_m + k_offs[None, :] * stride_a_k,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0,
            )
            # Load W[e, N, K] transposed as [BLOCK_K, BLOCK_N] for int8 x int8 -> int32 tl.dot.
            w_blk = tl.load(
                w_ptr
                + expert_i64 * stride_w_e
                + offs_n[None, :] * stride_w_n
                + k_offs[:, None] * stride_w_k,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0,
            )
            acc = tl.dot(a_blk, w_blk, acc, out_dtype=tl.int32)

        y = acc.to(tl.float32) * xs[:, None] * ws[None, :]
        tl.store(
            out_ptr + out_row_idx[:, None] * stride_out_m + offs_n[None, :] * stride_out_n,
            y.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _grouped_int8_gemm_swiglu7_kernel(
        a_ptr,
        xs_ptr,
        w_ptr,
        ws_ptr,
        out_ptr,
        gather_ptr,
        offsets_ptr,
        cu_tiles_ptr,
        stride_a_m,
        stride_a_k,
        stride_w_e,
        stride_w_n,
        stride_w_k,
        stride_ws_e,
        stride_ws_n,
        stride_out_m,
        stride_out_n,
        I,
        K,
        num_experts,
        swiglu_alpha,
        swiglu_limit,
        swiglu_bias,
        HAS_GATHER: tl.constexpr,
        LOG2_EXPERTS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused chunked gate+up INT8 GEMM -> FP32 rescale -> clamped SwiGLU7 -> out_dtype.

        Reads `a_blk` ONCE for both gate `[0..I)` and up `[I..2I)` and writes `hidden [T, I]` directly,
        eliminating the entire FP32 `gate_up [T, 2I]` VRAM round-trip and 6 eager PyTorch SwiGLU kernels.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        total_m_tiles = tl.load(cu_tiles_ptr + num_experts)
        if pid_m >= total_m_tiles:
            return

        expert_id = _binary_search_expert(cu_tiles_ptr, pid_m, num_experts, LOG2_EXPERTS)
        expert_i64 = expert_id.to(tl.int64)
        tile_in_e = (pid_m - tl.load(cu_tiles_ptr + expert_id)).to(tl.int64)
        t_start = tl.load(offsets_ptr + expert_id).to(tl.int64) + tile_in_e * BLOCK_M
        t_end = tl.load(offsets_ptr + expert_id + 1).to(tl.int64)
        m_valid = tl.minimum(t_start + BLOCK_M, t_end) - t_start

        offs_m = tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_n_u = I + offs_n
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < m_valid
        mask_n = offs_n < I

        out_row_idx = t_start + offs_m
        if HAS_GATHER:
            src_rows = tl.load(gather_ptr + out_row_idx, mask=mask_m, other=0).to(tl.int64)
        else:
            src_rows = out_row_idx.to(tl.int64)

        xs = tl.load(xs_ptr + src_rows, mask=mask_m, other=0.0).to(tl.float32)
        ws_g = tl.load(
            ws_ptr + expert_i64 * stride_ws_e + offs_n * stride_ws_n,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
        ws_u = tl.load(
            ws_ptr + expert_i64 * stride_ws_e + offs_n_u * stride_ws_n,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)

        acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int32)
        acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int32)
        w_e_base = w_ptr + expert_i64 * stride_w_e
        for k0 in tl.range(0, K, BLOCK_K):
            k_offs = k0 + offs_k
            mask_k = k_offs < K
            a_blk = tl.load(
                a_ptr + src_rows[:, None] * stride_a_m + k_offs[None, :] * stride_a_k,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0,
            )
            wg_blk = tl.load(
                w_e_base + offs_n[None, :] * stride_w_n + k_offs[:, None] * stride_w_k,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0,
            )
            acc_g = tl.dot(a_blk, wg_blk, acc_g, out_dtype=tl.int32)
            wu_blk = tl.load(
                w_e_base + offs_n_u[None, :] * stride_w_n + k_offs[:, None] * stride_w_k,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0,
            )
            acc_u = tl.dot(a_blk, wu_blk, acc_u, out_dtype=tl.int32)

        g = acc_g.to(tl.float32) * xs[:, None] * ws_g[None, :]
        u = acc_u.to(tl.float32) * xs[:, None] * ws_u[None, :]
        g_c = tl.minimum(g, swiglu_limit)
        u_c = tl.minimum(tl.maximum(u, -swiglu_limit), swiglu_limit)
        hid = g_c * tl.sigmoid(swiglu_alpha * g_c) * (u_c + swiglu_bias)
        tl.store(
            out_ptr + out_row_idx[:, None] * stride_out_m + offs_n[None, :] * stride_out_n,
            hid.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


def will_use_triton_grouped_int8(
    device: torch.device,
    *,
    rem_centre: float,
    n_out: int,
    k_in: int,
) -> bool:
    """Single source of truth for whether `grouped_int8_gemm` launches Triton vs eager fallback."""
    return (
        _HAS_TRITON
        and device.type == "cuda"
        and rem_centre == 0.0
        and (k_in % 16) == 0
        and (n_out % 16) == 0
        and torch.cuda.get_device_capability(device) >= (8, 0)
    )


def grouped_int8_gemm(
    a_i8: torch.Tensor,
    x_scale: torch.Tensor,
    w_s8: torch.Tensor,
    w_eff_scale: torch.Tensor,
    gather_ids: Optional[torch.Tensor],
    expert_offsets: torch.Tensor,
    *,
    rem_centre: float = 0.0,
    sum_a: Optional[torch.Tensor] = None,
    w_raw_eff_scale: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
    t_total: Optional[int] = None,
    autotune: bool = False,
) -> torch.Tensor:
    """Dispatch Grouped INT8 GEMM to Triton on CUDA (when zero-centre) or exact eager fallback."""
    t_total = int(expert_offsets[-1].item()) if t_total is None else int(t_total)
    num_experts, n_out, k_in = w_s8.shape
    if (
        a_i8.device != w_s8.device
        or a_i8.device != x_scale.device
        or a_i8.device != w_eff_scale.device
        or a_i8.device != expert_offsets.device
        or (gather_ids is not None and gather_ids.device != a_i8.device)
    ):
        raise ValueError(
            f"All grouped_int8_gemm inputs must reside on the same device (got a_i8={a_i8.device}, w_s8={w_s8.device})"
        )

    can_use_triton = (
        will_use_triton_grouped_int8(a_i8.device, rem_centre=rem_centre, n_out=n_out, k_in=k_in)
        and w_s8.is_cuda
        and a_i8.dtype == torch.int8
        and w_s8.dtype == torch.int8
        and t_total > 0
    )
    if not can_use_triton:
        return grouped_int8_gemm_eager(
            a_i8,
            x_scale,
            w_s8,
            w_eff_scale,
            gather_ids,
            expert_offsets,
            rem_centre=rem_centre,
            sum_a=sum_a,
            w_raw_eff_scale=w_raw_eff_scale,
            out_dtype=out_dtype,
        )

    a_i8 = a_i8.contiguous()
    x_scale = x_scale.contiguous()
    w_s8 = w_s8.contiguous()
    w_eff_scale = w_eff_scale.contiguous()
    expert_offsets = expert_offsets.contiguous()
    if gather_ids is not None:
        gather_ids = gather_ids.contiguous()

    with torch.cuda.device(a_i8.device):
        counts = expert_offsets.diff()
        # Bucket LOG2_EXPERTS to 9 for all typical expert counts (<=512) so variable-size slices
        # reuse ONE compiled Triton kernel per (device, HAS_GATHER, out_dtype) without JIT races.
        log2_e = 9 if num_experts <= 512 else max(1, math.ceil(math.log2(num_experts + 1)))
        has_gather = gather_ids is not None
        g_ptr = gather_ids if gather_ids is not None else expert_offsets
        proj_kind = "w13_unfused" if has_gather else "w2"

        def _launch(cfg: TileConfig) -> torch.Tensor:
            bm, bn, bk, warps, stages = cfg
            out_buf = torch.empty((t_total, n_out), device=a_i8.device, dtype=out_dtype)
            cu_tiles, grid = _build_tile_metadata(counts, bm, t_total, num_experts, n_out, bn)
            _grouped_int8_gemm_kernel[grid](
                a_i8,
                x_scale,
                w_s8,
                w_eff_scale,
                out_buf,
                g_ptr,
                expert_offsets,
                cu_tiles,
                a_i8.stride(0),
                a_i8.stride(1),
                w_s8.stride(0),
                w_s8.stride(1),
                w_s8.stride(2),
                w_eff_scale.stride(0),
                w_eff_scale.stride(1),
                out_buf.stride(0),
                out_buf.stride(1),
                n_out,
                k_in,
                num_experts,
                HAS_GATHER=has_gather,
                LOG2_EXPERTS=log2_e,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                num_stages=stages,
                num_warps=warps,
            )
            return out_buf

        chosen_cfg, precomputed = _select_or_autotune_tile_config(
            device=a_i8.device,
            autotune=bool(autotune),
            proj_kind=proj_kind,
            legacy_cfg=LEGACY_GEMM_CONFIG,
            candidates=HIGH_VRAM_GEMM_CONFIGS,
            n_out=n_out,
            k_in=k_in,
            num_experts=num_experts,
            has_gather=has_gather,
            out_dtype=out_dtype,
            t_total=t_total,
            run_fn=_launch,
        )
        out = precomputed if precomputed is not None else _launch(chosen_cfg)
    return out


def grouped_int8_gemm_swiglu7(
    a_i8: torch.Tensor,
    x_scale: torch.Tensor,
    w13_s8: torch.Tensor,
    w13_eff_scale: torch.Tensor,
    gather_ids: Optional[torch.Tensor],
    expert_offsets: torch.Tensor,
    *,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    rem_centre: float = 0.0,
    sum_a: Optional[torch.Tensor] = None,
    w_raw_eff_scale: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    t_total: Optional[int] = None,
    autotune: bool = False,
) -> torch.Tensor:
    """Fused chunked `w13` Grouped INT8 GEMM + SwiGLU7 returning `[T, I]` in `out_dtype`.

    Uses `_grouped_int8_gemm_swiglu7_kernel` on CUDA SM80+ when zero-centre (`rem_centre == 0.0`),
    otherwise falls back cleanly to exact `grouped_int8_gemm` + `swiglu7_pair`.
    """
    t_total = int(expert_offsets[-1].item()) if t_total is None else int(t_total)
    num_experts, two_i, k_in = w13_s8.shape
    if (two_i % 2) != 0:
        raise ValueError(f"grouped_int8_gemm_swiglu7 requires even N=2*I, got {two_i}")
    d_expert = two_i // 2
    if (
        a_i8.device != w13_s8.device
        or a_i8.device != x_scale.device
        or a_i8.device != w13_eff_scale.device
        or a_i8.device != expert_offsets.device
        or (gather_ids is not None and gather_ids.device != a_i8.device)
    ):
        raise ValueError(
            f"All grouped_int8_gemm_swiglu7 inputs must reside on the same device "
            f"(got a_i8={a_i8.device}, w13_s8={w13_s8.device})"
        )

    can_use_triton = (
        will_use_triton_grouped_int8(a_i8.device, rem_centre=rem_centre, n_out=d_expert, k_in=k_in)
        and w13_s8.is_cuda
        and a_i8.dtype == torch.int8
        and w13_s8.dtype == torch.int8
        and t_total > 0
    )
    if not can_use_triton:
        from ..model.mhc import swiglu7_pair

        gu = grouped_int8_gemm(
            a_i8,
            x_scale,
            w13_s8,
            w13_eff_scale,
            gather_ids,
            expert_offsets,
            rem_centre=rem_centre,
            sum_a=sum_a,
            w_raw_eff_scale=w_raw_eff_scale,
            out_dtype=torch.float32,
            t_total=t_total,
        )
        g_part, u_part = gu.chunk(2, dim=-1)
        return swiglu7_pair(
            g_part, u_part, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias
        ).to(out_dtype)

    a_i8 = a_i8.contiguous()
    x_scale = x_scale.contiguous()
    w13_s8 = w13_s8.contiguous()
    w13_eff_scale = w13_eff_scale.contiguous()
    expert_offsets = expert_offsets.contiguous()
    if gather_ids is not None:
        gather_ids = gather_ids.contiguous()

    with torch.cuda.device(a_i8.device):
        counts = expert_offsets.diff()
        log2_e = 9 if num_experts <= 512 else max(1, math.ceil(math.log2(num_experts + 1)))
        has_gather = gather_ids is not None
        g_ptr = gather_ids if gather_ids is not None else expert_offsets

        def _launch_fused(cfg: TileConfig) -> torch.Tensor:
            bm, bn, bk, warps, stages = cfg
            out_buf = torch.empty((t_total, d_expert), device=a_i8.device, dtype=out_dtype)
            cu_tiles, grid = _build_tile_metadata(counts, bm, t_total, num_experts, d_expert, bn)
            _grouped_int8_gemm_swiglu7_kernel[grid](
                a_i8,
                x_scale,
                w13_s8,
                w13_eff_scale,
                out_buf,
                g_ptr,
                expert_offsets,
                cu_tiles,
                a_i8.stride(0),
                a_i8.stride(1),
                w13_s8.stride(0),
                w13_s8.stride(1),
                w13_s8.stride(2),
                w13_eff_scale.stride(0),
                w13_eff_scale.stride(1),
                out_buf.stride(0),
                out_buf.stride(1),
                d_expert,
                k_in,
                num_experts,
                float(swiglu_alpha),
                float(swiglu_limit),
                float(swiglu_bias),
                HAS_GATHER=has_gather,
                LOG2_EXPERTS=log2_e,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                num_stages=stages,
                num_warps=warps,
            )
            return out_buf

        chosen_cfg, precomputed = _select_or_autotune_tile_config(
            device=a_i8.device,
            autotune=bool(autotune),
            proj_kind="w13_fused_swiglu7",
            legacy_cfg=LEGACY_FUSED_SWIGLU_CONFIG,
            candidates=HIGH_VRAM_FUSED_SWIGLU_CONFIGS,
            n_out=d_expert,
            k_in=k_in,
            num_experts=num_experts,
            has_gather=has_gather,
            out_dtype=out_dtype,
            t_total=t_total,
            run_fn=_launch_fused,
        )
        out = precomputed if precomputed is not None else _launch_fused(chosen_cfg)
    return out


if _HAS_TRITON:

    @triton.jit
    def _moe_weighted_sum_kernel(
        y_ptr,
        place_ptr,
        probs_ptr,
        out_ptr,
        stride_y_m,
        stride_out_m,
        D: tl.constexpr,
        TOP_K: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Lock-free gather-weighted sum: `out[token, d] = sum_{j=0..TOP_K-1} y[place[token, j], d] * probs[token, j]`."""
        tok = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BD + tl.arange(0, BD)
        mask_d = col < D
        acc = tl.zeros((BD,), dtype=tl.float32)
        for j in tl.static_range(0, TOP_K):
            row = tl.load(place_ptr + tok * TOP_K + j).to(tl.int64)
            w = tl.load(probs_ptr + tok * TOP_K + j).to(tl.float32)
            val = tl.load(y_ptr + row * stride_y_m + col, mask=mask_d, other=0.0).to(tl.float32)
            acc += val * w
        tl.store(out_ptr + tok * stride_out_m + col, acc.to(out_ptr.dtype.element_ty), mask=mask_d)


def triton_moe_weighted_sum(
    y_sorted: torch.Tensor,
    order: torch.Tensor,
    topk_probs: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Lock-free Triton weighted scatter-sum replacing FP32 atomic `index_add_` when all routed rows are present."""
    if not _HAS_TRITON or not y_sorted.is_cuda or y_sorted.shape[0] == 0:
        return None
    tokens, top_k = int(topk_probs.shape[0]), int(topk_probs.shape[1])
    d_head = int(y_sorted.shape[1])
    if tokens * top_k != int(y_sorted.shape[0]) or int(order.shape[0]) != int(y_sorted.shape[0]):
        return None
    y_c = y_sorted if y_sorted.is_contiguous() else y_sorted.contiguous()
    p_c = topk_probs.contiguous().float()
    with torch.cuda.device(y_c.device):
        place = torch.empty(int(order.shape[0]), device=y_c.device, dtype=torch.int32)
        place[order] = torch.arange(int(order.shape[0]), device=y_c.device, dtype=torch.int32)
        out = torch.empty((tokens, d_head), device=y_c.device, dtype=out_dtype)
        bd = 256 if (d_head % 256) == 0 else (128 if (d_head % 128) == 0 else 64)
        grid = (tokens, (d_head + bd - 1) // bd)
        _moe_weighted_sum_kernel[grid](
            y_c,
            place,
            p_c,
            out,
            y_c.stride(0),
            out.stride(0),
            D=d_head,
            TOP_K=top_k,
            BD=bd,
            num_warps=4,
        )
    return out
