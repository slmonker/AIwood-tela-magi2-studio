# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""FITQ 2.0 3D Expert Bank (`FITQMHLMoEBank`) with head-shared `sign_in` and async double-buffering."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import queue
import threading
from typing import Callable, Literal, Optional

import numpy as np
import torch

from ..fitq_interop import FitqInterop, get_fitq_interop
from ..model.mhc import LeasedPinnedBufferPool, PinnedBufferLease, swiglu7_pair
from .triton_grouped_int8 import (
    grouped_int8_gemm,
    grouped_int8_gemm_swiglu7,
    route_head_tokens,
    route_head_tokens_with_order,
    triton_moe_weighted_sum,
    will_use_triton_grouped_int8,
)

MoEExecutionMode = Literal["auto", "token_major", "expert_major"]
DecodeGranularity = Literal["auto", "full_head", "expert_group"]

_DECODE_STREAMS_LOCK = threading.Lock()
_DECODE_STREAMS: dict[int, torch.cuda.Stream] = {}
_D2H_STREAMS: dict[int, torch.cuda.Stream] = {}
_HEAD_RING_LOCK = threading.Lock()
_HEAD_H2D_RINGS: dict[int, "_PinnedHeadH2DRing"] = {}
_MOE_PIN_POOL = LeasedPinnedBufferPool(max_idle_per_key=8)
_MOE_EXEC_STATS_LOCK = threading.Lock()
_MOE_EXEC_STATS: dict[str, int | str] = {
    "fused_w13_calls": 0,
    "unfused_w13_calls": 0,
    "eager_fallback_calls": 0,
    "last_token_chunk": 0,
    "expert_major_calls": 0,
    "token_major_calls": 0,
    "grouped_decode_calls": 0,
    "full_head_decode_calls": 0,
    "oom_retries": 0,
    "dead_experts_skipped": 0,
    "mega_hot_subslice_calls": 0,
    "last_requested_mode": "",
    "last_resolved_mode": "",
    "last_decode_granularity": "",
    "last_group_size": 0,
}


def get_moe_exec_stats() -> dict[str, int | str]:
    with _MOE_EXEC_STATS_LOCK:
        return dict(_MOE_EXEC_STATS)


def reset_moe_exec_stats() -> None:
    with _MOE_EXEC_STATS_LOCK:
        for k, v in list(_MOE_EXEC_STATS.items()):
            _MOE_EXEC_STATS[k] = "" if isinstance(v, str) else 0


def estimate_moe_routed_row_bytes(
    *,
    d_head: int,
    d_expert: int,
    uses_fused_w13_swiglu: bool,
    uses_triton_w13: bool,
    uses_triton_w2: bool,
    lora_extra_bytes_per_row: int = 0,
) -> int:
    """Explicit 3-path activation workspace estimator (Fused INT8+SwiGLU7 / Unfused INT8 / Eager Fallback).

    Measured live peak per routed token-expert row:
      - Fused INT8+SwiGLU7 (no w13 LoRA, SM80+ zero-centre):
          hidden BF16 (I*2) + a2 INT8 (I*1) + y_sorted FP32 (D*4) + small scratch (D*2)
      - Unfused INT8 (w13 LoRA active or non-fused Triton):
          gate_up FP32 (2*I*4) + eager SwiGLU7 temporaries (6*I*4) + hidden (I*2) + a2 (I*1) + y_sorted (D*4)
      - Eager fallback (CPU, non-SM80, or non-zero-centre):
          unfused + FP32 activation/weight dequant scratch
      - Plus optional `lora_extra_bytes_per_row` for per-expert LoRA gathers/intermediates.
    """
    fallback_extra = 0
    if not uses_triton_w13:
        fallback_extra += (d_head + 2 * d_expert) * 4
    if not uses_triton_w2:
        fallback_extra += (d_expert + d_head) * 4
    lora_extra = max(0, int(lora_extra_bytes_per_row))
    if uses_fused_w13_swiglu and uses_triton_w2:
        return (d_expert * 3) + (d_head * 6) + lora_extra
    if uses_fused_w13_swiglu:
        return (d_expert * 3) + (d_head * 4) + fallback_extra + lora_extra
    return (8 * d_expert * 4) + (d_expert * 3) + (d_head * 4) + fallback_extra + lora_extra


def _head_lora_extra_row_bytes(head_lora: Optional[object], *, d_head: int, d_expert: int) -> int:
    if head_lora is None:
        return 0
    fn = getattr(head_lora, "extra_routed_row_bytes", None)
    if callable(fn):
        return max(0, int(fn(d_head=d_head, d_expert=d_expert)))
    extra = 0
    if bool(getattr(head_lora, "has_w13", False)):
        extra += int(d_head) * 4
    if bool(getattr(head_lora, "has_w2", False)):
        extra += int(d_expert) * 4
    return extra


@dataclass(frozen=True)
class HeadExecPlan:
    requested_mode: MoEExecutionMode
    resolved_mode: Literal["token_major", "expert_major"]
    requested_decode_granularity: DecodeGranularity
    decode_granularity: Literal["full_head", "expert_group"]
    max_group_experts: int       # in [1, E]
    activation_budget: int       # in [min_single_row_bytes, max_activation_bytes]
    expert_double_buffer: bool   # False in Phase 1
    alpha_cache: float           # 0.5 initially, 0.0 after any OOM
    infeasible: bool = False

    def is_minimum(self, min_row_bytes: int) -> bool:
        min_b = max(1, int(min_row_bytes))
        return (
            (not self.expert_double_buffer)
            and self.activation_budget <= min_b
            and (self.decode_granularity == "full_head" or self.max_group_experts <= 1)
            and (self.requested_mode != "auto" or self.resolved_mode == "expert_major")
        )

    def shrink(self, min_row_bytes: int) -> "HeadExecPlan":
        """Strictly decrease plan memory footprint while respecting explicit user mode/granularity choices."""
        min_b = max(1, int(min_row_bytes))
        if self.requested_mode == "auto" and self.resolved_mode == "token_major":
            next_gran: Literal["full_head", "expert_group"] = (
                "expert_group" if self.requested_decode_granularity == "auto" else self.decode_granularity
            )
            next_g = (
                max(1, self.max_group_experts // 2)
                if (next_gran == "expert_group" and self.max_group_experts > 1)
                else self.max_group_experts
            )
            next_act = (
                max(min_b, self.activation_budget // 2)
                if self.activation_budget > min_b
                else min_b
            )
            return replace(
                self,
                resolved_mode="expert_major",
                decode_granularity=next_gran,
                max_group_experts=next_g,
                activation_budget=next_act,
                expert_double_buffer=False,
                alpha_cache=0.0,
            )

        if self.requested_mode == "token_major":
            # Explicit token_major: NEVER switch resolved_mode to expert_major or flip explicit full_head.
            if self.expert_double_buffer:
                return replace(
                    self,
                    resolved_mode="token_major",
                    expert_double_buffer=False,
                    alpha_cache=0.0,
                )
            next_g = (
                max(1, self.max_group_experts // 2)
                if (self.decode_granularity == "expert_group" and self.max_group_experts > 1)
                else self.max_group_experts
            )
            next_act = (
                max(min_b, self.activation_budget // 2)
                if self.activation_budget > min_b
                else min_b
            )
            return replace(
                self,
                resolved_mode="token_major",
                decode_granularity=self.decode_granularity,
                max_group_experts=next_g,
                activation_budget=next_act,
                expert_double_buffer=False,
                alpha_cache=0.0,
            )

        # requested_mode == "expert_major" or resolved_mode == "expert_major"
        if self.expert_double_buffer:
            return replace(
                self,
                resolved_mode="expert_major",
                expert_double_buffer=False,
                alpha_cache=0.0,
            )
        next_g = (
            max(1, self.max_group_experts // 2)
            if (self.decode_granularity == "expert_group" and self.max_group_experts > 1)
            else self.max_group_experts
        )
        next_act = (
            max(min_b, self.activation_budget // 2)
            if self.activation_budget > min_b
            else min_b
        )
        return replace(
            self,
            resolved_mode="expert_major",
            decode_granularity=self.decode_granularity,
            max_group_experts=next_g,
            activation_budget=next_act,
            expert_double_buffer=False,
            alpha_cache=0.0,
        )


_HeadExecPlan = HeadExecPlan


def resolve_head_exec_plan(
    *,
    device: torch.device,
    s_len: int,
    d_head: int,
    d_expert: int,
    num_experts: int,
    top_k: int,
    bytes_per_routed_row: int,
    requested_mode: MoEExecutionMode = "auto",
    expert_group_size: Literal["auto"] | int = "auto",
    decode_granularity: DecodeGranularity = "auto",
    expert_double_buffer: bool = False,
    max_activation_bytes: Optional[int] = None,
    predecoded: bool = False,
    alpha_cache: float = 0.5,
    _mem_info: Optional[tuple[int, int]] = None,
    _cached_unused: Optional[int] = None,
) -> HeadExecPlan:
    """Conservative post-transfer admission control resolving execution mode, group size, and budget.

    MUST be called AFTER `x_h`, `router_weight`, `expert_bias`, and packed `head_weights` already
    reside on `device` so live `mem_get_info` already accounts for them.
    """
    if requested_mode not in ("auto", "token_major", "expert_major"):
        raise ValueError(f"Unsupported moe_execution_mode: {requested_mode!r}")
    if decode_granularity not in ("auto", "full_head", "expert_group"):
        raise ValueError(f"Unsupported decode_granularity: {decode_granularity!r}")
    if expert_group_size != "auto":
        if isinstance(expert_group_size, bool) or not isinstance(expert_group_size, int) or expert_group_size < 1:
            raise ValueError(f"expert_group_size must be 'auto' or a positive int, got {expert_group_size!r}")

    del expert_double_buffer  # Phase 1 enforces expert_double_buffer=False (Phase 2 gated on telemetry).
    e_cnt = max(1, int(num_experts))
    s_val = max(0, int(s_len))
    k_val = max(0, int(top_k))
    d_h = max(1, int(d_head))
    d_e = max(1, int(d_expert))
    min_single_row_bytes = max(1, int(bytes_per_routed_row))
    alpha_val = max(0.0, min(1.0, float(alpha_cache)))

    is_cuda_like = device.type == "cuda" or _mem_info is not None
    if is_cuda_like:
        if _mem_info is not None:
            free_b, total_b = int(_mem_info[0]), int(_mem_info[1])
        else:
            try:
                qf, qt = torch.cuda.mem_get_info(device)
                free_b, total_b = int(qf), int(qt)
            except RuntimeError:
                free_b, total_b = 256 << 20, 4 << 30
        if _cached_unused is not None:
            cached_unused = max(0, int(_cached_unused))
        elif device.type == "cuda" and torch.cuda.is_available():
            try:
                cached_unused = max(
                    0,
                    int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
                )
            except RuntimeError:
                cached_unused = 0
        else:
            cached_unused = 0
    else:
        free_b, total_b, cached_unused = 0, 0, 0

    # Stage-wise peak sequence-wide NEW allocations (excluding already-resident x_h & packed head_weights):
    m_quant = (s_val * d_h * 1) + (s_val * 4) + (s_val * 4)
    route_chunk = min(s_val, 16384) if s_val > 32768 else s_val
    sk = s_val * k_val
    m_routing_sort = (
        (route_chunk * e_cnt * 4)
        + (sk * 8)
        + (sk * 4)
        + (sk * 8)
        + (sk * 4)
        + (sk * 4)
        + (3 * sk * 4)
    )
    m_decode_gemm = m_quant + (s_val * d_h * 4) + (sk * 4) + (sk * 4) + ((e_cnt + 1) * 8)
    seq_wide_new_bytes = max(m_quant, m_routing_sort, m_decode_gemm)

    if is_cuda_like:
        effective_free = int(free_b) + int(alpha_val * cached_unused)
        safety_cushion = min(384 << 20, max(192 << 20, int(total_b * 0.08)))
        available_for_head = max(0, effective_free - safety_cushion - seq_wide_new_bytes)
    else:
        available_for_head = 0

    if max_activation_bytes is None:
        if is_cuda_like:
            user_max_act = min(2 << 30, max(256 << 20, int(free_b // 4)))
        else:
            user_max_act = 256 << 20
    else:
        user_max_act = max(min_single_row_bytes, int(max_activation_bytes))
    max_activation_cap = user_max_act
    requires_multi_chunk = (sk * min_single_row_bytes) > user_max_act

    if requested_mode == "token_major":
        resolved_mode: Literal["token_major", "expert_major"] = "token_major"
        resolved_gran: Literal["full_head", "expert_group"] = (
            "full_head" if decode_granularity == "auto" else decode_granularity
        )
    elif requested_mode == "expert_major":
        resolved_mode = "expert_major"
        resolved_gran = (
            ("full_head" if predecoded else "expert_group")
            if decode_granularity == "auto"
            else decode_granularity
        )
    else:
        if predecoded:
            resolved_mode = "expert_major" if requires_multi_chunk else "token_major"
            default_gran: Literal["full_head", "expert_group"] = "full_head"
        elif is_cuda_like and (total_b < (16 << 30) or requires_multi_chunk):
            resolved_mode = "expert_major"
            default_gran = "expert_group"
        else:
            resolved_mode = "token_major"
            default_gran = "full_head"
        resolved_gran = default_gran if decode_granularity == "auto" else decode_granularity

    # Conservatively budget 3 MiB/expert (2*I*D + D*I) when sizing g so mega-hot/future double-buffer stay safe.
    bytes_per_expert = (2 * d_e * d_h) + (d_h * d_e)

    if resolved_gran == "full_head":
        weight_buf_bytes = 0 if predecoded else (e_cnt * bytes_per_expert)
        g = e_cnt
    else:
        if expert_group_size == "auto":
            if not is_cuda_like:
                cap = min(e_cnt, 64)
            elif total_b < (12 << 30):
                cap = min(e_cnt, 64)
            elif total_b < (24 << 30):
                cap = min(e_cnt, 128)
            else:
                cap = min(e_cnt, 256)
        else:
            cap = max(1, min(e_cnt, int(expert_group_size)))

        if not is_cuda_like:
            g = cap
            weight_buf_bytes = 0
        elif predecoded:
            g = cap
            weight_buf_bytes = 0
        else:
            if bytes_per_expert > 0:
                max_fit_g = (available_for_head - min_single_row_bytes) // bytes_per_expert
                min_act_target = min(
                    max_activation_cap,
                    max(min_single_row_bytes, min(64 << 20, available_for_head // 2)),
                )
                pref_g = (available_for_head - min_act_target) // bytes_per_expert
                g = max(1, min(cap, max_fit_g, max(1, pref_g)))
            else:
                g = cap
            weight_buf_bytes = g * bytes_per_expert

    if not is_cuda_like:
        infeasible = False
        activation_budget = max(min_single_row_bytes, max_activation_cap)
    else:
        remaining = available_for_head - weight_buf_bytes
        if remaining < min_single_row_bytes:
            if resolved_gran == "expert_group" and g > 1:
                g = 1
                weight_buf_bytes = 0 if predecoded else bytes_per_expert
                remaining = available_for_head - weight_buf_bytes
            if remaining < min_single_row_bytes:
                infeasible = True
                activation_budget = min_single_row_bytes
            else:
                infeasible = False
                activation_budget = min(max_activation_cap, remaining)
        else:
            infeasible = False
            activation_budget = min(max_activation_cap, remaining)

    return HeadExecPlan(
        requested_mode=requested_mode,
        resolved_mode=resolved_mode,
        requested_decode_granularity=decode_granularity,
        decode_granularity=resolved_gran,
        max_group_experts=int(g),
        activation_budget=int(activation_budget),
        expert_double_buffer=False,
        alpha_cache=alpha_val,
        infeasible=infeasible,
    )


def _plan_expert_groups(
    counts: list[int],
    max_group_experts: int,
    max_rows: int,
    *,
    dead_run_split: int = 4,
) -> list[tuple[int, int, bool]]:
    """Partition `[0..E)` into skew-aware contiguous ranges `(e0, e1, is_mega_hot)`.

    - Skips leading/trailing `counts[e] == 0` experts and splits across internal runs of
      `>= dead_run_split` consecutive zero-token experts.
    - Isolates mega-hot experts (`counts[e] > max_rows`) as `(e, e + 1, True)` so they are
      decoded strictly once and sub-sliced by `max_rows`.
    - Greedily packs normal contiguous `[e0, e + 1)` while `(e + 1 - e0) <= max_group_experts`
      and `group_rows + counts[e] <= max_rows`, never emitting trailing zero-token experts.
    """
    max_g = max(1, int(max_group_experts))
    max_r = max(1, int(max_rows))
    split_run = max(1, int(dead_run_split))

    groups: list[tuple[int, int, bool]] = []
    e0: Optional[int] = None
    last_nz = -1
    group_rows = 0
    zero_run = 0

    def _flush() -> None:
        nonlocal e0, last_nz, group_rows, zero_run
        if e0 is not None:
            groups.append((e0, last_nz + 1, False))
            e0 = None
            last_nz = -1
            group_rows = 0
        zero_run = 0

    for e, cnt_raw in enumerate(counts):
        cnt = int(cnt_raw)
        if cnt <= 0:
            if e0 is not None:
                zero_run += 1
                if zero_run >= split_run:
                    _flush()
            continue

        if cnt > max_r:
            _flush()
            groups.append((e, e + 1, True))
            continue

        if e0 is None:
            e0 = e
            last_nz = e
            group_rows = cnt
            zero_run = 0
            continue

        if (e + 1 - e0) <= max_g and (group_rows + cnt) <= max_r:
            last_nz = e
            group_rows += cnt
            zero_run = 0
        else:
            _flush()
            e0 = e
            last_nz = e
            group_rows = cnt
            zero_run = 0

    _flush()
    return groups


def _drain_head_streams(device: torch.device) -> None:
    """Synchronize current, decode, and D2H CUDA streams for `device` before `empty_cache()`."""
    if device.type != "cuda":
        return
    try:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    except (RuntimeError, AssertionError):
        return
    with _DECODE_STREAMS_LOCK:
        dec_s = _DECODE_STREAMS.get(dev_idx)
        d2h_s = _D2H_STREAMS.get(dev_idx)
    try:
        torch.cuda.current_stream(device).synchronize()
    except (RuntimeError, AssertionError):
        pass
    for st in (dec_s, d2h_s):
        if st is not None:
            try:
                st.synchronize()
            except (RuntimeError, AssertionError):
                pass


def _allow_full_head_async_predecode(
    device: torch.device,
    moe_execution_mode: MoEExecutionMode,
    decode_granularity: DecodeGranularity,
) -> bool:
    """Prevent old 2-slot 768 MiB full-head async pre-decoder when expert_major / expert_group is active."""
    if decode_granularity == "expert_group" or moe_execution_mode == "expert_major":
        return False
    if moe_execution_mode == "token_major":
        return True
    # moe_execution_mode == "auto": only allow full-head 2-slot predecode on >= 16 GiB GPUs.
    if device.type != "cuda":
        return False
    try:
        _, total_b = torch.cuda.mem_get_info(device)
        return int(total_b) >= (16 << 30)
    except RuntimeError:
        return False


def _get_decode_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with _DECODE_STREAMS_LOCK:
        stream = _DECODE_STREAMS.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            _DECODE_STREAMS[dev_idx] = stream
        return stream


def _get_d2h_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with _DECODE_STREAMS_LOCK:
        stream = _D2H_STREAMS.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            _D2H_STREAMS[dev_idx] = stream
        return stream


_HEAD_TENSOR_FIELDS = (
    "w13_streams",
    "w13_s_row",
    "w13_sign_in",
    "w2_streams",
    "w2_s_row",
    "w2_sign_in",
)


class _HeadRingSlot:
    __slots__ = ("host", "gpu", "copied", "used", "copying")

    def __init__(self) -> None:
        self.host: dict[str, torch.Tensor] = {}
        self.gpu: dict[str, torch.Tensor] = {}
        self.copied = torch.cuda.Event()
        self.used = torch.cuda.Event()
        self.copying: bool = False

    def ensure_host(self, name: str, nbytes: int) -> torch.Tensor:
        buf = self.host.get(name)
        if buf is None or int(buf.numel()) < nbytes:
            buf = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
            self.host[name] = buf
        return buf

    def ensure_gpu(self, name: str, nbytes: int, device: torch.device) -> torch.Tensor:
        buf = self.gpu.get(name)
        if buf is None or int(buf.numel()) < nbytes or buf.device != device:
            buf = torch.empty((nbytes,), dtype=torch.uint8, device=device)
            self.gpu[name] = buf
        return buf

    def clear_gpu(self) -> None:
        self.gpu.clear()
        self.copying = False


class _PinnedHeadH2DRing:
    """Per-device pre-allocated pinned-host + GPU ring buffer for GIL-free async MoE head H2D.

    A background thread copies unpinned CPU head tensors into pinned host slots and launches
    non-blocking PCIe DMA onto `copy_stream` 1-2 heads ahead of GPU compute, with zero per-step
    allocations and instant OOM release.
    """

    def __init__(self, device: torch.device, slots: int = 3) -> None:
        self.device = torch.device(device)
        self.num_slots = max(2, int(slots))
        self.use_lock = threading.Lock()
        self._slots: list[_HeadRingSlot] = []
        self._copy_stream = _get_decode_stream(self.device)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._free_q: queue.Queue[Optional[_HeadRingSlot]] = queue.Queue()
        self._ready_q: queue.Queue[tuple[Optional[int], Optional[_HeadRingSlot], object]] = queue.Queue()
        self._held: Optional[_HeadRingSlot] = None

    def _ensure_slots(self, heads: list["Fitq2HeadWeights"], active_slots: int) -> None:
        sizes: dict[str, int] = {}
        for hw in heads:
            for name in _HEAD_TENSOR_FIELDS:
                t = getattr(hw, name)
                if t is not None and t.device != self.device:
                    nb = int(t.numel()) * int(t.element_size())
                    if nb > sizes.get(name, 0):
                        sizes[name] = nb
        count = max(2, min(self.num_slots, int(active_slots)))
        while len(self._slots) < count:
            self._slots.append(_HeadRingSlot())
        with torch.cuda.device(self.device):
            ev_main = torch.cuda.Event()
            ev_main.record(torch.cuda.current_stream(self.device))
            self._copy_stream.wait_event(ev_main)
            with torch.cuda.stream(self._copy_stream):
                for i in range(count):
                    slot = self._slots[i]
                    for name, nb in sizes.items():
                        if nb > 0:
                            slot.ensure_gpu(name, nb, self.device)

    def start(self, heads: list["Fitq2HeadWeights"], *, active_slots: int = 3) -> None:
        self.stop()
        self._ensure_slots(heads, active_slots)
        self._stop.clear()
        self._free_q = queue.Queue()
        self._ready_q = queue.Queue()
        count = max(2, min(len(self._slots), int(active_slots)))
        for i in range(count):
            self._free_q.put(self._slots[i])
        self._thread = threading.Thread(
            target=self._feeder,
            args=(heads,),
            name=f"magi2-head-h2d-{self.device.index}",
            daemon=True,
        )
        self._thread.start()

    def _feeder(self, heads: list["Fitq2HeadWeights"]) -> None:
        try:
            with torch.cuda.device(self.device), torch.inference_mode(False), torch.no_grad():
                for h_idx, hw in enumerate(heads):
                    slot = self._free_q.get()
                    if slot is None or self._stop.is_set():
                        return
                    if slot.copying:
                        slot.copied.synchronize()
                        slot.copying = False
                    staged_host: dict[str, torch.Tensor] = {}
                    for name in _HEAD_TENSOR_FIELDS:
                        t = getattr(hw, name)
                        if t is None or t.device == self.device:
                            continue
                        nb = int(t.numel()) * int(t.element_size())
                        if nb == 0:
                            continue
                        if t.is_pinned():
                            staged_host[name] = t.contiguous()
                        else:
                            tc = t if t.is_contiguous() else t.contiguous()
                            pin_u8 = slot.ensure_host(name, nb)[:nb]
                            pin_u8.copy_(tc.view(torch.uint8).reshape(-1))
                            staged_host[name] = pin_u8.view(tc.dtype).view(tc.shape)

                    gpu_fields: dict[str, Optional[torch.Tensor]] = {}
                    with torch.cuda.stream(self._copy_stream):
                        self._copy_stream.wait_event(slot.used)
                        for name in _HEAD_TENSOR_FIELDS:
                            t = getattr(hw, name)
                            if t is None:
                                gpu_fields[name] = None
                            elif t.device == self.device:
                                gpu_fields[name] = t
                            else:
                                src = staged_host.get(name)
                                if src is None:
                                    gpu_fields[name] = t.to(self.device, non_blocking=True)
                                else:
                                    nb = int(src.numel()) * int(src.element_size())
                                    dst = slot.ensure_gpu(name, nb, self.device)[:nb].view(src.dtype).view(src.shape)
                                    dst.copy_(src, non_blocking=True)
                                    gpu_fields[name] = dst
                        slot.copied.record(self._copy_stream)
                    slot.copying = True
                    gpu_hw = Fitq2HeadWeights(
                        code_w13=hw.code_w13,
                        unit_w13=hw.unit_w13,
                        rot_in_w13=hw.rot_in_w13,
                        w13_streams=gpu_fields["w13_streams"],
                        w13_s_row=gpu_fields["w13_s_row"],
                        w13_sign_in=gpu_fields["w13_sign_in"],
                        code_w2=hw.code_w2,
                        unit_w2=hw.unit_w2,
                        rot_in_w2=hw.rot_in_w2,
                        w2_streams=gpu_fields["w2_streams"],
                        w2_s_row=gpu_fields["w2_s_row"],
                        w2_sign_in=gpu_fields["w2_sign_in"],
                    )
                    self._ready_q.put((h_idx, slot, gpu_hw))
        except BaseException as exc:
            self._ready_q.put((None, None, exc))

    def get(self, expected_h: int) -> "Fitq2HeadWeights":
        self.done()
        got_h, slot, payload = self._ready_q.get()
        if got_h != expected_h or slot is None:
            self.stop()
            if isinstance(payload, BaseException):
                raise payload
            raise RuntimeError(f"HeadH2DRing out-of-order head: expected {expected_h}, got {got_h}")
        torch.cuda.current_stream(self.device).wait_event(slot.copied)
        self._held = slot
        assert isinstance(payload, Fitq2HeadWeights)
        return payload

    def done(self) -> None:
        if self._held is not None:
            self._held.used.record(torch.cuda.current_stream(self.device))
            self._free_q.put(self._held)
            self._held = None

    def stop(self) -> None:
        self.done()
        if self._thread is not None:
            self._stop.set()
            self._free_q.put(None)
            self._thread.join()
            self._thread = None

    def release_gpu_on_oom(self) -> None:
        self.stop()
        try:
            self._copy_stream.synchronize()
        except RuntimeError:
            pass
        for slot in self._slots:
            slot.clear_gpu()


def _get_head_h2d_ring(device: torch.device) -> _PinnedHeadH2DRing:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with _HEAD_RING_LOCK:
        ring = _HEAD_H2D_RINGS.get(dev_idx)
        if ring is None:
            ring = _PinnedHeadH2DRing(device, slots=3)
            _HEAD_H2D_RINGS[dev_idx] = ring
        return ring


@dataclass
class Fitq2HeadWeights:
    """Packed FITQ 2.0 3D weights for one routing head (`E` experts sharing one `sign_in`)."""

    code_w13: str
    unit_w13: float
    rot_in_w13: int
    w13_streams: torch.Tensor  # [E, (2*I)//16, (D//16)*W] int32/uint32
    w13_s_row: torch.Tensor    # [E, 2*I] float32
    w13_sign_in: Optional[torch.Tensor]  # [ceil(D/32)] int32 (head-shared!)

    code_w2: str
    unit_w2: float
    rot_in_w2: int
    w2_streams: torch.Tensor   # [E, D//16, (I//16)*W] int32/uint32
    w2_s_row: torch.Tensor     # [E, D] float32
    w2_sign_in: Optional[torch.Tensor]   # [ceil(I/32)] int32 (head-shared!)

    def to(self, device: torch.device, *, non_blocking: bool = False) -> "Fitq2HeadWeights":
        def _mv(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            return t.to(device=device, non_blocking=non_blocking)

        return Fitq2HeadWeights(
            code_w13=self.code_w13,
            unit_w13=self.unit_w13,
            rot_in_w13=self.rot_in_w13,
            w13_streams=_mv(self.w13_streams),
            w13_s_row=_mv(self.w13_s_row),
            w13_sign_in=_mv(self.w13_sign_in),
            code_w2=self.code_w2,
            unit_w2=self.unit_w2,
            rot_in_w2=self.rot_in_w2,
            w2_streams=_mv(self.w2_streams),
            w2_s_row=_mv(self.w2_s_row),
            w2_sign_in=_mv(self.w2_sign_in),
        )

    def pin_memory(self) -> "Fitq2HeadWeights":
        """Pin host tensors for true asynchronous PCIe DMA on CUDA `non_blocking=True` transfers."""
        def _pin(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None or t.device.type != "cpu" or t.is_pinned():
                return t
            return t.pin_memory()

        return Fitq2HeadWeights(
            code_w13=self.code_w13,
            unit_w13=self.unit_w13,
            rot_in_w13=self.rot_in_w13,
            w13_streams=_pin(self.w13_streams),
            w13_s_row=_pin(self.w13_s_row),
            w13_sign_in=_pin(self.w13_sign_in),
            code_w2=self.code_w2,
            unit_w2=self.unit_w2,
            rot_in_w2=self.rot_in_w2,
            w2_streams=_pin(self.w2_streams),
            w2_s_row=_pin(self.w2_s_row),
            w2_sign_in=_pin(self.w2_sign_in),
        )

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Register CUDA stream ownership on every tensor to prevent allocator reuse races."""
        for t in (
            self.w13_streams,
            self.w13_s_row,
            self.w13_sign_in,
            self.w2_streams,
            self.w2_s_row,
            self.w2_sign_in,
        ):
            if t is not None and t.is_cuda:
                t.record_stream(stream)


def _quantize_act_whole_token_cpu(
    x: torch.Tensor,
    sign_in: Optional[torch.Tensor],
    rot_in: int,
    interop: FitqInterop,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU reference matching `fitq_comfy.cuda_rt.fwht_quant_i8` (whole-token symmetric INT8)."""
    xf = x.float()
    if rot_in > 1:
        sb = None if sign_in is None else sign_in.contiguous().view(torch.uint8)
        xf = interop.hadamard.rotate_in(xf, sb, rot_in, dtype=torch.float32)
    amax = xf.abs().amax(dim=-1).clamp_min(1e-8)
    s_inv = 127.0 / amax
    q = torch.round(xf * s_inv[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    x_scale = amax / 127.0
    sum_a = q.to(torch.int32).sum(dim=-1)
    return q.contiguous(), x_scale.contiguous(), sum_a.contiguous()


def _quantize_act_head(
    x: torch.Tensor,
    sign_in: Optional[torch.Tensor],
    rot_in: int,
    interop: FitqInterop,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.is_cuda and interop.cuda_rt.is_v2_inference_runtime_available(x.device):
        sb = None if sign_in is None else sign_in.contiguous().view(torch.uint8)
        return interop.cuda_rt.fwht_quant_i8(x.contiguous(), sb, rot_in, 0)
    return _quantize_act_whole_token_cpu(x, sign_in, rot_in, interop)


def _decode_bank_s8_centered(
    code: str,
    streams_3d: torch.Tensor,
    n_out: int,
    k_in: int,
    interop: FitqInterop,
) -> tuple[torch.Tensor, float, float]:
    """Decode `[E, N/16, (K/16)*W]` FITQ 2.0 packed bank into centered INT8 `[E, N, K]`."""
    spec = interop.spec._spec(code)
    e_cnt = streams_3d.shape[0]
    scale_mult, rem_centre = interop.zero_centre_scale_mult(code)

    if streams_3d.is_cuda and interop.cuda_rt.is_v2_inference_runtime_available(streams_3d.device):
        flat_streams = streams_3d.contiguous().reshape(e_cnt * (n_out // 16), (k_in // 16) * spec.W)
        w_flat = interop.cuda_rt.dequant_s8_centered(spec, flat_streams, e_cnt * n_out, k_in, 0, e_cnt * n_out)
        return w_flat.view(e_cnt, n_out, k_in), scale_mult, rem_centre

    # Bounded expert-by-expert CPU reference decode (avoids 6+ GiB full-bank FP32/INT32 allocation on Flagship!).
    w_s8_cpu = torch.empty((e_cnt, n_out, k_in), dtype=torch.int8)
    n_tiles_h = n_out // 16
    n_tiles_w = k_in // 16
    centre_f = float(spec.centre)
    rem_f = float(rem_centre)
    inv_sm = 1.0 / float(scale_mult)
    for e in range(e_cnt):
        words_e = streams_3d[e].detach().cpu().contiguous().numpy().view(np.uint32)
        tiles_e = interop.spec.decode_tiles(spec, words_e.reshape(-1, spec.W))
        q_u8_e = (
            tiles_e.reshape(n_tiles_h, n_tiles_w, 16, 16)
            .transpose(0, 2, 1, 3)
            .reshape(n_out, k_in)
        )
        w_f = np.rint((q_u8_e.astype(np.float32) - centre_f + rem_f) * inv_sm)
        w_s8_cpu[e].copy_(torch.from_numpy(np.clip(w_f, -128.0, 127.0).astype(np.int8)))
        del words_e, tiles_e, q_u8_e, w_f
    return w_s8_cpu.to(device=streams_3d.device), scale_mult, rem_centre


def _compute_head_row_bytes(
    device: torch.device,
    head_weights: Fitq2HeadWeights,
    d_head: int,
    d_expert: int,
    interop: FitqInterop,
    head_lora: Optional[object],
    *,
    predecoded_w13: Optional[tuple[torch.Tensor, float, float]] = None,
    predecoded_w2: Optional[tuple[torch.Tensor, float, float]] = None,
) -> tuple[int, bool, bool, bool, float, float, float, float]:
    if predecoded_w13 is not None:
        sm13, rc13 = float(predecoded_w13[1]), float(predecoded_w13[2])
    else:
        sm13, rc13 = interop.zero_centre_scale_mult(head_weights.code_w13)
    if predecoded_w2 is not None:
        sm2, rc2 = float(predecoded_w2[1]), float(predecoded_w2[2])
    else:
        sm2, rc2 = interop.zero_centre_scale_mult(head_weights.code_w2)
    has_lora_w13 = bool(head_lora is not None and getattr(head_lora, "has_w13", False))
    uses_fused_w13_swiglu = (
        not has_lora_w13
        and device.type == "cuda"
        and will_use_triton_grouped_int8(device, rem_centre=rc13, n_out=d_expert, k_in=d_head)
    )
    uses_triton_w13 = uses_fused_w13_swiglu or will_use_triton_grouped_int8(
        device, rem_centre=rc13, n_out=2 * d_expert, k_in=d_head
    )
    uses_triton_w2 = will_use_triton_grouped_int8(
        device, rem_centre=rc2, n_out=d_head, k_in=d_expert
    )
    lora_extra = _head_lora_extra_row_bytes(head_lora, d_head=d_head, d_expert=d_expert)
    bytes_per_routed_row = estimate_moe_routed_row_bytes(
        d_head=d_head,
        d_expert=d_expert,
        uses_fused_w13_swiglu=uses_fused_w13_swiglu,
        uses_triton_w13=uses_triton_w13,
        uses_triton_w2=uses_triton_w2,
        lora_extra_bytes_per_row=lora_extra,
    )
    return (
        bytes_per_routed_row,
        uses_fused_w13_swiglu,
        uses_triton_w13,
        uses_triton_w2,
        sm13,
        rc13,
        sm2,
        rc2,
    )


def _slice_precomputed_routing_for_chunk(
    routing: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    t0: int,
    t1: int,
    s_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g_all, p_all, off_all = routing
    if g_all.device != device:
        g_all = g_all.to(device)
    if p_all.device != device:
        p_all = p_all.to(device)
    if off_all.device != device:
        off_all = off_all.to(device)
    if t0 == 0 and t1 == s_len:
        return g_all, p_all, off_all
    mask = (g_all >= t0) & (g_all < t1)
    gather_ids = (g_all[mask] - t0).to(torch.int32)
    probs_sorted = p_all[mask].float()
    cs0 = torch.zeros((int(mask.numel()) + 1,), device=device, dtype=torch.int64)
    if mask.numel() > 0:
        cs0[1:] = mask.to(torch.int64).cumsum(0)
    offsets = cs0[off_all]
    return gather_ids, probs_sorted, offsets


def _run_expert_groups_into_acc(
    *,
    x_src: torch.Tensor,
    a13_i8: torch.Tensor,
    x13_scale: torch.Tensor,
    sum_a13: torch.Tensor,
    gather_ids: torch.Tensor,
    probs_sorted: torch.Tensor,
    offsets: torch.Tensor,
    offsets_list: list[int],
    groups: list[tuple[int, int, bool]],
    out_acc: torch.Tensor,
    head_weights: Fitq2HeadWeights,
    eff13: torch.Tensor,
    raw_eff13: torch.Tensor,
    eff2: torch.Tensor,
    raw_eff2: torch.Tensor,
    rc13: float,
    rc2: float,
    d_head: int,
    d_expert: int,
    max_rows: int,
    uses_fused_w13_swiglu: bool,
    swiglu_alpha: float,
    swiglu_limit: float,
    swiglu_bias: float,
    interop: FitqInterop,
    hl_dev: Optional[object],
    has_lora_w13: bool,
    has_lora_w2: bool,
    gemm_autotune: bool,
    w13_full: Optional[torch.Tensor],
    w2_full: Optional[torch.Tensor],
) -> int:
    """Execute skew-aware contiguous expert groups `(e0, e1, is_mega_hot)` accumulating into `out_acc`."""
    mega_hot_subslice_calls = 0
    out_dtype = x_src.dtype

    for e0, e1, is_mega_hot in groups:
        row_start = offsets_list[e0]
        row_end = offsets_list[e1]
        group_rows = row_end - row_start
        if group_rows <= 0:
            continue

        eff13_g = eff13[e0:e1]
        raw_eff13_g = raw_eff13[e0:e1]
        eff2_g = eff2[e0:e1]
        raw_eff2_g = raw_eff2[e0:e1]

        if is_mega_hot:
            # Decode single mega-hot expert ONCE (3 MiB on Flagship), then sub-slice by `max_rows`.
            w13_e = None
            w2_e = None
            try:
                if w13_full is not None:
                    w13_e = w13_full[e0:e1]
                else:
                    w13_e, _, _ = _decode_bank_s8_centered(
                        head_weights.code_w13, head_weights.w13_streams[e0:e1], 2 * d_expert, d_head, interop
                    )
                if w2_full is not None:
                    w2_e = w2_full[e0:e1]
                else:
                    w2_e, _, _ = _decode_bank_s8_centered(
                        head_weights.code_w2, head_weights.w2_streams[e0:e1], d_head, d_expert, interop
                    )
                for sl0 in range(row_start, row_end, max_rows):
                    sl1 = min(sl0 + max_rows, row_end)
                    sl_len = sl1 - sl0
                    mega_hot_subslice_calls += 1
                    sl_gather = gather_ids[sl0:sl1]
                    sl_probs = probs_sorted[sl0:sl1]
                    sl_offsets = torch.tensor([0, sl_len], device=x_src.device, dtype=torch.int64)
                    sl_off_list = [0, sl_len] if (has_lora_w13 or has_lora_w2) else None

                    if uses_fused_w13_swiglu:
                        hidden_sl = grouped_int8_gemm_swiglu7(
                            a13_i8,
                            x13_scale,
                            w13_e,
                            eff13_g,
                            sl_gather,
                            sl_offsets,
                            swiglu_alpha=swiglu_alpha,
                            swiglu_limit=swiglu_limit,
                            swiglu_bias=swiglu_bias,
                            rem_centre=rc13,
                            sum_a=sum_a13,
                            w_raw_eff_scale=raw_eff13_g,
                            out_dtype=out_dtype,
                            t_total=sl_len,
                            autotune=gemm_autotune,
                        )
                    else:
                        gate_up_sl = grouped_int8_gemm(
                            a13_i8,
                            x13_scale,
                            w13_e,
                            eff13_g,
                            sl_gather,
                            sl_offsets,
                            rem_centre=rc13,
                            sum_a=sum_a13,
                            w_raw_eff_scale=raw_eff13_g,
                            out_dtype=torch.float32,
                            t_total=sl_len,
                            autotune=gemm_autotune,
                        )
                        if has_lora_w13:
                            assert hl_dev is not None and sl_off_list is not None
                            hl_dev.apply_w13_inplace(
                                gate_up_sl, x_src, sl_gather, sl_off_list, expert_offset=e0
                            )
                        g_part, u_part = gate_up_sl.chunk(2, dim=-1)
                        hidden_sl = swiglu7_pair(
                            g_part, u_part, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias
                        ).to(out_dtype)
                        del gate_up_sl, g_part, u_part

                    a2_i8, x2_scale, sum_a2 = _quantize_act_head(
                        hidden_sl, head_weights.w2_sign_in, head_weights.rot_in_w2, interop
                    )
                    if not has_lora_w2:
                        del hidden_sl

                    y_sorted_sl = grouped_int8_gemm(
                        a2_i8,
                        x2_scale,
                        w2_e,
                        eff2_g,
                        None,
                        sl_offsets,
                        rem_centre=rc2,
                        sum_a=sum_a2,
                        w_raw_eff_scale=raw_eff2_g,
                        out_dtype=torch.float32,
                        t_total=sl_len,
                        autotune=gemm_autotune,
                    )
                    del a2_i8, x2_scale, sum_a2
                    if has_lora_w2:
                        assert hl_dev is not None and sl_off_list is not None
                        hl_dev.apply_w2_inplace(y_sorted_sl, hidden_sl, sl_off_list, expert_offset=e0)
                        del hidden_sl

                    out_acc.index_add_(0, sl_gather.long(), y_sorted_sl * sl_probs[:, None])
                    del y_sorted_sl, sl_offsets, sl_gather, sl_probs
            finally:
                w13_e = None
                w2_e = None
            continue

        # Normal contiguous expert group [e0:e1): free w13_g BEFORE decoding w2_g!
        g_gather = gather_ids[row_start:row_end]
        g_probs = probs_sorted[row_start:row_end]
        local_offsets = offsets[e0 : e1 + 1] - row_start
        local_off_list = (
            [o - row_start for o in offsets_list[e0 : e1 + 1]] if (has_lora_w13 or has_lora_w2) else None
        )

        w13_g = None
        w2_g = None
        hidden_g = None
        try:
            if w13_full is not None:
                w13_g = w13_full[e0:e1]
            else:
                w13_g, _, _ = _decode_bank_s8_centered(
                    head_weights.code_w13, head_weights.w13_streams[e0:e1], 2 * d_expert, d_head, interop
                )

            if uses_fused_w13_swiglu:
                hidden_g = grouped_int8_gemm_swiglu7(
                    a13_i8,
                    x13_scale,
                    w13_g,
                    eff13_g,
                    g_gather,
                    local_offsets,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_limit=swiglu_limit,
                    swiglu_bias=swiglu_bias,
                    rem_centre=rc13,
                    sum_a=sum_a13,
                    w_raw_eff_scale=raw_eff13_g,
                    out_dtype=out_dtype,
                    t_total=group_rows,
                    autotune=gemm_autotune,
                )
            else:
                gate_up_g = grouped_int8_gemm(
                    a13_i8,
                    x13_scale,
                    w13_g,
                    eff13_g,
                    g_gather,
                    local_offsets,
                    rem_centre=rc13,
                    sum_a=sum_a13,
                    w_raw_eff_scale=raw_eff13_g,
                    out_dtype=torch.float32,
                    t_total=group_rows,
                    autotune=gemm_autotune,
                )
                if has_lora_w13:
                    assert hl_dev is not None and local_off_list is not None
                    hl_dev.apply_w13_inplace(gate_up_g, x_src, g_gather, local_off_list, expert_offset=e0)
                g_part, u_part = gate_up_g.chunk(2, dim=-1)
                hidden_g = swiglu7_pair(
                    g_part, u_part, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias
                ).to(out_dtype)
                del gate_up_g, g_part, u_part

            # Free w13_g IMMEDIATELY before decoding w2_g to cap single-buffer decoded weight residency!
            w13_g = None

            a2_i8, x2_scale, sum_a2 = _quantize_act_head(
                hidden_g, head_weights.w2_sign_in, head_weights.rot_in_w2, interop
            )
            if not has_lora_w2:
                hidden_g = None

            if w2_full is not None:
                w2_g = w2_full[e0:e1]
            else:
                w2_g, _, _ = _decode_bank_s8_centered(
                    head_weights.code_w2, head_weights.w2_streams[e0:e1], d_head, d_expert, interop
                )

            y_sorted_g = grouped_int8_gemm(
                a2_i8,
                x2_scale,
                w2_g,
                eff2_g,
                None,
                local_offsets,
                rem_centre=rc2,
                sum_a=sum_a2,
                w_raw_eff_scale=raw_eff2_g,
                out_dtype=torch.float32,
                t_total=group_rows,
                autotune=gemm_autotune,
            )
            del a2_i8, x2_scale, sum_a2
            w2_g = None

            if has_lora_w2:
                assert hl_dev is not None and local_off_list is not None and hidden_g is not None
                hl_dev.apply_w2_inplace(y_sorted_g, hidden_g, local_off_list, expert_offset=e0)
                hidden_g = None

            out_acc.index_add_(0, g_gather.long(), y_sorted_g * g_probs[:, None])
            del y_sorted_g
        finally:
            w13_g = None
            w2_g = None
            hidden_g = None
            del local_offsets, g_gather, g_probs

    return mega_hot_subslice_calls


def _execute_fitq2_head_with_plan(
    x_h: torch.Tensor,
    head_weights: Fitq2HeadWeights,
    router_weight: torch.Tensor,
    expert_bias: Optional[torch.Tensor],
    plan: HeadExecPlan,
    *,
    top_k: int,
    route_scale: float,
    score_func: Literal["sigmoid", "softmax"] = "sigmoid",
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    interop: FitqInterop,
    predecoded_w13: Optional[tuple[torch.Tensor, float, float]] = None,
    predecoded_w2: Optional[tuple[torch.Tensor, float, float]] = None,
    head_lora: Optional[object] = None,
    gemm_autotune: bool = False,
    precomputed_routing: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    stable_sort: bool = False,
) -> torch.Tensor:
    """Execute one MoE head according to `plan` (Modes A / B / C / D) with fresh output allocation."""
    s_len, d_head = x_h.shape
    if s_len == 0:
        return torch.zeros_like(x_h)
    num_experts, n_w13 = head_weights.w13_s_row.shape
    d_expert = n_w13 // 2

    (
        bytes_per_routed_row,
        uses_fused_w13_swiglu,
        uses_triton_w13,
        uses_triton_w2,
        sm13,
        rc13,
        sm2,
        rc2,
    ) = _compute_head_row_bytes(
        x_h.device,
        head_weights,
        d_head,
        d_expert,
        interop,
        head_lora,
        predecoded_w13=predecoded_w13,
        predecoded_w2=predecoded_w2,
    )

    raw_eff13 = head_weights.w13_s_row.float() * float(head_weights.unit_w13)
    eff13 = raw_eff13 * float(sm13)
    raw_eff2 = head_weights.w2_s_row.float() * float(head_weights.unit_w2)
    eff2 = raw_eff2 * float(sm2)

    hl_dev = None
    has_lora_w13 = False
    has_lora_w2 = False
    w13_s8: Optional[torch.Tensor] = None
    w2_s8: Optional[torch.Tensor] = None
    out_acc: Optional[torch.Tensor] = None
    dead_skipped_local = 0
    mega_hot_calls_local = 0
    reported_token_chunk = int(s_len)

    try:
        if head_lora is not None and (getattr(head_lora, "has_w13", False) or getattr(head_lora, "has_w2", False)):
            hl_dev = head_lora.to(x_h.device)
            has_lora_w13 = bool(hl_dev.has_w13)
            has_lora_w2 = bool(hl_dev.has_w2)

        if plan.resolved_mode == "expert_major":
            # Modes C (full_head) & D (expert_group): global routing ONCE + head-shared input quant ONCE.
            max_rows = max(1, int(plan.activation_budget) // max(1, bytes_per_routed_row))
            route_order: Optional[torch.Tensor] = None
            topk_probs_2d: Optional[torch.Tensor] = None
            if precomputed_routing is not None:
                gather_ids, probs_sorted, offsets = _slice_precomputed_routing_for_chunk(
                    precomputed_routing, 0, s_len, s_len, x_h.device
                )
            elif x_h.is_cuda and not has_lora_w2 and plan.decode_granularity == "full_head":
                gather_ids, probs_sorted, offsets, route_order, topk_probs_2d = route_head_tokens_with_order(
                    x_h,
                    router_weight,
                    expert_bias,
                    top_k=top_k,
                    route_scale=route_scale,
                    score_func=score_func,
                    route_norm=route_norm,
                    norm_eps=norm_eps,
                    stable_sort=stable_sort,
                )
            else:
                gather_ids, probs_sorted, offsets = route_head_tokens(
                    x_h,
                    router_weight,
                    expert_bias,
                    top_k=top_k,
                    route_scale=route_scale,
                    score_func=score_func,
                    route_norm=route_norm,
                    norm_eps=norm_eps,
                    stable_sort=stable_sort,
                )

            offsets_list = offsets.tolist()
            routed_total = offsets_list[-1]

            if routed_total == 0:
                dead_skipped_local = num_experts
                result = torch.zeros((s_len, d_head), device=x_h.device, dtype=x_h.dtype)
            else:
                counts = [offsets_list[i + 1] - offsets_list[i] for i in range(num_experts)]
                groups = _plan_expert_groups(counts, plan.max_group_experts, max_rows)
                covered_experts = sum(e1 - e0 for e0, e1, _ in groups)
                dead_skipped_local = max(0, num_experts - covered_experts)

                a13_i8, x13_scale, sum_a13 = _quantize_act_head(
                    x_h, head_weights.w13_sign_in, head_weights.rot_in_w13, interop
                )

                if plan.decode_granularity == "full_head":
                    if predecoded_w13 is not None:
                        w13_s8 = predecoded_w13[0]
                    else:
                        w13_s8, _, _ = _decode_bank_s8_centered(
                            head_weights.code_w13, head_weights.w13_streams, 2 * d_expert, d_head, interop
                        )
                    if predecoded_w2 is not None:
                        w2_s8 = predecoded_w2[0]
                    else:
                        w2_s8, _, _ = _decode_bank_s8_centered(
                            head_weights.code_w2, head_weights.w2_streams, d_head, d_expert, interop
                        )
                else:
                    # Mode D: on-demand [e0:e1] decode (zero-copy slice if caller already predecoded).
                    w13_s8 = predecoded_w13[0] if predecoded_w13 is not None else None
                    w2_s8 = predecoded_w2[0] if predecoded_w2 is not None else None

                # Lock-free Triton weighted-sum fast path for Mode C single-group execution:
                # writes w2 output in BF16 (2x less HBM write) and skips FP32 out_acc + atomic index_add_!
                can_lockfree_scatter = (
                    route_order is not None
                    and topk_probs_2d is not None
                    and not has_lora_w2
                    and len(groups) == 1
                    and not groups[0][2]
                    and offsets_list[groups[0][0]] == 0
                    and offsets_list[groups[0][1]] == s_len * int(top_k)
                    and w13_s8 is not None
                    and w2_s8 is not None
                    and uses_triton_w2
                )
                if can_lockfree_scatter:
                    e0, e1, _ = groups[0]
                    local_offsets = offsets[e0 : e1 + 1]
                    if uses_fused_w13_swiglu:
                        hidden_g = grouped_int8_gemm_swiglu7(
                            a13_i8,
                            x13_scale,
                            w13_s8[e0:e1],
                            eff13[e0:e1],
                            gather_ids,
                            local_offsets,
                            swiglu_alpha=swiglu_alpha,
                            swiglu_limit=swiglu_limit,
                            swiglu_bias=swiglu_bias,
                            rem_centre=rc13,
                            sum_a=sum_a13,
                            w_raw_eff_scale=raw_eff13[e0:e1],
                            out_dtype=x_h.dtype,
                            t_total=routed_total,
                            autotune=gemm_autotune,
                        )
                    else:
                        gate_up_g = grouped_int8_gemm(
                            a13_i8,
                            x13_scale,
                            w13_s8[e0:e1],
                            eff13[e0:e1],
                            gather_ids,
                            local_offsets,
                            rem_centre=rc13,
                            sum_a=sum_a13,
                            w_raw_eff_scale=raw_eff13[e0:e1],
                            out_dtype=torch.float32,
                            t_total=routed_total,
                            autotune=gemm_autotune,
                        )
                        if has_lora_w13:
                            assert hl_dev is not None
                            hl_dev.apply_w13_inplace(
                                gate_up_g, x_h, gather_ids, offsets_list[e0 : e1 + 1], expert_offset=e0
                            )
                        g_part, u_part = gate_up_g.chunk(2, dim=-1)
                        hidden_g = swiglu7_pair(
                            g_part, u_part, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias
                        ).to(x_h.dtype)
                        del gate_up_g, g_part, u_part
                    w13_s8 = None
                    a2_i8, x2_scale, sum_a2 = _quantize_act_head(
                        hidden_g, head_weights.w2_sign_in, head_weights.rot_in_w2, interop
                    )
                    del hidden_g
                    y_sorted_g = grouped_int8_gemm(
                        a2_i8,
                        x2_scale,
                        w2_s8[e0:e1],
                        eff2[e0:e1],
                        None,
                        local_offsets,
                        rem_centre=rc2,
                        sum_a=sum_a2,
                        w_raw_eff_scale=raw_eff2[e0:e1],
                        out_dtype=x_h.dtype,
                        t_total=routed_total,
                        autotune=gemm_autotune,
                    )
                    del a2_i8, x2_scale, sum_a2
                    w2_s8 = None
                    assert route_order is not None and topk_probs_2d is not None
                    fast_res = triton_moe_weighted_sum(
                        y_sorted_g, route_order, topk_probs_2d, out_dtype=x_h.dtype
                    )
                    if fast_res is not None:
                        result = fast_res
                    else:
                        out_acc = torch.zeros((s_len, d_head), device=x_h.device, dtype=torch.float32)
                        out_acc.index_add_(0, gather_ids.long(), y_sorted_g.float() * probs_sorted[:, None])
                        result = out_acc.to(x_h.dtype)
                    del y_sorted_g, local_offsets
                else:
                    out_acc = torch.zeros((s_len, d_head), device=x_h.device, dtype=torch.float32)
                    mega_hot_calls_local = _run_expert_groups_into_acc(
                        x_src=x_h,
                        a13_i8=a13_i8,
                        x13_scale=x13_scale,
                        sum_a13=sum_a13,
                        gather_ids=gather_ids,
                        probs_sorted=probs_sorted,
                        offsets=offsets,
                        offsets_list=offsets_list,
                        groups=groups,
                        out_acc=out_acc,
                        head_weights=head_weights,
                        eff13=eff13,
                        raw_eff13=raw_eff13,
                        eff2=eff2,
                        raw_eff2=raw_eff2,
                        rc13=rc13,
                        rc2=rc2,
                        d_head=d_head,
                        d_expert=d_expert,
                        max_rows=max_rows,
                        uses_fused_w13_swiglu=uses_fused_w13_swiglu,
                        swiglu_alpha=swiglu_alpha,
                        swiglu_limit=swiglu_limit,
                        swiglu_bias=swiglu_bias,
                        interop=interop,
                        hl_dev=hl_dev,
                        has_lora_w13=has_lora_w13,
                        has_lora_w2=has_lora_w2,
                        gemm_autotune=gemm_autotune,
                        w13_full=w13_s8,
                        w2_full=w2_s8,
                    )
                    result = out_acc.to(x_h.dtype)
                del a13_i8, x13_scale, sum_a13, gather_ids, probs_sorted, offsets, route_order, topk_probs_2d
        else:
            # Modes A (token_major + full_head) & B (token_major + expert_group)
            bytes_per_token = max(1, int(top_k) * bytes_per_routed_row)
            budget = int(plan.activation_budget)
            if budget < bytes_per_token:
                logging.warning(
                    "execute_fitq2_head: activation_budget=%d < minimum single-token estimate=%d "
                    "(triton_w13=%s, triton_w2=%s); using 1-token chunks",
                    budget,
                    bytes_per_token,
                    uses_triton_w13,
                    uses_triton_w2,
                )
            token_chunk = min(s_len, max(1, budget // bytes_per_token))
            reported_token_chunk = int(token_chunk)
            max_rows = max(1, budget // max(1, bytes_per_routed_row))

            if plan.decode_granularity == "full_head":
                if predecoded_w13 is not None:
                    w13_s8 = predecoded_w13[0]
                else:
                    w13_s8, _, _ = _decode_bank_s8_centered(
                        head_weights.code_w13, head_weights.w13_streams, 2 * d_expert, d_head, interop
                    )
                if predecoded_w2 is not None:
                    w2_s8 = predecoded_w2[0]
                else:
                    w2_s8, _, _ = _decode_bank_s8_centered(
                        head_weights.code_w2, head_weights.w2_streams, d_head, d_expert, interop
                    )
            else:
                w13_s8 = predecoded_w13[0] if predecoded_w13 is not None else None
                w2_s8 = predecoded_w2[0] if predecoded_w2 is not None else None

            out = torch.empty((s_len, d_head), device=x_h.device, dtype=x_h.dtype)
            for t0 in range(0, s_len, token_chunk):
                t1 = min(t0 + token_chunk, s_len)
                xc = x_h[t0:t1]
                c_len = t1 - t0
                if precomputed_routing is not None:
                    gather_ids, probs_sorted, offsets = _slice_precomputed_routing_for_chunk(
                        precomputed_routing, t0, t1, s_len, x_h.device
                    )
                    routed_total = int(gather_ids.numel())
                else:
                    gather_ids, probs_sorted, offsets = route_head_tokens(
                        xc,
                        router_weight,
                        expert_bias,
                        top_k=top_k,
                        route_scale=route_scale,
                        score_func=score_func,
                        route_norm=route_norm,
                        norm_eps=norm_eps,
                        stable_sort=stable_sort,
                    )
                    routed_total = c_len * int(top_k)
                if routed_total == 0:
                    out[t0:t1].zero_()
                    if plan.decode_granularity == "expert_group":
                        dead_skipped_local += num_experts
                    del gather_ids, probs_sorted, offsets
                    continue

                a13_i8, x13_scale, sum_a13 = _quantize_act_head(
                    xc, head_weights.w13_sign_in, head_weights.rot_in_w13, interop
                )

                if plan.decode_granularity == "expert_group":
                    # Mode B: grouped decode per token chunk (diagnostic ablation mode)
                    offsets_list = offsets.tolist()
                    counts = [offsets_list[i + 1] - offsets_list[i] for i in range(num_experts)]
                    groups = _plan_expert_groups(counts, plan.max_group_experts, max_rows)
                    dead_skipped_local += max(0, num_experts - sum(e1 - e0 for e0, e1, _ in groups))
                    chunk_out = torch.zeros((c_len, d_head), device=x_h.device, dtype=torch.float32)
                    mega_hot_calls_local += _run_expert_groups_into_acc(
                        x_src=xc,
                        a13_i8=a13_i8,
                        x13_scale=x13_scale,
                        sum_a13=sum_a13,
                        gather_ids=gather_ids,
                        probs_sorted=probs_sorted,
                        offsets=offsets,
                        offsets_list=offsets_list,
                        groups=groups,
                        out_acc=chunk_out,
                        head_weights=head_weights,
                        eff13=eff13,
                        raw_eff13=raw_eff13,
                        eff2=eff2,
                        raw_eff2=raw_eff2,
                        rc13=rc13,
                        rc2=rc2,
                        d_head=d_head,
                        d_expert=d_expert,
                        max_rows=max_rows,
                        uses_fused_w13_swiglu=uses_fused_w13_swiglu,
                        swiglu_alpha=swiglu_alpha,
                        swiglu_limit=swiglu_limit,
                        swiglu_bias=swiglu_bias,
                        interop=interop,
                        hl_dev=hl_dev,
                        has_lora_w13=has_lora_w13,
                        has_lora_w2=has_lora_w2,
                        gemm_autotune=gemm_autotune,
                        w13_full=w13_s8,
                        w2_full=w2_s8,
                    )
                    del a13_i8, x13_scale, sum_a13
                    out[t0:t1] = chunk_out.to(x_h.dtype)
                    del chunk_out, gather_ids, probs_sorted, offsets
                    continue

                # Mode A: existing production token_major + full_head path
                assert w13_s8 is not None and w2_s8 is not None
                off_list = offsets.tolist() if (has_lora_w13 or has_lora_w2) else None
                if uses_fused_w13_swiglu:
                    hidden = grouped_int8_gemm_swiglu7(
                        a13_i8,
                        x13_scale,
                        w13_s8,
                        eff13,
                        gather_ids,
                        offsets,
                        swiglu_alpha=swiglu_alpha,
                        swiglu_limit=swiglu_limit,
                        swiglu_bias=swiglu_bias,
                        rem_centre=rc13,
                        sum_a=sum_a13,
                        w_raw_eff_scale=raw_eff13,
                        out_dtype=x_h.dtype,
                        t_total=routed_total,
                        autotune=gemm_autotune,
                    )
                    del a13_i8, x13_scale, sum_a13
                else:
                    gate_up = grouped_int8_gemm(
                        a13_i8,
                        x13_scale,
                        w13_s8,
                        eff13,
                        gather_ids,
                        offsets,
                        rem_centre=rc13,
                        sum_a=sum_a13,
                        w_raw_eff_scale=raw_eff13,
                        out_dtype=torch.float32,
                        t_total=routed_total,
                        autotune=gemm_autotune,
                    )
                    del a13_i8, x13_scale, sum_a13
                    if has_lora_w13:
                        assert hl_dev is not None and off_list is not None
                        hl_dev.apply_w13_inplace(gate_up, xc, gather_ids, off_list)
                    g_part, u_part = gate_up.chunk(2, dim=-1)
                    hidden = swiglu7_pair(
                        g_part, u_part, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias
                    ).to(x_h.dtype)
                    del gate_up, g_part, u_part

                a2_i8, x2_scale, sum_a2 = _quantize_act_head(
                    hidden, head_weights.w2_sign_in, head_weights.rot_in_w2, interop
                )
                if not has_lora_w2:
                    del hidden

                y_sorted = grouped_int8_gemm(
                    a2_i8,
                    x2_scale,
                    w2_s8,
                    eff2,
                    None,
                    offsets,
                    rem_centre=rc2,
                    sum_a=sum_a2,
                    w_raw_eff_scale=raw_eff2,
                    out_dtype=torch.float32,
                    t_total=routed_total,
                    autotune=gemm_autotune,
                )
                del a2_i8, x2_scale, sum_a2
                if has_lora_w2:
                    assert hl_dev is not None and off_list is not None
                    hl_dev.apply_w2_inplace(y_sorted, hidden, off_list)
                    del hidden
                chunk_out = torch.zeros((c_len, d_head), device=x_h.device, dtype=torch.float32)
                chunk_out.index_add_(0, gather_ids.long(), y_sorted * probs_sorted[:, None])
                out[t0:t1] = chunk_out.to(x_h.dtype)
                del y_sorted, chunk_out, gather_ids, probs_sorted, offsets
            result = out
    finally:
        hl_dev = None
        w13_s8 = None
        w2_s8 = None
        out_acc = None

    with _MOE_EXEC_STATS_LOCK:
        _MOE_EXEC_STATS["last_token_chunk"] = int(reported_token_chunk)
        _MOE_EXEC_STATS["last_requested_mode"] = str(plan.requested_mode)
        _MOE_EXEC_STATS["last_resolved_mode"] = str(plan.resolved_mode)
        _MOE_EXEC_STATS["last_decode_granularity"] = str(plan.decode_granularity)
        _MOE_EXEC_STATS["last_group_size"] = int(plan.max_group_experts)
        if plan.resolved_mode == "expert_major":
            _MOE_EXEC_STATS["expert_major_calls"] = int(_MOE_EXEC_STATS["expert_major_calls"]) + 1
        else:
            _MOE_EXEC_STATS["token_major_calls"] = int(_MOE_EXEC_STATS["token_major_calls"]) + 1
        if plan.decode_granularity == "expert_group":
            _MOE_EXEC_STATS["grouped_decode_calls"] = int(_MOE_EXEC_STATS["grouped_decode_calls"]) + 1
        else:
            _MOE_EXEC_STATS["full_head_decode_calls"] = int(_MOE_EXEC_STATS["full_head_decode_calls"]) + 1
        if uses_fused_w13_swiglu:
            _MOE_EXEC_STATS["fused_w13_calls"] = int(_MOE_EXEC_STATS["fused_w13_calls"]) + 1
        elif uses_triton_w13:
            _MOE_EXEC_STATS["unfused_w13_calls"] = int(_MOE_EXEC_STATS["unfused_w13_calls"]) + 1
        else:
            _MOE_EXEC_STATS["eager_fallback_calls"] = int(_MOE_EXEC_STATS["eager_fallback_calls"]) + 1
        if dead_skipped_local:
            _MOE_EXEC_STATS["dead_experts_skipped"] = (
                int(_MOE_EXEC_STATS["dead_experts_skipped"]) + int(dead_skipped_local)
            )
        if mega_hot_calls_local:
            _MOE_EXEC_STATS["mega_hot_subslice_calls"] = (
                int(_MOE_EXEC_STATS["mega_hot_subslice_calls"]) + int(mega_hot_calls_local)
            )
    return result


def _try_execute_head_plan(
    x_h: torch.Tensor,
    head_weights: Fitq2HeadWeights,
    router_weight: torch.Tensor,
    expert_bias: Optional[torch.Tensor],
    plan: HeadExecPlan,
    *,
    top_k: int,
    route_scale: float,
    score_func: Literal["sigmoid", "softmax"] = "sigmoid",
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    interop: FitqInterop,
    predecoded_w13: Optional[tuple[torch.Tensor, float, float]] = None,
    predecoded_w2: Optional[tuple[torch.Tensor, float, float]] = None,
    head_lora: Optional[object] = None,
    gemm_autotune: bool = False,
    precomputed_routing: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    stable_sort: bool = False,
) -> tuple[Optional[torch.Tensor], bool]:
    """Run one head plan in an isolated frame so OOM tracebacks never pin failed GPU tensors."""
    try:
        y_dev = _execute_fitq2_head_with_plan(
            x_h,
            head_weights,
            router_weight,
            expert_bias,
            plan,
            top_k=top_k,
            route_scale=route_scale,
            score_func=score_func,
            route_norm=route_norm,
            norm_eps=norm_eps,
            swiglu_alpha=swiglu_alpha,
            swiglu_limit=swiglu_limit,
            swiglu_bias=swiglu_bias,
            interop=interop,
            predecoded_w13=predecoded_w13,
            predecoded_w2=predecoded_w2,
            head_lora=head_lora,
            gemm_autotune=gemm_autotune,
            precomputed_routing=precomputed_routing,
            stable_sort=stable_sort,
        )
        return y_dev, True
    except torch.cuda.OutOfMemoryError:
        return None, False


def _execute_head_with_oom_retry(
    xh_dev: torch.Tensor,
    hw_dev: Fitq2HeadWeights,
    rwh_dev: torch.Tensor,
    ebh_dev: Optional[torch.Tensor],
    *,
    head_idx: int,
    exec_device: torch.device,
    top_k: int,
    route_scale: float,
    score_func: Literal["sigmoid", "softmax"],
    route_norm: bool,
    norm_eps: float,
    swiglu_alpha: float,
    swiglu_limit: float,
    swiglu_bias: float,
    max_activation_bytes: Optional[int],
    interop: FitqInterop,
    head_lora: Optional[object],
    gemm_autotune: bool,
    moe_execution_mode: MoEExecutionMode,
    expert_group_size: Literal["auto"] | int,
    decode_granularity: DecodeGranularity,
    expert_double_buffer: bool,
    on_oom_release: Optional[Callable[[], None]] = None,
) -> torch.Tensor:
    """Post-transfer admission + traceback-isolated finite shrink OOM retry for one head."""
    s_len, d_head = xh_dev.shape
    num_experts, n_w13 = hw_dev.w13_s_row.shape
    d_expert = n_w13 // 2
    bytes_per_routed_row = _compute_head_row_bytes(
        xh_dev.device, hw_dev, d_head, d_expert, interop, head_lora
    )[0]
    min_row_bytes = max(1, bytes_per_routed_row)

    plan = resolve_head_exec_plan(
        device=exec_device,
        s_len=s_len,
        d_head=d_head,
        d_expert=d_expert,
        num_experts=num_experts,
        top_k=top_k,
        bytes_per_routed_row=bytes_per_routed_row,
        requested_mode=moe_execution_mode,
        expert_group_size=expert_group_size,
        decode_granularity=decode_granularity,
        expert_double_buffer=expert_double_buffer,
        max_activation_bytes=max_activation_bytes,
        predecoded=False,
        alpha_cache=0.5,
    )

    while True:
        yh_dev, ok = _try_execute_head_plan(
            xh_dev,
            hw_dev,
            rwh_dev,
            ebh_dev,
            plan,
            top_k=top_k,
            route_scale=route_scale,
            score_func=score_func,
            route_norm=route_norm,
            norm_eps=norm_eps,
            swiglu_alpha=swiglu_alpha,
            swiglu_limit=swiglu_limit,
            swiglu_bias=swiglu_bias,
            interop=interop,
            head_lora=head_lora,
            gemm_autotune=gemm_autotune,
        )
        if ok:
            assert yh_dev is not None
            return yh_dev
        with _MOE_EXEC_STATS_LOCK:
            _MOE_EXEC_STATS["oom_retries"] = int(_MOE_EXEC_STATS["oom_retries"]) + 1
        if on_oom_release is not None:
            on_oom_release()
        if exec_device.type == "cuda":
            _drain_head_streams(exec_device)
            torch.cuda.empty_cache()
        if plan.is_minimum(min_row_bytes):
            raise torch.cuda.OutOfMemoryError(
                f"MoE head {head_idx} failed even at minimum plan "
                f"(mode={plan.resolved_mode}, gran={plan.decode_granularity}, "
                f"group_size={plan.max_group_experts}, act={plan.activation_budget})"
            )
        shrunk = plan.shrink(min_row_bytes)
        if exec_device.type == "cuda":
            remeasured = resolve_head_exec_plan(
                device=exec_device,
                s_len=s_len,
                d_head=d_head,
                d_expert=d_expert,
                num_experts=num_experts,
                top_k=top_k,
                bytes_per_routed_row=bytes_per_routed_row,
                requested_mode=shrunk.resolved_mode,
                expert_group_size=(
                    shrunk.max_group_experts if shrunk.decode_granularity == "expert_group" else "auto"
                ),
                decode_granularity=shrunk.decode_granularity,
                expert_double_buffer=False,
                max_activation_bytes=shrunk.activation_budget,
                predecoded=False,
                alpha_cache=0.0,
            )
            plan = HeadExecPlan(
                requested_mode=shrunk.requested_mode,
                resolved_mode=shrunk.resolved_mode,
                requested_decode_granularity=shrunk.requested_decode_granularity,
                decode_granularity=shrunk.decode_granularity,
                max_group_experts=(
                    min(shrunk.max_group_experts, remeasured.max_group_experts)
                    if shrunk.decode_granularity == "expert_group"
                    else shrunk.max_group_experts
                ),
                activation_budget=max(
                    min_row_bytes, min(shrunk.activation_budget, remeasured.activation_budget)
                ),
                expert_double_buffer=False,
                alpha_cache=0.0,
                infeasible=remeasured.infeasible,
            )
        else:
            plan = shrunk


def execute_fitq2_head(
    x_h: torch.Tensor,
    head_weights: Fitq2HeadWeights,
    router_weight: torch.Tensor,
    expert_bias: Optional[torch.Tensor],
    *,
    top_k: int,
    route_scale: float,
    score_func: Literal["sigmoid", "softmax"] = "sigmoid",
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    max_activation_bytes: Optional[int] = None,
    interop: Optional[FitqInterop] = None,
    predecoded_w13: Optional[tuple[torch.Tensor, float, float]] = None,
    predecoded_w2: Optional[tuple[torch.Tensor, float, float]] = None,
    head_lora: Optional[object] = None,
    gemm_autotune: bool = False,
    moe_execution_mode: MoEExecutionMode = "token_major",
    expert_group_size: Literal["auto"] | int = "auto",
    decode_granularity: DecodeGranularity = "auto",
    expert_double_buffer: bool = False,
    precomputed_routing: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    stable_sort: bool = False,
) -> torch.Tensor:
    """Run one routed MoE head (`x_h [S, D]` -> `[S, D]`) supporting Modes A / B / C / D.

    Aligns all packed tensors onto `x_h.device` BEFORE running conservative post-transfer admission
    control (`resolve_head_exec_plan`), then executes via `_execute_fitq2_head_with_plan`.
    """
    interop = interop or get_fitq_interop()
    s_len, d_head = x_h.shape
    if s_len == 0:
        return torch.zeros_like(x_h)
    if head_weights.w13_streams.device != x_h.device:
        head_weights = head_weights.to(x_h.device)
    if router_weight.device != x_h.device:
        router_weight = router_weight.to(x_h.device)
    if expert_bias is not None and expert_bias.device != x_h.device:
        expert_bias = expert_bias.to(x_h.device)

    num_experts, n_w13 = head_weights.w13_s_row.shape
    d_expert = n_w13 // 2
    bytes_per_routed_row = _compute_head_row_bytes(
        x_h.device,
        head_weights,
        d_head,
        d_expert,
        interop,
        head_lora,
        predecoded_w13=predecoded_w13,
        predecoded_w2=predecoded_w2,
    )[0]

    plan = resolve_head_exec_plan(
        device=x_h.device,
        s_len=s_len,
        d_head=d_head,
        d_expert=d_expert,
        num_experts=num_experts,
        top_k=top_k,
        bytes_per_routed_row=bytes_per_routed_row,
        requested_mode=moe_execution_mode,
        expert_group_size=expert_group_size,
        decode_granularity=decode_granularity,
        expert_double_buffer=expert_double_buffer,
        max_activation_bytes=max_activation_bytes,
        predecoded=(predecoded_w13 is not None and predecoded_w2 is not None),
        alpha_cache=0.5,
    )
    return _execute_fitq2_head_with_plan(
        x_h,
        head_weights,
        router_weight,
        expert_bias,
        plan,
        top_k=top_k,
        route_scale=route_scale,
        score_func=score_func,
        route_norm=route_norm,
        norm_eps=norm_eps,
        swiglu_alpha=swiglu_alpha,
        swiglu_limit=swiglu_limit,
        swiglu_bias=swiglu_bias,
        interop=interop,
        predecoded_w13=predecoded_w13,
        predecoded_w2=predecoded_w2,
        head_lora=head_lora,
        gemm_autotune=gemm_autotune,
        precomputed_routing=precomputed_routing,
        stable_sort=stable_sort,
    )


class FITQMHLMoEBank:
    """Multi-Head FITQ 2.0 MoE execution engine with optional CUDA async head double-buffering."""

    def __init__(
        self,
        heads: list[Fitq2HeadWeights],
        *,
        head_buffer_slots: int = 2,
        interop: Optional[FitqInterop] = None,
    ) -> None:
        self.heads = heads
        self.head_buffer_slots = max(1, min(2, int(head_buffer_slots)))
        self.interop = interop or get_fitq_interop()

    def forward(
        self,
        x_heads: torch.Tensor,
        router_weight: torch.Tensor,
        expert_bias: Optional[torch.Tensor],
        *,
        top_k: int,
        route_scale: float,
        score_func: Literal["sigmoid", "softmax"] = "sigmoid",
        route_norm: bool = True,
        norm_eps: float = 1e-12,
        swiglu_alpha: float = 1.702,
        swiglu_limit: float = 7.0,
        swiglu_bias: float = 1.0,
        max_activation_bytes: Optional[int] = None,
        head_loras: Optional[dict[int, object]] = None,
        gemm_autotune: bool = False,
        head_buffer_slots_override: Optional[int] = None,
        moe_execution_mode: MoEExecutionMode = "token_major",
        expert_group_size: Literal["auto"] | int = "auto",
        decode_granularity: DecodeGranularity = "auto",
        expert_double_buffer: bool = False,
    ) -> torch.Tensor:
        """Run all `H` independent routing heads (`x_heads [S, H, D]` -> `[S, H, D]`)."""
        s_len, num_heads, d_head = x_heads.shape
        if len(self.heads) != num_heads:
            raise ValueError(f"Expected {num_heads} FITQ2 head banks, got {len(self.heads)}")
        if s_len == 0:
            return torch.empty_like(x_heads)
        e_cnt = router_weight.shape[0] // num_heads
        rw = router_weight.view(num_heads, e_cnt, d_head)
        eb = None if expert_bias is None else expert_bias.view(num_heads, e_cnt)
        device = x_heads.device
        out = torch.empty_like(x_heads)

        eff_slots = (
            self.head_buffer_slots
            if head_buffer_slots_override is None
            else max(1, min(2, int(head_buffer_slots_override)))
        )
        predecode_next = _allow_full_head_async_predecode(device, moe_execution_mode, decode_granularity)
        needs_packed_h2d = any(hw.w13_streams.device != device for hw in self.heads)
        use_async = False
        if (
            eff_slots >= 2
            and device.type == "cuda"
            and num_heads > 1
            and (predecode_next or needs_packed_h2d)
            and self.interop.cuda_rt.is_v2_inference_runtime_available(device)
        ):
            with torch.cuda.device(device):
                use_async = not torch.cuda.is_current_stream_capturing()

        if not use_async:
            use_head_retry = moe_execution_mode != "token_major" or decode_granularity == "expert_group"
            for h in range(num_heads):
                hw = self.heads[h]
                hw_dev = None
                try:
                    hw_dev = hw if hw.w13_streams.device == device else hw.to(device)
                    hl_h = None if head_loras is None else head_loras.get(h)
                    if use_head_retry:
                        yh = _execute_head_with_oom_retry(
                            x_heads[:, h],
                            hw_dev,
                            rw[h],
                            None if eb is None else eb[h],
                            head_idx=h,
                            exec_device=device,
                            top_k=top_k,
                            route_scale=route_scale,
                            score_func=score_func,
                            route_norm=route_norm,
                            norm_eps=norm_eps,
                            swiglu_alpha=swiglu_alpha,
                            swiglu_limit=swiglu_limit,
                            swiglu_bias=swiglu_bias,
                            max_activation_bytes=max_activation_bytes,
                            interop=self.interop,
                            head_lora=hl_h,
                            gemm_autotune=gemm_autotune,
                            moe_execution_mode=moe_execution_mode,
                            expert_group_size=expert_group_size,
                            decode_granularity=decode_granularity,
                            expert_double_buffer=expert_double_buffer,
                        )
                        out[:, h] = yh
                        del yh
                    else:
                        out[:, h] = execute_fitq2_head(
                            x_heads[:, h],
                            hw_dev,
                            rw[h],
                            None if eb is None else eb[h],
                            top_k=top_k,
                            route_scale=route_scale,
                            score_func=score_func,
                            route_norm=route_norm,
                            norm_eps=norm_eps,
                            swiglu_alpha=swiglu_alpha,
                            swiglu_limit=swiglu_limit,
                            swiglu_bias=swiglu_bias,
                            max_activation_bytes=max_activation_bytes,
                            interop=self.interop,
                            head_lora=hl_h,
                            gemm_autotune=gemm_autotune,
                            moe_execution_mode=moe_execution_mode,
                            expert_group_size=expert_group_size,
                            decode_granularity=decode_granularity,
                            expert_double_buffer=expert_double_buffer,
                        )
                finally:
                    hw_dev = None
            return out

        # High-throughput pinned-host + GPU async head H2D ring buffer for unpinned CPU heads (Mode C / D).
        if use_async and needs_packed_h2d and not predecode_next:
            ring = _get_head_h2d_ring(device)
            if ring.use_lock.acquire(blocking=False):
                ring_active = False
                ring_slots = 0
                try:
                    h0 = self.heads[0]
                    head_packed_b = sum(
                        int(getattr(h0, f).numel()) * int(getattr(h0, f).element_size())
                        for f in _HEAD_TENSOR_FIELDS
                        if getattr(h0, f) is not None
                    )
                    free_b, _ = torch.cuda.mem_get_info(device)
                    cached_unused = max(
                        0,
                        int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
                    )
                    eff_free = int(free_b) + cached_unused
                    if eff_free >= (head_packed_b * 3 + (3 << 30)):
                        ring_slots = 3
                    elif eff_free >= (head_packed_b * 2 + (1536 << 20)):
                        ring_slots = 2
                    if ring_slots >= 2:
                        ring.start(self.heads, active_slots=ring_slots)
                        ring_active = True
                except RuntimeError:
                    ring.release_gpu_on_oom()
                    ring_active = False

                if ring_active:
                    oom_dropped = False

                    def _drop_ring_on_oom() -> None:
                        nonlocal oom_dropped
                        if not oom_dropped:
                            oom_dropped = True
                            ring.release_gpu_on_oom()

                    try:
                        with torch.cuda.device(device):
                            for h in range(num_heads):
                                if oom_dropped:
                                    hw = self.heads[h]
                                    hw_dev = hw if hw.w13_streams.device == device else hw.to(device)
                                else:
                                    hw_dev = ring.get(h)
                                yh = _execute_head_with_oom_retry(
                                    x_heads[:, h],
                                    hw_dev,
                                    rw[h],
                                    None if eb is None else eb[h],
                                    head_idx=h,
                                    exec_device=device,
                                    top_k=top_k,
                                    route_scale=route_scale,
                                    score_func=score_func,
                                    route_norm=route_norm,
                                    norm_eps=norm_eps,
                                    swiglu_alpha=swiglu_alpha,
                                    swiglu_limit=swiglu_limit,
                                    swiglu_bias=swiglu_bias,
                                    max_activation_bytes=max_activation_bytes,
                                    interop=self.interop,
                                    head_lora=None if head_loras is None else head_loras.get(h),
                                    gemm_autotune=gemm_autotune,
                                    moe_execution_mode=moe_execution_mode,
                                    expert_group_size=expert_group_size,
                                    decode_granularity=decode_granularity,
                                    expert_double_buffer=expert_double_buffer,
                                    on_oom_release=_drop_ring_on_oom,
                                )
                                out[:, h] = yh
                                del yh
                                if not oom_dropped:
                                    ring.done()
                        return out
                    finally:
                        ring.stop()
                        try:
                            torch.cuda.current_stream(device).wait_stream(ring._copy_stream)
                        except RuntimeError:
                            pass
                        ring.use_lock.release()
                else:
                    ring.use_lock.release()

        with torch.cuda.device(device):
            compute_stream = torch.cuda.current_stream(device)
            dec_stream = _get_decode_stream(device)
            ev_in = torch.cuda.Event()
            ev_in.record(compute_stream)
            dec_stream.wait_event(ev_in)

            stage_w2 = False
            if predecode_next:
                try:
                    free_b, _ = torch.cuda.mem_get_info(device)
                    cached_unused = max(
                        0,
                        int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
                    )
                    h0 = self.heads[0]
                    n_w13_0 = int(h0.w13_s_row.shape[1])
                    w2_dec_b = int(e_cnt) * d_head * (n_w13_0 // 2)
                    stage_w2 = (int(free_b) + cached_unused) >= (w2_dec_b * 3 + (512 << 20))
                except RuntimeError:
                    stage_w2 = False

            def _stage_head(h_idx: int):
                hw = self.heads[h_idx]
                with torch.cuda.stream(dec_stream):
                    if hw.w13_streams.device == device:
                        hw_dev = hw
                        hw_dev.record_stream(dec_stream)
                    else:
                        hw_dev = hw.to(device, non_blocking=True)
                    if predecode_next:
                        n_w13 = hw_dev.w13_s_row.shape[1]
                        pre_w13 = _decode_bank_s8_centered(
                            hw_dev.code_w13, hw_dev.w13_streams, n_w13, d_head, self.interop
                        )
                        pre_w2 = (
                            _decode_bank_s8_centered(
                                hw_dev.code_w2, hw_dev.w2_streams, d_head, n_w13 // 2, self.interop
                            )
                            if stage_w2
                            else None
                        )
                    else:
                        pre_w13 = None
                        pre_w2 = None
                    ev = torch.cuda.Event()
                    ev.record(dec_stream)
                return hw_dev, pre_w13, pre_w2, ev

            staged = _stage_head(0)

            def _drop_staged_on_oom() -> None:
                nonlocal staged
                if staged is not None:
                    try:
                        dec_stream.synchronize()
                    except RuntimeError:
                        pass
                    staged = None

            try:
                for h in range(num_heads):
                    if staged is None:
                        staged = _stage_head(h)
                    hw_dev, pre_w13, pre_w2, ev = staged
                    staged = None
                    compute_stream.wait_event(ev)
                    hw_dev.record_stream(compute_stream)
                    if pre_w13 is not None:
                        pre_w13[0].record_stream(compute_stream)
                    if pre_w2 is not None:
                        pre_w2[0].record_stream(compute_stream)
                    if h + 1 < num_heads:
                        staged = _stage_head(h + 1)
                    if predecode_next:
                        out[:, h] = execute_fitq2_head(
                            x_heads[:, h],
                            hw_dev,
                            rw[h],
                            None if eb is None else eb[h],
                            top_k=top_k,
                            route_scale=route_scale,
                            score_func=score_func,
                            route_norm=route_norm,
                            norm_eps=norm_eps,
                            swiglu_alpha=swiglu_alpha,
                            swiglu_limit=swiglu_limit,
                            swiglu_bias=swiglu_bias,
                            max_activation_bytes=max_activation_bytes,
                            interop=self.interop,
                            predecoded_w13=pre_w13,
                            predecoded_w2=pre_w2,
                            head_lora=None if head_loras is None else head_loras.get(h),
                            gemm_autotune=gemm_autotune,
                            moe_execution_mode=moe_execution_mode,
                            expert_group_size=expert_group_size,
                            decode_granularity=decode_granularity,
                            expert_double_buffer=expert_double_buffer,
                        )
                    else:
                        yh = _execute_head_with_oom_retry(
                            x_heads[:, h],
                            hw_dev,
                            rw[h],
                            None if eb is None else eb[h],
                            head_idx=h,
                            exec_device=device,
                            top_k=top_k,
                            route_scale=route_scale,
                            score_func=score_func,
                            route_norm=route_norm,
                            norm_eps=norm_eps,
                            swiglu_alpha=swiglu_alpha,
                            swiglu_limit=swiglu_limit,
                            swiglu_bias=swiglu_bias,
                            max_activation_bytes=max_activation_bytes,
                            interop=self.interop,
                            head_lora=None if head_loras is None else head_loras.get(h),
                            gemm_autotune=gemm_autotune,
                            moe_execution_mode=moe_execution_mode,
                            expert_group_size=expert_group_size,
                            decode_granularity=decode_granularity,
                            expert_double_buffer=expert_double_buffer,
                            on_oom_release=_drop_staged_on_oom,
                        )
                        out[:, h] = yh
                        del yh
            finally:
                if staged is not None:
                    compute_stream.wait_event(staged[-1])
                compute_stream.wait_stream(dec_stream)
        return out

    def forward_cpu_io_inplace(
        self,
        x_heads_cpu: torch.Tensor,
        router_weight_cpu: torch.Tensor,
        expert_bias_cpu: Optional[torch.Tensor],
        *,
        exec_device: torch.device,
        top_k: int,
        route_scale: float,
        score_func: Literal["sigmoid", "softmax"] = "sigmoid",
        route_norm: bool = True,
        norm_eps: float = 1e-12,
        swiglu_alpha: float = 1.702,
        swiglu_limit: float = 7.0,
        swiglu_bias: float = 1.0,
        max_activation_bytes: int = 256 << 20,
        head_loras: Optional[dict[int, object]] = None,
        moe_execution_mode: MoEExecutionMode = "token_major",
        expert_group_size: Literal["auto"] | int = "auto",
        decode_granularity: DecodeGranularity = "auto",
        expert_double_buffer: bool = False,
    ) -> torch.Tensor:
        """Low-VRAM head-by-head execution overwriting CPU `x_heads_cpu [S, H, D]` in-place.

        Automatically enables VRAM-guarded 2-slot async head prefetch/decode (`dec_stream`) only
        when full-head predecoding is permitted and live free VRAM comfortably fits the staged next
        head; otherwise runs synchronous per-head execution with post-transfer admission control,
        traceback-isolated finite OOM shrink, and transactional per-head CPU commit.
        """
        s_len, num_heads, d_head = x_heads_cpu.shape
        if len(self.heads) != num_heads:
            raise ValueError(f"Expected {num_heads} FITQ2 head banks, got {len(self.heads)}")
        if s_len == 0:
            return x_heads_cpu
        e_cnt = router_weight_cpu.shape[0] // num_heads
        rw = router_weight_cpu.detach().view(num_heads, e_cnt, d_head)
        eb = None if expert_bias_cpu is None else expert_bias_cpu.detach().view(num_heads, e_cnt)

        predecode_next = _allow_full_head_async_predecode(
            exec_device, moe_execution_mode, decode_granularity
        )
        use_async = False
        stage_w2 = False
        if (
            self.head_buffer_slots >= 2
            and exec_device.type == "cuda"
            and num_heads > 1
            and self.interop.cuda_rt.is_v2_inference_runtime_available(exec_device)
        ):
            with torch.cuda.device(exec_device):
                if not torch.cuda.is_current_stream_capturing():
                    try:
                        free_vram, _ = torch.cuda.mem_get_info(exec_device)
                        cached_unused = max(
                            0,
                            int(torch.cuda.memory_reserved(exec_device))
                            - int(torch.cuda.memory_allocated(exec_device)),
                        )
                        eff_free_vram = int(free_vram) + (cached_unused // 2)
                        h0 = self.heads[0]
                        n_w13 = int(h0.w13_s_row.shape[1])
                        d_exp = n_w13 // 2
                        packed_b = int(h0.w13_streams.numel() * h0.w13_streams.element_size()) + int(
                            h0.w2_streams.numel() * h0.w2_streams.element_size()
                        )
                        w13_dec_b = int(e_cnt) * n_w13 * d_head
                        w2_dec_b = int(e_cnt) * d_head * d_exp
                        xh_b = s_len * d_head * int(x_heads_cpu.element_size())
                        if predecode_next:
                            # Include stream-pending w13 cushion so 4 GB GPUs never thrash 512 MiB cudaMalloc OOMs!
                            est_2slot = (
                                (packed_b + w13_dec_b + w2_dec_b + 2 * xh_b + int(max_activation_bytes))
                                + (packed_b + 2 * w13_dec_b + xh_b)
                                + (384 << 20)
                            )
                            if eff_free_vram >= est_2slot:
                                use_async = True
                                stage_w2 = eff_free_vram >= est_2slot + w2_dec_b
                            else:
                                # Automatically demote to Packed-Only Async H2D + D2H (eliminates 512 MiB OOM thrash!).
                                predecode_next = False
                        if not predecode_next:
                            # Packed-only async H2D + pinned async D2H reinvestment (ZERO 512 MiB predecode!).
                            if decode_granularity == "full_head" or moe_execution_mode == "token_major":
                                active_dec_b = w13_dec_b + w2_dec_b
                            else:
                                g_est = (
                                    int(expert_group_size)
                                    if isinstance(expert_group_size, int) and not isinstance(expert_group_size, bool)
                                    else min(64, int(e_cnt))
                                )
                                g_est = max(1, min(int(e_cnt), g_est))
                                active_dec_b = g_est * n_w13 * d_head
                            act_est = min(int(max_activation_bytes), 256 << 20)
                            est_2slot = (
                                (packed_b + active_dec_b + 2 * xh_b + act_est)
                                + (packed_b + xh_b)
                                + (384 << 20)
                            )
                            use_async = eff_free_vram >= est_2slot
                            stage_w2 = False
                    except RuntimeError:
                        use_async = False
                        stage_w2 = False

        with torch.inference_mode(False), torch.no_grad():
            if not use_async:
                for h in range(num_heads):
                    hw_dev = None
                    xh_dev = None
                    rwh_dev = None
                    ebh_dev = None
                    yh_dev = None
                    try:
                        hw = self.heads[h]
                        # Transfer packed head + inputs onto exec_device FIRST before admission control!
                        hw_dev = hw if hw.w13_streams.device == exec_device else hw.to(exec_device)
                        xh_dev = x_heads_cpu[:, h].contiguous().to(device=exec_device)
                        rwh_dev = rw[h].to(device=exec_device)
                        ebh_dev = None if eb is None else eb[h].to(device=exec_device)
                        yh_dev = _execute_head_with_oom_retry(
                            xh_dev,
                            hw_dev,
                            rwh_dev,
                            ebh_dev,
                            head_idx=h,
                            exec_device=exec_device,
                            top_k=top_k,
                            route_scale=route_scale,
                            score_func=score_func,
                            route_norm=route_norm,
                            norm_eps=norm_eps,
                            swiglu_alpha=swiglu_alpha,
                            swiglu_limit=swiglu_limit,
                            swiglu_bias=swiglu_bias,
                            max_activation_bytes=int(max_activation_bytes),
                            interop=self.interop,
                            head_lora=None if head_loras is None else head_loras.get(h),
                            gemm_autotune=False,
                            moe_execution_mode=moe_execution_mode,
                            expert_group_size=expert_group_size,
                            decode_granularity=decode_granularity,
                            expert_double_buffer=expert_double_buffer,
                        )
                        # Transactional per-head commit: ONLY overwrite x_heads_cpu[:, h] after head h succeeds!
                        x_heads_cpu[:, h].copy_(yh_dev.to(device="cpu", dtype=x_heads_cpu.dtype))
                    finally:
                        yh_dev = None
                        xh_dev = None
                        rwh_dev = None
                        ebh_dev = None
                        hw_dev = None
                return x_heads_cpu

            with torch.cuda.device(exec_device):
                compute_stream = torch.cuda.current_stream(exec_device)
                dec_stream = _get_decode_stream(exec_device)
                d2h_stream = _get_d2h_stream(exec_device)
                ev_in = torch.cuda.Event()
                ev_in.record(compute_stream)
                dec_stream.wait_event(ev_in)

                dev_tag = exec_device.index if exec_device.index is not None else torch.cuda.current_device()
                xh_leases: list[Optional[PinnedBufferLease]] = [
                    _MOE_PIN_POOL.checkout(
                        (f"cuda:{dev_tag}", "moe_xh", x_heads_cpu.dtype),
                        (s_len, d_head),
                        x_heads_cpu.dtype,
                    )
                    for _ in range(2)
                ]
                yh_leases: list[Optional[PinnedBufferLease]] = [
                    _MOE_PIN_POOL.checkout(
                        (f"cuda:{dev_tag}", "moe_yh", x_heads_cpu.dtype),
                        (s_len, d_head),
                        x_heads_cpu.dtype,
                    )
                    for _ in range(2)
                ]
                xh_pins: list[Optional[torch.Tensor]] = [None if l is None else l.tensor for l in xh_leases]
                yh_pins: list[Optional[torch.Tensor]] = [None if l is None else l.tensor for l in yh_leases]
                use_async_d2h = yh_pins[0] is not None and yh_pins[1] is not None
                xh_ev_done: list[Optional[torch.cuda.Event]] = [None, None]
                pending_d2h: list[Optional[tuple[int, torch.cuda.Event]]] = [None, None]

                def _drain_d2h_slot(slot_i: int) -> None:
                    pend = pending_d2h[slot_i]
                    if pend is not None:
                        prev_h, ev_d = pend
                        ev_d.synchronize()
                        pin_buf = yh_pins[slot_i]
                        assert pin_buf is not None
                        x_heads_cpu[:, prev_h].copy_(pin_buf)
                        pending_d2h[slot_i] = None

                def _stage_head_cpu_io(h_idx: int):
                    slot_x = h_idx & 1
                    hw = self.heads[h_idx]
                    x_pin = xh_pins[slot_x]
                    if x_pin is not None:
                        if xh_ev_done[slot_x] is not None:
                            xh_ev_done[slot_x].synchronize()
                            xh_ev_done[slot_x] = None
                        x_pin.copy_(x_heads_cpu[:, h_idx])
                        xh_src = x_pin
                    else:
                        xh_src = x_heads_cpu[:, h_idx].contiguous()
                    with torch.cuda.stream(dec_stream):
                        if hw.w13_streams.device == exec_device:
                            hw_dev = hw
                            hw_dev.record_stream(dec_stream)
                        else:
                            hw_dev = hw.to(exec_device, non_blocking=True)
                        xh_dev = xh_src.to(device=exec_device, non_blocking=True)
                        if x_pin is not None:
                            ev_xh = torch.cuda.Event()
                            ev_xh.record(dec_stream)
                            xh_ev_done[slot_x] = ev_xh
                        rwh_dev = rw[h_idx].to(device=exec_device, non_blocking=True)
                        ebh_dev = None if eb is None else eb[h_idx].to(device=exec_device, non_blocking=True)
                        if predecode_next:
                            n_w13 = hw_dev.w13_s_row.shape[1]
                            pre_w13 = _decode_bank_s8_centered(
                                hw_dev.code_w13, hw_dev.w13_streams, n_w13, d_head, self.interop
                            )
                            pre_w2 = (
                                _decode_bank_s8_centered(
                                    hw_dev.code_w2, hw_dev.w2_streams, d_head, n_w13 // 2, self.interop
                                )
                                if stage_w2
                                else None
                            )
                        else:
                            pre_w13 = None
                            pre_w2 = None
                        ev = torch.cuda.Event()
                        ev.record(dec_stream)
                    return hw_dev, xh_dev, rwh_dev, ebh_dev, pre_w13, pre_w2, ev

                staged = None
                had_error = False

                def _drop_staged_cpu_io_on_oom() -> None:
                    nonlocal staged
                    if staged is not None:
                        try:
                            dec_stream.synchronize()
                        except RuntimeError:
                            pass
                        staged = None

                try:
                    staged = _stage_head_cpu_io(0)
                    for h in range(num_heads):
                        if staged is None:
                            staged = _stage_head_cpu_io(h)
                        hw_dev, xh_dev, rwh_dev, ebh_dev, pre_w13, pre_w2, ev = staged
                        staged = None
                        compute_stream.wait_event(ev)
                        hw_dev.record_stream(compute_stream)
                        xh_dev.record_stream(compute_stream)
                        rwh_dev.record_stream(compute_stream)
                        if ebh_dev is not None:
                            ebh_dev.record_stream(compute_stream)
                        if pre_w13 is not None:
                            pre_w13[0].record_stream(compute_stream)
                        if pre_w2 is not None:
                            pre_w2[0].record_stream(compute_stream)
                        if h + 1 < num_heads:
                            staged = _stage_head_cpu_io(h + 1)
                        if predecode_next:
                            yh_dev = execute_fitq2_head(
                                xh_dev,
                                hw_dev,
                                rwh_dev,
                                ebh_dev,
                                top_k=top_k,
                                route_scale=route_scale,
                                score_func=score_func,
                                route_norm=route_norm,
                                norm_eps=norm_eps,
                                swiglu_alpha=swiglu_alpha,
                                swiglu_limit=swiglu_limit,
                                swiglu_bias=swiglu_bias,
                                max_activation_bytes=int(max_activation_bytes),
                                interop=self.interop,
                                predecoded_w13=pre_w13,
                                predecoded_w2=pre_w2,
                                head_lora=None if head_loras is None else head_loras.get(h),
                                moe_execution_mode=moe_execution_mode,
                                expert_group_size=expert_group_size,
                                decode_granularity=decode_granularity,
                                expert_double_buffer=expert_double_buffer,
                            )
                        else:
                            yh_dev = _execute_head_with_oom_retry(
                                xh_dev,
                                hw_dev,
                                rwh_dev,
                                ebh_dev,
                                head_idx=h,
                                exec_device=exec_device,
                                top_k=top_k,
                                route_scale=route_scale,
                                score_func=score_func,
                                route_norm=route_norm,
                                norm_eps=norm_eps,
                                swiglu_alpha=swiglu_alpha,
                                swiglu_limit=swiglu_limit,
                                swiglu_bias=swiglu_bias,
                                max_activation_bytes=int(max_activation_bytes),
                                interop=self.interop,
                                head_lora=None if head_loras is None else head_loras.get(h),
                                gemm_autotune=False,
                                moe_execution_mode=moe_execution_mode,
                                expert_group_size=expert_group_size,
                                decode_granularity=decode_granularity,
                                expert_double_buffer=expert_double_buffer,
                                on_oom_release=_drop_staged_cpu_io_on_oom,
                            )
                        if use_async_d2h:
                            slot_y = h & 1
                            _drain_d2h_slot(slot_y)
                            ev_comp = torch.cuda.Event()
                            ev_comp.record(compute_stream)
                            with torch.cuda.stream(d2h_stream):
                                d2h_stream.wait_event(ev_comp)
                                yh_dev.record_stream(d2h_stream)
                                pin_out = yh_pins[slot_y]
                                assert pin_out is not None
                                pin_out.copy_(yh_dev, non_blocking=True)
                                ev_d = torch.cuda.Event()
                                ev_d.record(d2h_stream)
                            pending_d2h[slot_y] = (h, ev_d)
                            # Opportunistically drain the other slot if already finished while GPU runs h+1
                            other_slot = slot_y ^ 1
                            if pending_d2h[other_slot] is not None and pending_d2h[other_slot][1].query():
                                _drain_d2h_slot(other_slot)
                        else:
                            x_heads_cpu[:, h].copy_(yh_dev.to(device="cpu", dtype=x_heads_cpu.dtype))
                        del yh_dev, xh_dev, rwh_dev, ebh_dev, hw_dev, pre_w13, pre_w2
                    for slot_i in range(2):
                        _drain_d2h_slot(slot_i)
                except BaseException:
                    had_error = True
                    raise
                finally:
                    sync_errors: list[BaseException] = []
                    if staged is not None:
                        try:
                            compute_stream.wait_event(staged[-1])
                        except BaseException as exc:
                            sync_errors.append(exc)
                        staged = None
                    for ev_xh in xh_ev_done:
                        if ev_xh is not None:
                            try:
                                ev_xh.synchronize()
                            except BaseException as exc:
                                sync_errors.append(exc)
                    for slot_i in range(2):
                        pend = pending_d2h[slot_i]
                        if pend is not None:
                            try:
                                pend[1].synchronize()
                            except BaseException as exc:
                                sync_errors.append(exc)
                            pending_d2h[slot_i] = None
                    if had_error:
                        try:
                            dec_stream.synchronize()
                        except BaseException as exc:
                            sync_errors.append(exc)
                    try:
                        compute_stream.wait_stream(dec_stream)
                    except BaseException as exc:
                        sync_errors.append(exc)
                    try:
                        d2h_stream.synchronize()
                    except BaseException as exc:
                        sync_errors.append(exc)
                    sync_ok = not sync_errors
                    for lease in xh_leases:
                        if lease is not None:
                            lease.release(safe_to_reuse=sync_ok)
                    for lease in yh_leases:
                        if lease is not None:
                            lease.release(safe_to_reuse=sync_ok)
                    # Propagate synchronization failure ONLY when the body succeeded so we never mask the original exception!
                    if sync_errors and not had_error:
                        raise sync_errors[0]
        return x_heads_cpu
