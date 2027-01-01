# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Independent VRAM & Host-RAM runtime execution policy and tiered MoE placement planner.

Preserves the proven 4 GB `LEGACY_POLICY` execution path untouched while enabling:
  - Hybrid RAM static full-layer MoE residency on ANY GPU (4 GB -> 96 GB) whenever host RAM permits.
  - High-VRAM static packed GPU layer caching, dynamic activation workspace budgeting, and
    projection-aware Triton INT8 GEMM autotuning exclusively on eligible >= 16 GiB CUDA GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Literal, Mapping, Optional, Sequence

import torch

from .config import Magi2Config

GiB = 1 << 30
MiB = 1 << 20

PerformanceMode = Literal["auto", "legacy", "high_vram"]
AutotuneMode = Literal["auto", "disabled", "enabled"]
PlacementPolicy = Literal["spaced", "contiguous"]
MoEExecutionMode = Literal["auto", "token_major", "expert_major"]
DecodeGranularity = Literal["auto", "full_head", "expert_group"]


@dataclass(frozen=True)
class Magi2RuntimePolicy:
    """Immutable per-handle execution policy governing VRAM & RAM caching, workspace, and autotune."""

    performance_mode: PerformanceMode = "legacy"
    high_vram: bool = False

    # VRAM optimization controls (all strictly disabled/neutral in LEGACY_POLICY)
    gpu_cache_bytes: int = 0
    workspace_bytes: Optional[int] = None
    workspace_cap_bytes: int = 2 * GiB
    gemm_autotune: bool = False
    reserve_vram_bytes: int = 0

    # Independent Host-RAM & NVMe I/O controls (usable on 4 GB GPUs too when RAM is abundant)
    ram_cache_bytes: int = 0
    ram_reserve_bytes: int = 4 * GiB
    pinned_pool_bytes: int = 0
    io_threads: int = 4
    placement: PlacementPolicy = "spaced"

    # Optional Head-Parallel Multi-GPU MoE controls (strictly empty/False in LEGACY_POLICY & single-GPU)
    moe_devices: tuple[str, ...] = ()
    head_parallel_moe: bool = False

    # Expert-Major MoE execution controls (LEGACY_POLICY stays strictly on token_major)
    moe_execution_mode: MoEExecutionMode = "token_major"
    expert_group_size: Literal["auto"] | int = "auto"
    decode_granularity: DecodeGranularity = "auto"
    expert_double_buffer: bool = False
    quant_bpw_est: Optional[float] = None
    gpu_arch: Optional[str] = None


LEGACY_POLICY = Magi2RuntimePolicy()


@dataclass(frozen=True)
class HeadShardPlan:
    """Balanced contiguous partition of `H` independent MoE routing heads across `G` execution devices."""

    devices: tuple[torch.device, ...]
    head_indices_per_device: tuple[tuple[int, ...], ...]
    head_to_device_idx: tuple[int, ...]
    num_heads: int

    @property
    def num_shards(self) -> int:
        return len(self.devices)

    @property
    def is_multi_shard(self) -> bool:
        return len(self.devices) > 1


def _canonicalize_policy_device(dev_spec: torch.device | str) -> torch.device:
    if isinstance(dev_spec, str):
        s = dev_spec.strip().lower()
        if s.isdigit():
            dev = torch.device("cuda", int(s))
        else:
            dev = torch.device(s)
    else:
        dev = torch.device(dev_spec)
    if dev.type == "cuda" and dev.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        dev = torch.device("cuda", idx)
    return dev


def parse_moe_devices(
    moe_devices: Optional[str | Sequence[torch.device | str]],
    primary_device: torch.device | str,
    *,
    performance_mode: PerformanceMode = "auto",
    max_devices: Optional[int] = None,
    _cuda_device_count: Optional[int] = None,
) -> tuple[torch.device, ...]:
    """Parse optional `moe_devices` into an ordered tuple of execution devices for Head-Parallel MoE.

    - `None` / `""` / `"single"` -> `(primary_device,)` (100% single-GPU legacy-compatible default).
    - `"auto"` -> all visible CUDA GPUs (`primary_device` first) when >= 2 GPUs exist and not in `legacy` mode.
    - `"all"` -> all visible CUDA GPUs (`primary_device` first) whenever CUDA is active (explicit multi-GPU request).
    - CSV string (`"0,1"`, `"cuda:0,cuda:1"`) or sequence -> explicit validated devices.
    """
    primary = _canonicalize_policy_device(primary_device)
    cuda_cnt = (
        int(_cuda_device_count)
        if _cuda_device_count is not None
        else (int(torch.cuda.device_count()) if torch.cuda.is_available() else 0)
    )

    if moe_devices is None:
        return (primary,)

    raw_items: list[torch.device | str]
    if isinstance(moe_devices, str):
        s = moe_devices.strip()
        if not s or s.lower() in ("single", "none", "off", "false"):
            return (primary,)
        if s.lower() == "auto":
            if performance_mode == "legacy" or primary.type != "cuda" or cuda_cnt < 2:
                return (primary,)
            ordered = [primary] + [
                torch.device("cuda", i) for i in range(cuda_cnt) if i != primary.index
            ]
            if max_devices is not None and max_devices > 0:
                ordered = ordered[: int(max_devices)]
            return tuple(ordered)
        if s.lower() == "all":
            if primary.type != "cuda" or cuda_cnt < 2:
                return (primary,)
            ordered = [primary] + [
                torch.device("cuda", i) for i in range(cuda_cnt) if i != primary.index
            ]
            if max_devices is not None and max_devices > 0:
                ordered = ordered[: int(max_devices)]
            return tuple(ordered)
        raw_items = [tok.strip() for tok in s.split(",") if tok.strip()]
    else:
        raw_items = list(moe_devices)

    if not raw_items:
        return (primary,)

    parsed: list[torch.device] = []
    seen_cuda: set[int] = set()
    for item in raw_items:
        d = _canonicalize_policy_device(item)
        if d.type == "cuda":
            idx = int(d.index if d.index is not None else 0)
            if idx < 0 or idx >= cuda_cnt:
                raise ValueError(
                    f"Requested CUDA device {d} in moe_devices={moe_devices!r}, "
                    f"but only {cuda_cnt} CUDA device(s) are visible"
                )
            if idx in seen_cuda:
                continue
            seen_cuda.add(idx)
            parsed.append(torch.device("cuda", idx))
        else:
            parsed.append(d)

    if not parsed:
        return (primary,)
    if max_devices is not None and max_devices > 0:
        parsed = parsed[: int(max_devices)]
    return tuple(parsed)


def plan_head_shards(
    num_heads: int,
    devices: Sequence[torch.device | str],
    *,
    device_weights: Optional[Sequence[float]] = None,
) -> HeadShardPlan:
    """Partition `num_heads` independent MoE heads contiguously across `devices`.

    Defaults to equal compute balance (`device_weights=None`). When positive `device_weights` are
    supplied (e.g. heterogeneous GPU capacities), allocates heads proportionally via largest-remainder
    apportionment while guaranteeing at least 1 head per active device.
    """
    h_cnt = int(num_heads)
    if h_cnt <= 0:
        raise ValueError(f"num_heads must be positive, got {h_cnt}")
    dev_list = [_canonicalize_policy_device(d) for d in devices]
    if not dev_list:
        raise ValueError("plan_head_shards requires at least one device")

    # Never allocate empty shards if more devices than heads are passed.
    active_devs = tuple(dev_list[: min(h_cnt, len(dev_list))])
    g = len(active_devs)

    if device_weights is not None:
        raw_w = [float(w) for w in list(device_weights)[:g]]
        if len(raw_w) != g or any((not math.isfinite(w)) or w <= 0.0 for w in raw_w):
            raise ValueError(f"device_weights must contain {g} finite positive floats, got {device_weights!r}")
        w_sum = sum(raw_w)
        quotas = [h_cnt * (w / w_sum) for w in raw_w]
        counts = [int(math.floor(q)) for q in quotas]
        rem_total = h_cnt - sum(counts)
        order = sorted(range(g), key=lambda i: (quotas[i] - counts[i], raw_w[i]), reverse=True)
        for i in order[:rem_total]:
            counts[i] += 1
        # Guarantee >= 1 head per active device by borrowing from the largest shard(s).
        for i in range(g):
            if counts[i] == 0:
                donor = max(range(g), key=lambda j: (counts[j], raw_w[j]))
                counts[donor] -= 1
                counts[i] += 1
    else:
        base = h_cnt // g
        rem = h_cnt % g
        counts = [base + (1 if i < rem else 0) for i in range(g)]

    shards: list[tuple[int, ...]] = []
    head_to_dev = [0] * h_cnt
    cursor = 0
    for shard_idx, sz in enumerate(counts):
        ids = tuple(range(cursor, cursor + sz))
        shards.append(ids)
        for h in ids:
            head_to_dev[h] = shard_idx
        cursor += sz

    assert cursor == h_cnt
    return HeadShardPlan(
        devices=active_devs,
        head_indices_per_device=tuple(shards),
        head_to_device_idx=tuple(head_to_dev),
        num_heads=h_cnt,
    )


@dataclass(frozen=True)
class WorkerDevicePolicy:
    """Per-GPU execution policy resolved independently for each shard in Head-Parallel MoE."""

    device: torch.device
    high_vram: bool
    gpu_cache_bytes: int
    reserve_vram_bytes: int
    workspace_bytes: Optional[int]
    gemm_autotune: bool
    head_buffer_slots: int


def _low_vram_conservative_workspace(
    free_vram_bytes: Optional[int],
    moe_workspace_gb: float = 0.0,
) -> int:
    """Return an explicit conservative activation workspace cap (`<= 256 MiB`) for low-VRAM workers."""
    if free_vram_bytes is None:
        ws = 128 * MiB
    else:
        ws = min(256 * MiB, max(64 * MiB, int(free_vram_bytes) // 16))
    if moe_workspace_gb > 0.0:
        ws = min(ws, max(16 * MiB, int(moe_workspace_gb * GiB)))
    return int(ws)


def resolve_multi_gpu_worker_policies(
    *,
    plan: HeadShardPlan,
    primary_device: torch.device,
    primary_policy: Magi2RuntimePolicy,
    config: Magi2Config,
    per_layer_moe_bytes: int,
    gpu_cache_gb: float = -1.0,
    moe_workspace_gb: float = 0.0,
    gemm_autotune: AutotuneMode = "auto",
    _device_mem_info: Optional[Mapping[int, tuple[int, int]]] = None,
) -> tuple[tuple[WorkerDevicePolicy, ...], int]:
    """Resolve independent per-device `(WorkerDevicePolicy, ...)` and `aggregate_complete_layer_budget`.

    - Primary GPU uses `primary_policy` (already deducted core weights, full activations, and attention).
    - Every secondary GPU is evaluated strictly from ITS OWN VRAM via `allow_high_vram_path`:
      - Low-VRAM secondary GPUs (`< 16 GiB` total or `< 4 GiB` free or unknown or `legacy`) ALWAYS
        receive `high_vram=False`, `gpu_cache_bytes=0`, an explicit conservative `workspace_bytes <= 256 MiB`
        (NEVER `None`!), `gemm_autotune=False`, and `head_buffer_slots=1`.
      - High-VRAM secondary GPUs (`>= 16 GiB` total, `>= 4 GiB` free, non-legacy) compute their own
        workspace, reserve, autotune, buffering, and packed head-cache capacity independently of primary.
    - `aggregate_complete_layer_budget` is the maximum total packed layer bytes whose per-shard splits
      fit simultaneously across ALL shards (`min_g(budget_g * H / len(shard_g))`).
    """
    primary = _canonicalize_policy_device(primary_device)
    g = plan.num_shards
    h_total = max(1, int(plan.num_heads))
    per_head_packed = int(per_layer_moe_bytes) // h_total if per_layer_moe_bytes > 0 else 0
    if config.moe.enabled and per_layer_moe_bytes > 0:
        per_head_w13 = int(config.moe.num_experts) * (
            2 * int(config.moe.expert_intermediate_size) * int(config.moe_d_head)
        )
        per_head_w2 = int(config.moe.num_experts) * (
            int(config.moe_d_head) * int(config.moe.expert_intermediate_size)
        )
        worker_moe_working = (per_head_packed + per_head_w13 + per_head_w2) + (per_head_packed + per_head_w13)
    else:
        worker_moe_working = 0

    policies: list[WorkerDevicePolicy] = []

    for shard_idx, dev in enumerate(plan.devices):
        shard_heads = len(plan.head_indices_per_device[shard_idx])
        frac = float(shard_heads) / float(h_total)
        if dev == primary:
            policies.append(
                WorkerDevicePolicy(
                    device=dev,
                    high_vram=bool(primary_policy.high_vram),
                    gpu_cache_bytes=int(primary_policy.gpu_cache_bytes),
                    reserve_vram_bytes=int(primary_policy.reserve_vram_bytes),
                    workspace_bytes=primary_policy.workspace_bytes,
                    gemm_autotune=bool(primary_policy.gemm_autotune) if primary_policy.high_vram else False,
                    head_buffer_slots=2 if primary_policy.high_vram else 1,
                )
            )
            continue

        if dev.type != "cuda":
            policies.append(
                WorkerDevicePolicy(
                    device=dev,
                    high_vram=False,
                    gpu_cache_bytes=0,
                    reserve_vram_bytes=0,
                    workspace_bytes=256 * MiB,
                    gemm_autotune=False,
                    head_buffer_slots=1,
                )
            )
            continue

        dev_idx = int(dev.index if dev.index is not None else 0)
        free_b: Optional[int] = None
        total_b: Optional[int] = None
        if _device_mem_info is not None and dev_idx in _device_mem_info:
            free_b, total_b = _device_mem_info[dev_idx]
        else:
            try:
                qf, qt = torch.cuda.mem_get_info(dev)
                free_b, total_b = int(qf), int(qt)
            except RuntimeError:
                free_b, total_b = None, None

        worker_high_vram = allow_high_vram_path(
            dev,
            total_b,
            free_b,
            "none",
            primary_policy.performance_mode,
        )
        if not worker_high_vram or total_b is None or free_b is None:
            res_low = (
                min(int(1.0 * GiB), max(256 * MiB, int(total_b) // 4))
                if total_b is not None
                else int(1.0 * GiB)
            )
            policies.append(
                WorkerDevicePolicy(
                    device=dev,
                    high_vram=False,
                    gpu_cache_bytes=0,
                    reserve_vram_bytes=int(res_low),
                    workspace_bytes=_low_vram_conservative_workspace(free_b, moe_workspace_gb),
                    gemm_autotune=False,
                    head_buffer_slots=1,
                )
            )
            continue

        res_g = _recommended_vram_reserve(int(total_b))
        # Worker GPU has NO core weights, NO attention KV, and NO full 4-stream hidden state!
        worker_act_io = int(512 * MiB)
        discretionary = max(0, int(free_b) - worker_moe_working - worker_act_io - res_g)
        auto_ws_cap = _recommended_workspace_cap(int(total_b))
        if moe_workspace_gb > 0.0:
            ws_g = min(int(moe_workspace_gb * GiB), max(256 * MiB, discretionary // 2))
        elif discretionary >= 2 * GiB:
            ws_g = min(auto_ws_cap, max(256 * MiB, discretionary // 3))
        else:
            ws_g = _low_vram_conservative_workspace(free_b, moe_workspace_gb)
        safe_cache = max(0, discretionary - int(ws_g))
        min_shard_layer = int(math.ceil(per_layer_moe_bytes * frac)) if per_layer_moe_bytes > 0 else 0

        if not (config.moe.enabled and per_layer_moe_bytes > 0) or gpu_cache_gb == 0.0:
            b_g = 0
        elif gpu_cache_gb > 0.0:
            # Explicit gpu_cache_gb is total across GPUs -> scale proportionally per shard
            b_g = min(int(gpu_cache_gb * GiB * frac), safe_cache)
        else:
            b_g = safe_cache if safe_cache >= min_shard_layer else 0

        worker_autotune = (gemm_autotune != "disabled") and (discretionary >= 2 * GiB)
        worker_slots = 2 if discretionary >= 1 * GiB else 1

        policies.append(
            WorkerDevicePolicy(
                device=dev,
                high_vram=True,
                gpu_cache_bytes=int(b_g),
                reserve_vram_bytes=int(res_g),
                workspace_bytes=int(ws_g),
                gemm_autotune=bool(worker_autotune),
                head_buffer_slots=int(worker_slots),
            )
        )

    # Complete-layer aggregate capacity is bottlenecked by the tightest shard's proportional budget!
    agg_limits: list[int] = []
    for shard_idx in range(g):
        shard_heads = len(plan.head_indices_per_device[shard_idx])
        if shard_heads <= 0:
            continue
        agg_limits.append(int((policies[shard_idx].gpu_cache_bytes * h_total) // shard_heads))
    aggregate_budget = min(agg_limits) if agg_limits else 0
    return tuple(policies), int(aggregate_budget)


def resolve_multi_gpu_cache_budgets(
    *,
    plan: HeadShardPlan,
    primary_device: torch.device,
    primary_policy: Magi2RuntimePolicy,
    config: Magi2Config,
    per_layer_moe_bytes: int,
    gpu_cache_gb: float = -1.0,
    moe_workspace_gb: float = 0.0,
    _device_mem_info: Optional[Mapping[int, tuple[int, int]]] = None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[Optional[int], ...], int]:
    """Compute per-shard `(cache_budgets, reserve_bytes, workspace_bytes, aggregate_complete_layer_budget)`."""
    worker_policies, aggregate_budget = resolve_multi_gpu_worker_policies(
        plan=plan,
        primary_device=primary_device,
        primary_policy=primary_policy,
        config=config,
        per_layer_moe_bytes=per_layer_moe_bytes,
        gpu_cache_gb=gpu_cache_gb,
        moe_workspace_gb=moe_workspace_gb,
        _device_mem_info=_device_mem_info,
    )
    budgets = tuple(p.gpu_cache_bytes for p in worker_policies)
    reserves = tuple(p.reserve_vram_bytes for p in worker_policies)
    workspaces = tuple(p.workspace_bytes for p in worker_policies)
    return budgets, reserves, workspaces, int(aggregate_budget)


@dataclass(frozen=True)
class TieredMoEPlacement:
    """Disjoint static placement plan partitioning MoE layers across GPU VRAM, Host RAM, and NVMe."""

    gpu_layers: tuple[int, ...]
    ram_layers: tuple[int, ...]
    disk_layers: tuple[int, ...]
    gpu_planned_bytes: int
    ram_planned_bytes: int
    disk_planned_bytes: int
    placement: PlacementPolicy


def total_host_ram_bytes() -> Optional[int]:
    """Return total physical host RAM in bytes via `/proc/meminfo` (Linux) or None."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def available_host_ram_bytes() -> Optional[int]:
    """Return available host RAM in bytes via `/proc/meminfo` (`MemAvailable`, already excludes active RSS)."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def default_io_threads(explicit: Optional[int] = None) -> int:
    """Resolve bounded parallel `os.pread` thread count (`1..8`), respecting `MAGI2_IO_THREADS` env."""
    if explicit is not None and int(explicit) > 0:
        return max(1, min(8, int(explicit)))
    env_v = os.environ.get("MAGI2_IO_THREADS", "").strip()
    if env_v:
        try:
            return max(1, min(8, int(env_v)))
        except ValueError:
            pass
    cpu_cnt = os.cpu_count() or 4
    return max(1, min(4, cpu_cnt))


def allow_high_vram_path(
    device: torch.device,
    total_vram_bytes: Optional[int],
    free_vram_bytes: Optional[int],
    activation_offload: str,
    performance_mode: PerformanceMode,
) -> bool:
    """Fail-closed eligibility gate for High-VRAM optimizations (4–12 GB & CPU offload ALWAYS return False)."""
    if performance_mode == "legacy":
        return False
    if device.type != "cuda":
        return False
    if activation_offload == "cpu":
        return False
    if total_vram_bytes is None or int(total_vram_bytes) < 16 * GiB:
        return False
    if free_vram_bytes is not None and int(free_vram_bytes) < 4 * GiB:
        return False
    return True


def _recommended_workspace_cap(total_vram_bytes: int) -> int:
    """Smart workspace cap calibrated for `1b044d1` fused INT8+SwiGLU7 (leaves max VRAM for GPU weight cache)."""
    if total_vram_bytes >= 48 * GiB:
        return 6 * GiB
    if total_vram_bytes >= 24 * GiB:
        return 4 * GiB
    if total_vram_bytes >= 16 * GiB:
        return 3 * GiB
    return 2 * GiB


def _recommended_vram_reserve(total_vram_bytes: int) -> int:
    if total_vram_bytes >= 48 * GiB:
        return 2 * GiB
    if total_vram_bytes >= 24 * GiB:
        return int(1.75 * GiB)
    return int(1.5 * GiB)


def estimate_moe_bpw(config: Magi2Config, per_layer_moe_bytes: int) -> Optional[float]:
    """Estimate effective bits-per-weight of a quantized MoE layer from its packed byte size."""
    if not config.moe.enabled or per_layer_moe_bytes <= 0:
        return None
    params_per_layer = (
        int(config.moe.num_heads)
        * int(config.moe.num_experts)
        * 3
        * int(config.moe_d_head)
        * int(config.moe.expert_intermediate_size)
    )
    if params_per_layer <= 0:
        return None
    return round((float(per_layer_moe_bytes) * 8.0) / float(params_per_layer), 3)


def resolve_moe_execution_policy(
    *,
    moe_execution_mode: MoEExecutionMode,
    decode_granularity: DecodeGranularity,
    expert_group_size: Literal["auto"] | int,
    expert_double_buffer: bool,
    exec_device: torch.device,
    total_vram_bytes: Optional[int],
    free_vram_bytes: Optional[int],
    avail_ram_bytes: Optional[int],
    gpu_count: int = 1,
    num_experts: int = 256,
    performance_mode: PerformanceMode = "auto",
    quant_bpw_est: Optional[float] = None,
    gpu_arch: Optional[str] = None,
) -> tuple[
    Literal["token_major", "expert_major"],
    DecodeGranularity,
    Literal["auto"] | int,
    bool,
]:
    """Resolve hardware-adaptive Expert-Major execution policy independently inside `runtime_policy`.

    Policy matrix (when `moe_execution_mode == 'auto'`):
      - `performance_mode == 'legacy'` or non-CUDA device -> `token_major` (strict legacy isolation).
      - CUDA `<= 12 GiB` (`< 14 GiB`, incl. verified 4 GB RTX 3050; conservative default on 6/8/12 GB)
        -> `expert_major` + `expert_group` (`G=64`).
      - CUDA `16 GiB` tier (`14..20 GiB`, conservative default on unverified tier)
        -> `expert_major` + `expert_group` (`G=128`).
      - CUDA `>= 20 GiB` single-GPU (verified 1x RTX 4090 24 GB)
        -> `expert_major` + `full_head` (Mode C: fastest & lowest fragmentation).
      - CUDA `20..30 GiB` multi-GPU (verified 2x RTX 4090 24 GB)
        -> `expert_major` + `expert_group` (`G=128`, Mode D_128: preserves GPU-0 VRAM headroom for cache & 720p).
      - CUDA `>= 30 GiB` multi-GPU (32/48/80+ GB)
        -> `expert_major` + `full_head` (Mode C).
    Explicit user overrides (`token_major`, `expert_major`, non-`auto` granularity or integer group size)
    are always respected verbatim.
    """
    _ = (free_vram_bytes, avail_ram_bytes, quant_bpw_est, gpu_arch)
    resolved_group_size: Literal["auto"] | int = (
        "auto" if expert_group_size == "auto" else int(expert_group_size)
    )
    resolved_double_buffer = bool(expert_double_buffer)
    e_cap = max(1, int(num_experts))
    g_cnt = max(1, int(gpu_count))

    if moe_execution_mode != "auto":
        return (
            moe_execution_mode,
            decode_granularity,
            resolved_group_size,
            resolved_double_buffer,
        )

    if performance_mode == "legacy" or exec_device.type != "cuda":
        return (
            "token_major",
            "full_head" if decode_granularity == "auto" else decode_granularity,
            resolved_group_size,
            False,
        )

    if total_vram_bytes is None or int(total_vram_bytes) < 14 * GiB:
        # 4 GB (verified RTX 3050) and 6/8/12 GB (conservative default; manual override supported)
        auto_gran: DecodeGranularity = "expert_group"
        auto_group: Literal["auto"] | int = min(64, e_cap)
    elif int(total_vram_bytes) < 20 * GiB:
        # 16 GB tier (explicitly covered conservative default; manual override supported)
        auto_gran = "expert_group"
        auto_group = min(128, e_cap)
    elif g_cnt >= 2 and int(total_vram_bytes) < 30 * GiB:
        # Verified 2x RTX 4090 24 GB: Mode D_128 saves ~4.6 GiB GPU-0 reserved VRAM at equal/faster speed
        auto_gran = "expert_group"
        auto_group = min(128, e_cap)
    else:
        # Verified 1x RTX 4090 24 GB (Mode C: -30.6% at 512x320, fastest + -5.7 GiB at 896x512) & >=32 GB GPUs
        auto_gran = "full_head"
        auto_group = "auto"

    if decode_granularity != "auto":
        final_gran: DecodeGranularity = decode_granularity
    elif isinstance(resolved_group_size, int) and resolved_group_size < e_cap:
        final_gran = "expert_group"
    else:
        final_gran = auto_gran
    final_group: Literal["auto"] | int = (
        auto_group if resolved_group_size == "auto" else resolved_group_size
    )
    return ("expert_major", final_gran, final_group, resolved_double_buffer)


def resolve_runtime_policy(
    *,
    exec_device: torch.device,
    config: Magi2Config,
    core_bytes: int,
    per_layer_moe_bytes: int,
    total_moe_bytes: int,
    core_offload: str,
    activation_offload: str,
    core_streaming: str,
    performance_mode: PerformanceMode = "auto",
    gpu_cache_gb: float = -1.0,
    ram_cache_gb: float = -1.0,
    ram_reserve_gb: float = -1.0,
    moe_workspace_gb: float = 0.0,
    gemm_autotune: AutotuneMode = "auto",
    pinned_pool_mb: int = -1,
    io_threads: Optional[int] = None,
    placement: PlacementPolicy = "spaced",
    moe_execution_mode: MoEExecutionMode = "auto",
    expert_group_size: Literal["auto"] | int = "auto",
    decode_granularity: DecodeGranularity = "auto",
    expert_double_buffer: bool = False,
    core_already_allocated: bool = False,
    gpu_count: int = 1,
    quant_bpw_est: Optional[float] = None,
    _total_vram_bytes: Optional[int] = None,
    _free_vram_bytes: Optional[int] = None,
    _avail_ram_bytes: Optional[int] = None,
    _total_ram_bytes: Optional[int] = None,
    _gpu_arch: Optional[str] = None,
) -> Magi2RuntimePolicy:
    """Resolve independent VRAM & Host-RAM policies without double-deducting already allocated memory."""
    if performance_mode not in ("auto", "legacy", "high_vram"):
        raise ValueError(f"Unsupported performance_mode: {performance_mode!r}")
    if gemm_autotune not in ("auto", "disabled", "enabled"):
        raise ValueError(f"Unsupported gemm_autotune: {gemm_autotune!r}")
    if placement not in ("spaced", "contiguous"):
        raise ValueError(f"Unsupported placement policy: {placement!r}")
    if moe_execution_mode not in ("auto", "token_major", "expert_major"):
        raise ValueError(f"Unsupported moe_execution_mode: {moe_execution_mode!r}")
    if decode_granularity not in ("auto", "full_head", "expert_group"):
        raise ValueError(f"Unsupported decode_granularity: {decode_granularity!r}")
    if expert_group_size != "auto" and (
        isinstance(expert_group_size, bool)
        or not isinstance(expert_group_size, int)
        or expert_group_size < 1
    ):
        raise ValueError(
            f"Unsupported expert_group_size: {expert_group_size!r} (expected 'auto' or positive int >= 1)"
        )
    resolved_io_threads = default_io_threads(io_threads)
    total_vram = _total_vram_bytes
    free_vram = _free_vram_bytes
    gpu_arch = _gpu_arch
    if exec_device.type == "cuda":
        if total_vram is None or free_vram is None:
            try:
                q_free, q_total = torch.cuda.mem_get_info(exec_device)
                if free_vram is None:
                    free_vram = int(q_free)
                if total_vram is None:
                    total_vram = int(q_total)
            except RuntimeError:
                pass
        if gpu_arch is None and torch.cuda.is_available():
            try:
                maj, mn = torch.cuda.get_device_capability(exec_device)
                gpu_arch = f"sm_{maj}{mn}"
            except RuntimeError:
                pass

    avail_ram = _avail_ram_bytes if _avail_ram_bytes is not None else available_host_ram_bytes()
    total_ram = _total_ram_bytes if _total_ram_bytes is not None else total_host_ram_bytes()
    bpw_est = quant_bpw_est if quant_bpw_est is not None else estimate_moe_bpw(config, per_layer_moe_bytes)

    resolved_moe_mode, resolved_dec_gran, resolved_group_size, resolved_double_buffer = (
        resolve_moe_execution_policy(
            moe_execution_mode=moe_execution_mode,
            decode_granularity=decode_granularity,
            expert_group_size=expert_group_size,
            expert_double_buffer=expert_double_buffer,
            exec_device=exec_device,
            total_vram_bytes=total_vram,
            free_vram_bytes=free_vram,
            avail_ram_bytes=avail_ram,
            gpu_count=gpu_count,
            num_experts=int(config.moe.num_experts) if config.moe.enabled else 256,
            performance_mode=performance_mode,
            quant_bpw_est=bpw_est,
            gpu_arch=gpu_arch,
        )
    )

    # 1. Independent Host-RAM policy (usable even on 4 GB GPUs when system RAM is plentiful!)
    if ram_reserve_gb >= 0.0:
        ram_reserve = int(ram_reserve_gb * GiB)
    elif total_ram is not None:
        ram_reserve = max(3 * GiB, min(12 * GiB, int(total_ram) // 8))
    else:
        ram_reserve = 4 * GiB

    layer_core_est = max(int(core_bytes) // max(1, int(config.num_layers)), 0)
    if core_already_allocated:
        remaining_core_ram = 0 if core_streaming == "resident" else (2 * layer_core_est)
    else:
        remaining_core_ram = int(core_bytes) if (core_streaming == "resident" and core_offload == "layer") else (
            2 * layer_core_est if core_streaming == "nvme_streaming" else (int(core_bytes) if exec_device.type == "cpu" else 0)
        )
    cpu_act_est = int(2.5 * GiB) if activation_offload == "cpu" else int(0.5 * GiB)
    prefetch_ram_est = int(per_layer_moe_bytes) if (config.moe.enabled and per_layer_moe_bytes > 0) else 0

    if pinned_pool_mb >= 0:
        pinned_bytes = int(pinned_pool_mb) * MiB
    elif exec_device.type == "cuda" and config.moe.enabled and per_layer_moe_bytes > 0:
        per_head_est = max(1, int(per_layer_moe_bytes) // max(1, int(config.moe.num_heads)))
        pinned_bytes = min(1 * GiB, 2 * per_head_est)
    else:
        pinned_bytes = 0

    safe_ram_for_cache = 0
    if avail_ram is not None and config.moe.enabled and per_layer_moe_bytes > 0:
        overhead = ram_reserve + remaining_core_ram + cpu_act_est + prefetch_ram_est + pinned_bytes
        safe_ram_for_cache = max(0, int(avail_ram) - overhead)

    if performance_mode == "legacy":
        ram_cache_bytes = 0
    elif ram_cache_gb == 0.0:
        ram_cache_bytes = 0
    elif ram_cache_gb > 0.0:
        req_ram = int(ram_cache_gb * GiB)
        if avail_ram is not None:
            ram_cache_bytes = min(req_ram, safe_ram_for_cache)
        elif ram_reserve > 0:
            # Fail closed when host RAM availability is unknown and a positive reserve is requested!
            ram_cache_bytes = 0
        else:
            ram_cache_bytes = req_ram
    else:
        # Auto: use safe available RAM when it can cache at least 1 complete MoE layer
        ram_cache_bytes = safe_ram_for_cache if safe_ram_for_cache >= int(per_layer_moe_bytes) else 0

    # 2. High-VRAM policy (strictly gated off on <=12 GB, CPU offload, or legacy mode!)
    high_vram = allow_high_vram_path(
        exec_device, total_vram, free_vram, activation_offload, performance_mode
    )
    if not high_vram:
        return Magi2RuntimePolicy(
            performance_mode="legacy" if performance_mode == "legacy" else "auto",
            high_vram=False,
            gpu_cache_bytes=0,
            workspace_bytes=None,
            workspace_cap_bytes=2 * GiB,
            gemm_autotune=False,
            reserve_vram_bytes=0,
            ram_cache_bytes=ram_cache_bytes,
            ram_reserve_bytes=ram_reserve,
            pinned_pool_bytes=pinned_bytes if ram_cache_bytes > 0 else 0,
            io_threads=resolved_io_threads,
            placement=placement,
            moe_execution_mode=resolved_moe_mode,
            expert_group_size=resolved_group_size,
            decode_granularity=resolved_dec_gran,
            expert_double_buffer=resolved_double_buffer,
            quant_bpw_est=bpw_est,
            gpu_arch=gpu_arch,
        )

    assert total_vram is not None
    eff_free_vram = int(free_vram) if free_vram is not None else int(total_vram * 0.85)
    reserve_vram = _recommended_vram_reserve(int(total_vram))

    # Deduct essential VRAM BEFORE deciding workspace and GPU weight cache (strict priority order!)
    # Core weights on GPU (if core_offload == "none" and not yet allocated) + working activations + 2-slot decoded MoE heads
    core_vram_pending = (
        int(core_bytes)
        if (core_offload == "none" and not core_already_allocated)
        else (layer_core_est if core_offload == "layer" else 0)
    )
    if config.moe.enabled and per_layer_moe_bytes > 0:
        per_head_packed = int(per_layer_moe_bytes) // max(1, int(config.moe.num_heads))
        per_head_w13 = int(config.moe.num_experts) * (2 * int(config.moe.expert_intermediate_size) * int(config.moe_d_head))
        per_head_w2 = int(config.moe.num_experts) * (int(config.moe_d_head) * int(config.moe.expert_intermediate_size))
        moe_working_vram = (per_head_packed + per_head_w13 + per_head_w2) + (per_head_packed + per_head_w13)
    else:
        moe_working_vram = 0
    # Eager activation & attention baseline (~1.5 GiB Preview / ~2.5 GiB Flagship)
    act_baseline_vram = int(2.5 * GiB) if config.variant == "flagship" else int(1.5 * GiB)

    discretionary_vram = max(
        0, eff_free_vram - core_vram_pending - moe_working_vram - act_baseline_vram - reserve_vram
    )

    # Smart workspace cap (fused INT8+SwiGLU7 needs only ~2-4 GiB even for 32k-64k tokens -> save VRAM for GPU cache!)
    auto_ws_cap = _recommended_workspace_cap(int(total_vram))
    if moe_workspace_gb > 0.0:
        ws_cap = min(int(moe_workspace_gb * GiB), max(256 * MiB, discretionary_vram // 2))
    else:
        ws_cap = min(auto_ws_cap, max(256 * MiB, discretionary_vram // 3)) if discretionary_vram >= 2 * GiB else 2 * GiB
    ws_budget: Optional[int] = int(ws_cap) if discretionary_vram >= 2 * GiB else None

    # Remaining VRAM after workspace goes to packed static GPU MoE layer cache!
    ws_reserved = int(ws_budget) if ws_budget is not None else 0
    safe_gpu_for_cache = max(0, discretionary_vram - ws_reserved)
    if not (config.moe.enabled and per_layer_moe_bytes > 0):
        gpu_cache_bytes = 0
    elif gpu_cache_gb == 0.0:
        gpu_cache_bytes = 0
    elif gpu_cache_gb > 0.0:
        gpu_cache_bytes = min(int(gpu_cache_gb * GiB), safe_gpu_for_cache)
    else:
        gpu_cache_bytes = safe_gpu_for_cache if safe_gpu_for_cache >= int(per_layer_moe_bytes) else 0

    use_autotune = gemm_autotune != "disabled"

    return Magi2RuntimePolicy(
        performance_mode=performance_mode,
        high_vram=True,
        gpu_cache_bytes=gpu_cache_bytes,
        workspace_bytes=ws_budget,
        workspace_cap_bytes=ws_cap,
        gemm_autotune=use_autotune,
        reserve_vram_bytes=reserve_vram,
        ram_cache_bytes=ram_cache_bytes,
        ram_reserve_bytes=ram_reserve,
        pinned_pool_bytes=pinned_bytes,
        io_threads=resolved_io_threads,
        placement=placement,
        moe_execution_mode=resolved_moe_mode,
        expert_group_size=resolved_group_size,
        decode_granularity=resolved_dec_gran,
        expert_double_buffer=resolved_double_buffer,
        quant_bpw_est=bpw_est,
        gpu_arch=gpu_arch,
    )


def resolve_auto_load_mode(
    *,
    total_moe_bytes: int,
    max_layer_bytes: int,
    ram_cache_bytes: int,
    ram_reserve_bytes: int = 0,
    avail_ram_bytes: Optional[int] = None,
    has_gpu_resident_plan: bool = False,
) -> Literal["resident", "hybrid", "nvme_streaming"]:
    """Resolve `load_mode='auto'` strictly respecting `ram_cache_bytes` and `ram_reserve_bytes`.

    - Explicit `load_mode='resident'` remains an intentional override in `Magi2MoELayerStreamer`.
    - `load_mode='auto'` ALWAYS enforces RAM cache & reserve eligibility first (even when a GPU-resident
      plan is active — a GPU plan only prevents promoting `hybrid` to full `resident` so GPU layers are
      never duplicated in host RAM).
    """
    budget = max(0, int(ram_cache_bytes))
    reserve = max(0, int(ram_reserve_bytes))
    total_b = max(0, int(total_moe_bytes))
    max_l = max(0, int(max_layer_bytes))
    if budget <= 0 or max_l <= 0:
        return "nvme_streaming"
    avail_after_reserve = (
        None if avail_ram_bytes is None else max(0, int(avail_ram_bytes) - reserve)
    )
    # Fail closed on unknown host memory availability: automatic full residency requires known RAM
    # proving the reserve is preserved, and automatic hybrid requires known RAM whenever reserve > 0.
    if (
        not has_gpu_resident_plan
        and total_b > 0
        and budget >= total_b
        and avail_after_reserve is not None
        and avail_after_reserve >= total_b
    ):
        return "resident"
    if budget >= max_l and (
        (avail_after_reserve is not None and avail_after_reserve >= max_l)
        or (avail_after_reserve is None and reserve == 0)
    ):
        return "hybrid"
    return "nvme_streaming"


def plan_tiered_moe_placement(
    moe_layers: tuple[int, ...],
    layer_bytes: Mapping[int, int],
    *,
    gpu_budget_bytes: int = 0,
    ram_budget_bytes: int = 0,
    placement: PlacementPolicy = "spaced",
) -> TieredMoEPlacement:
    """Partition complete MoE layers disjointly across GPU VRAM, Host RAM, and NVMe SSD.

    - Zero duplication between GPU and RAM (`set(gpu) & set(ram) == set()`).
    - Under `placement="spaced"`, spreads NVMe-backed layers evenly across the layer sequence
      (e.g. `[7, 13, 19, 25, 31, 37]` when 30/36 layers fit in cache) so cached layers running
      on GPU give maximum overlap time for async NVMe prefetching of the next disk layer!
    """
    layers = tuple(int(l) for l in moe_layers)
    m = len(layers)
    if m == 0:
        return TieredMoEPlacement((), (), (), 0, 0, 0, placement)

    sizes = [max(0, int(layer_bytes.get(l, 0))) for l in layers]
    gpu_budget = max(0, int(gpu_budget_bytes))
    ram_budget = max(0, int(ram_budget_bytes))

    # First determine maximum count of layers that can fit in GPU + RAM (assuming homogeneous order estimate)
    avg_or_max_sz = max(sizes) if sizes else 0
    if avg_or_max_sz == 0:
        return TieredMoEPlacement(layers if gpu_budget > 0 else (), () if gpu_budget > 0 else (layers if ram_budget > 0 else ()), () if (gpu_budget > 0 or ram_budget > 0) else layers, 0, 0, 0, placement)

    # Greedy count estimate for how many layers fit into (gpu_budget, ram_budget)
    est_gpu = 0
    acc = 0
    for sz in sizes:
        if acc + sz <= gpu_budget:
            acc += sz
            est_gpu += 1
        else:
            break
    est_ram = 0
    acc = 0
    for sz in sizes[est_gpu:]:
        if acc + sz <= ram_budget:
            acc += sz
            est_ram += 1
        else:
            break
    est_cached = min(m, est_gpu + est_ram)
    est_disk = m - est_cached

    if placement == "spaced" and 0 < est_disk < m:
        # Spread disk positions evenly across [0..m-1], placing the last disk layer at index m-1
        # so leading layers are cached and provide immediate lead time for prefetching the first disk layer.
        disk_pos: set[int] = set()
        for i in range(est_disk):
            pos = int(round(((i + 1) * m) / float(est_disk))) - 1
            pos = max(0, min(m - 1, pos))
            while pos in disk_pos and pos > 0:
                pos -= 1
            while pos in disk_pos and pos < m - 1:
                pos += 1
            disk_pos.add(pos)
        cached_indices = [idx for idx in range(m) if idx not in disk_pos]
        disk_indices = [idx for idx in range(m) if idx in disk_pos]
    else:
        cached_indices = list(range(est_cached))
        disk_indices = list(range(est_cached, m))

    # Enforce EXACT per-layer byte budgets (handles any layer size heterogeneity with zero over-allocation!)
    gpu_l: list[int] = []
    ram_l: list[int] = []
    disk_l: list[int] = [layers[idx] for idx in disk_indices]
    gpu_used = 0
    ram_used = 0

    for idx in cached_indices:
        li = layers[idx]
        sz = sizes[idx]
        if gpu_used + sz <= gpu_budget:
            gpu_l.append(li)
            gpu_used += sz
        elif ram_used + sz <= ram_budget:
            ram_l.append(li)
            ram_used += sz
        else:
            disk_l.append(li)

    gpu_l.sort()
    ram_l.sort()
    disk_l.sort()
    disk_used = sum(int(layer_bytes.get(li, 0)) for li in disk_l)

    return TieredMoEPlacement(
        gpu_layers=tuple(gpu_l),
        ram_layers=tuple(ram_l),
        disk_layers=tuple(disk_l),
        gpu_planned_bytes=gpu_used,
        ram_planned_bytes=ram_used,
        disk_planned_bytes=disk_used,
        placement=placement,
    )
