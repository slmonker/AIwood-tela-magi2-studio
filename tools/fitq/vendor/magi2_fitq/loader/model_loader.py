# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""End-to-end FITQ 2.0 MAGI-2 model loader (integrating `comfyui-fitq` 2D linears + MoE streamer)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Iterator, Literal, Optional, Sequence
import weakref

from safetensors import safe_open
from safetensors.torch import load as load_safetensors_bytes
import torch
from torch import nn

from ..config import Magi2Config, config_from_dict, load_config_from_dir
from ..fitq_interop import FitqInterop, get_fitq_interop
from ..kernels.head_parallel_moe import HeadParallelMoEExecutor
from ..model.dit import Magi2Transformer, estimate_activation_vram_bytes
from ..model.mhc import GroupedLinear
from ..model.rope import freq_bands
from ..runtime_policy import (
    LEGACY_POLICY,
    AutotuneMode,
    DecodeGranularity,
    HeadShardPlan,
    Magi2RuntimePolicy,
    MoEExecutionMode,
    PerformanceMode,
    PlacementPolicy,
    parse_moe_devices,
    plan_head_shards,
    plan_tiered_moe_placement,
    resolve_multi_gpu_cache_budgets,
    resolve_multi_gpu_worker_policies,
    resolve_runtime_policy,
)
from .core_streamer import CheckpointResources, Magi2CoreLayerStreamer
from .gpu_head_cache import MultiGPUHeadCache, StaticGPULayerCache
from .format import (
    CORE_SHARD_NAME,
    FORMAT_VERSION,
    MANIFEST_NAME,
    UNIFIED_SINGLE_FILE_LAYOUT,
    _is_power_of_2,
    acquire_checkpoint_lock,
    is_moe_head_bank_key,
    moe_shard_name,
    parse_moe_head_bank_layer,
    read_fd_bytes,
    release_checkpoint_lock,
    require_strict_int,
    sha256_fd,
    sha256_file,
    validate_moe_bank_entry,
    verify_manifest,
)
from .key_mapper import is_protected_non_quant_key, parse_layer_key
from .lora import (
    Magi2LoRAStack,
    _LoRAMagi2TransformerProxy,
    activate_lora_stack,
    get_active_lora_stack,
)
from .nvme_streamer import (
    LoadMode,
    Magi2MoELayerStreamer,
    _PinnedSafeTensorsReader,
    _available_host_ram_bytes,
    _stat_identity,
)


_SUPPORTS_PREAD: bool = hasattr(os, "pread")
_SUPPORTS_DIRFD_OPEN: bool = (
    _SUPPORTS_PREAD
    and hasattr(os, "O_DIRECTORY")
    and os.open in os.supports_dir_fd
)


class _DictTensorReader:
    """Adapter exposing `.keys()` / `.get_tensor(k)` over an in-memory verified safetensors dict."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._tensors[key]


def _load_verified_safetensors_bytes(path: Path, expected_sha256: str) -> dict[str, torch.Tensor]:
    """Read `path` once, verify SHA-256 over those exact bytes, and parse directly from the verified buffer."""
    h = hashlib.sha256()
    chunks: list[bytes] = []
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(16 << 20)
            if not chunk:
                break
            h.update(chunk)
            chunks.append(chunk)
    got_sha = h.hexdigest()
    if got_sha != expected_sha256:
        raise RuntimeError(
            f"Core shard {path.name} failed SHA-256 integrity check on read "
            f"({got_sha[:12]} != {expected_sha256[:12]})"
        )
    raw_bytes = b"".join(chunks)
    del chunks
    tensors = load_safetensors_bytes(raw_bytes)
    del raw_bytes
    return tensors


def _canonicalize_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _finalize_resources(resources: Optional[CheckpointResources]) -> None:
    if resources is not None:
        try:
            resources.close()
        except Exception:
            pass


def _finalize_streamers(
    core_streamer: Optional[Magi2CoreLayerStreamer],
    streamer: Optional[Magi2MoELayerStreamer],
) -> None:
    for st in (core_streamer, streamer):
        if st is not None:
            try:
                st.close()
            except Exception:
                pass


class Fitq2LinearModule(nn.Module):
    """Standalone drop-in linear executing `comfyui-fitq` FITQ 2.0 `fitq_linear` on CPU or CUDA."""

    def __init__(
        self,
        streams: torch.Tensor,
        s_row: torch.Tensor,
        code: str,
        unit: float,
        rot_in: int,
        rot_out: int,
        sign_in: Optional[torch.Tensor],
        sign_out: Optional[torch.Tensor],
        *,
        interop: FitqInterop,
        a8_block_size: Optional[int] = None,
        lora_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.register_buffer("weight_streams", streams)
        self.register_buffer("weight_scale", s_row.to(torch.float32))
        if sign_in is not None:
            self.register_buffer("weight_sign_in", sign_in)
        else:
            self.register_buffer("weight_sign_in", None)
        if sign_out is not None:
            self.register_buffer("weight_sign_out", sign_out)
        else:
            self.register_buffer("weight_sign_out", None)
        self.code = code
        self.unit = float(unit)
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.a8_block_size = a8_block_size
        self._interop = interop
        self._lora_path: Optional[str] = lora_path

    def _apply(self, fn, recurse=True):
        # Preserve normative FITQ 2.0 FP32 row scales across `.half()` / `.bfloat16()` casts
        # while still applying device moves (`.to(device)`).
        res = super()._apply(fn, recurse=recurse)
        if self.weight_scale is not None and self.weight_scale.dtype != torch.float32:
            self.weight_scale = self.weight_scale.to(dtype=torch.float32)
        return res

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        result.register_buffer("weight_streams", self.weight_streams.clone())
        result.register_buffer("weight_scale", self.weight_scale.clone())
        result.register_buffer(
            "weight_sign_in", None if self.weight_sign_in is None else self.weight_sign_in.clone()
        )
        result.register_buffer(
            "weight_sign_out", None if self.weight_sign_out is None else self.weight_sign_out.clone()
        )
        result.code = self.code
        result.unit = self.unit
        result.rot_in = self.rot_in
        result.rot_out = self.rot_out
        result.a8_block_size = self.a8_block_size
        result._interop = self._interop
        result._lora_path = self._lora_path
        return result

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        out = self._interop.ops.fitq_linear(
            x,
            self.weight_streams,
            self.weight_scale,
            self.code,
            self.unit,
            self.rot_in,
            self.rot_out,
            self.weight_sign_in,
            self.weight_sign_out,
            a8_block_size=self.a8_block_size,
        )
        stack = get_active_lora_stack()
        if stack is not None and self._lora_path:
            stack.apply_linear_inplace(out, x, self._lora_path)
        return out


def _try_make_fitq_quantized_tensor(
    streams: torch.Tensor,
    s_row: torch.Tensor,
    orig_dtype: torch.dtype,
    orig_shape: tuple[int, ...],
    code: str,
    unit: float,
    rot_in: int,
    rot_out: int,
    sign_in: Optional[torch.Tensor],
    sign_out: Optional[torch.Tensor],
    a8_blk: Optional[int],
    interop: FitqInterop,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Build a `comfy_kitchen` `QuantizedTensor` (`FITQLayout`) if registered, else return None."""
    try:
        from comfy_kitchen.tensor.base import LAYOUTS, QuantizedTensor

        fitq_layout = interop.layout.FITQLayout
        if "FITQLayout" not in LAYOUTS:
            interop.ensure_comfy_bridge_installed()
            if "FITQLayout" not in LAYOUTS:
                return None

        scale_dev = s_row.to(device=device, dtype=torch.float32)
        sign_in_dev = None if sign_in is None else sign_in.to(device=device)
        sign_out_dev = None if sign_out is None else sign_out.to(device=device)
        eff_scale = scale_dev.float() * unit
        eff_c = interop.ops.centered_eff_scale(code, eff_scale)
        eff_ver = None if eff_scale.is_inference() else eff_scale._version
        scale_ver = None if scale_dev.is_inference() else scale_dev._version
        sign_ver = (
            None
            if (sign_in_dev is None or sign_in_dev.is_inference())
            else sign_in_dev._version
        )
        params = fitq_layout.Params(
            scale_dev,
            orig_dtype,
            orig_shape,
            code,
            unit,
            rot_in,
            rot_out,
            sign_in_dev,
            sign_out_dev,
            eff_scale,
            False,
            interop.layout._sign_fingerprint(sign_in_dev),
            eff_c,
            eff_ver,
            scale_ver,
            sign_ver,
            a8_blk,
        )
        return QuantizedTensor(streams.to(device=device), "FITQLayout", params)
    except (ImportError, KeyError, AttributeError, TypeError):
        return None


_FLOAT_SAFETENSOR_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
_INT32_SAFETENSOR_DTYPES = frozenset({"I32", "U32"})


def _validate_fitq2_linear_contract(
    module_path: str,
    orig_shape: tuple[int, ...],
    conf: dict[str, Any],
    *,
    stream_dtype: str,
    stream_shape: tuple[int, ...],
    s_row: torch.Tensor,
    sign_in_meta: Optional[tuple[str, tuple[int, ...]]],
    sign_out_meta: Optional[tuple[str, tuple[int, ...]]],
    interop: FitqInterop,
) -> tuple[str, float, int, int, Optional[int]]:
    """Shared strict FITQ2 2D linear validation executed identically by BOTH staging and runtime attachment."""
    if conf.get("format") not in ("fitq", "fitq2"):
        raise ValueError(f"Unsupported .comfy_quant format at {module_path!r}: {conf.get('format')!r}")
    code = str(conf.get("code", ""))
    if not interop.spec.is_v2_code(code):
        raise ValueError(f"Unsupported FITQ2 code at {module_path!r}: {code!r}")
    raw_unit = conf.get("unit", 0.0)
    if isinstance(raw_unit, bool) or not isinstance(raw_unit, (int, float)):
        raise ValueError(f"Invalid unit type at {module_path!r}: {raw_unit!r}")
    unit = float(raw_unit)
    if not math.isfinite(unit) or unit <= 0.0:
        raise ValueError(f"Invalid unit at {module_path!r}: {unit!r}")
    rot_in = require_strict_int(conf.get("rot_in"), f"{module_path}.rot_in")
    rot_out = require_strict_int(conf.get("rot_out"), f"{module_path}.rot_out")
    a8_blk = (
        None
        if conf.get("a8_block_size") is None
        else require_strict_int(conf["a8_block_size"], f"{module_path}.a8_block_size")
    )
    if stream_dtype not in _INT32_SAFETENSOR_DTYPES:
        raise ValueError(f"Invalid streams dtype at {module_path!r}: {stream_dtype} != I32/U32")

    if len(orig_shape) != 2:
        raise ValueError(f"FITQ2 linear target {module_path!r} must be 2D, got shape {orig_shape}")
    n_out, k_in = int(orig_shape[0]), int(orig_shape[1])
    if n_out <= 0 or k_in <= 0 or (n_out % 16) != 0 or (k_in % 16) != 0:
        raise ValueError(f"FITQ2 linear target {module_path!r} shape {orig_shape} not divisible by 16")
    if not _is_power_of_2(rot_in) or rot_in > 4096 or (k_in % rot_in) != 0:
        raise ValueError(f"Invalid rot_in={rot_in} for {module_path!r} with K={k_in}")
    if not _is_power_of_2(rot_out) or rot_out > 128 or (n_out % rot_out) != 0:
        raise ValueError(f"Invalid rot_out={rot_out} for {module_path!r} with N={n_out}")
    if a8_blk is not None:
        if a8_blk < 16 or (a8_blk % 16) != 0 or (k_in % a8_blk) != 0:
            raise ValueError(
                f"Invalid a8_block_size={a8_blk} at {module_path!r} (must be positive multiple of 16 dividing K={k_in})"
            )

    spec = interop.spec._spec(code)
    expected_stream_shape = (n_out // 16, (k_in // 16) * int(spec.W))
    if tuple(stream_shape) != expected_stream_shape:
        raise ValueError(
            f"Corrupt streams shape at {module_path!r}: {tuple(stream_shape)} != {expected_stream_shape}"
        )
    if (
        s_row.dtype != torch.float32
        or tuple(s_row.shape) != (n_out,)
        or not torch.isfinite(s_row).all()
        or bool((s_row <= 0.0).any())
    ):
        raise ValueError(
            f"Corrupt weight_scale at {module_path!r}: dtype={s_row.dtype}, shape={tuple(s_row.shape)}, "
            f"expected strictly-positive finite float32 ({n_out},)"
        )

    exp_sin = ((k_in + 31) // 32,)
    if rot_in > 1 and sign_in_meta is None:
        raise ValueError(f"Missing required weight_sign_in at {module_path!r} for rot_in={rot_in}")
    if sign_in_meta is not None:
        si_dt, si_shp = sign_in_meta
        if si_dt not in _INT32_SAFETENSOR_DTYPES or tuple(si_shp) != exp_sin:
            raise ValueError(f"Corrupt weight_sign_in at {module_path!r}: {si_dt} {si_shp} != I32 {exp_sin}")

    exp_sout = ((n_out + 31) // 32,)
    if rot_out > 1 and sign_out_meta is None:
        raise ValueError(f"Missing required weight_sign_out at {module_path!r} for rot_out={rot_out}")
    if sign_out_meta is not None:
        so_dt, so_shp = sign_out_meta
        if so_dt not in _INT32_SAFETENSOR_DTYPES or tuple(so_shp) != exp_sout:
            raise ValueError(f"Corrupt weight_sign_out at {module_path!r}: {so_dt} {so_shp} != I32 {exp_sout}")

    return code, unit, rot_in, rot_out, a8_blk


def _torch_int32_dtype_tag(t: torch.Tensor) -> str:
    if t.dtype == torch.int32:
        return "I32"
    if t.dtype == torch.uint32:
        return "U32"
    return str(t.dtype)


def _attach_fitq2_linear(
    model: nn.Module,
    module_path: str,
    streams: torch.Tensor,
    s_row: torch.Tensor,
    conf: dict[str, Any],
    sign_in: Optional[torch.Tensor],
    sign_out: Optional[torch.Tensor],
    interop: FitqInterop,
    device: torch.device,
    *,
    prefer_plain_module: bool = False,
) -> None:
    """Validate and attach a quantized 2D linear using `FITQLayout` if registered, else `Fitq2LinearModule`."""
    dev = _canonicalize_device(device)
    if is_protected_non_quant_key(f"{module_path}.weight"):
        raise ValueError(f"Refusing to attach quantized FITQ2 weight to protected module {module_path!r}")
    parent_path, _, attr_name = module_path.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    target = getattr(parent, attr_name)
    if isinstance(target, GroupedLinear):
        if target.num_modality != 1:
            raise ValueError(
                f"Cannot attach FITQ2 2D linear to per-modality module {module_path!r} "
                f"(num_modality={target.num_modality} != 1)"
            )
    elif not isinstance(target, nn.Linear):
        raise ValueError(
            f"Unsupported quantized target module {module_path!r} of type {type(target).__name__}"
        )

    orig_dtype = target.weight.dtype if hasattr(target, "weight") and target.weight is not None else torch.bfloat16
    orig_shape = tuple(getattr(target, "_orig_shape", tuple(target.weight.shape)))
    norm_conf = dict(conf)
    if "format" not in norm_conf:
        norm_conf["format"] = "fitq2"
    code, unit, rot_in, rot_out, a8_blk = _validate_fitq2_linear_contract(
        module_path,
        orig_shape,
        norm_conf,
        stream_dtype=_torch_int32_dtype_tag(streams),
        stream_shape=tuple(streams.shape),
        s_row=s_row,
        sign_in_meta=None if sign_in is None else (_torch_int32_dtype_tag(sign_in), tuple(sign_in.shape)),
        sign_out_meta=None if sign_out is None else (_torch_int32_dtype_tag(sign_out), tuple(sign_out.shape)),
        interop=interop,
    )
    if streams.dtype == torch.uint32:
        streams = streams.view(torch.int32)
    if sign_in is not None:
        sign_in = sign_in.view(torch.int32)
    if sign_out is not None:
        sign_out = sign_out.view(torch.int32)

    qt = (
        None
        if prefer_plain_module
        else _try_make_fitq_quantized_tensor(
            streams,
            s_row,
            orig_dtype,
            orig_shape,
            code,
            unit,
            rot_in,
            rot_out,
            sign_in,
            sign_out,
            a8_blk,
            interop,
            dev,
        )
    )
    if qt is not None:
        if hasattr(target, "set_quantized_weight"):
            target.set_quantized_weight(qt)
        else:
            target.weight = nn.Parameter(qt, requires_grad=False)
        return

    adapter = Fitq2LinearModule(
        streams.to(device=dev),
        s_row.to(device=dev),
        code,
        unit,
        rot_in,
        rot_out,
        None if sign_in is None else sign_in.to(device=dev),
        None if sign_out is None else sign_out.to(device=dev),
        interop=interop,
        a8_block_size=a8_blk,
        lora_path=getattr(target, "_lora_path", None) or module_path,
    )
    setattr(parent, attr_name, adapter)


CoreOffloadMode = Literal["auto", "none", "layer"]
ActivationOffloadMode = Literal["auto", "none", "cpu"]
CoreStreamingMode = Literal["auto", "resident", "nvme_streaming"]


def _resolve_core_offload(
    core_offload: CoreOffloadMode,
    exec_device: torch.device,
    core_bytes: int,
    *,
    config: Optional[Magi2Config] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Literal["none", "layer"]:
    if core_offload not in ("auto", "none", "layer"):
        raise ValueError(f"Unsupported core_offload mode: {core_offload!r} (expected 'auto', 'none', or 'layer')")
    if exec_device.type != "cuda":
        return "none"
    if core_offload == "none":
        return "none"
    if core_offload == "layer":
        return "layer"
    # Auto: budget variant-aware activation + MoE scratch headroom and FP32 weight expansion.
    headroom = (
        (5 << 30)
        if (config is not None and config.variant == "flagship")
        else (3 << 30)
        if (config is not None and config.moe.enabled)
        else (2 << 30)
    )
    eff_core_bytes = int(core_bytes) * (2 if dtype == torch.float32 else 1)
    try:
        free_vram, _ = torch.cuda.mem_get_info(exec_device)
        if eff_core_bytes + headroom > int(free_vram):
            return "layer"
    except RuntimeError:
        pass
    return "none"


def _resolve_constrained_plan(
    *,
    exec_device: torch.device,
    config: Magi2Config,
    dtype: torch.dtype,
    core_bytes: int,
    per_layer_moe_bytes: int,
    core_offload: CoreOffloadMode,
    activation_offload: ActivationOffloadMode,
    core_streaming: CoreStreamingMode,
    head_buffer_slots: int,
    prefetch_next: Optional[bool] = None,
    _total_vram_bytes: Optional[int] = None,
    _free_vram_bytes: Optional[int] = None,
    _avail_ram_bytes: Optional[int] = None,
    _supports_pread: Optional[bool] = None,
) -> tuple[
    Literal["none", "layer"],
    Literal["none", "cpu"],
    Literal["resident", "nvme_streaming"],
    int,
    bool,
]:
    """Resolve safe unified `(core_offload, activation_offload, core_streaming, head_buffer_slots, prefetch_next)`."""
    if core_offload not in ("auto", "none", "layer"):
        raise ValueError(f"Unsupported core_offload mode: {core_offload!r} (expected 'auto', 'none', or 'layer')")
    if activation_offload not in ("auto", "none", "cpu"):
        raise ValueError(
            f"Unsupported activation_offload mode: {activation_offload!r} (expected 'auto', 'none', or 'cpu')"
        )
    if core_streaming not in ("auto", "resident", "nvme_streaming"):
        raise ValueError(
            f"Unsupported core_streaming mode: {core_streaming!r} (expected 'auto', 'resident', or 'nvme_streaming')"
        )

    can_pread = _SUPPORTS_PREAD if _supports_pread is None else bool(_supports_pread)
    if core_streaming == "nvme_streaming" and not can_pread:
        raise RuntimeError(
            "core_streaming='nvme_streaming' requires POSIX os.pread support (unavailable on this platform)"
        )

    if exec_device.type != "cuda":
        actual_core_offload: Literal["none", "layer"] = "none"
        actual_act_offload: Literal["none", "cpu"] = "cpu" if activation_offload == "cpu" else "none"
        actual_core_streaming: Literal["resident", "nvme_streaming"] = (
            "nvme_streaming" if core_streaming == "nvme_streaming" else "resident"
        )
        if actual_act_offload == "cpu":
            return actual_core_offload, actual_act_offload, actual_core_streaming, 1, False
        return (
            actual_core_offload,
            actual_act_offload,
            actual_core_streaming,
            max(1, min(2, int(head_buffer_slots))),
            True if prefetch_next is None else bool(prefetch_next),
        )

    free_vram = _free_vram_bytes
    total_vram = _total_vram_bytes
    if free_vram is None or total_vram is None:
        try:
            q_free, q_total = torch.cuda.mem_get_info(exec_device)
            if free_vram is None:
                free_vram = int(q_free)
            if total_vram is None:
                total_vram = int(q_total)
        except RuntimeError:
            pass

    # Worst-case eager SwiGLU7 + 1 core layer + 1 MoE head + CUDA headroom admission check (Astra P0-05, P0-07).
    ref_tokens = (28900 if config.variant == "preview" else 57662) if config.hidden_size >= 1024 else 64
    eager_swiglu_bytes = ref_tokens * int(config.intermediate_size) * 24
    act_est = max(estimate_activation_vram_bytes(config, ref_tokens, dtype=dtype), eager_swiglu_bytes)
    layer_core_est = max(int(core_bytes) // max(1, int(config.num_layers)), 0)
    moe_head_est = (
        (int(per_layer_moe_bytes) // max(1, int(config.moe.num_heads))) * 3
        if (config.moe.enabled and per_layer_moe_bytes > 0)
        else 0
    )
    eager_needed = act_est + layer_core_est + moe_head_est + (1 << 30)

    if activation_offload == "cpu":
        actual_act_offload = "cpu"
    elif activation_offload == "none":
        actual_act_offload = "none"
    else:
        if (total_vram is not None and total_vram <= (6 << 30)) or (
            free_vram is not None and eager_needed > free_vram
        ):
            actual_act_offload = "cpu"
        else:
            actual_act_offload = "none"

    if actual_act_offload == "cpu":
        if core_offload == "none":
            if activation_offload == "cpu":
                raise ValueError(
                    "Incompatible forced configuration on CUDA: activation_offload='cpu' cannot be combined with core_offload='none'"
                )
            # Explicit core_offload="none" with activation_offload="auto": honor core_offload="none".
            actual_core_offload = "none"
            actual_act_offload = "none"
        else:
            actual_core_offload = "layer"
    else:
        if _free_vram_bytes is not None and core_offload == "auto":
            headroom = (
                (5 << 30)
                if config.variant == "flagship"
                else (3 << 30)
                if config.moe.enabled
                else (2 << 30)
            )
            eff_core = int(core_bytes) * (2 if dtype == torch.float32 else 1)
            actual_core_offload = "layer" if (eff_core + headroom > _free_vram_bytes) else "none"
        else:
            actual_core_offload = _resolve_core_offload(
                core_offload, exec_device, core_bytes, config=config, dtype=dtype
            )

    if core_streaming == "nvme_streaming":
        if actual_core_offload != "layer":
            if core_offload == "none":
                raise ValueError(
                    "Incompatible forced configuration on CUDA: core_streaming='nvme_streaming' cannot be combined with core_offload='none'"
                )
            actual_core_offload = "layer"
        actual_core_streaming = "nvme_streaming"
    elif core_streaming == "resident":
        actual_core_streaming = "resident"
    else:
        if actual_core_offload == "layer" and can_pread:
            avail_ram = _avail_ram_bytes if _avail_ram_bytes is not None else _available_host_ram_bytes()
            ram_needed = int(core_bytes) + 2 * int(per_layer_moe_bytes) + (8 << 30)
            actual_core_streaming = (
                "nvme_streaming" if (avail_ram is not None and avail_ram < ram_needed) else "resident"
            )
        else:
            actual_core_streaming = "resident"

    req_slots = max(1, min(2, int(head_buffer_slots)))
    if actual_act_offload == "cpu":
        # Allow VRAM-guarded 2-slot async MoE head double-buffering when free VRAM comfortably fits active + staged head.
        if req_slots >= 2 and config.moe.enabled and per_layer_moe_bytes > 0 and free_vram is not None:
            per_head_packed = int(per_layer_moe_bytes) // max(1, int(config.moe.num_heads))
            per_head_w13_dec = int(config.moe.num_experts) * (2 * int(config.moe.expert_intermediate_size) * int(config.moe_d_head))
            per_head_w2_dec = int(config.moe.num_experts) * (int(config.moe_d_head) * int(config.moe.expert_intermediate_size))
            vram_2slot_est = (
                (per_head_packed + per_head_w13_dec + per_head_w2_dec + (256 << 20))
                + (per_head_packed + per_head_w13_dec)
                + (512 << 20)
            )
            actual_head_slots = 2 if int(free_vram) >= vram_2slot_est else 1
        else:
            actual_head_slots = 1

        # Allow next-MoE-layer background prefetch when host RAM comfortably fits 2 MoE layers + core + CPU activations.
        if prefetch_next is False or not (config.moe.enabled and per_layer_moe_bytes > 0):
            actual_prefetch = False
        else:
            avail_ram_pref = _avail_ram_bytes if _avail_ram_bytes is not None else _available_host_ram_bytes()
            core_ram_est = int(core_bytes) if actual_core_streaming == "resident" else (2 * layer_core_est)
            prefetch_ram_needed = core_ram_est + 2 * int(per_layer_moe_bytes) + (3 << 30)
            actual_prefetch = avail_ram_pref is not None and int(avail_ram_pref) >= prefetch_ram_needed
    else:
        actual_head_slots = req_slots
        actual_prefetch = True if prefetch_next is None else bool(prefetch_next)

    return actual_core_offload, actual_act_offload, actual_core_streaming, actual_head_slots, actual_prefetch


@dataclass
class Magi2ModelHandle:
    """Loaded MAGI-2 FITQ 2.0 handle returned by `MAGI2ModelLoader` and `MAGI2FITQLoRALoader`."""

    model: Any
    config: Magi2Config
    streamer: Optional[Magi2MoELayerStreamer]
    checkpoint_dir: Path
    load_mode: str
    core_offload: str = "none"
    activation_offload: str = "none"
    core_streaming: str = "resident"
    core_streamer: Optional[Magi2CoreLayerStreamer] = None
    gpu_cache: Optional[StaticGPULayerCache | MultiGPUHeadCache] = None
    head_parallel_executor: Optional[HeadParallelMoEExecutor] = None
    moe_devices: tuple[str, ...] = ()
    resources: Optional[CheckpointResources] = field(default=None, repr=False)
    runtime_policy: Magi2RuntimePolicy = field(default=LEGACY_POLICY)
    lora_stack: Optional[Magi2LoRAStack] = field(default=None, repr=False)
    _parent_handle: Optional["Magi2ModelHandle"] = field(default=None, repr=False)
    _owns_resources: bool = field(default=True, repr=False)
    _finalizer: Optional[weakref.finalize] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self._owns_resources:
            return
        if self.resources is not None:
            self._finalizer = weakref.finalize(self, _finalize_resources, self.resources)
        elif self.streamer is not None or self.core_streamer is not None:
            self._finalizer = weakref.finalize(self, _finalize_streamers, self.core_streamer, self.streamer)

    @property
    def base_model(self) -> Magi2Transformer:
        if isinstance(self.model, _LoRAMagi2TransformerProxy):
            return self.model.base_model
        return self.model

    @contextmanager
    def active_loras(self) -> Iterator[None]:
        """Activate this handle's runtime LoRA stack for direct submodule calls."""
        with activate_lora_stack(self.lora_stack):
            yield

    def with_lora_stack(self, stack: Optional[Magi2LoRAStack]) -> "Magi2ModelHandle":
        """Return a non-destructive shallow clone combining `self.lora_stack` and `stack`."""
        combined = stack if self.lora_stack is None else self.lora_stack.merge(stack)
        base = self.base_model
        wrapped_model: Any = (
            base
            if (combined is None or combined.is_empty)
            else _LoRAMagi2TransformerProxy(base, combined)
        )
        return Magi2ModelHandle(
            model=wrapped_model,
            config=self.config,
            streamer=self.streamer,
            checkpoint_dir=self.checkpoint_dir,
            load_mode=self.load_mode,
            core_offload=self.core_offload,
            activation_offload=self.activation_offload,
            core_streaming=self.core_streaming,
            core_streamer=self.core_streamer,
            gpu_cache=self.gpu_cache,
            head_parallel_executor=self.head_parallel_executor,
            moe_devices=self.moe_devices,
            resources=self.resources,
            runtime_policy=self.runtime_policy,
            lora_stack=None if (combined is None or combined.is_empty) else combined,
            _parent_handle=self,
            _owns_resources=False,
        )

    def close(self) -> None:
        if not self._owns_resources:
            return
        try:
            base = self.base_model
            stager = getattr(base, "_core_stager", None)
            if stager is not None:
                stager.close()
                base._core_stager = None
        except Exception:
            pass
        if self._finalizer is not None:
            self._finalizer.detach()
        if self.resources is not None:
            self.resources.close()
            return
        if self.head_parallel_executor is not None:
            self.head_parallel_executor.close()
        if self.gpu_cache is not None:
            self.gpu_cache.close()
        if self.core_streamer is not None:
            self.core_streamer.close()
        if self.streamer is not None:
            self.streamer.close()


def _materialize_meta_tensor(
    model: nn.Module,
    full_key: str,
    value: torch.Tensor,
    target_meta: torch.Tensor,
    device: torch.device,
) -> None:
    if tuple(value.shape) != tuple(target_meta.shape):
        raise ValueError(
            f"Core tensor {full_key!r} shape mismatch: checkpoint {tuple(value.shape)} != model {tuple(target_meta.shape)}"
        )
    parent_path, _, attr_name = full_key.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    materialized = value.to(device=device, dtype=target_meta.dtype, copy=True).contiguous()
    if attr_name in parent._parameters:
        parent._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)
    elif attr_name in parent._buffers:
        parent._buffers[attr_name] = materialized
    else:
        raise KeyError(f"Key {full_key!r} is neither a parameter nor a buffer on {parent_path!r}")


def _resolve_unified_expected_sha256(
    unified_path: Path,
    expected_sha256: Optional[str],
) -> Optional[str]:
    """Resolve trusted SHA-256 hex digest from explicit argument or sibling `<file>.sha256` sidecar."""
    if expected_sha256 is not None and str(expected_sha256).strip():
        cand = str(expected_sha256).strip().lower()
        if len(cand) != 64 or any(c not in "0123456789abcdef" for c in cand):
            raise ValueError(f"Invalid expected_sha256 digest (expected 64 hex chars): {expected_sha256!r}")
        return cand
    sidecar = Path(f"{unified_path}.sha256")
    if sidecar.exists():
        if sidecar.is_symlink() or not sidecar.is_file():
            raise ValueError(f"Refusing non-regular or symlink SHA-256 sidecar: {sidecar}")
        text = sidecar.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Empty SHA-256 sidecar file: {sidecar}")
        tok = text.splitlines()[0].strip().split()[0].lower()
        if len(tok) != 64 or any(c not in "0123456789abcdef" for c in tok):
            raise ValueError(f"Malformed SHA-256 digest in sidecar {sidecar}: {tok!r}")
        return tok
    return None


def _inspect_unified_moe_banks(
    reader: Any,
    config: Magi2Config,
    *,
    is_pinned_reader: bool,
    verify_contracts: bool,
    compute_digests: bool,
    interop: FitqInterop,
) -> tuple[int, int, dict[int, str]]:
    """Validate unified single-file MoE bank keys/contracts and compute `(core_bytes, per_layer_moe_bytes, layer_digests)`."""
    all_keys = list(reader.keys())
    expected_moe_layers = tuple(config.moe.moe_layers) if (config.moe.enabled and config.moe.moe_layers) else ()
    expected_moe_set = set(expected_moe_layers)

    moe_keys_by_layer: dict[int, list[str]] = {l_idx: [] for l_idx in expected_moe_layers}
    core_bytes = 0
    moe_bytes_by_layer: dict[int, int] = {l_idx: 0 for l_idx in expected_moe_layers}

    for k in all_keys:
        l_moe = parse_moe_head_bank_layer(k)
        if l_moe is not None:
            if l_moe not in expected_moe_set:
                raise ValueError(
                    f"Unified checkpoint contains unexpected MoE head key on non-MoE layer {l_moe}: {k!r}"
                )
            moe_keys_by_layer[l_moe].append(k)
            if is_pinned_reader:
                _, _, s0, s1 = reader.get_meta(k)
                moe_bytes_by_layer[l_moe] += (s1 - s0)
        else:
            if is_pinned_reader:
                _, _, s0, s1 = reader.get_meta(k)
                core_bytes += (s1 - s0)

    layer_digests: dict[int, str] = {}
    if expected_moe_layers:
        e_exp = config.moe.num_experts
        d_head = config.moe_d_head
        d_exp = config.moe.expert_intermediate_size
        for l_idx in expected_moe_layers:
            lkeys = sorted(moe_keys_by_layer[l_idx])
            lkey_set = set(lkeys)
            expected_lkeys: set[str] = set()
            for h_idx in range(config.moe.num_heads):
                p = f"block.layers.{l_idx}.mlp.heads.{h_idx}"
                for tag, n_out, k_in in (("w13", 2 * d_exp, d_head), ("w2", d_head, d_exp)):
                    cq_k = f"{p}.{tag}.comfy_quant"
                    st_k = f"{p}.{tag}.streams"
                    sr_k = f"{p}.{tag}.s_row"
                    si_k = f"{p}.{tag}.sign_in"
                    expected_lkeys.update({cq_k, st_k, sr_k})
                    if cq_k not in lkey_set or st_k not in lkey_set or sr_k not in lkey_set:
                        raise ValueError(f"Unified checkpoint missing required MoE bank keys for {p}.{tag}")
                    if si_k in lkey_set:
                        expected_lkeys.add(si_k)
                    if verify_contracts:
                        conf = json.loads(bytes(reader.get_tensor(cq_k).to(torch.uint8).tolist()).decode("utf-8"))
                        if is_pinned_reader:
                            st_dt, st_shp, _, _ = reader.get_meta(st_k)
                            si_meta = reader.get_meta(si_k)[:2] if si_k in lkey_set else None
                        else:
                            st_sl = reader.get_slice(st_k)
                            st_dt, st_shp = str(st_sl.get_dtype()), tuple(int(d) for d in st_sl.get_shape())
                            if si_k in lkey_set:
                                si_sl = reader.get_slice(si_k)
                                si_meta = (str(si_sl.get_dtype()), tuple(int(d) for d in si_sl.get_shape()))
                            else:
                                si_meta = None
                        sr = reader.get_tensor(sr_k)
                        validate_moe_bank_entry(
                            f"{p}.{tag}",
                            conf,
                            stream_dtype=st_dt,
                            stream_shape=st_shp,
                            s_row=sr,
                            sign_in_meta=si_meta,
                            interop=interop,
                            expected_num_experts=e_exp,
                            expected_out_features=n_out,
                            expected_in_features=k_in,
                        )
                        del sr
            extra_lkeys = sorted(lkey_set - expected_lkeys)
            if extra_lkeys:
                raise ValueError(
                    f"Unified checkpoint layer {l_idx} contains unexpected MoE head keys: {extra_lkeys[:8]}"
                )
            if compute_digests and is_pinned_reader:
                h_l = hashlib.sha256()
                starts: list[int] = []
                ends: list[int] = []
                for k in lkeys:
                    _, _, s0, s1 = reader.get_meta(k)
                    starts.append(s0)
                    ends.append(s1)
                    h_l.update(k.encode("utf-8"))
                    h_l.update(b"\x00")
                    h_l.update(reader.read_raw_span(k))
                layer_digests[l_idx] = h_l.hexdigest()
                if starts and ends:
                    reader.advise_dontneed_range(min(starts), max(ends))

    per_layer_moe = max(moe_bytes_by_layer.values(), default=0)
    return core_bytes, per_layer_moe, layer_digests


def load_magi2_fitq2_checkpoint(
    checkpoint_dir: str | Path,
    *,
    load_mode: LoadMode = "auto",
    core_offload: CoreOffloadMode = "auto",
    activation_offload: ActivationOffloadMode = "auto",
    core_streaming: CoreStreamingMode = "auto",
    head_buffer_slots: int = 2,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    verify_hashes: bool = False,
    expected_sha256: Optional[str] = None,
    strict: bool = True,
    interop: Optional[FitqInterop] = None,
    performance_mode: PerformanceMode = "auto",
    gpu_cache_gb: float = -1.0,
    ram_cache_gb: float = -1.0,
    ram_reserve_gb: float = -1.0,
    moe_workspace_gb: float = 0.0,
    gemm_autotune: AutotuneMode = "auto",
    pinned_pool_mb: int = -1,
    io_threads: Optional[int] = None,
    placement: PlacementPolicy = "spaced",
    moe_devices: Optional[str | Sequence[torch.device | str]] = None,
    moe_execution_mode: MoEExecutionMode = "auto",
    expert_group_size: Literal["auto"] | int = "auto",
    decode_granularity: DecodeGranularity = "auto",
    expert_double_buffer: bool = False,
) -> Magi2ModelHandle:
    """Load a MAGI-2 FITQ 2.0 checkpoint from EITHER a layer-sharded directory OR a unified single `.safetensors` file.

    Supports full resident execution, layer core offload, 4 GB VRAM activation offload (`activation_offload="cpu"`),
    and 30 GB host RAM descriptor-pinned core + MoE NVMe streaming (`core_streaming="nvme_streaming"`).
    """
    d = Path(checkpoint_dir)
    d_resolved = d.resolve()
    interop = interop or get_fitq_interop()
    interop.ensure_comfy_bridge_installed()

    is_single_file = d_resolved.is_file()
    if not is_single_file and not d_resolved.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {d}")

    shared_lock_fd = acquire_checkpoint_lock(d_resolved, exclusive=False)
    dir_fd: Optional[int] = None
    core_fd: Optional[int] = None
    core_stat: Optional[tuple[int, int, int, int, int]] = None
    pinned_moe_fds: dict[int, int] = {}
    pinned_moe_stats: dict[int, tuple[int, int, int, int, int]] = {}
    expected_core_sha256: Optional[str] = None
    expected_moe_sha256: Optional[dict[int, str]] = None
    expected_moe_layer_digests: Optional[dict[int, str]] = None
    resources: Optional[CheckpointResources] = None
    succeeded = False

    nofollow = getattr(os, "O_NOFOLLOW", 0)
    use_pinned_fds = _SUPPORTS_PREAD
    use_dirfd = _SUPPORTS_DIRFD_OPEN and use_pinned_fds

    def _open_pinned_regular(
        name_or_path: str | Path, *, parent_dir_fd: Optional[int] = None
    ) -> tuple[int, tuple[int, int, int, int, int]]:
        if parent_dir_fd is not None:
            fd = os.open(str(name_or_path), os.O_RDONLY | nofollow, dir_fd=parent_dir_fd)
        else:
            fd = os.open(str(name_or_path), os.O_RDONLY | nofollow)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Checkpoint shard is not a regular file: {name_or_path}")
            return fd, _stat_identity(st)
        except BaseException:
            os.close(fd)
            raise

    def _read_json_from_dirfd(parent_dir_fd: int, filename: str) -> Optional[dict[str, Any]]:
        try:
            jfd = os.open(filename, os.O_RDONLY | nofollow, dir_fd=parent_dir_fd)
        except FileNotFoundError:
            return None
        try:
            return json.loads(read_fd_bytes(jfd).decode("utf-8"))
        finally:
            os.close(jfd)

    try:
        dev = _canonicalize_device(device)
        verified_core_path: Optional[Path] = None
        verified_moe_paths: Optional[dict[int, Path]] = None
        core_bytes = 0
        per_layer_moe_bytes = 0

        verified_unified_dict: Optional[dict[str, torch.Tensor]] = None
        if is_single_file:
            # Unified single `.safetensors` file path: pin ONE read-only fd owned by CheckpointResources!
            resolved_expected_sha: Optional[str] = None
            if verify_hashes:
                resolved_expected_sha = _resolve_unified_expected_sha256(d_resolved, expected_sha256)
                if resolved_expected_sha is None:
                    raise ValueError(
                        f"verify_hashes=True on unified single-file checkpoint {d.name!r} requires a trusted "
                        f"expected_sha256 (or sibling {d.name}.sha256 sidecar); per-layer digests alone only "
                        "detect mid-run mutation, not preexisting corruption."
                    )

            if use_pinned_fds:
                core_fd, core_stat = _open_pinned_regular(d_resolved)
                if verify_hashes and resolved_expected_sha is not None:
                    got_sha = sha256_fd(core_fd)
                    if got_sha != resolved_expected_sha:
                        raise ValueError(
                            f"Unified checkpoint {d.name} SHA-256 mismatch ({got_sha[:12]} != {resolved_expected_sha[:12]})"
                        )
                hdr_reader = _PinnedSafeTensorsReader(core_fd, expected_stat=core_stat)
                meta = hdr_reader.metadata
            else:
                if verify_hashes and resolved_expected_sha is not None:
                    # Non-pread platform: read & hash exact file bytes once so verified == consumed bytes!
                    h_sf = hashlib.sha256()
                    chunks_sf: list[bytes] = []
                    with open(d_resolved, "rb") as sf_raw_fh:
                        while True:
                            ch = sf_raw_fh.read(16 << 20)
                            if not ch:
                                break
                            h_sf.update(ch)
                            chunks_sf.append(ch)
                    got_sha = h_sf.hexdigest()
                    if got_sha != resolved_expected_sha:
                        raise ValueError(
                            f"Unified checkpoint {d.name} SHA-256 mismatch ({got_sha[:12]} != {resolved_expected_sha[:12]})"
                        )
                    raw_sf_bytes = b"".join(chunks_sf)
                    del chunks_sf
                    import struct as _struct

                    if len(raw_sf_bytes) < 8:
                        raise ValueError(f"Truncated unified safetensors file: {d}")
                    hlen_sf = _struct.unpack("<Q", raw_sf_bytes[:8])[0]
                    hdr_sf = json.loads(raw_sf_bytes[8 : 8 + hlen_sf].decode("utf-8"))
                    meta = hdr_sf.get("__metadata__", {}) if isinstance(hdr_sf, dict) else {}
                    verified_unified_dict = load_safetensors_bytes(raw_sf_bytes)
                    del raw_sf_bytes
                else:
                    with safe_open(str(d_resolved), framework="pt", device="cpu") as sf_fh:
                        meta = sf_fh.metadata() or {}
                hdr_reader = None

            if meta.get("format") != FORMAT_VERSION or meta.get("layout") != UNIFIED_SINGLE_FILE_LAYOUT:
                raise ValueError(
                    f"Unsupported unified checkpoint metadata in {d}: "
                    f"format={meta.get('format')!r}, layout={meta.get('layout')!r}"
                )
            if "model_config" not in meta:
                raise ValueError(f"Unified checkpoint {d} missing __metadata__['model_config']")
            config = config_from_dict(json.loads(meta["model_config"]))

            if hdr_reader is not None:
                core_bytes, per_layer_moe_bytes, dig_map = _inspect_unified_moe_banks(
                    hdr_reader,
                    config,
                    is_pinned_reader=True,
                    verify_contracts=bool(verify_hashes),
                    compute_digests=bool(verify_hashes),
                    interop=interop,
                )
                hdr_reader.verify_unchanged()
                if verify_hashes and dig_map:
                    expected_moe_layer_digests = dig_map
                del hdr_reader
            else:
                if verified_unified_dict is not None:
                    # Validate non-MoE layer exclusion & contracts on verified in-memory dict (non-pread platform).
                    exp_moe_set = set(config.moe.moe_layers) if (config.moe.enabled and config.moe.moe_layers) else set()
                    for k_u in verified_unified_dict:
                        lm = parse_moe_head_bank_layer(k_u)
                        if lm is not None and lm not in exp_moe_set:
                            raise ValueError(
                                f"Unified checkpoint contains unexpected MoE head key on non-MoE layer {lm}: {k_u!r}"
                            )
                else:
                    with safe_open(str(d_resolved), framework="pt", device="cpu") as sf_fh:
                        _inspect_unified_moe_banks(
                            sf_fh,
                            config,
                            is_pinned_reader=False,
                            verify_contracts=bool(verify_hashes),
                            compute_digests=False,
                            interop=interop,
                        )
                file_sz = int(d_resolved.stat().st_size)
                core_bytes = file_sz
                per_layer_moe_bytes = (
                    file_sz // max(1, len(config.moe.moe_layers))
                    if (config.moe.enabled and config.moe.moe_layers)
                    else 0
                )

            if config.moe.enabled and config.moe.moe_layers and core_fd is not None:
                assert core_stat is not None
                for l_idx in config.moe.moe_layers:
                    li = int(l_idx)
                    pinned_moe_fds[li] = core_fd
                    pinned_moe_stats[li] = core_stat
            verified_core_path = d_resolved
        else:
            manifest_doc: Optional[dict[str, Any]] = None
            if use_dirfd:
                # Pin ONE directory descriptor so manifest, config, core, and all MoE shards are
                # guaranteed to be resolved from the exact same checkpoint generation.
                dir_fd = os.open(str(d_resolved), os.O_RDONLY | os.O_DIRECTORY)
                manifest_doc = _read_json_from_dirfd(dir_fd, MANIFEST_NAME)
                if manifest_doc is not None:
                    if not isinstance(manifest_doc, dict) or "model_config" not in manifest_doc:
                        raise ValueError(f"Malformed {MANIFEST_NAME} in {d}: missing 'model_config'")
                    config = config_from_dict(manifest_doc["model_config"])
                else:
                    cfg_doc = _read_json_from_dirfd(dir_fd, "config.json")
                    if cfg_doc is None:
                        raise FileNotFoundError(f"No {MANIFEST_NAME} or config.json found in {d}")
                    config = config_from_dict(cfg_doc)

                try:
                    core_fd, core_stat = _open_pinned_regular(CORE_SHARD_NAME, parent_dir_fd=dir_fd)
                except FileNotFoundError as exc:
                    raise FileNotFoundError(f"Missing {CORE_SHARD_NAME} in {d}") from exc

                if config.moe.enabled and config.moe.moe_layers:
                    for l_idx in config.moe.moe_layers:
                        li = int(l_idx)
                        if li in pinned_moe_fds:
                            raise ValueError(f"Duplicate MoE layer index in config.moe.moe_layers: {li}")
                        try:
                            mfd, mst = _open_pinned_regular(moe_shard_name(li), parent_dir_fd=dir_fd)
                        except FileNotFoundError as exc:
                            raise FileNotFoundError(f"Missing {moe_shard_name(li)} in {d}") from exc
                        pinned_moe_fds[li] = mfd
                        pinned_moe_stats[li] = mst

                os.close(dir_fd)
                dir_fd = None
            else:
                man_path = d / MANIFEST_NAME
                if man_path.is_file():
                    manifest_doc = json.loads(man_path.read_text(encoding="utf-8"))
                    if not isinstance(manifest_doc, dict) or "model_config" not in manifest_doc:
                        raise ValueError(f"Malformed {MANIFEST_NAME} in {d}: missing 'model_config'")
                    config = config_from_dict(manifest_doc["model_config"])
                else:
                    cfg_p = d / "config.json"
                    if not cfg_p.is_file():
                        raise FileNotFoundError(f"No {MANIFEST_NAME} or config.json found in {d}")
                    config = config_from_dict(json.loads(cfg_p.read_text(encoding="utf-8")))
                cand_core = d / CORE_SHARD_NAME
                if not cand_core.is_file() or cand_core.is_symlink():
                    raise FileNotFoundError(f"Missing regular {CORE_SHARD_NAME} in {d}")
                if use_pinned_fds:
                    core_fd, core_stat = _open_pinned_regular(cand_core)
                    if config.moe.enabled and config.moe.moe_layers:
                        for l_idx in config.moe.moe_layers:
                            li = int(l_idx)
                            if li in pinned_moe_fds:
                                raise ValueError(f"Duplicate MoE layer index in config.moe.moe_layers: {li}")
                            cand_moe = d / moe_shard_name(li)
                            if not cand_moe.is_file() or cand_moe.is_symlink():
                                raise FileNotFoundError(f"Missing regular {moe_shard_name(li)} in {d}")
                            mfd, mst = _open_pinned_regular(cand_moe)
                            pinned_moe_fds[li] = mfd
                            pinned_moe_stats[li] = mst

            if verify_hashes or manifest_doc is not None:
                if manifest_doc is None:
                    raise FileNotFoundError(f"Missing {MANIFEST_NAME} in {d}")
                rep = verify_manifest(
                    d,
                    verify_hashes=verify_hashes,
                    manifest_doc=manifest_doc,
                    pinned_core_fd=core_fd,
                    pinned_moe_fds=pinned_moe_fds if use_pinned_fds else None,
                    require_pinned=use_pinned_fds,
                )
                if not rep["ok"]:
                    raise ValueError(f"Checkpoint verification failed: {rep['errors']}")
                if rep.get("verified_core_path"):
                    verified_core_path = Path(rep["verified_core_path"])
                if rep.get("verified_moe_paths"):
                    verified_moe_paths = {int(k): Path(v) for k, v in rep["verified_moe_paths"].items()}
                if verify_hashes:
                    core_entry = manifest_doc.get("core_shard")
                    if isinstance(core_entry, dict) and isinstance(core_entry.get("sha256"), str):
                        expected_core_sha256 = core_entry["sha256"]
                    expected_moe_sha256 = {
                        int(e["layer_idx"]): str(e["sha256"])
                        for e in manifest_doc.get("moe_shards", [])
                        if isinstance(e, dict) and "layer_idx" in e and isinstance(e.get("sha256"), str)
                    }

            core_path_tmp = verified_core_path if verified_core_path is not None else (d / CORE_SHARD_NAME)
            if core_fd is None and not core_path_tmp.is_file():
                raise FileNotFoundError(f"Missing {CORE_SHARD_NAME} in {d}")
            core_bytes = int(os.fstat(core_fd).st_size) if core_fd is not None else int(core_path_tmp.stat().st_size)
            if config.moe.enabled and config.moe.moe_layers:
                if pinned_moe_fds:
                    per_layer_moe_bytes = max(int(os.fstat(fd).st_size) for fd in pinned_moe_fds.values())
                else:
                    per_layer_moe_bytes = max(
                        int((verified_moe_paths[int(l)] if (verified_moe_paths and int(l) in verified_moe_paths) else (d / moe_shard_name(int(l)))).stat().st_size)
                        for l in config.moe.moe_layers
                    )

        # Transfer ownership of shared lock and all pinned fds to centralized CheckpointResources!
        active_core_fd = core_fd
        active_moe_fds = dict(pinned_moe_fds)
        resources = CheckpointResources(
            shared_lock_fd=shared_lock_fd,
            core_fd=active_core_fd,
            moe_fds=active_moe_fds,
        )
        shared_lock_fd = None
        core_fd = None
        pinned_moe_fds = {}

        (
            actual_core_offload,
            actual_act_offload,
            actual_core_streaming,
            actual_head_slots,
            actual_prefetch,
        ) = _resolve_constrained_plan(
            exec_device=dev,
            config=config,
            dtype=dtype,
            core_bytes=core_bytes,
            per_layer_moe_bytes=per_layer_moe_bytes,
            core_offload=core_offload,
            activation_offload=activation_offload,
            core_streaming=core_streaming,
            head_buffer_slots=head_buffer_slots,
        )

        # Fail closed on non-pread platforms for verified unified streaming (cannot guarantee snapshot across reopens!).
        if is_single_file and verify_hashes and not use_pinned_fds:
            if actual_core_streaming == "nvme_streaming" or (
                config.moe.enabled and config.moe.moe_layers and load_mode != "resident"
            ):
                raise RuntimeError(
                    "verify_hashes=True with unified single-file streaming requires POSIX os.pread descriptor "
                    "pinning (unavailable on this platform); pass load_mode='resident' and core_streaming='resident'."
                )

        with torch.device("meta"):
            model = Magi2Transformer(config, allocate_dense_experts=False, dtype=dtype)

        core_path = verified_core_path if verified_core_path is not None else (d / CORE_SHARD_NAME)
        core_dev = (
            torch.device("cpu")
            if (actual_core_offload == "layer" or actual_act_offload == "cpu" or actual_core_streaming == "nvme_streaming")
            else dev
        )
        prefer_plain_fitq = actual_core_offload == "layer" or actual_act_offload == "cpu"

        core_streamer_obj: Optional[Magi2CoreLayerStreamer] = None
        if actual_core_streaming == "nvme_streaming":
            if active_core_fd is None:
                raise RuntimeError("core_streaming='nvme_streaming' requires a pinned core file descriptor")
            avail_ram_core = _available_host_ram_bytes()
            layer_core_est_bytes = max(int(core_bytes) // max(1, int(config.num_layers)), 0)
            core_prefetch_ok = avail_ram_core is None or int(avail_ram_core) >= (
                2 * layer_core_est_bytes + (2 << 30)
            )
            core_streamer_obj = Magi2CoreLayerStreamer(
                active_core_fd,
                config,
                expected_stat=core_stat,
                dtype=dtype,
                strict=strict,
                verify_layer_digests=bool(verify_hashes),
                ignore_moe_head_keys=is_single_file,
                prefetch_next=core_prefetch_ok,
                io_threads=io_threads,
                interop=interop,
            )
            resources.attach_core_streamer(core_streamer_obj)

            # Materialize ONLY non-layer modules (`pre_adapter.*`, `post_adapter.*`) permanently onto CPU!
            model_sd = model.state_dict()
            with torch.inference_mode(False), torch.no_grad():
                for mod_path, conf in core_streamer_obj.non_layer_fitq_confs.items():
                    w = core_streamer_obj.read_non_layer_tensor(f"{mod_path}.weight").clone()
                    sc = core_streamer_obj.read_non_layer_tensor(f"{mod_path}.weight_scale").clone()
                    sin_k = f"{mod_path}.weight_sign_in"
                    sout_k = f"{mod_path}.weight_sign_out"
                    sin = (
                        core_streamer_obj.read_non_layer_tensor(sin_k).clone()
                        if sin_k in core_streamer_obj._all_key_set
                        else None
                    )
                    sout = (
                        core_streamer_obj.read_non_layer_tensor(sout_k).clone()
                        if sout_k in core_streamer_obj._all_key_set
                        else None
                    )
                    _attach_fitq2_linear(
                        model,
                        mod_path,
                        w,
                        sc,
                        conf,
                        sin,
                        sout,
                        interop,
                        torch.device("cpu"),
                        prefer_plain_module=True,
                    )
                for k in core_streamer_obj.non_layer_dense_keys:
                    val = core_streamer_obj.read_non_layer_tensor(k)
                    _materialize_meta_tensor(model, k, val, model_sd[k], torch.device("cpu"))
                    del val
                if not strict and core_streamer_obj.missing_non_layer_keys:
                    for k in core_streamer_obj.missing_non_layer_keys:
                        tgt = model_sd[k]
                        _materialize_meta_tensor(
                            model, k, torch.zeros(tgt.shape, dtype=tgt.dtype), tgt, torch.device("cpu")
                        )
                rope_mod = model.pre_adapter.rope
                if rope_mod.bands.device.type == "meta":
                    rope_mod._buffers["bands"] = freq_bands(rope_mod.rope_dim // 8, device=torch.device("cpu"))
            model.attach_core_streamer(core_streamer_obj)
        else:
            # Resident core loading: stream ordinary tensors one-by-one directly into model (zero `core_tensors` copy!).
            def _consume_core_reader_streaming(fh: Any) -> None:
                raw_keys = list(fh.keys())
                all_keys = [k for k in raw_keys if not (is_single_file and is_moe_head_bank_key(k))]
                all_key_set = set(all_keys)
                fitq_prefixes: dict[str, dict[str, Any]] = {}
                for k in all_keys:
                    if k.endswith(".comfy_quant"):
                        raw = fh.get_tensor(k)
                        conf = json.loads(bytes(raw.to(torch.uint8).tolist()).decode("utf-8"))
                        if conf.get("format") not in ("fitq", "fitq2"):
                            raise ValueError(f"Unsupported .comfy_quant format at {k!r}: {conf.get('format')!r}")
                        fitq_prefixes[k[: -len(".comfy_quant")]] = conf

                consumed: set[str] = set()
                fitq_owned_keys: set[str] = set()
                with torch.inference_mode(False), torch.no_grad():
                    for mod_path, conf in fitq_prefixes.items():
                        w = fh.get_tensor(f"{mod_path}.weight").clone()
                        sc = fh.get_tensor(f"{mod_path}.weight_scale").clone()
                        sin = (
                            fh.get_tensor(f"{mod_path}.weight_sign_in").clone()
                            if f"{mod_path}.weight_sign_in" in all_key_set
                            else None
                        )
                        sout = (
                            fh.get_tensor(f"{mod_path}.weight_sign_out").clone()
                            if f"{mod_path}.weight_sign_out" in all_key_set
                            else None
                        )
                        _attach_fitq2_linear(
                            model,
                            mod_path,
                            w,
                            sc,
                            conf,
                            sin,
                            sout,
                            interop,
                            core_dev,
                            prefer_plain_module=prefer_plain_fitq,
                        )
                        consumed.update({
                            f"{mod_path}.weight",
                            f"{mod_path}.weight_scale",
                            f"{mod_path}.weight_sign_in",
                            f"{mod_path}.weight_sign_out",
                            f"{mod_path}.comfy_quant",
                        })
                        fitq_owned_keys.update({
                            f"{mod_path}.weight",
                            f"{mod_path}.weight_streams",
                            f"{mod_path}.weight_scale",
                            f"{mod_path}.weight_sign_in",
                            f"{mod_path}.weight_sign_out",
                        })

                    model_sd = model.state_dict()
                    expected_non_fitq = {k for k in model_sd.keys() if k not in fitq_owned_keys}
                    loaded_non_fitq: set[str] = set()
                    unexpected: list[str] = []

                    for k in all_keys:
                        if k in consumed or k.endswith(".comfy_quant"):
                            continue
                        if k not in expected_non_fitq:
                            unexpected.append(k)
                            continue
                        val = fh.get_tensor(k)
                        if model_sd[k].is_floating_point() and not val.is_floating_point():
                            raise ValueError(
                                f"Core floating tensor {k!r} has non-float dtype {val.dtype!r}"
                            )
                        _materialize_meta_tensor(model, k, val, model_sd[k], core_dev)
                        del val
                        loaded_non_fitq.add(k)

                    missing = sorted(expected_non_fitq - loaded_non_fitq)
                    if strict and (missing or unexpected):
                        raise ValueError(
                            f"Core checkpoint key mismatch in {core_path}: "
                            f"missing={missing[:8]} (total {len(missing)}), "
                            f"unexpected={unexpected[:8]} (total {len(unexpected)})"
                        )
                    if not strict and missing:
                        for k in missing:
                            tgt = model_sd[k]
                            _materialize_meta_tensor(
                                model, k, torch.zeros(tgt.shape, dtype=tgt.dtype), tgt, core_dev
                            )

                    rope_mod = model.pre_adapter.rope
                    if rope_mod.bands.device.type == "meta":
                        rope_mod._buffers["bands"] = freq_bands(rope_mod.rope_dim // 8, device=core_dev)

            if active_core_fd is not None and use_pinned_fds:
                pinned_core = _PinnedSafeTensorsReader(active_core_fd, expected_stat=core_stat)
                _consume_core_reader_streaming(pinned_core)
                pinned_core.verify_unchanged()
                del pinned_core
            elif verified_unified_dict is not None:
                _consume_core_reader_streaming(_DictTensorReader(verified_unified_dict))
            elif expected_core_sha256 is not None and not is_single_file:
                verified_core_dict = _load_verified_safetensors_bytes(core_path, expected_core_sha256)
                try:
                    _consume_core_reader_streaming(_DictTensorReader(verified_core_dict))
                finally:
                    del verified_core_dict
            else:
                with safe_open(str(core_path), framework="pt", device="cpu") as fh:
                    _consume_core_reader_streaming(fh)

        if actual_act_offload == "cpu":
            model.enable_activation_offload(dev)
        elif actual_core_offload == "layer":
            model._core_offload_device = dev

        # Final safety guard: zero unmaterialized meta tensors outside explicitly declared dormant streamed layers.
        leftover_meta: list[str] = []
        for name, t in list(model.named_parameters()) + list(model.named_buffers()):
            if t is not None and t.device.type == "meta":
                l_idx, _ = parse_layer_key(name)
                if l_idx is None or l_idx not in model._streamed_core_layers:
                    leftover_meta.append(name)
        if leftover_meta:
            raise RuntimeError(f"Unmaterialized meta tensors remain after load: {leftover_meta[:8]}")

        parsed_moe_devs = parse_moe_devices(
            moe_devices,
            dev,
            performance_mode=performance_mode,
            max_devices=int(config.moe.num_heads) if config.moe.enabled else 1,
        )
        total_moe_est_bytes = (
            int(per_layer_moe_bytes) * len(config.moe.moe_layers)
            if (config.moe.enabled and config.moe.moe_layers)
            else 0
        )
        runtime_policy = resolve_runtime_policy(
            exec_device=dev,
            config=config,
            core_bytes=core_bytes,
            per_layer_moe_bytes=per_layer_moe_bytes,
            total_moe_bytes=total_moe_est_bytes,
            core_offload=actual_core_offload,
            activation_offload=actual_act_offload,
            core_streaming=actual_core_streaming,
            performance_mode=performance_mode,
            gpu_cache_gb=gpu_cache_gb,
            ram_cache_gb=ram_cache_gb,
            ram_reserve_gb=ram_reserve_gb,
            moe_workspace_gb=moe_workspace_gb,
            gemm_autotune=gemm_autotune,
            pinned_pool_mb=pinned_pool_mb,
            io_threads=io_threads,
            placement=placement,
            moe_execution_mode=moe_execution_mode,
            expert_group_size=expert_group_size,
            decode_granularity=decode_granularity,
            expert_double_buffer=expert_double_buffer,
            core_already_allocated=True,
            gpu_count=len(parsed_moe_devs),
        )
        hp_executor: Optional[HeadParallelMoEExecutor] = None
        head_shard_plan: Optional[HeadShardPlan] = None
        multi_shard_budgets: tuple[int, ...] = ()
        multi_shard_reserves: tuple[int, ...] = ()
        effective_gpu_cache_budget = runtime_policy.gpu_cache_bytes

        if len(parsed_moe_devs) >= 2 and config.moe.enabled and config.moe.moe_layers:
            head_shard_plan = plan_head_shards(config.moe.num_heads, parsed_moe_devs)
            if head_shard_plan.is_multi_shard:
                worker_policies, agg_gpu_budget = resolve_multi_gpu_worker_policies(
                    plan=head_shard_plan,
                    primary_device=dev,
                    primary_policy=runtime_policy,
                    config=config,
                    per_layer_moe_bytes=per_layer_moe_bytes,
                    gpu_cache_gb=gpu_cache_gb,
                    moe_workspace_gb=moe_workspace_gb,
                    gemm_autotune=gemm_autotune,
                )
                hp_executor = HeadParallelMoEExecutor(
                    head_shard_plan,
                    primary_device=dev,
                    worker_policies=worker_policies,
                    interop=interop,
                )
                # Keep per-shard GPU cache budgets strictly consistent with executor high-VRAM demotions!
                multi_shard_budgets = tuple(
                    (int(p.gpu_cache_bytes) if hp_executor.worker_high_vram[s_i] else 0)
                    for s_i, p in enumerate(worker_policies)
                )
                multi_shard_reserves = tuple(p.reserve_vram_bytes for p in worker_policies)
                if all(b > 0 for b in multi_shard_budgets) and all(hp_executor.worker_high_vram):
                    min_eff_layers = min(
                        (
                            int(multi_shard_budgets[s_i])
                            // max(
                                1,
                                (
                                    int(per_layer_moe_bytes)
                                    * len(head_shard_plan.head_indices_per_device[s_i])
                                    + head_shard_plan.num_heads
                                    - 1
                                )
                                // max(1, head_shard_plan.num_heads),
                            )
                        )
                        for s_i in range(head_shard_plan.num_shards)
                    )
                    effective_gpu_cache_budget = int(min_eff_layers * int(per_layer_moe_bytes))
                else:
                    multi_shard_budgets = tuple(0 for _ in worker_policies)
                    effective_gpu_cache_budget = 0
                resources.attach_head_parallel_executor(hp_executor)
                model.attach_head_parallel_executor(hp_executor)
                runtime_policy = replace(
                    runtime_policy,
                    gpu_cache_bytes=effective_gpu_cache_budget if runtime_policy.high_vram else 0,
                    moe_devices=tuple(str(d) for d in head_shard_plan.devices),
                    head_parallel_moe=True,
                )
        model.attach_runtime_policy(runtime_policy)

        gpu_cache_obj: Optional[StaticGPULayerCache | MultiGPUHeadCache] = None
        gpu_planned_layers: tuple[int, ...] = ()
        if (
            runtime_policy.high_vram
            and effective_gpu_cache_budget > 0
            and config.moe.enabled
            and config.moe.moe_layers
            and dev.type == "cuda"
        ):
            # Build exact per-layer MoE size map for disjoint GPU + RAM + NVMe planning!
            moe_size_map: dict[int, int] = {}
            for li_raw in config.moe.moe_layers:
                li = int(li_raw)
                if li in active_moe_fds and not is_single_file:
                    moe_size_map[li] = int(os.fstat(active_moe_fds[li]).st_size)
                else:
                    moe_size_map[li] = int(per_layer_moe_bytes)
            tiered_plan = plan_tiered_moe_placement(
                tuple(int(l) for l in config.moe.moe_layers),
                moe_size_map,
                gpu_budget_bytes=effective_gpu_cache_budget,
                ram_budget_bytes=runtime_policy.ram_cache_bytes,
                placement=runtime_policy.placement,
            )
            if tiered_plan.gpu_layers:
                gpu_planned_layers = tiered_plan.gpu_layers
                if head_shard_plan is not None and head_shard_plan.is_multi_shard:
                    gpu_cache_obj = MultiGPUHeadCache(
                        head_shard_plan,
                        primary_device=dev,
                        shard_budgets_bytes=multi_shard_budgets,
                        shard_reserves_bytes=multi_shard_reserves,
                        planned_layers=gpu_planned_layers,
                    )
                else:
                    gpu_cache_obj = StaticGPULayerCache(
                        device=dev,
                        budget_bytes=runtime_policy.gpu_cache_bytes,
                        planned_layers=gpu_planned_layers,
                        reserve_vram_bytes=runtime_policy.reserve_vram_bytes,
                    )
                resources.attach_gpu_cache(gpu_cache_obj)
                model.attach_gpu_cache(gpu_cache_obj)

        streamer: Optional[Magi2MoELayerStreamer] = None
        actual_mode = "dense_only"
        if config.moe.enabled and config.moe.moe_layers:
            if verified_unified_dict is not None:
                # Non-pread verified unified resident load: parse MoE banks directly from the verified in-memory buffer!
                from ..kernels.fitq2_moe_bank import FITQMHLMoEBank
                from .format import _parse_heads_from_dict

                for l_idx in config.moe.moe_layers:
                    pref = f"block.layers.{l_idx}.mlp.heads."
                    layer_t = {k: v for k, v in verified_unified_dict.items() if k.startswith(pref)}
                    heads_l = _parse_heads_from_dict(
                        layer_t,
                        int(l_idx),
                        config.moe.num_heads,
                        expected_num_experts=config.moe.num_experts,
                        expected_d_head=config.moe_d_head,
                        expected_d_expert=config.moe.expert_intermediate_size,
                    )
                    model.block.layers[int(l_idx)].mlp.moe_mlp.attach_fitq2_bank(
                        FITQMHLMoEBank(heads_l, head_buffer_slots=actual_head_slots, interop=interop)
                    )
                verified_unified_dict.clear()
                actual_mode = "resident"
            else:
                streamer = Magi2MoELayerStreamer(
                    d_resolved if is_single_file else d,
                    config.moe.moe_layers,
                    config.moe.num_heads,
                    mode=load_mode,
                    head_buffer_slots=actual_head_slots,
                    prefetch_next=actual_prefetch,
                    verified_shard_paths=verified_moe_paths,
                    pinned_shard_fds=active_moe_fds if use_pinned_fds else None,
                    pinned_shard_stats=pinned_moe_stats if use_pinned_fds else None,
                    expected_shard_sha256=expected_moe_sha256,
                    expected_layer_digests=expected_moe_layer_digests,
                    unified_single_file=is_single_file,
                    shared_lock_fd=None,
                    owns_fds=not use_pinned_fds,
                    owns_lock=False,
                    expected_num_experts=config.moe.num_experts,
                    expected_d_head=config.moe_d_head,
                    expected_d_expert=config.moe.expert_intermediate_size,
                    ram_cache_bytes=runtime_policy.ram_cache_bytes,
                    ram_reserve_bytes=runtime_policy.ram_reserve_bytes,
                    gpu_resident_layers=gpu_planned_layers,
                    placement=runtime_policy.placement,
                    io_threads=runtime_policy.io_threads,
                    interop=interop,
                )
                resources.attach_moe_streamer(streamer)
                model.attach_moe_streamer(streamer)
                actual_mode = streamer.mode
        elif verified_unified_dict is not None:
            verified_unified_dict.clear()

        # Release unused descriptors & shared lock cleanly according to actual resident vs streamed usage!
        resources.release_moe_fds_if_unused()
        resources.release_core_fd_if_unused()
        resources.release_lock_if_all_resident()

        model.eval()
        succeeded = True
        return Magi2ModelHandle(
            model=model,
            config=config,
            streamer=streamer,
            checkpoint_dir=d,
            load_mode=actual_mode,
            core_offload=actual_core_offload,
            activation_offload=actual_act_offload,
            core_streaming=actual_core_streaming,
            core_streamer=core_streamer_obj,
            gpu_cache=gpu_cache_obj,
            head_parallel_executor=hp_executor,
            moe_devices=tuple(str(d) for d in parsed_moe_devs),
            resources=resources,
            runtime_policy=runtime_policy,
        )
    finally:
        if dir_fd is not None:
            try:
                os.close(dir_fd)
            except OSError:
                pass
        if not succeeded:
            if resources is not None:
                resources.close()
            else:
                fds_to_close: set[int] = set()
                if core_fd is not None:
                    fds_to_close.add(int(core_fd))
                for fd in pinned_moe_fds.values():
                    fds_to_close.add(int(fd))
                for fd in fds_to_close:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                release_checkpoint_lock(shared_lock_fd)


def validate_checkpoint_structure(
    checkpoint_dir: str | Path,
    *,
    interop: Optional[FitqInterop] = None,
) -> None:
    """Validate complete core + MoE shard structure against a `meta` `Magi2Transformer` with ~0 RAM.

    Inspects safetensors headers (shapes/dtypes) and small metadata/scale tensors without loading
    multi-GB packed streams, rejecting malformed core tensors, invalid FITQ2 metadata/block sizes,
    non-positive scales, or mismatched MoE shard banks before publication or loading.
    """
    d = Path(checkpoint_dir)
    interop = interop or get_fitq_interop()
    rep = verify_manifest(d, verify_hashes=False)
    if not rep["ok"]:
        raise ValueError(f"Checkpoint manifest invalid: {rep['errors']}")

    config = load_config_from_dir(d)
    with torch.device("meta"):
        meta_model = Magi2Transformer(config, allocate_dense_experts=False, dtype=torch.bfloat16)
    meta_sd = meta_model.state_dict()

    core_path = Path(rep["verified_core_path"]) if rep.get("verified_core_path") else (d / CORE_SHARD_NAME)
    with safe_open(str(core_path), framework="pt", device="cpu") as fh:
        all_keys = list(fh.keys())
        all_key_set = set(all_keys)
        fitq_prefixes: dict[str, dict[str, Any]] = {}
        for k in all_keys:
            if k.endswith(".comfy_quant"):
                raw = fh.get_tensor(k)
                conf = json.loads(bytes(raw.to(torch.uint8).tolist()).decode("utf-8"))
                if conf.get("format") not in ("fitq", "fitq2"):
                    raise ValueError(f"Unsupported .comfy_quant format at {k!r}: {conf.get('format')!r}")
                fitq_prefixes[k[: -len(".comfy_quant")]] = conf

        consumed: set[str] = set()
        fitq_owned_keys: set[str] = set()
        for mod_path, conf in fitq_prefixes.items():
            if is_protected_non_quant_key(f"{mod_path}.weight"):
                raise ValueError(f"Staged core shard quantizes protected module {mod_path!r}")
            parent_path, _, attr_name = mod_path.rpartition(".")
            parent = meta_model.get_submodule(parent_path) if parent_path else meta_model
            if not hasattr(parent, attr_name):
                raise ValueError(f"Staged core shard references unknown module {mod_path!r}")
            target = getattr(parent, attr_name)
            if isinstance(target, GroupedLinear):
                if target.num_modality != 1:
                    raise ValueError(f"Staged core shard quantizes per-modality linear {mod_path!r}")
            elif not isinstance(target, nn.Linear):
                raise ValueError(f"Staged core shard targets non-linear module {mod_path!r}")

            orig_shape = tuple(int(dim) for dim in target.weight.shape)
            w_key = f"{mod_path}.weight"
            s_key = f"{mod_path}.weight_scale"
            sin_key = f"{mod_path}.weight_sign_in"
            sout_key = f"{mod_path}.weight_sign_out"
            if w_key not in all_key_set or s_key not in all_key_set:
                raise ValueError(f"Missing weight/weight_scale for FITQ2 module {mod_path!r}")
            w_sl = fh.get_slice(w_key)
            sr = fh.get_tensor(s_key)
            sin_meta = None
            if sin_key in all_key_set:
                sl_in = fh.get_slice(sin_key)
                sin_meta = (str(sl_in.get_dtype()), tuple(int(dim) for dim in sl_in.get_shape()))
            sout_meta = None
            if sout_key in all_key_set:
                sl_out = fh.get_slice(sout_key)
                sout_meta = (str(sl_out.get_dtype()), tuple(int(dim) for dim in sl_out.get_shape()))
            _validate_fitq2_linear_contract(
                mod_path,
                orig_shape,
                conf,
                stream_dtype=str(w_sl.get_dtype()),
                stream_shape=tuple(int(dim) for dim in w_sl.get_shape()),
                s_row=sr,
                sign_in_meta=sin_meta,
                sign_out_meta=sout_meta,
                interop=interop,
            )

            consumed.update({w_key, s_key, sin_key, sout_key, f"{mod_path}.comfy_quant"})
            fitq_owned_keys.add(w_key)

        expected_non_fitq = {k for k in meta_sd.keys() if k not in fitq_owned_keys}
        seen_non_fitq: set[str] = set()
        unexpected: list[str] = []
        for k in all_keys:
            if k in consumed or k.endswith(".comfy_quant"):
                continue
            if k not in expected_non_fitq:
                unexpected.append(k)
                continue
            sl = fh.get_slice(k)
            got_dtype = str(sl.get_dtype())
            if got_dtype not in _FLOAT_SAFETENSOR_DTYPES:
                raise ValueError(
                    f"Staged ordinary core tensor {k!r} has non-floating dtype {got_dtype!r} "
                    f"(expected one of {sorted(_FLOAT_SAFETENSOR_DTYPES)})"
                )
            got_shape = tuple(int(dim) for dim in sl.get_shape())
            exp_shape = tuple(int(dim) for dim in meta_sd[k].shape)
            if got_shape != exp_shape:
                raise ValueError(f"Staged core tensor {k!r} shape {got_shape} != expected {exp_shape}")
            seen_non_fitq.add(k)
        missing = sorted(expected_non_fitq - seen_non_fitq)
        if missing or unexpected:
            raise ValueError(
                f"Staged core tensor set mismatch in {core_path}: "
                f"missing={missing[:8]} (total {len(missing)}), unexpected={unexpected[:8]} (total {len(unexpected)})"
            )

    if config.moe.enabled and config.moe.moe_layers:
        moe_paths = {int(k): Path(v) for k, v in rep["verified_moe_paths"].items()}
        e_exp = config.moe.num_experts
        d_head = config.moe_d_head
        d_exp = config.moe.expert_intermediate_size
        for l_idx in config.moe.moe_layers:
            sp = moe_paths[int(l_idx)]
            with safe_open(str(sp), framework="pt", device="cpu") as fh:
                shard_keys = set(fh.keys())
                expected_shard_keys: set[str] = set()
                for h_idx in range(config.moe.num_heads):
                    p = f"block.layers.{l_idx}.mlp.heads.{h_idx}"
                    for tag, n_out, k_in in (("w13", 2 * d_exp, d_head), ("w2", d_head, d_exp)):
                        cq_k = f"{p}.{tag}.comfy_quant"
                        st_k = f"{p}.{tag}.streams"
                        sr_k = f"{p}.{tag}.s_row"
                        si_k = f"{p}.{tag}.sign_in"
                        expected_shard_keys.update({cq_k, st_k, sr_k})
                        if cq_k not in shard_keys or st_k not in shard_keys or sr_k not in shard_keys:
                            raise ValueError(f"MoE shard {sp.name} missing required keys for {p}.{tag}")
                        conf = json.loads(bytes(fh.get_tensor(cq_k).to(torch.uint8).tolist()).decode("utf-8"))
                        st_sl = fh.get_slice(st_k)
                        sr = fh.get_tensor(sr_k)
                        si_meta = None
                        if si_k in shard_keys:
                            expected_shard_keys.add(si_k)
                            si_sl = fh.get_slice(si_k)
                            si_meta = (str(si_sl.get_dtype()), tuple(int(dim) for dim in si_sl.get_shape()))
                        validate_moe_bank_entry(
                            f"{p}.{tag}",
                            conf,
                            stream_dtype=str(st_sl.get_dtype()),
                            stream_shape=tuple(int(dim) for dim in st_sl.get_shape()),
                            s_row=sr,
                            sign_in_meta=si_meta,
                            interop=interop,
                            expected_num_experts=e_exp,
                            expected_out_features=n_out,
                            expected_in_features=k_in,
                        )
                extra_shard_keys = sorted(shard_keys - expected_shard_keys)
                if extra_shard_keys:
                    raise ValueError(
                        f"MoE shard {sp.name} contains unexpected keys: {extra_shard_keys[:8]} (total {len(extra_shard_keys)})"
                    )
