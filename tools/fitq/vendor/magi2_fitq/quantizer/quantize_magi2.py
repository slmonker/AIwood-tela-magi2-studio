# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Streaming layer-by-layer MAGI-2 & MAGI-2-preview FITQ 2.0 quantizer (RTN + Sequential Flow-Matching GPTAQ)."""

from __future__ import annotations

from collections import defaultdict
import copy
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import queue
import re
import shutil
import stat
import struct
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence
import uuid

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from ..config import Magi2Config, config_from_dict, load_config_from_dir
from ..fitq_interop import FitqInterop, get_fitq_interop
from ..kernels.triton_grouped_int8 import route_head_tokens
from ..loader.format import (
    CORE_SHARD_NAME,
    FORMAT_VERSION,
    MANIFEST_NAME,
    _atomic_save_safetensors_exclusive,
    _create_exclusive_temp_file,
    _encode_json_u8,
    _fsync_dir,
    _fsync_fd_strict,
    _merge_safetensors_streaming,
    acquire_checkpoint_lock,
    merge_sharded_to_single_safetensors,
    moe_shard_name,
    read_fd_bytes,
    release_checkpoint_lock,
    sha256_fd,
    sha256_file,
    verify_manifest,
    write_manifest,
    write_moe_layer_shard,
)
from ..loader.key_mapper import (
    canonicalize_core_layer_state_dict,
    canonicalize_core_shapes,
    extract_canonical_head_experts_from_weight_map,
    is_protected_non_quant_key,
    is_routed_expert_key,
    parse_layer_key,
)
from ..loader.model_loader import _attach_fitq2_linear, validate_checkpoint_structure
from ..model.attention import validate_local_attn_spec
from ..model.dit import Magi2PreAdapter, Magi2Transformer, Magi2TransformerLayer, build_local_attn_spec_for_config
from ..model.mhc import VIDEO, FlagshipHyperConnection, ForwardContext, preview_mhc_post, swiglu7, swiglu7_pair
from .calib_flow import Block0CalibrationSample, DEFAULT_CALIB_SIGMAS, build_flow_matching_block0_samples
from .gptaq_driver import (
    _infer_layer_dtype,
    _move_layer_core_to_device,
    _prewarm_fitq_cuda_runtime,
    _syrk_f64_cpu,
    capture_layer_inputs,
    compute_linear_hessian_only,
    compute_linear_stats_from_pairs,
    eval_fitq2_moe_heads_multi_gpu,
    extract_moe_inputs_for_samples,
    quantize_moe_layer_sequential_gptaq,
)
from .head_ldlq import (
    quantize_head_expert_bank,
    resolve_encoder_device,
    resolve_encoder_devices,
    select_rot_in,
    shrink_single_expert_hessian,
)
from .sensitivity_bpw import (
    load_code_map_json,
    moe_bank_code_key,
    probe_core_linear_sensitivity,
    probe_moe_bank_sensitivity,
)

PresetName = Literal["quality", "balanced", "compact", "ultra"]


@dataclass(frozen=True)
class Magi2QuantPreset:
    name: PresetName
    protect_edge_dense: bool
    core_code: str          # Dense 1/38, Attention, Latent split/merge, Shared experts
    attn_code: str          # Attention QKV / proj
    expert_code: str        # Routed MoE experts (zero-centre FITQ 2.0 code!)
    core_beam: int
    expert_beam: int


QUANT_PRESETS: dict[PresetName, Magi2QuantPreset] = {
    "quality": Magi2QuantPreset("quality", True, "fq6", "fq6", "fq3p5", 256, 64),
    "balanced": Magi2QuantPreset("balanced", True, "fq5", "fq5", "fq3", 256, 32),
    "compact": Magi2QuantPreset("compact", True, "fq5", "fq4", "fq2p5", 128, 32),
    "ultra": Magi2QuantPreset("ultra", False, "fq4", "fq4", "fq2", 128, 32),
}


def select_core_linear_code(
    canon_key: str,
    shape: tuple[int, ...],
    config: Magi2Config,
    preset: Magi2QuantPreset,
    *,
    code_map: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Return FITQ 2.0 code for a 2D core linear, or None to preserve exact BF16/FP32."""
    if is_protected_non_quant_key(canon_key):
        return None
    if not canon_key.endswith(".weight") or len(shape) != 2:
        return None
    n, k = int(shape[0]), int(shape[1])
    if n < 16 or k < 32 or (n % 16) != 0 or (k % 16) != 0 or k > 65536:
        return None

    layer_idx, local = parse_layer_key(canon_key)
    if layer_idx is None:
        return None
    if preset.protect_edge_dense and layer_idx in (0, config.num_layers - 1):
        return None
    if layer_idx in config.mm_layers or local.startswith("mlp.modality_"):
        return None
    if code_map is not None and canon_key in code_map:
        return str(code_map[canon_key])
    if local.startswith("attention."):
        return preset.attn_code
    return preset.core_code


_SAFETENSOR_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}
_SAFETENSOR_DTYPE_TO_TORCH_FLOAT = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
}


def estimate_quantized_plan(
    config: Magi2Config,
    preset_name: PresetName = "balanced",
    *,
    expert_code_override: Optional[str] = None,
    calib_tokens: int = 8192,
    max_sample_tokens: Optional[int] = None,
    rot_in_max: int = 1024,
    num_workers: int = 1,
    source_dtypes: Optional[Mapping[str, str]] = None,
    interop: Optional[FitqInterop] = None,
) -> dict[str, Any]:
    """Zero-weight-load size, VRAM scratch, and host-RAM plan for Preview (114B), Refiner (30L), or Flagship (482B)."""
    interop = interop or get_fitq_interop()
    base_preset = QUANT_PRESETS[preset_name]
    preset = (
        Magi2QuantPreset(
            base_preset.name,
            base_preset.protect_edge_dense,
            base_preset.core_code,
            base_preset.attn_code,
            expert_code_override,
            base_preset.core_beam,
            base_preset.expert_beam,
        )
        if expert_code_override
        else base_preset
    )
    exp_spec = interop.spec._spec(preset.expert_code)

    moe_layers = len(config.moe.moe_layers) if config.moe.enabled else 0
    heads = config.moe.num_heads if config.moe.enabled else 0
    experts = config.moe.num_experts if config.moe.enabled else 0
    d_head = config.moe_d_head
    d_exp = config.moe.expert_intermediate_size if config.moe.enabled else 0

    rot13_exp = select_rot_in(d_head, rot_in_max) if moe_layers else 1
    rot2_exp = select_rot_in(d_exp, rot_in_max) if moe_layers else 1
    per_head_w13_bytes = (
        experts * ((2 * d_exp) // 16) * (d_head // 16) * 4 * exp_spec.W
        + experts * (2 * d_exp) * 4
        + (4 * ((d_head + 31) // 32) if rot13_exp > 1 else 0)
    ) if moe_layers else 0
    per_head_w2_bytes = (
        experts * (d_head // 16) * (d_exp // 16) * 4 * exp_spec.W
        + experts * d_head * 4
        + (4 * ((d_exp + 31) // 32) if rot2_exp > 1 else 0)
    ) if moe_layers else 0
    per_layer_moe_bytes = heads * (per_head_w13_bytes + per_head_w2_bytes)
    total_moe_bytes = moe_layers * per_layer_moe_bytes

    # Exact core sizing derived directly from meta-model tensor shapes + `select_core_linear_code`
    # (captures non-divisible-by-16 preserved weights such as Refiner `down_proj` [4096, 10920]
    # and respects actual source tensor dtypes when `source_dtypes` is supplied).
    with torch.device("meta"):
        meta_model = Magi2Transformer(config, allocate_dense_experts=False, dtype=torch.bfloat16)
    core_bytes = 0
    packed_layer_bytes: dict[int, int] = defaultdict(int)
    dense_layer_bytes: dict[int, int] = defaultdict(int)
    max_quant_core_k = 0
    for k_name, t_meta in meta_model.state_dict().items():
        shp = tuple(int(dim) for dim in t_meta.shape)
        dense_elem_b = (
            _SAFETENSOR_DTYPE_BYTES.get(source_dtypes[k_name], int(t_meta.element_size()))
            if source_dtypes is not None and k_name in source_dtypes
            else int(t_meta.element_size())
        )
        t_dense_bytes = int(t_meta.numel()) * dense_elem_b
        sel = select_core_linear_code(k_name, shp, config, preset)
        if sel is not None:
            sp_c = interop.spec._spec(sel)
            n_out, k_in = shp
            rot_in = select_rot_in(k_in, rot_in_max)
            t_bytes = (
                (n_out // 16) * (k_in // 16) * 4 * sp_c.W
                + n_out * 4
                + (4 * ((k_in + 31) // 32) if rot_in > 1 else 0)
                + 160  # compact JSON `.comfy_quant` + safetensors header entry
            )
            max_quant_core_k = max(max_quant_core_k, k_in)
        else:
            t_bytes = t_dense_bytes
        core_bytes += t_bytes
        l_idx, _ = parse_layer_key(k_name)
        if l_idx is not None:
            packed_layer_bytes[l_idx] += t_bytes
            dense_layer_bytes[l_idx] += t_dense_bytes
    max_packed_layer_bytes = max(packed_layer_bytes.values(), default=0)
    max_dense_layer_bytes = max(dense_layer_bytes.values(), default=0)

    total_bytes = core_bytes + total_moe_bytes
    per_head_dequant_w13_mb = (experts * (2 * d_exp) * d_head) / (1024 ** 2) if moe_layers else 0.0
    per_head_dequant_w2_mb = (experts * d_head * d_exp) / (1024 ** 2) if moe_layers else 0.0
    packed_2heads_mb = 2.0 * (per_head_w13_bytes + per_head_w2_bytes) / (1024 ** 2) if moe_layers else 0.0
    act_chunk_mb = 256.0 if moe_layers else 0.0
    peak_vram_double_buf_mb = (
        2.0 * per_head_dequant_w13_mb + per_head_dequant_w2_mb + packed_2heads_mb + act_chunk_mb
    ) if moe_layers else 0.0

    # Offline quantizer host RAM & sequence-dependent per-sample device estimates.
    # Model actual routed-expert source dtypes (BF16/FP16/FP32/FP64) AND Preview split-layout
    # concatenation/transpose temporaries matching `extract_canonical_head_experts_from_weight_map`.
    one_head_extract_bytes = 0
    if moe_layers:
        edi = experts * d_head * d_exp
        if source_dtypes is not None:
            for l_idx in config.moe.moe_layers:
                pref = f"block.layers.{l_idx}.mlp.moe_mlp."
                if (pref + "W_gate_up") in source_dtypes:
                    b_w13 = _SAFETENSOR_DTYPE_BYTES.get(source_dtypes[pref + "W_gate_up"], 2)
                    b_w2 = _SAFETENSOR_DTYPE_BYTES.get(source_dtypes.get(pref + "W_down", "BF16"), 2)
                    head_peak = (2 * b_w13 + b_w2) * edi
                elif (pref + "W_gate") in source_dtypes or (pref + "W_up") in source_dtypes:
                    dt_wg_name = source_dtypes.get(pref + "W_gate", "BF16")
                    dt_wu_name = source_dtypes.get(pref + "W_up", "BF16")
                    dt_wd_name = source_dtypes.get(pref + "W_down", "BF16")
                    b_wg = _SAFETENSOR_DTYPE_BYTES.get(dt_wg_name, 2)
                    b_wu = _SAFETENSOR_DTYPE_BYTES.get(dt_wu_name, 2)
                    b_wd = _SAFETENSOR_DTYPE_BYTES.get(dt_wd_name, 2)
                    dt_wg = _SAFETENSOR_DTYPE_TO_TORCH_FLOAT.get(dt_wg_name, torch.bfloat16)
                    dt_wu = _SAFETENSOR_DTYPE_TO_TORCH_FLOAT.get(dt_wu_name, torch.bfloat16)
                    # Exact PyTorch `torch.cat` promotion (e.g., BF16 + FP16 promotes to FP32 = 4 bytes!)
                    b_w13 = int(torch.promote_types(dt_wg, dt_wu).itemsize)
                    # Peak while building `w13` (`wg + wu + w13`) vs building `w2` (`w13 + wd + w2`)
                    head_peak = max(b_wg + b_wu + 2 * b_w13, 2 * b_w13 + 2 * b_wd) * edi
                else:
                    head_peak = (4 if config.variant == "preview" else 3) * edi * 2
                one_head_extract_bytes = max(one_head_extract_bytes, head_peak)
        else:
            # Plan-only BF16 assumption: Preview uses split W_gate/W_up/W_down (4*E*D*I*2 peak),
            # Flagship uses fused W_gate_up/W_down (3*E*D*I*2 peak).
            one_head_extract_bytes = (4 if config.variant == "preview" else 3) * edi * 2

    core_hessian_peak_bytes = 5 * (max_quant_core_k * max_quant_core_k) * 8 if max_quant_core_k > 0 else 0
    w13_hessian_1exp_bytes = 5 * (d_head * d_head) * 8 if moe_layers else 0
    w2_hessian_1exp_bytes = 5 * (d_exp * d_exp) * 8 if moe_layers else 0

    c_toks = max(0, int(calib_tokens))
    s_toks = max(0, int(max_sample_tokens)) if max_sample_tokens is not None else min(c_toks, 8192)
    # Aggregate calibration host retention across teacher capture + student trajectories + cached state:
    calib_host_bytes = (
        4 * c_toks * config.adapter_width * 2
        + 4 * c_toks * config.hidden_size * 2
        + (4 * c_toks * config.moe_input_width * 2 if moe_layers else 0)
        + (c_toks * config.moe.top_k * 4 if moe_layers else 0)
    )
    n_workers = max(1, min(int(num_workers), max(1, heads))) if moe_layers else 1
    w2_fast_bank_bytes = (experts * d_exp * d_exp * 4) if (moe_layers and (experts * d_exp * d_exp * 4) <= (6 << 30)) else 0
    # Working-layer RAM includes unquantized source layer + packed output layer + peak concurrent head extraction + 1 packed MoE shard.
    rtn_ram_bytes = max_dense_layer_bytes + max_packed_layer_bytes + n_workers * one_head_extract_bytes + per_layer_moe_bytes + (64 << 20)
    gptaq_rtn_w2_ram_bytes = (
        rtn_ram_bytes
        + max_dense_layer_bytes  # live BF16 teacher `layer_mod` alongside canonical CPU source dict
        + calib_host_bytes
        + n_workers * max(core_hessian_peak_bytes, w13_hessian_1exp_bytes)
        + (128 << 20)
    )
    gptaq_full_ram_bytes = (
        rtn_ram_bytes
        + max_dense_layer_bytes
        + calib_host_bytes
        + max(core_hessian_peak_bytes, n_workers * max(w13_hessian_1exp_bytes, w2_hessian_1exp_bytes, w2_fast_bank_bytes))
        + (256 << 20)
    )
    # Sequence-dependent compute-device scratch for one calibration sample of length `s_toks`
    # (includes chunked 4096-row Dense MLP FP32 SwiGLU7 temporaries):
    qkv_width = (config.num_heads_q + 2 * config.num_heads_kv) * config.head_dim
    sample_act_dev_bytes = (
        2 * s_toks * config.adapter_width * 2  # input + post-attention hidden in BF16
        + s_toks * qkv_width * 2               # attention QKV
        + min(s_toks, 4096) * int(config.intermediate_size) * 24  # chunked dense SwiGLU7 FP32 scratch
        + (s_toks * config.moe_input_width * 2 if moe_layers else 0)
    )
    per_sample_device_bytes = (
        max_dense_layer_bytes
        + sample_act_dev_bytes
        + (int(per_head_dequant_w13_mb * (1024 ** 2)) if moe_layers else 0)
        + (128 << 20)  # chunked teacher/replay + routing scratch
    )

    return {
        "variant": config.variant,
        "preset": preset.name,
        "calib_tokens": c_toks,
        "max_sample_tokens": s_toks,
        "rot_in_max": int(rot_in_max),
        "source_dtype_aware": source_dtypes is not None,
        "core_code": preset.core_code,
        "attn_code": preset.attn_code,
        "expert_code": preset.expert_code,
        "expert_zero_centre": interop.is_zero_centre_v2_code(preset.expert_code),
        "core_gb": round(core_bytes / (1024 ** 3), 2),
        "moe_layer_gb": round(per_layer_moe_bytes / (1024 ** 3), 2),
        "total_moe_gb": round(total_moe_bytes / (1024 ** 3), 2),
        "total_gb": round(total_bytes / (1024 ** 3), 2),
        "head_dequant_w13_mb": round(per_head_dequant_w13_mb, 1),
        "head_dequant_w2_mb": round(per_head_dequant_w2_mb, 1),
        "peak_vram_double_buf_mb": round(peak_vram_double_buf_mb, 1),
        "nvme_2slot_ram_gb_est": round((core_bytes + 2 * per_layer_moe_bytes) / (1024 ** 3), 2),
        "quant_per_sample_device_mb_est": round(per_sample_device_bytes / (1024 ** 2), 1),
        "quant_rtn_ram_gb_est": round(rtn_ram_bytes / (1024 ** 3), 2),
        "quant_gptaq_rtn_w2_ram_gb_est": round(gptaq_rtn_w2_ram_bytes / (1024 ** 3), 2),
        "quant_gptaq_full_ram_gb_est": round(gptaq_full_ram_bytes / (1024 ** 3), 2),
    }


def _safe_resolve_under_root(root: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `root` (rejects absolute paths, `..`, and escaping symlinks)."""
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError(f"Invalid shard path in index: {rel_path!r}")
    p = Path(rel_path)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe shard path in index (escapes source dir): {rel_path!r}")
    root_res = root.resolve()
    full_res = (root_res / p).resolve()
    try:
        full_res.relative_to(root_res)
    except ValueError as exc:
        raise ValueError(f"Indexed shard {rel_path!r} resolves outside source directory {root_res}") from exc
    return full_res


def _read_hf_weight_map(source_dir: Path) -> dict[str, Path]:
    idx_path = source_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        return {k: _safe_resolve_under_root(source_dir, v) for k, v in wmap.items()}
    single = source_dir / "model.safetensors"
    if single.is_file():
        single_res = _safe_resolve_under_root(source_dir, "model.safetensors")
        with safe_open(str(single_res), framework="pt", device="cpu") as fh:
            return {k: single_res for k in fh.keys()}
    raise FileNotFoundError(f"No model.safetensors.index.json or model.safetensors in {source_dir}")


_FLOAT_SAFETENSOR_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})


def _verify_exclusively_owned_checkpoint_dir(target_dir: Path) -> set[str]:
    """Verify `target_dir` passes canonical manifest validation and contains ZERO unmanaged files/subdirs/symlinks.

    Returns the exact canonical set of regular filenames owned by the checkpoint.
    """
    man_path = target_dir / MANIFEST_NAME
    if not man_path.is_file() or man_path.is_symlink():
        raise ValueError(f"Refusing to overwrite non-MAGI2-FITQ directory {target_dir} (missing {MANIFEST_NAME}).")
    try:
        rep = verify_manifest(target_dir, verify_hashes=False)
    except Exception as exc:
        raise ValueError(
            f"Refusing to overwrite directory with invalid {MANIFEST_NAME} ({exc}): {target_dir}"
        ) from exc
    if not rep["ok"]:
        raise ValueError(
            f"Refusing to overwrite directory whose manifest failed canonical verification: {rep['errors']}"
        )

    owned_files: set[str] = {MANIFEST_NAME, "config.json", CORE_SHARD_NAME}
    for l_idx in rep["verified_moe_paths"]:
        owned_files.add(moe_shard_name(int(l_idx)))

    unmanaged: list[str] = []
    for child in target_dir.iterdir():
        if child.is_symlink() or child.is_dir() or child.name not in owned_files:
            unmanaged.append(child.name)
    if unmanaged:
        raise ValueError(
            f"Refusing to overwrite {target_dir}: contains unmanaged files or subdirectories {sorted(unmanaged)[:8]} "
            f"(total {len(unmanaged)}). Move or remove unrelated files first."
        )
    return owned_files


_SUPPORTS_SAFE_DIRFD_CLEANUP: bool = (
    hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "pread")
    and os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.mkdir in os.supports_dir_fd
    and os.rename in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
    and os.rmdir in os.supports_dir_fd
    and os.link in os.supports_dir_fd
)


def _supports_safe_dirfd_cleanup() -> bool:
    return _SUPPORTS_SAFE_DIRFD_CLEANUP


@dataclass
class _VerifiedFileRecord:
    fd: int
    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int
    sha256_small: Optional[str]


class _VerifiedCheckpointSnapshot:
    """Pre-displacement pinned inode snapshot of an exclusively owned MAGI2-FITQ directory.

    Holding open read-only file descriptors across `os.rename(dst, backup)` guarantees that
    `(st_dev, st_ino)` cannot be recycled by the OS kernel before quarantine verification.
    """

    def __init__(
        self,
        dir_fd: int,
        dir_id: tuple[int, int],
        file_records: dict[str, _VerifiedFileRecord],
    ) -> None:
        self.dir_fd = dir_fd
        self.dir_id = dir_id
        self.file_records = file_records
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for rec in self.file_records.values():
            try:
                os.close(rec.fd)
            except OSError:
                pass
        self.file_records.clear()
        try:
            os.close(self.dir_fd)
        except OSError:
            pass


def _snapshot_verified_owned_checkpoint(target_dir: Path) -> Optional[_VerifiedCheckpointSnapshot]:
    """Pin `dir_fd` and ALL canonical regular file descriptors FIRST, THEN cryptographically verify ownership.

    Because every ownership check (manifest parsing, `config.json` metadata check, exact file inventory,
    and SHA-256 shard digest validation) operates strictly on the pinned descriptors, no concurrent
    directory or file substitution can fool snapshot creation into adopting unrelated user files.
    """
    if not _supports_safe_dirfd_cleanup():
        _verify_exclusively_owned_checkpoint_dir(target_dir)
        return None

    dir_fd = os.open(str(target_dir), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    records: dict[str, _VerifiedFileRecord] = {}
    try:
        dir_st = os.fstat(dir_fd)
        if not stat.S_ISDIR(dir_st.st_mode):
            raise ValueError(f"Destination is not a directory: {target_dir}")

        # 1. Open and parse manifest STRICTLY relative to pinned `dir_fd` first.
        try:
            man_fd = os.open(MANIFEST_NAME, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
        except OSError as exc:
            raise ValueError(
                f"Refusing to overwrite non-MAGI2-FITQ directory {target_dir} (cannot open {MANIFEST_NAME}: {exc})"
            ) from exc
        try:
            man_st = os.fstat(man_fd)
            if not stat.S_ISREG(man_st.st_mode):
                raise ValueError(f"Non-regular {MANIFEST_NAME} in {target_dir}")
            man_bytes = read_fd_bytes(man_fd)
            doc = json.loads(man_bytes.decode("utf-8"))
            if not isinstance(doc, dict) or doc.get("format") != FORMAT_VERSION:
                raise ValueError(f"Invalid manifest format in {target_dir}")
            cfg = config_from_dict(doc["model_config"])
            records[MANIFEST_NAME] = _VerifiedFileRecord(
                fd=man_fd,
                dev=int(man_st.st_dev),
                ino=int(man_st.st_ino),
                size=int(man_st.st_size),
                mtime_ns=int(man_st.st_mtime_ns),
                ctime_ns=int(man_st.st_ctime_ns),
                sha256_small=hashlib.sha256(man_bytes).hexdigest(),
            )
        except BaseException:
            if MANIFEST_NAME not in records:
                os.close(man_fd)
            raise

        # 2. Enforce exact inventory: ZERO unmanaged entries AND ZERO missing canonical files!
        expected_moe = sorted(cfg.moe.moe_layers) if cfg.moe.enabled else []
        expected_files: set[str] = {MANIFEST_NAME, "config.json", CORE_SHARD_NAME} | {
            moe_shard_name(l_idx) for l_idx in expected_moe
        }
        entries = set(os.listdir(dir_fd))
        extra = sorted(entries - expected_files)
        missing = sorted(expected_files - entries)
        if extra or missing:
            raise ValueError(
                f"Refusing to overwrite {target_dir}: inventory mismatch "
                f"(unmanaged={extra[:8]}, missing={missing[:8]})"
            )

        # 3. Pin every remaining canonical file strictly via `dir_fd` (`O_NOFOLLOW` + `S_ISREG`).
        for fname in sorted(expected_files):
            if fname in records:
                continue
            ffd = os.open(fname, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
            try:
                fst = os.fstat(ffd)
                if not stat.S_ISREG(fst.st_mode):
                    raise ValueError(f"Non-regular file {fname!r} inside {target_dir}")
                small_hash: Optional[str] = None
                if fname == "config.json":
                    cfg_bytes = read_fd_bytes(ffd)
                    cfg_doc = json.loads(cfg_bytes.decode("utf-8"))
                    qcfg = cfg_doc.get("quantization_config") if isinstance(cfg_doc, dict) else None
                    if (
                        not isinstance(qcfg, dict)
                        or qcfg.get("quant_method") != "fitq2_mhl_moe"
                        or qcfg.get("manifest") != MANIFEST_NAME
                        or config_from_dict(cfg_doc).to_dict() != cfg.to_dict()
                    ):
                        raise ValueError(
                            f"Refusing to overwrite {target_dir}: config.json is not a matching MAGI2-FITQ companion config"
                        )
                    small_hash = hashlib.sha256(cfg_bytes).hexdigest()
                records[fname] = _VerifiedFileRecord(
                    fd=ffd,
                    dev=int(fst.st_dev),
                    ino=int(fst.st_ino),
                    size=int(fst.st_size),
                    mtime_ns=int(fst.st_mtime_ns),
                    ctime_ns=int(fst.st_ctime_ns),
                    sha256_small=small_hash,
                )
            except BaseException:
                os.close(ffd)
                raise

        # 4. Cryptographically verify manifest sizes AND SHA-256 digests directly on those pinned descriptors!
        rep = verify_manifest(
            target_dir,
            verify_hashes=True,
            manifest_doc=doc,
            pinned_core_fd=records[CORE_SHARD_NAME].fd,
            pinned_moe_fds={l_idx: records[moe_shard_name(l_idx)].fd for l_idx in expected_moe},
        )
        if not rep["ok"]:
            raise ValueError(
                f"Refusing to overwrite {target_dir}: pinned checkpoint failed SHA-256 manifest verification: {rep['errors']}"
            )
        return _VerifiedCheckpointSnapshot(dir_fd, (int(dir_st.st_dev), int(dir_st.st_ino)), records)
    except BaseException:
        for rec in records.values():
            try:
                os.close(rec.fd)
            except OSError:
                pass
        os.close(dir_fd)
        raise


def _restore_quarantined_file(q_fd: int, qname: str, b_fd: int, fname: str) -> None:
    """Non-destructively return a quarantined entry back to `backup` without overwriting any newer entry."""
    try:
        os.link(qname, fname, src_dir_fd=q_fd, dst_dir_fd=b_fd)
        os.unlink(qname, dir_fd=q_fd)
        return
    except FileExistsError:
        alt = f"{fname}.preserved-{uuid.uuid4().hex[:8]}"
        os.link(qname, alt, src_dir_fd=q_fd, dst_dir_fd=b_fd)
        os.unlink(qname, dir_fd=q_fd)


def _remove_verified_owned_backup(
    backup: Path,
    snapshot: Optional[_VerifiedCheckpointSnapshot],
) -> bool:
    """Descriptor-relative, two-phase quarantine-verified backup cleanup (never `shutil.rmtree`).

    Guarantees:
      1. If safe `dir_fd`/`O_NOFOLLOW`/`O_DIRECTORY` primitives or a pre-displacement `snapshot` are unavailable,
         preserves `backup` intact on disk.
      2. Rejects backup-root symlink or directory substitution by verifying `parent_fd` `lstat` + `fstat` against
         `snapshot.dir_id`.
      3. Creates the `0o700` quarantine directory strictly via `os.mkdir(..., dir_fd=parent_fd)`.
      4. Moves and verifies ALL canonical entries via `sameopenfile` + `(dev, ino, size, mtime_ns)` + JSON SHA-256
         BEFORE unlinking ANY file. Any failure or `OSError` prior to Phase 2 restores ALL moved entries back into
         `backup` non-destructively (and explicitly warns with the quarantine path if any file remains quarantined).
    """
    if snapshot is None or not _supports_safe_dirfd_cleanup():
        logging.warning(
            "Preserving displaced backup directory %s intact because descriptor-safe verification is unavailable",
            backup,
        )
        return False

    parent_fd: Optional[int] = None
    b_fd: Optional[int] = None
    q_fd: Optional[int] = None
    qdir_name: Optional[str] = None
    quarantined: list[tuple[str, str]] = []
    phase2_started = False

    def _restore_all_quarantined() -> None:
        nonlocal quarantined
        if q_fd is None or b_fd is None or not quarantined:
            return
        to_restore = list(quarantined)
        quarantined = []
        for orig_name, q_name in reversed(to_restore):
            try:
                _restore_quarantined_file(q_fd, q_name, b_fd, orig_name)
            except OSError as rest_exc:
                logging.warning(
                    "Failed to restore %s from quarantine %s (%s); file remains preserved at %s",
                    orig_name,
                    backup.parent / (qdir_name or ""),
                    rest_exc,
                    backup.parent / (qdir_name or "") / q_name,
                )

    try:
        parent_fd = os.open(str(backup.parent), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            bst = os.stat(backup.name, dir_fd=parent_fd, follow_symlinks=False)
        except OSError as exc:
            logging.warning("Preserving displaced backup %s: stat failed (%s)", backup, exc)
            return False
        if not stat.S_ISDIR(bst.st_mode) or (int(bst.st_dev), int(bst.st_ino)) != snapshot.dir_id:
            logging.warning(
                "Preserving displaced backup %s intact: backup root was substituted or replaced by symlink",
                backup,
            )
            return False

        b_fd = os.open(backup.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        b_fst = os.fstat(b_fd)
        if (int(b_fst.st_dev), int(b_fst.st_ino)) != snapshot.dir_id:
            logging.warning("Preserving displaced backup %s intact: root directory inode mismatch", backup)
            return False

        entries = set(os.listdir(b_fd))
        unexpected = sorted(entries - set(snapshot.file_records.keys()))
        if unexpected:
            logging.warning(
                "Preserving displaced backup directory %s intact because unexpected entries appeared: %s",
                backup,
                unexpected[:8],
            )
            return False

        # Create private 0o700 quarantine directory strictly via `dir_fd=parent_fd` (no pathname lookup).
        for _ in range(16):
            cand_q = f".{backup.name}.quarantine-{uuid.uuid4().hex}"
            try:
                os.mkdir(cand_q, 0o700, dir_fd=parent_fd)
                qdir_name = cand_q
                break
            except FileExistsError:
                continue
        if qdir_name is None:
            logging.warning("Preserving displaced backup %s intact: failed to allocate quarantine dir", backup)
            return False
        q_fd = os.open(qdir_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)

        # Phase 1: Quarantine and verify EVERY canonical entry BEFORE unlinking ANY file.
        for fname in sorted(entries):
            rec = snapshot.file_records[fname]
            try:
                cur_st = os.stat(fname, dir_fd=b_fd, follow_symlinks=False)
            except OSError as exc:
                _restore_all_quarantined()
                logging.warning(
                    "Preserving displaced backup %s: pre-quarantine stat failed for %s (%s)", backup, fname, exc
                )
                return False
            if (
                not stat.S_ISREG(cur_st.st_mode)
                or (int(cur_st.st_dev), int(cur_st.st_ino)) != (rec.dev, rec.ino)
                or int(cur_st.st_size) != rec.size
                or int(cur_st.st_mtime_ns) != rec.mtime_ns
                or int(cur_st.st_ctime_ns) != rec.ctime_ns
            ):
                _restore_all_quarantined()
                logging.warning(
                    "Preserving displaced backup %s intact: canonical entry %s was replaced or modified concurrently",
                    backup,
                    fname,
                )
                return False

            qname = f"q-{uuid.uuid4().hex}-{fname}"
            try:
                os.rename(fname, qname, src_dir_fd=b_fd, dst_dir_fd=q_fd)
            except OSError as exc:
                _restore_all_quarantined()
                logging.warning("Preserving displaced backup %s: quarantine rename failed for %s (%s)", backup, fname, exc)
                return False
            quarantined.append((fname, qname))

            q_file_fd: Optional[int] = None
            verified_owned = False
            try:
                q_file_fd = os.open(qname, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=q_fd)
                qst = os.fstat(q_file_fd)
                if (
                    stat.S_ISREG(qst.st_mode)
                    and os.path.sameopenfile(q_file_fd, rec.fd)
                    and (int(qst.st_dev), int(qst.st_ino)) == (rec.dev, rec.ino)
                    and int(qst.st_size) == rec.size
                    and int(qst.st_mtime_ns) == rec.mtime_ns
                ):
                    if rec.sha256_small is None or sha256_fd(q_file_fd) == rec.sha256_small:
                        verified_owned = True
            except OSError:
                verified_owned = False
            finally:
                if q_file_fd is not None:
                    try:
                        os.close(q_file_fd)
                    except OSError:
                        pass

            if not verified_owned:
                _restore_all_quarantined()
                logging.warning(
                    "Preserving displaced backup %s intact: post-quarantine identity verification failed for %s",
                    backup,
                    fname,
                )
                return False

        # Re-check backup directory is now completely empty and still the exact same inode before unlinking!
        bst_final = os.stat(backup.name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            not stat.S_ISDIR(bst_final.st_mode)
            or (int(bst_final.st_dev), int(bst_final.st_ino)) != snapshot.dir_id
            or len(os.listdir(b_fd)) != 0
        ):
            _restore_all_quarantined()
            logging.warning(
                "Preserving displaced backup %s intact: root directory changed or received new entries before cleanup",
                backup,
            )
            return False

        # Phase 2: All entries verified owned & quarantined; unlink verified quarantined files and rmdir backup.
        phase2_started = True
        for _, qname in quarantined:
            os.unlink(qname, dir_fd=q_fd)
        quarantined = []
        os.rmdir(backup.name, dir_fd=parent_fd)
        return True
    except OSError as exc:
        if not phase2_started:
            _restore_all_quarantined()
        logging.warning(
            "Preserving displaced backup directory %s because cleanup failed (%s)%s",
            backup,
            exc,
            f" (quarantine dir: {backup.parent / qdir_name})" if qdir_name else "",
        )
        return False
    except BaseException:
        if not phase2_started:
            _restore_all_quarantined()
        raise
    finally:
        if q_fd is not None:
            try:
                os.close(q_fd)
            except OSError:
                pass
        if qdir_name is not None and parent_fd is not None:
            try:
                os.rmdir(qdir_name, dir_fd=parent_fd)
            except OSError as qrm_exc:
                logging.warning(
                    "Quarantine directory %s remains non-empty after recovery (%s); inspect before removing",
                    backup.parent / qdir_name,
                    qrm_exc,
                )
        if b_fd is not None:
            try:
                os.close(b_fd)
            except OSError:
                pass
        if parent_fd is not None:
            try:
                os.close(parent_fd)
            except OSError:
                pass


def _validate_output_destination(src: Path, dst: Path, *, overwrite: bool) -> None:
    """Prevent destructive publication over source checkpoints, unmanaged files, or unauthorized destinations."""
    src_res = src.resolve()
    dst_res = dst.resolve()
    if dst_res == src_res:
        raise ValueError(f"Output directory must differ from source directory: {dst_res}")
    try:
        src_res.relative_to(dst_res)
        raise ValueError(
            f"Refusing to publish into ancestor directory {dst_res} containing source checkpoint {src_res}"
        )
    except ValueError as exc:
        if "Refusing to publish" in str(exc):
            raise
    try:
        dst_res.relative_to(src_res)
        raise ValueError(
            f"Refusing to publish inside source checkpoint directory {src_res}: {dst_res}"
        )
    except ValueError as exc:
        if "Refusing to publish" in str(exc):
            raise

    if dst.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink destination: {dst}")
    if dst.exists():
        if not dst.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {dst}")
        has_entries = any(dst.iterdir())
        if has_entries:
            if not overwrite:
                raise FileExistsError(
                    f"Output directory {dst} already exists and is non-empty; "
                    "pass overwrite=True / --overwrite to replace an existing exclusively-owned MAGI2-FITQ checkpoint."
                )
            _verify_exclusively_owned_checkpoint_dir(dst)


def _canonical_target_path(p: Path) -> Path:
    """Resolve parent directory canonically while preserving final filename (does not follow target leaf symlink)."""
    return p.parent.resolve() / p.name


def _validate_auxiliary_output_path(
    src: Path,
    aux_path: Path,
    *,
    overwrite: bool,
    label: str = "auxiliary output",
    forbidden_dirs: Sequence[Optional[Path]] = (),
    forbidden_files: Sequence[Optional[Path]] = (),
) -> None:
    """Prevent auxiliary output files from overwriting source, destination, resume dirs, lockfiles, symlinks, or colliding outputs."""
    if aux_path.is_symlink():
        raise ValueError(f"Refusing to write {label} to symlink path: {aux_path}")
    if aux_path.exists() and aux_path.is_dir():
        raise ValueError(f"{label} path is a directory, expected file path: {aux_path}")
    aux_res = _canonical_target_path(aux_path)
    src_res = src.resolve()
    check_dirs: list[tuple[str, Path]] = [("source checkpoint directory", src_res)]
    for fdir in forbidden_dirs:
        if fdir is not None:
            check_dirs.append(("protected directory", fdir.resolve()))
    for dlabel, d_res in check_dirs:
        if aux_res == d_res or d_res in aux_res.parents or aux_res in d_res.parents:
            raise ValueError(f"Refusing to write {label} overlapping {dlabel} {d_res}: {aux_res}")
    reserved_files: set[Path] = {
        src_res.parent / f".{src_res.name}.publish.lock",
        src_res.parent / f".{src_res.name}.resume.lock",
    }
    for _, d_res in check_dirs:
        reserved_files.add(d_res.parent / f".{d_res.name}.publish.lock")
        reserved_files.add(d_res.parent / f".{d_res.name}.resume.lock")
    for ff in forbidden_files:
        if ff is not None:
            reserved_files.add(_canonical_target_path(ff))
    if aux_res in reserved_files:
        raise ValueError(f"Refusing to write {label} over reserved lock/output path: {aux_res}")
    if aux_path.exists() and not overwrite:
        raise FileExistsError(
            f"{label} file {aux_path} already exists; pass overwrite=True / --overwrite to replace it."
        )


def _validate_all_publication_paths(
    *,
    src: Path,
    dst: Optional[Path],
    resume_dir: Optional[Path],
    save_sensitivity_path: Optional[Path],
    extra_output_files: Sequence[Optional[Path]] = (),
    probe_only: bool = False,
) -> None:
    """Comprehensive pre-flight collision validation across source, destination, resume, locks, sensitivity, and extra outputs."""
    src_res = src.resolve()
    dst_res = dst.resolve() if (dst is not None and not probe_only) else None
    rdir_res = resume_dir.resolve() if resume_dir is not None else None

    if dst is not None and not probe_only:
        if dst.is_symlink():
            raise ValueError(f"Refusing to use symlink output directory: {dst}")
        if _paths_overlap(src_res, dst_res):  # type: ignore[arg-type]
            raise ValueError(f"output_dir {dst_res} must not overlap source_dir {src_res}")
    if resume_dir is not None:
        if resume_dir.is_symlink():
            raise ValueError(f"Refusing to use symlink resume_dir: {resume_dir}")
        if resume_dir.exists() and not resume_dir.is_dir():
            raise ValueError(f"resume_dir exists and is not a directory: {resume_dir}")
        if _paths_overlap(rdir_res, src_res):  # type: ignore[arg-type]
            raise ValueError(f"resume_dir {rdir_res} must not overlap source_dir {src_res}")
        if dst_res is not None and _paths_overlap(rdir_res, dst_res):  # type: ignore[arg-type]
            raise ValueError(f"resume_dir {rdir_res} must not overlap output_dir {dst_res}")

    protected_dirs: list[Path] = [src_res]
    if dst_res is not None:
        protected_dirs.append(dst_res)
    if rdir_res is not None:
        protected_dirs.append(rdir_res)

    reserved_locks: set[Path] = set()
    for d in protected_dirs:
        reserved_locks.add(d.parent / f".{d.name}.publish.lock")
        reserved_locks.add(d.parent / f".{d.name}.resume.lock")

    aux_specs: list[tuple[str, Path]] = []
    if save_sensitivity_path is not None:
        aux_specs.append(("save_sensitivity_path", save_sensitivity_path))
    for idx, ef in enumerate(extra_output_files):
        if ef is None:
            continue
        ef_p = Path(ef)
        aux_specs.append((f"extra_output[{idx}]", ef_p))
        ef_res = _canonical_target_path(ef_p)
        reserved_locks.add(ef_res.parent / f".{ef_res.name}.publish.lock")

    seen_aux: dict[Path, str] = {}
    for label, aux_p in aux_specs:
        if aux_p.is_symlink():
            raise ValueError(f"Refusing to write {label} to symlink path: {aux_p}")
        if aux_p.exists() and aux_p.is_dir():
            raise ValueError(f"{label} path is a directory, expected file path: {aux_p}")
        aux_res = _canonical_target_path(aux_p)
        for pdir in protected_dirs:
            if aux_res == pdir or pdir in aux_res.parents or aux_res in pdir.parents:
                raise ValueError(f"Refusing to write {label} overlapping protected directory {pdir}: {aux_res}")
        if aux_res in reserved_locks:
            raise ValueError(f"Refusing to write {label} over reserved lockfile path: {aux_res}")
        if aux_res in seen_aux:
            raise ValueError(f"Output path collision between {seen_aux[aux_res]} and {label}: {aux_res}")
        seen_aux[aux_res] = label


def _acquire_destination_lock(dst: Path) -> tuple[int, Path]:
    """Acquire non-blocking exclusive OS lock on a stable regular lockfile inode (shared with readers)."""
    lock_path = dst.parent / f".{dst.name}.publish.lock"
    fd = acquire_checkpoint_lock(dst, exclusive=True)
    assert fd is not None
    return fd, lock_path


def _release_destination_lock(fd: int, lock_path: Path) -> None:
    """Release exclusive OS lock without unlinking the stable lockfile inode."""
    release_checkpoint_lock(fd)


def _acquire_resume_dir_lock(rdir: Path) -> int:
    """Acquire non-blocking exclusive OS lock on sibling `.{rdir.name}.resume.lock` to serialize resume writers."""
    if rdir.is_symlink():
        raise ValueError(f"Refusing to lock symlink resume_dir: {rdir}")
    rdir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = rdir.parent / f".{rdir.name}.resume.lock"
    if lock_path.is_symlink():
        raise ValueError(f"Refusing to use symlink resume lock path: {lock_path}")
    if sys.platform == "win32":
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Resume lock path is not a regular file: {lock_path}")
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except BaseException as exc:
            os.close(fd)
            if isinstance(exc, OSError):
                raise BlockingIOError(
                    f"Another MAGI2-FITQ process holds the exclusive resume lock for {rdir} ({lock_path})"
                ) from exc
            raise
        return fd

    import fcntl

    nofollow = getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | nofollow, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Resume lock path is not a regular file: {lock_path}")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException as exc:
        os.close(fd)
        if isinstance(exc, OSError):
            raise BlockingIOError(
                f"Another MAGI2-FITQ process holds the exclusive resume lock for {rdir} ({lock_path})"
            ) from exc
        raise
    return fd


def _release_resume_dir_lock(fd: Optional[int]) -> None:
    """Release exclusive resume OS lock without unlinking the stable lockfile inode."""
    release_checkpoint_lock(fd)


def _validate_calib_samples_for_config(
    samples: list[Block0CalibrationSample],
    config: Magi2Config,
) -> None:
    """Strictly validate calibration sample tensor alignment and complete Refiner `LocalAttnSpec` compatibility."""
    for idx, s in enumerate(samples):
        seq_len = int(s.hidden.shape[0])
        if seq_len <= 0 or int(s.rope.shape[0]) != seq_len or int(s.modality.shape[0]) != seq_len:
            raise ValueError(
                f"Calibration sample {idx} mismatched sequence lengths: hidden={tuple(s.hidden.shape)}, "
                f"rope={tuple(s.rope.shape)}, modality={tuple(s.modality.shape)}"
            )
        if s.valid <= 0 or s.valid > seq_len:
            raise ValueError(f"Calibration sample {idx} invalid valid={s.valid} for seq_len={seq_len}")
        if not config.local_attn_layers:
            continue
        if s.local_attn_spec is None:
            raise ValueError(
                f"Calibration sample {idx} is missing required `local_attn_spec` for local-attention "
                f"config (variant={config.variant!r}, mode={config.refiner_attn_mode!r})"
            )
        spec = s.local_attn_spec
        validate_local_attn_spec(spec, s.valid)
        if not bool((s.modality[: spec.num_video_tokens] == VIDEO).all()):
            raise ValueError(
                f"Calibration sample {idx} leading {spec.num_video_tokens} tokens must all have VIDEO modality"
            )
        if spec.mode != config.refiner_attn_mode:
            raise ValueError(
                f"Calibration sample {idx} local_attn_spec.mode={spec.mode!r} != "
                f"config.refiner_attn_mode={config.refiner_attn_mode!r}"
            )
        rw = config.refiner_window
        if spec.mode == "frame_window":
            if spec.frame_receptive_field != int(config.frame_receptive_field):
                raise ValueError(
                    f"Calibration sample {idx} frame_receptive_field={spec.frame_receptive_field} != "
                    f"configured {config.frame_receptive_field}"
                )
        elif spec.mode == "block_grid":
            exp_bs = (rw.block_t_size, rw.block_h_size, rw.block_w_size)
            exp_rad = (rw.block_t_radius, rw.block_h_radius, rw.block_w_radius)
            if spec.block_sizes != exp_bs or spec.block_radii != exp_rad:
                raise ValueError(
                    f"Calibration sample {idx} block_grid params (sizes={spec.block_sizes}, radii={spec.block_radii}) != "
                    f"configured (sizes={exp_bs}, radii={exp_rad})"
                )
        elif spec.mode == "block_scan":
            exp_bs = (rw.block_t_size, rw.block_h_size, rw.block_w_size)
            if spec.block_sizes != exp_bs or spec.win_size != int(rw.win_size):
                raise ValueError(
                    f"Calibration sample {idx} block_scan params (sizes={spec.block_sizes}, win_size={spec.win_size}) != "
                    f"configured (sizes={exp_bs}, win_size={rw.win_size})"
                )


def _preflight_source_schema(wmap: Mapping[str, Path], config: Magi2Config) -> dict[str, str]:
    """Validate source safetensors header shapes & dtypes against `meta` model; return canonical core dtype map."""
    by_shard: dict[Path, list[str]] = defaultdict(list)
    for k, sp in wmap.items():
        if not sp.is_file():
            raise FileNotFoundError(f"Missing indexed source shard: {sp}")
        by_shard[sp].append(k)

    raw_shapes: dict[str, tuple[int, ...]] = {}
    raw_dtypes: dict[str, str] = {}
    for shard_path, keys in by_shard.items():
        with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
            shard_keys = set(fh.keys())
            for k in keys:
                if k not in shard_keys:
                    raise ValueError(f"Indexed key {k!r} not found in shard {shard_path.name}")
                sl = fh.get_slice(k)
                dt = str(sl.get_dtype())
                if dt not in _FLOAT_SAFETENSOR_DTYPES:
                    raise ValueError(
                        f"Source tensor {k!r} has non-floating dtype {dt!r} (expected one of {sorted(_FLOAT_SAFETENSOR_DTYPES)})"
                    )
                raw_shapes[k] = tuple(int(d) for d in sl.get_shape())
                raw_dtypes[k] = dt

    with torch.device("meta"):
        meta_model = Magi2Transformer(config, allocate_dense_experts=False, dtype=torch.bfloat16)
    expected_core = {k: tuple(int(d) for d in v.shape) for k, v in meta_model.state_dict().items()}
    canon_shapes = canonicalize_core_shapes(raw_shapes, config.variant)
    # Derive canonical core dtype map using the exact same per-layer EMA canonicalization rule
    from ..loader.key_mapper import _ema_bias_layers, _resolve_canonical_core_key

    bias_src = (os.environ.get("MAGI2_ROUTER_BIAS_SOURCE") or "ema").strip().lower()
    ema_layers = _ema_bias_layers(raw_dtypes)
    canon_dtypes: dict[str, str] = {}
    for fk, dt_s in raw_dtypes.items():
        if is_routed_expert_key(fk):
            # Retain routed expert source dtypes so RAM planner accurately budgets FP32/FP64 & split temporaries.
            canon_dtypes[fk] = dt_s
            continue
        ck, _ = _resolve_canonical_core_key(fk, bias_src, ema_layers)
        if ck is not None:
            canon_dtypes[ck] = dt_s

    missing_core = sorted(set(expected_core) - set(canon_shapes))
    extra_core = sorted(set(canon_shapes) - set(expected_core))
    if missing_core or extra_core:
        raise ValueError(
            f"Source checkpoint core schema mismatch for variant={config.variant!r}: "
            f"missing={missing_core[:8]} (total {len(missing_core)}), "
            f"unexpected={extra_core[:8]} (total {len(extra_core)})"
        )
    for k, exp_shp in expected_core.items():
        got_shp = canon_shapes[k]
        if got_shp != exp_shp:
            raise ValueError(
                f"Source checkpoint core tensor {k!r} shape mismatch: got {got_shp}, expected {exp_shp}"
            )

    expected_moe_set = set(config.moe.moe_layers) if config.moe.enabled else set()
    unexpected_expert_keys = [
        k for k in raw_shapes
        if is_routed_expert_key(k) and parse_layer_key(k)[0] not in expected_moe_set
    ]
    if unexpected_expert_keys:
        raise ValueError(
            f"Source checkpoint contains routed expert tensors on non-MoE layers: "
            f"{unexpected_expert_keys[:8]} (total {len(unexpected_expert_keys)})"
        )

    if config.moe.enabled:
        he = config.moe.num_heads * config.moe.num_experts
        d_head = config.moe_d_head
        d_exp = config.moe.expert_intermediate_size
        for l_idx in config.moe.moe_layers:
            pref = f"block.layers.{l_idx}.mlp.moe_mlp."
            has_fused = (pref + "W_gate_up") in raw_shapes
            has_split = (pref + "W_gate") in raw_shapes or (pref + "W_up") in raw_shapes
            if has_fused and has_split:
                raise ValueError(
                    f"Source MoE layer {l_idx} mixes fused W_gate_up and split W_gate/W_up expert layouts"
                )
            if has_fused and (pref + "W_down") in raw_shapes:
                if raw_shapes[pref + "W_gate_up"] != (he, 2 * d_exp, d_head):
                    raise ValueError(
                        f"Source MoE layer {l_idx} W_gate_up shape {raw_shapes[pref + 'W_gate_up']} != {(he, 2 * d_exp, d_head)}"
                    )
                if raw_shapes[pref + "W_down"] != (he, d_head, d_exp):
                    raise ValueError(
                        f"Source MoE layer {l_idx} W_down shape {raw_shapes[pref + 'W_down']} != {(he, d_head, d_exp)}"
                    )
            elif (pref + "W_gate") in raw_shapes and (pref + "W_up") in raw_shapes and (pref + "W_down") in raw_shapes:
                if raw_shapes[pref + "W_gate"] != (he, d_head, d_exp):
                    raise ValueError(
                        f"Source MoE layer {l_idx} W_gate shape {raw_shapes[pref + 'W_gate']} != {(he, d_head, d_exp)}"
                    )
                if raw_shapes[pref + "W_up"] != (he, d_head, d_exp):
                    raise ValueError(
                        f"Source MoE layer {l_idx} W_up shape {raw_shapes[pref + 'W_up']} != {(he, d_head, d_exp)}"
                    )
                if raw_shapes[pref + "W_down"] != (he, d_exp, d_head):
                    raise ValueError(
                        f"Source MoE layer {l_idx} W_down shape {raw_shapes[pref + 'W_down']} != {(he, d_exp, d_head)}"
                    )
            else:
                raise ValueError(f"Source checkpoint missing routed expert tensors for MoE layer {l_idx} under {pref!r}")
    return canon_dtypes


def _load_keys_subset(weight_map: dict[str, Path], keys: list[str]) -> dict[str, torch.Tensor]:
    by_shard: dict[Path, list[str]] = defaultdict(list)
    for k in keys:
        by_shard[weight_map[k]].append(k)
    out: dict[str, torch.Tensor] = {}
    for shard_path, shard_keys in by_shard.items():
        with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
            for k in shard_keys:
                out[k] = fh.get_tensor(k)
    return out


class _PreAdapterHolder(torch.nn.Module):
    """Minimal PreAdapter-only wrapper for zero-full-model `blocks.0` Flow-Matching calibration."""

    def __init__(self, config: Magi2Config, pre_adapter_sd: dict[str, torch.Tensor], dtype: torch.dtype) -> None:
        super().__init__()
        self.config = config
        self.compute_dtype = dtype
        self.pre_adapter = Magi2PreAdapter(config)
        sub_sd = {k[len("pre_adapter.") :]: v for k, v in pre_adapter_sd.items() if k.startswith("pre_adapter.")}
        self.pre_adapter.load_state_dict(sub_sd, strict=True)

    def prepare_block0_inputs(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
    ) -> tuple[torch.Tensor, torch.Tensor, ForwardContext]:
        rope = self.pre_adapter.rope(coords)
        hidden = self.pre_adapter(x, text, modality, out_dtype=self.compute_dtype)
        if time_features is not None and time_features.shape[-1] > 0:
            hidden[:, : time_features.shape[-1]] = time_features.to(hidden.dtype)
        ctx = ForwardContext(modality, valid)
        return hidden[ctx.perm], rope, ctx

    def build_local_attn_spec(self, coords: torch.Tensor, modality: torch.Tensor, valid: int):
        return build_local_attn_spec_for_config(self.config, coords, modality, valid)


def _load_calibration_bundle(
    calib_path: Path,
    config: Magi2Config,
    non_layer_sd: dict[str, torch.Tensor],
    *,
    sigmas: tuple[float, ...] = DEFAULT_CALIB_SIGMAS,
    device: torch.device,
) -> list[Block0CalibrationSample]:
    """Load calibration latents (`video_z0`, `audio_z0`, `text_feat`) from `.pt` or `.safetensors`."""
    if calib_path.suffix == ".safetensors":
        raw: dict[str, Any] = {}
        with safe_open(str(calib_path), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                raw[k] = fh.get_tensor(k)
        v_list = [raw[k] for k in sorted(raw) if k.startswith("video_z0")]
        a_list = [raw[k] for k in sorted(raw) if k.startswith("audio_z0")]
        t_list = [raw[k] for k in sorted(raw) if k.startswith("text_feat")]
        fps = None
        audio_latent_fps = None
    else:
        payload = torch.load(str(calib_path), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(f"Calibration file {calib_path} must contain a dict")
        v_list = list(payload["video_z0"])
        a_list = list(payload["audio_z0"])
        t_list = list(payload["text_feat"])
        fps = payload.get("fps")
        audio_latent_fps = payload.get("audio_latent_fps")
        if payload.get("sigmas") is not None:
            sigmas = tuple(float(x) for x in payload["sigmas"])

    holder = _PreAdapterHolder(config, non_layer_sd, dtype=torch.bfloat16)
    return build_flow_matching_block0_samples(
        holder,
        v_list,
        a_list,
        t_list,
        fps=fps,
        audio_latent_fps=audio_latent_fps,
        sigmas=sigmas,
        device=device,
    )


def _load_single_layer_core_strict(
    config: Magi2Config,
    layer_idx: int,
    canon_core: dict[str, torch.Tensor],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> Magi2TransformerLayer:
    """Instantiate one `Magi2TransformerLayer` (WITHOUT dense experts) and strictly load all core weights."""
    layer = Magi2TransformerLayer(config, layer_idx, allocate_dense_experts=False, dtype=dtype)
    prefix = f"block.layers.{layer_idx}."
    layer_sd = layer.state_dict()
    loaded: set[str] = set()
    with torch.no_grad():
        for full_k, tensor in canon_core.items():
            if not full_k.startswith(prefix):
                continue
            local_k = full_k[len(prefix) :]
            if local_k not in layer_sd:
                raise ValueError(f"Unexpected core key {full_k!r} for layer {layer_idx}")
            tgt = layer_sd[local_k]
            if tuple(tensor.shape) != tuple(tgt.shape):
                raise ValueError(
                    f"Layer {layer_idx} core key {local_k!r} shape {tuple(tensor.shape)} != {tuple(tgt.shape)}"
                )
            tgt.copy_(tensor.to(dtype=tgt.dtype))
            loaded.add(local_k)
    missing = sorted(set(layer_sd.keys()) - loaded)
    if missing:
        raise ValueError(
            f"Layer {layer_idx} missing {len(missing)} core weights for GPTAQ calibration: {missing[:8]}"
        )
    return layer.eval()


def _quantize_and_record_core_linear(
    core_out: dict[str, torch.Tensor],
    layer_mod: Optional[Magi2TransformerLayer],
    canon_key: str,
    local_mod: str,
    tensor: torch.Tensor,
    code: str,
    *,
    h_mat: Optional[torch.Tensor],
    c_mat: Optional[torch.Tensor],
    rot_in_max: int,
    beam: int,
    starts: int,
    gptaq_alpha: float,
    enc_dev: Optional[torch.device],
    exec_dev: torch.device,
    interop: FitqInterop,
) -> None:
    prefix = canon_key[: -len(".weight")]
    rot_in = select_rot_in(tensor.shape[1], rot_in_max)
    q = interop.encoder.quantize_matrix(
        tensor,
        code,
        H=h_mat,
        C=c_mat,
        rot_in=rot_in,
        rot_out=1,
        beam=beam,
        starts=starts,
        gptaq_alpha=gptaq_alpha,
        compute_device=enc_dev,
        output_device="cpu",
    )
    sign_in_i32 = None if q.sign_in is None else q.sign_in.view(torch.int32)
    conf = {
        "format": "fitq2",
        "version": "2.0",
        "code": q.code,
        "unit": float(q.unit),
        "rot_in": int(q.rot_in),
        "rot_out": int(q.rot_out),
    }
    core_out[f"{prefix}.weight"] = q.streams
    core_out[f"{prefix}.weight_scale"] = q.s_row.float()
    if sign_in_i32 is not None:
        core_out[f"{prefix}.weight_sign_in"] = sign_in_i32
    core_out[f"{prefix}.comfy_quant"] = _encode_json_u8(conf)
    if layer_mod is not None:
        _attach_fitq2_linear(
            layer_mod,
            local_mod,
            q.streams,
            q.s_row,
            conf,
            sign_in_i32,
            None,
            interop,
            exec_dev,
            prefer_plain_module=True,
        )


def _quantize_and_record_core_linears_parallel(
    core_out: dict[str, torch.Tensor],
    layer_mod: Optional[Magi2TransformerLayer],
    jobs: list[tuple[str, str, torch.Tensor, str, Optional[torch.Tensor], Optional[torch.Tensor]]],
    *,
    rot_in_max: int,
    beam: int,
    starts: int,
    gptaq_alpha: float,
    enc_devices: Sequence[torch.device],
    exec_dev: torch.device,
    interop: FitqInterop,
) -> None:
    """Quantize 2+ independent core linears in parallel across separate CUDA GPUs, then record on main thread."""
    cuda_devs = [d for d in enc_devices if d.type == "cuda"]
    if len(jobs) <= 1 or len(cuda_devs) <= 1:
        enc0 = enc_devices[0] if enc_devices else None
        for ck, local_mod, tensor, code, h_mat, c_mat in jobs:
            _quantize_and_record_core_linear(
                core_out,
                layer_mod,
                ck,
                local_mod,
                tensor,
                code,
                h_mat=h_mat,
                c_mat=c_mat,
                rot_in_max=rot_in_max,
                beam=beam,
                starts=starts,
                gptaq_alpha=gptaq_alpha,
                enc_dev=enc0,
                exec_dev=exec_dev,
                interop=interop,
            )
        return

    active = cuda_devs[: len(jobs)]
    _prewarm_fitq_cuda_runtime(active, interop, beam=beam)
    results: list[Optional[Any]] = [None] * len(jobs)
    errs: list[BaseException] = []
    err_lock = threading.Lock()

    def _run_job(j_idx: int, gdev: torch.device) -> None:
        try:
            _, _, tensor, code, h_mat, c_mat = jobs[j_idx]
            rot_in = select_rot_in(tensor.shape[1], rot_in_max)
            with torch.cuda.device(gdev):
                results[j_idx] = interop.encoder.quantize_matrix(
                    tensor,
                    code,
                    H=h_mat,
                    C=c_mat,
                    rot_in=rot_in,
                    rot_out=1,
                    beam=beam,
                    starts=starts,
                    gptaq_alpha=gptaq_alpha,
                    compute_device=gdev,
                    output_device="cpu",
                )
        except BaseException as exc:
            with err_lock:
                errs.append(exc)

    threads = [
        threading.Thread(
            target=_run_job,
            args=(ji, active[ji % len(active)]),
            name=f"magi2-core-gpu{active[ji % len(active)].index}",
            daemon=True,
        )
        for ji in range(len(jobs))
    ]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        for t in threads:
            t.join()
    if errs:
        raise errs[0]

    for ji, (ck, local_mod, _, _, _, _) in enumerate(jobs):
        q = results[ji]
        assert q is not None
        prefix = ck[: -len(".weight")]
        sign_in_i32 = None if q.sign_in is None else q.sign_in.view(torch.int32)
        conf = {
            "format": "fitq2",
            "version": "2.0",
            "code": q.code,
            "unit": float(q.unit),
            "rot_in": int(q.rot_in),
            "rot_out": int(q.rot_out),
        }
        core_out[f"{prefix}.weight"] = q.streams
        core_out[f"{prefix}.weight_scale"] = q.s_row.float()
        if sign_in_i32 is not None:
            core_out[f"{prefix}.weight_sign_in"] = sign_in_i32
        core_out[f"{prefix}.comfy_quant"] = _encode_json_u8(conf)
        if layer_mod is not None:
            _attach_fitq2_linear(
                layer_mod,
                local_mod,
                q.streams,
                q.s_row,
                conf,
                sign_in_i32,
                None,
                interop,
                exec_dev,
                prefer_plain_module=True,
            )


def _read_json_nofollow(path: Path) -> Any:
    """Read a JSON regular file via `O_RDONLY|O_NOFOLLOW` + `S_ISREG` so symlinks are never followed."""
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if path.is_symlink():
        raise ValueError(f"Refusing to read symlink JSON path: {path}")
    fd = os.open(str(path), os.O_RDONLY | nofollow)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular JSON file, got non-regular path: {path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return json.loads(fh.read().decode("utf-8"))
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _stat_file_identity(path: Path) -> Optional[list[int]]:
    """Return `[st_dev, st_ino]` for an owned regular non-symlink file, else None."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return [int(st.st_dev), int(st.st_ino)]


@torch.no_grad()
def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], dst_path: Path) -> tuple[str, int]:
    return _atomic_save_safetensors_exclusive(dst_path, tensors, overwrite=True)


def _atomic_write_json(payload: dict[str, Any], dst_path: Path) -> None:
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    fd, tmp = _create_exclusive_temp_file(dst_path)
    fd_owned = True
    try:
        with os.fdopen(fd, "wb") as fh:
            fd_owned = False
            fh.write(raw)
            fh.flush()
            _fsync_fd_strict(fh.fileno())
        if dst_path.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink destination: {dst_path}")
        os.replace(tmp, dst_path)
        _fsync_dir(dst_path.parent)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)
        raise


def _atomic_torch_save(payload: Any, dst_path: Path) -> None:
    fd, tmp = _create_exclusive_temp_file(dst_path)
    fd_owned = True
    try:
        with os.fdopen(fd, "wb") as fh:
            fd_owned = False
            torch.save(payload, fh)
            fh.flush()
            _fsync_fd_strict(fh.fileno())
        if dst_path.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink destination: {dst_path}")
        os.replace(tmp, dst_path)
        _fsync_dir(dst_path.parent)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)
        raise


_RESUME_OWNER_MARKER = ".magi2_fitq_resume_owner.json"
_RESUME_STATE_NAME = "resume_state.json"
_HF_STREAM_GEN_NAME = ".hf_stream_gen.json"
_POST_PUBLISH_JOURNAL_NAME = ".post_publish_journal.json"
_MAGI2_OWNED_ARTIFACT_RE = re.compile(
    r"^(?:"
    r"resume_state\.json|"
    r"probe_resume_state\.json|"
    r"\.hf_stream_gen\.json|"
    r"\.post_publish_journal\.json|"
    r"\.core_part_non_layer\.safetensors|"
    r"\.core_part_layer_\d+\.safetensors|"
    r"\.calib_hidden_after_layer_\d+\.(?:safetensors|pt)|"
    r"moe_layer_\d+\.safetensors|"
    r"core\.safetensors|"
    r"config\.json|"
    r"magi2_fitq_manifest\.json"
    r")$"
)
_MAGI2_OWNED_TEMP_RE = re.compile(
    r"^\.(?:"
    r"\.?magi2_fitq_resume_owner\.json|"
    r"resume_state\.json|"
    r"probe_resume_state\.json|"
    r"\.hf_stream_gen\.json|"
    r"\.post_publish_journal\.json|"
    r"\.core_part_non_layer\.safetensors|"
    r"\.core_part_layer_\d+\.safetensors|"
    r"\.calib_hidden_after_layer_\d+\.(?:safetensors|pt)|"
    r"moe_layer_\d+\.safetensors|"
    r"core\.safetensors|"
    r"config\.json|"
    r"magi2_fitq_manifest\.json"
    r")\.tmp-(?:\d+-[0-9a-f]{32}|[A-Za-z0-9_-]+\.safetensors)$"
)


def _is_allowed_magi2_owned_artifact(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and _MAGI2_OWNED_ARTIFACT_RE.fullmatch(name) is not None


def _is_allowed_magi2_owned_temp(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and _MAGI2_OWNED_TEMP_RE.fullmatch(name) is not None


def _paths_overlap(a: Path, b: Path) -> bool:
    a_res = a.resolve()
    b_res = b.resolve()
    return a_res == b_res or b_res in a_res.parents or a_res in b_res.parents


def _cleanup_stray_resume_temps(rdir: Path) -> None:
    """Unlink strictly owned MAGI-2 temporary files; never touch foreign files even if named `*.tmp-*`."""
    if not rdir.is_dir() or rdir.is_symlink():
        return
    for child in rdir.iterdir():
        if _is_allowed_magi2_owned_temp(child.name) and child.is_file() and not child.is_symlink():
            child.unlink(missing_ok=True)


def _validate_resume_dir(
    src: Path,
    dst: Optional[Path],
    rdir: Path,
    *,
    aux_outputs: Sequence[Optional[Path]] = (),
) -> Path:
    if rdir.is_symlink():
        raise ValueError(f"Refusing to use symlink as resume_dir: {rdir}")
    if rdir.exists() and not rdir.is_dir():
        raise ValueError(f"resume_dir exists and is not a directory: {rdir}")
    if _paths_overlap(rdir, src):
        raise ValueError(f"resume_dir {rdir.resolve()} must not overlap source_dir {src.resolve()}")
    if dst is not None and _paths_overlap(rdir, dst):
        raise ValueError(f"resume_dir {rdir.resolve()} must not overlap output_dir {dst.resolve()}")
    for aux in aux_outputs:
        if aux is not None and _paths_overlap(rdir, aux):
            raise ValueError(f"resume_dir {rdir.resolve()} must not overlap auxiliary output {aux.resolve()}")
    return rdir


def _verify_resume_owner_marker(rdir: Path, *, kind: str) -> bool:
    if rdir.is_symlink() or not rdir.is_dir():
        return False
    marker = rdir / _RESUME_OWNER_MARKER
    if not marker.is_file() or marker.is_symlink():
        return False
    try:
        doc = _read_json_nofollow(marker)
    except Exception:
        return False
    return (
        isinstance(doc, dict)
        and doc.get("owner") == "magi2_fitq_resume"
        and doc.get("version") == 1
        and doc.get("kind") == kind
    )


def _claim_owned_resume_dir(
    src: Path,
    dst: Optional[Path],
    rdir: Path,
    *,
    kind: Literal["quantize", "probe"],
    aux_outputs: Sequence[Optional[Path]] = (),
) -> Path:
    """Validate and establish exclusive ownership over `rdir` without EVER touching unowned directories."""
    _validate_resume_dir(src, dst, rdir, aux_outputs=aux_outputs)
    if rdir.exists():
        entries = list(rdir.iterdir())
        if entries:
            if not _verify_resume_owner_marker(rdir, kind=kind):
                raise ValueError(
                    f"Refusing to use existing non-empty resume_dir {rdir} without valid ownership marker "
                    f"{_RESUME_OWNER_MARKER!r} (kind={kind!r}). Pass a fresh/empty --resume-dir."
                )
        else:
            _atomic_write_json(
                {"owner": "magi2_fitq_resume", "version": 1, "kind": kind},
                rdir / _RESUME_OWNER_MARKER,
            )
    else:
        rdir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(
            {"owner": "magi2_fitq_resume", "version": 1, "kind": kind},
            rdir / _RESUME_OWNER_MARKER,
        )
    return rdir


def _cleanup_owned_resume_files(
    rdir: Path,
    owned_filenames: Sequence[str],
    *,
    remove_dir_if_empty: bool,
    kind: str,
    owned_identities: Optional[Mapping[str, Sequence[int]]] = None,
) -> bool:
    """Delete ONLY explicitly recorded owned regular files matching recorded inode identity and `rmdir()` if empty."""
    if not _verify_resume_owner_marker(rdir, kind=kind):
        logging.warning(
            "Refusing to clean up resume_dir %s because valid ownership marker %s (kind=%s) is missing",
            rdir,
            _RESUME_OWNER_MARKER,
            kind,
        )
        return False
    for name in dict.fromkeys(owned_filenames):
        sname = str(name)
        if not _is_allowed_magi2_owned_artifact(sname):
            continue
        p = rdir / sname
        cur_id = _stat_file_identity(p)
        if cur_id is None:
            continue
        if owned_identities is not None and sname in owned_identities:
            exp_id = list(owned_identities[sname])
            if len(exp_id) == 2 and cur_id != [int(exp_id[0]), int(exp_id[1])]:
                logging.warning(
                    "Refusing to unlink %s during resume cleanup because its (dev, ino)=%s differs from owned identity %s",
                    p,
                    cur_id,
                    exp_id,
                )
                continue
        p.unlink(missing_ok=True)
    _cleanup_stray_resume_temps(rdir)
    marker = rdir / _RESUME_OWNER_MARKER
    if marker.is_file() and not marker.is_symlink():
        marker.unlink(missing_ok=True)
    if remove_dir_if_empty:
        try:
            rdir.rmdir()
            return True
        except OSError as exc:
            logging.warning(
                "Leaving resume_dir %s on disk after owned-file cleanup because it is not empty (%s); refusing recursive delete",
                rdir,
                exc,
            )
            return False
    return True


def _rel_source_shard_key(shard_path: Path, source_dir: Optional[Path]) -> str:
    """Return deterministic relative POSIX path under `source_dir` (distinguishes same-named shards in subdirs)."""
    if source_dir is not None:
        try:
            return shard_path.resolve().relative_to(source_dir.resolve()).as_posix()
        except ValueError:
            pass
    return str(shard_path.resolve())


def _fingerprint_source_shard(shard_path: Path, *, source_dir: Optional[Path] = None) -> dict[str, Any]:
    """Deterministically fingerprint a source safetensors shard via complete streaming SHA-256."""
    st = shard_path.stat()
    size = int(st.st_size)
    return {
        "rel_path": _rel_source_shard_key(shard_path, source_dir),
        "name": shard_path.name,
        "size": size,
        "mode": "full_sha256",
        "sha256": sha256_file(shard_path),
    }


def _tensor_content_digest(t: torch.Tensor) -> str:
    tc = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(tc.dtype).encode("utf-8"))
    h.update(json.dumps(list(tc.shape)).encode("utf-8"))
    if tc.numel() > 0:
        h.update(tc.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _fingerprint_calib_samples_in_memory(calib_samples: Sequence[Block0CalibrationSample]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in calib_samples:
        spec_meta: Any = None
        if s.local_attn_spec is not None:
            sp = s.local_attn_spec
            grid_thw_raw = getattr(sp, "grid_thw", None)
            spec_meta = {
                "mode": getattr(sp, "mode", None),
                "num_video_tokens": getattr(sp, "num_video_tokens", None),
                "num_frames": getattr(sp, "num_frames", None),
                "grid_thw": list(grid_thw_raw) if grid_thw_raw is not None else None,
                "frame_receptive_field": getattr(sp, "frame_receptive_field", None),
                "block_sizes": list(getattr(sp, "block_sizes", ()) or ()),
                "block_radii": list(getattr(sp, "block_radii", ()) or ()),
                "win_size": getattr(sp, "win_size", None),
            }
        out.append(
            {
                "hidden_shape": list(s.hidden.shape),
                "hidden_sha256": _tensor_content_digest(s.hidden),
                "rope_sha256": _tensor_content_digest(s.rope),
                "modality_sha256": _tensor_content_digest(s.modality),
                "valid": int(s.valid),
                "sigma_video": float(s.sigma_video),
                "sigma_audio": float(s.sigma_audio),
                "local_attn_spec": spec_meta,
            }
        )
    return out


def _compute_resume_fingerprint(
    *,
    config: Magi2Config,
    preset: Magi2QuantPreset,
    rot_in_max: int,
    starts: int,
    gptaq_alpha: float,
    gptaq_w2: str,
    min_tokens_shrink: float,
    probe_only: bool,
    resolved_code_map: Optional[dict[str, str]],
    wmap: Mapping[str, Path],
    calib_samples_path: str | Path | None,
    calib_samples: Optional[list[Block0CalibrationSample]],
    source_dir: Optional[Path] = None,
    collect_sensitivity: bool = False,
) -> str:
    h = hashlib.sha256()
    unique_shards = sorted(set(wmap.values()), key=lambda p: _rel_source_shard_key(p, source_dir))
    source_meta_files: dict[str, str] = {}
    if source_dir is not None:
        for mf in ("config.json", "model.safetensors.index.json"):
            mp = source_dir / mf
            if mp.is_file():
                source_meta_files[mf] = sha256_file(mp)
    if len(unique_shards) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(8, len(unique_shards))) as pool:
            shard_fps = list(pool.map(lambda sp: _fingerprint_source_shard(sp, source_dir=source_dir), unique_shards))
    else:
        shard_fps = [_fingerprint_source_shard(sp, source_dir=source_dir) for sp in unique_shards]
    meta = {
        "config": config.to_dict(),
        "preset": preset.name,
        "core_code": preset.core_code,
        "attn_code": preset.attn_code,
        "expert_code": preset.expert_code,
        "core_beam": int(preset.core_beam),
        "expert_beam": int(preset.expert_beam),
        "rot_in_max": int(rot_in_max),
        "starts": int(starts),
        "gptaq_alpha": float(gptaq_alpha),
        "gptaq_w2": str(gptaq_w2),
        "min_tokens_shrink": float(min_tokens_shrink),
        "probe_only": bool(probe_only),
        "collect_sensitivity": bool(collect_sensitivity),
        "code_map": resolved_code_map or {},
        "source_meta_files": source_meta_files,
        "source_keys": [[k, _rel_source_shard_key(p, source_dir)] for k, p in sorted(wmap.items())],
        "source_shards": shard_fps,
    }
    # Match execution precedence strictly: in-memory `calib_samples` overrides `calib_samples_path`.
    if calib_samples is not None:
        meta["calib_mem"] = _fingerprint_calib_samples_in_memory(calib_samples)
    elif calib_samples_path is not None:
        cp = Path(calib_samples_path)
        st = cp.stat()
        meta["calib_file"] = {"name": cp.name, "size": int(st.st_size), "sha256": sha256_file(cp)}
    else:
        meta["calib"] = None
    h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def _calib_hidden_filename(layer_idx: int) -> str:
    return f".calib_hidden_after_layer_{int(layer_idx):02d}.safetensors"


def _calib_hidden_legacy_filename(layer_idx: int) -> str:
    return f".calib_hidden_after_layer_{int(layer_idx):02d}.pt"


def _unlink_calib_hidden_files(rdir: Path, layer_idx: int) -> None:
    (rdir / _calib_hidden_filename(layer_idx)).unlink(missing_ok=True)
    (rdir / _calib_hidden_legacy_filename(layer_idx)).unlink(missing_ok=True)


def _save_calib_hidden_state(
    rdir: Path,
    layer_idx: int,
    samples_q: list[Block0CalibrationSample],
    samples_fp: Optional[list[Block0CalibrationSample]],
    *,
    pure_ldlq: bool,
) -> tuple[Path, str]:
    """Persist per-layer calibration hidden states via exclusive temp safetensors with fsync & SHA-256."""
    path = rdir / _calib_hidden_filename(layer_idx)
    tensors: dict[str, torch.Tensor] = {}
    for idx, s in enumerate(samples_q):
        tensors[f"q_{idx:04d}"] = s.hidden.detach().cpu().contiguous()
    has_fp = not (pure_ldlq or samples_fp is None)
    if has_fp and samples_fp is not None:
        for idx, s in enumerate(samples_fp):
            tensors[f"fp_{idx:04d}"] = s.hidden.detach().cpu().contiguous()
    meta = {
        "layer_idx": str(int(layer_idx)),
        "n_q": str(len(samples_q)),
        "has_fp": "1" if has_fp else "0",
    }
    digest, _ = _atomic_save_safetensors_exclusive(path, tensors, metadata=meta, overwrite=True)
    return path, digest


def _restore_calib_hidden_state(
    rdir: Path,
    layer_idx: int,
    base_samples_q: list[Block0CalibrationSample],
    base_samples_fp: Optional[list[Block0CalibrationSample]],
    *,
    pure_ldlq: bool,
    expected_sha256: Optional[str] = None,
    require_sha256: bool = False,
) -> tuple[list[Block0CalibrationSample], Optional[list[Block0CalibrationSample]]]:
    st_path = rdir / _calib_hidden_filename(layer_idx)
    pt_path = rdir / _calib_hidden_legacy_filename(layer_idx)
    if st_path.is_symlink() or pt_path.is_symlink():
        raise ValueError(f"Refusing symlink calibration activation snapshot in {rdir}")
    if st_path.is_file():
        if require_sha256 and not expected_sha256:
            raise ValueError(
                f"Resume state missing required calib_hidden_sha256 for {st_path}; refusing unverified snapshot"
            )
        if expected_sha256 is not None and sha256_file(st_path) != str(expected_sha256):
            raise ValueError(
                f"Resume calibration snapshot {st_path} failed SHA-256 verification against resume_state.json"
            )
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if int(meta.get("layer_idx", -1)) != int(layer_idx):
                raise ValueError(
                    f"Resume calibration snapshot {st_path} has layer_idx={meta.get('layer_idx')}, expected {layer_idx}"
                )
            n_q = int(meta.get("n_q", 0))
            if n_q != len(base_samples_q):
                raise ValueError(f"Resume calibration snapshot sample count {n_q} != {len(base_samples_q)}")
            q_hids = [f.get_tensor(f"q_{idx:04d}") for idx in range(n_q)]
            fp_hids = (
                [f.get_tensor(f"fp_{idx:04d}") for idx in range(len(base_samples_fp))]
                if (not pure_ldlq and base_samples_fp is not None and meta.get("has_fp") == "1")
                else None
            )
    elif pt_path.is_file():
        if require_sha256 and not expected_sha256:
            raise ValueError(
                f"Resume state missing required calib_hidden_sha256 for {pt_path}; refusing unverified snapshot"
            )
        if expected_sha256 is not None and sha256_file(pt_path) != str(expected_sha256):
            raise ValueError(
                f"Resume calibration snapshot {pt_path} failed SHA-256 verification against resume_state.json"
            )
        data = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        if int(data.get("layer_idx", -1)) != int(layer_idx):
            raise ValueError(
                f"Resume calibration snapshot {pt_path} has layer_idx={data.get('layer_idx')}, expected {layer_idx}"
            )
        q_hids = data["q_hiddens"]
        if len(q_hids) != len(base_samples_q):
            raise ValueError(f"Resume calibration snapshot sample count {len(q_hids)} != {len(base_samples_q)}")
        fp_hids = data.get("fp_hiddens")
    else:
        raise FileNotFoundError(f"Missing resume calibration activation snapshot: {st_path}")

    restored_q = [
        Block0CalibrationSample(
            h_new,
            s.rope,
            s.modality,
            s.valid,
            s.sigma_video,
            s.sigma_audio,
            local_attn_spec=s.local_attn_spec,
        )
        for s, h_new in zip(base_samples_q, q_hids)
    ]
    if pure_ldlq:
        return restored_q, list(restored_q)
    if base_samples_fp is None:
        return restored_q, None
    if fp_hids is None or len(fp_hids) != len(base_samples_fp):
        raise ValueError("Resume calibration snapshot missing matching fp_hiddens for gptaq_alpha > 0")
    restored_fp = [
        Block0CalibrationSample(
            h_new,
            s.rope,
            s.modality,
            s.valid,
            s.sigma_video,
            s.sigma_audio,
            local_attn_spec=s.local_attn_spec,
        )
        for s, h_new in zip(base_samples_fp, fp_hids)
    ]
    return restored_q, restored_fp


@torch.no_grad()
def quantize_magi2_checkpoint(
    source_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    preset_name: PresetName = "balanced",
    expert_code: Optional[str] = None,
    code_map: Optional[Mapping[str, str]] = None,
    save_sensitivity_path: str | Path | None = None,
    core_beam: Optional[int] = None,
    expert_beam: Optional[int] = None,
    rot_in_max: int = 1024,
    starts: int = 1,
    compute_device: Optional[torch.device | str] = None,
    compute_devices: Optional[Sequence[torch.device | str] | str] = None,
    calib_samples_path: str | Path | None = None,
    calib_samples: Optional[list[Block0CalibrationSample]] = None,
    gptaq_w2: Literal["full", "rtn"] = "rtn",
    gptaq_alpha: float = 1.0,
    min_tokens_shrink: float = 64.0,
    calib_tokens: Optional[int] = None,
    overwrite: bool = False,
    keep_backup: bool = False,
    dry_run: bool = False,
    probe_only: bool = False,
    resume_dir: str | Path | None = None,
    on_moe_shard_written: Optional[Callable[[int, Path, dict[str, Any]], None]] = None,
    on_before_publish: Optional[Callable[[Path], None]] = None,
    on_after_publish: Optional[Callable[[Path], None]] = None,
    on_abort: Optional[Callable[[], None]] = None,
    extra_output_files: Sequence[str | Path] = (),
    _resume_lock_held: bool = False,
    _allow_cpu_encoder: bool = False,
    interop: Optional[FitqInterop] = None,
) -> dict[str, Any]:
    """Stream a Hugging Face MAGI-2 / Preview / Refiner directory into a layer-sharded FITQ 2.0 checkpoint.

    - Runs comprehensive pre-flight path-collision validation BEFORE acquiring locks or writing files,
      acquires exclusive non-blocking OS locks on both `resume_dir` (when set) and `output_dir`,
      refuses symlinks or unowned directories, verifies canonical artifacts after callbacks, and retains
      resumable state until `on_after_publish` completes cleanly.
    """
    src_pre = Path(source_dir)
    dst_pre = Path(output_dir) if output_dir is not None else None
    rdir_pre = Path(resume_dir) if resume_dir is not None else None
    sens_pre = Path(save_sensitivity_path) if save_sensitivity_path is not None else None
    extra_pre = [Path(p) for p in extra_output_files]
    if not dry_run:
        _validate_all_publication_paths(
            src=src_pre,
            dst=dst_pre,
            resume_dir=rdir_pre,
            save_sensitivity_path=sens_pre,
            extra_output_files=extra_pre,
            probe_only=probe_only,
        )
    resume_lock_fd: Optional[int] = None
    if resume_dir is not None and not dry_run and not _resume_lock_held:
        resume_lock_fd = _acquire_resume_dir_lock(Path(resume_dir))
    try:
        return _quantize_magi2_checkpoint_body(
            source_dir,
            output_dir,
            preset_name=preset_name,
            expert_code=expert_code,
            code_map=code_map,
            save_sensitivity_path=save_sensitivity_path,
            core_beam=core_beam,
            expert_beam=expert_beam,
            rot_in_max=rot_in_max,
            starts=starts,
            compute_device=compute_device,
            compute_devices=compute_devices,
            calib_samples_path=calib_samples_path,
            calib_samples=calib_samples,
            gptaq_w2=gptaq_w2,
            gptaq_alpha=gptaq_alpha,
            min_tokens_shrink=min_tokens_shrink,
            calib_tokens=calib_tokens,
            overwrite=overwrite,
            keep_backup=keep_backup,
            dry_run=dry_run,
            probe_only=probe_only,
            resume_dir=resume_dir,
            on_moe_shard_written=on_moe_shard_written,
            on_before_publish=on_before_publish,
            on_after_publish=on_after_publish,
            on_abort=on_abort,
            extra_output_files=extra_output_files,
            _allow_cpu_encoder=_allow_cpu_encoder,
            interop=interop,
        )
    finally:
        _release_resume_dir_lock(resume_lock_fd)


@torch.no_grad()
def _quantize_magi2_checkpoint_body(
    source_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    preset_name: PresetName = "balanced",
    expert_code: Optional[str] = None,
    code_map: Optional[Mapping[str, str]] = None,
    save_sensitivity_path: str | Path | None = None,
    core_beam: Optional[int] = None,
    expert_beam: Optional[int] = None,
    rot_in_max: int = 1024,
    starts: int = 1,
    compute_device: Optional[torch.device | str] = None,
    compute_devices: Optional[Sequence[torch.device | str] | str] = None,
    calib_samples_path: str | Path | None = None,
    calib_samples: Optional[list[Block0CalibrationSample]] = None,
    gptaq_w2: Literal["full", "rtn"] = "rtn",
    gptaq_alpha: float = 1.0,
    min_tokens_shrink: float = 64.0,
    calib_tokens: Optional[int] = None,
    overwrite: bool = False,
    keep_backup: bool = False,
    dry_run: bool = False,
    probe_only: bool = False,
    resume_dir: str | Path | None = None,
    on_moe_shard_written: Optional[Callable[[int, Path, dict[str, Any]], None]] = None,
    on_before_publish: Optional[Callable[[Path], None]] = None,
    on_after_publish: Optional[Callable[[Path], None]] = None,
    on_abort: Optional[Callable[[], None]] = None,
    extra_output_files: Sequence[str | Path] = (),
    _allow_cpu_encoder: bool = False,
    interop: Optional[FitqInterop] = None,
) -> dict[str, Any]:
    src = Path(source_dir)
    if probe_only and save_sensitivity_path is None:
        raise ValueError("probe_only=True requires save_sensitivity_path to be specified")
    if not dry_run and not probe_only and output_dir is None:
        raise ValueError("output_dir is required unless dry_run=True or probe_only=True")
    dst = Path(output_dir) if output_dir is not None else (src.parent / f"{src.name}-fitq2")
    interop = interop or get_fitq_interop()
    if rot_in_max < 1 or rot_in_max > 4096:
        raise ValueError(f"rot_in_max must be in [1, 4096], got {rot_in_max}")
    config = load_config_from_dir(src)
    plan_calib_tokens = (
        int(calib_tokens)
        if calib_tokens is not None
        else (sum(int(s.hidden.shape[0]) for s in calib_samples) if calib_samples else 8192)
    )
    plan_max_sample = (
        max((int(s.hidden.shape[0]) for s in calib_samples), default=None) if calib_samples else None
    )
    dry_source_dtypes: Optional[dict[str, str]] = None
    if dry_run and ((src / "model.safetensors.index.json").is_file() or (src / "model.safetensors").is_file()):
        try:
            dry_wmap = _read_hf_weight_map(src)
            if all(sp.is_file() for sp in set(dry_wmap.values())):
                dry_source_dtypes = _preflight_source_schema(dry_wmap, config)
        except Exception:
            dry_source_dtypes = None
    plan = estimate_quantized_plan(
        config,
        preset_name,
        expert_code_override=expert_code,
        calib_tokens=plan_calib_tokens,
        max_sample_tokens=plan_max_sample,
        rot_in_max=rot_in_max,
        source_dtypes=dry_source_dtypes,
        interop=interop,
    )
    if dry_run:
        return {"dry_run": True, "plan": plan}

    def _peek_resume_state_phase() -> Optional[dict[str, Any]]:
        if resume_dir is None:
            return None
        rd = Path(resume_dir)
        sp = rd / _RESUME_STATE_NAME
        if not rd.is_dir() or rd.is_symlink() or not sp.is_file() or sp.is_symlink():
            return None
        try:
            doc = _read_json_nofollow(sp)
            return doc if isinstance(doc, dict) else None
        except Exception:
            return None

    def _dst_matches_resume_manifest(rstate_doc: Optional[dict[str, Any]]) -> bool:
        if rstate_doc is None or not dst.is_dir() or dst.is_symlink():
            return False
        exp_sha = str(
            rstate_doc.get("published_manifest_sha256")
            or rstate_doc.get("staged_manifest_sha256")
            or ""
        )
        if not exp_sha:
            return False
        pub_dir_rec = rstate_doc.get("published_dir")
        if isinstance(pub_dir_rec, str) and pub_dir_rec and pub_dir_rec != str(dst.resolve()):
            return False
        man_dst = dst / MANIFEST_NAME
        if not man_dst.is_file() or man_dst.is_symlink():
            return False
        try:
            return sha256_file(man_dst) == exp_sha
        except OSError:
            return False

    peeked_rstate = _peek_resume_state_phase() if not probe_only else None
    peek_phase = str(peeked_rstate.get("phase", "")) if peeked_rstate is not None else ""
    resuming_published_local = (
        peek_phase == "published_local"
        or (
            peek_phase in ("publishing_local", "merged_and_verified")
            and _dst_matches_resume_manifest(peeked_rstate)
        )
    )

    aux_forbidden_dirs: list[Optional[Path]] = [dst if not probe_only else None, Path(resume_dir) if resume_dir is not None else None]
    aux_forbidden_files: list[Optional[Path]] = [Path(p) for p in extra_output_files]
    # Validate destination safety (skipped in probe_only mode!), auxiliary output, calibration & CPU guard.
    if not probe_only:
        _validate_output_destination(src, dst, overwrite=(overwrite or resuming_published_local))
    if save_sensitivity_path is not None:
        sens_p_chk = Path(save_sensitivity_path)
        sens_idempotent = (
            peeked_rstate is not None
            and peek_phase in ("merged_and_verified", "publishing_local", "published_local")
            and isinstance(peeked_rstate.get("sensitivity_out_sha256"), str)
            and sens_p_chk.is_file()
            and not sens_p_chk.is_symlink()
            and sha256_file(sens_p_chk) == str(peeked_rstate["sensitivity_out_sha256"])
        )
        _validate_auxiliary_output_path(
            src,
            sens_p_chk,
            overwrite=(overwrite or sens_idempotent),
            label="save_sensitivity_path",
            forbidden_dirs=aux_forbidden_dirs,
            forbidden_files=aux_forbidden_files,
        )
    if calib_samples is not None:
        _validate_calib_samples_for_config(calib_samples, config)
    enc_devices = resolve_encoder_devices(
        compute_devices, compute_device=compute_device, allow_cpu_encoder=_allow_cpu_encoder
    )
    enc_dev = enc_devices[0] if enc_devices else None
    exec_dev = enc_dev if enc_dev is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if len(enc_devices) > 1 and not probe_only:
        logging.info(
            "Multi-GPU MoE head parallelism enabled across %d GPUs: %s",
            len(enc_devices),
            [str(d) for d in enc_devices],
        )

    base_preset = QUANT_PRESETS[preset_name]
    preset = Magi2QuantPreset(
        base_preset.name,
        base_preset.protect_edge_dense,
        base_preset.core_code,
        base_preset.attn_code,
        expert_code or base_preset.expert_code,
        int(core_beam) if core_beam is not None else base_preset.core_beam,
        int(expert_beam) if expert_beam is not None else base_preset.expert_beam,
    )
    resolved_code_map: Optional[dict[str, str]] = None
    if code_map is not None:
        resolved_code_map = {str(k): str(v) for k, v in code_map.items()}
        for k_cm, c_cm in resolved_code_map.items():
            if not interop.spec.is_v2_code(c_cm):
                raise ValueError(f"code_map[{k_cm!r}] must be a FITQ 2.0 code, got {c_cm!r}")
    sensitivity_stats: Optional[dict[str, dict[str, Any]]] = {} if save_sensitivity_path is not None else None
    if not interop.is_zero_centre_v2_code(preset.expert_code):
        logging.warning(
            "Expert code %s is not zero-centre (rem_centre != 0); zero-centre codes (fq2..fq4p5, fq6) are faster.",
            preset.expert_code,
        )

    wmap = _read_hf_weight_map(src)
    source_core_dtypes = _preflight_source_schema(wmap, config)
    resolved_workers = max(1, len(enc_devices))
    plan = estimate_quantized_plan(
        config,
        preset_name,
        expert_code_override=expert_code,
        calib_tokens=plan_calib_tokens,
        max_sample_tokens=plan_max_sample,
        rot_in_max=rot_in_max,
        num_workers=resolved_workers,
        source_dtypes=source_core_dtypes,
        interop=interop,
    )

    if probe_only:
        assert save_sensitivity_path is not None and sensitivity_stats is not None
        started_probe = time.perf_counter()
        probe_rdir: Optional[Path] = None
        probe_fp_sig: Optional[str] = None
        probe_start_layer = 0
        probe_owned_files: set[str] = {_RESUME_STATE_NAME}
        if resume_dir is not None:
            probe_rdir = _claim_owned_resume_dir(
                src,
                None,
                Path(resume_dir),
                kind="probe",
                aux_outputs=(Path(save_sensitivity_path),),
            )
            _cleanup_stray_resume_temps(probe_rdir)
            probe_fp_sig = _compute_resume_fingerprint(
                config=config,
                preset=preset,
                rot_in_max=rot_in_max,
                starts=starts,
                gptaq_alpha=gptaq_alpha,
                gptaq_w2=gptaq_w2,
                min_tokens_shrink=min_tokens_shrink,
                probe_only=True,
                resolved_code_map=resolved_code_map,
                wmap=wmap,
                calib_samples_path=calib_samples_path,
                calib_samples=calib_samples,
                source_dir=src,
                collect_sensitivity=True,
            )
        by_layer_p: dict[int, list[str]] = defaultdict(list)
        non_layer_keys_p: list[str] = []
        for k in sorted(wmap.keys()):
            l_idx, _ = parse_layer_key(k)
            if l_idx is None:
                non_layer_keys_p.append(k)
            else:
                by_layer_p[l_idx].append(k)

        samples_fp_p: Optional[list[Block0CalibrationSample]] = None
        if calib_samples is not None:
            samples_fp_p = list(calib_samples)
        elif calib_samples_path is not None:
            raw_nl = _load_keys_subset(wmap, non_layer_keys_p)
            canon_nl = canonicalize_core_layer_state_dict(raw_nl, config.variant)
            del raw_nl
            samples_fp_p = _load_calibration_bundle(Path(calib_samples_path), config, canon_nl, device=exec_dev)
            del canon_nl
        if samples_fp_p:
            _validate_calib_samples_for_config(samples_fp_p, config)
            plan = estimate_quantized_plan(
                config,
                preset_name,
                expert_code_override=expert_code,
                calib_tokens=sum(int(s.hidden.shape[0]) for s in samples_fp_p),
                max_sample_tokens=max(int(s.hidden.shape[0]) for s in samples_fp_p),
                rot_in_max=rot_in_max,
                num_workers=resolved_workers,
                source_dtypes=source_core_dtypes,
                interop=interop,
            )

        use_calib_p = samples_fp_p is not None and len(samples_fp_p) > 0
        if probe_rdir is not None and (probe_rdir / _RESUME_STATE_NAME).exists():
            rstate_p = _read_json_nofollow(probe_rdir / _RESUME_STATE_NAME)
            if rstate_p.get("fingerprint") != probe_fp_sig:
                raise ValueError(
                    f"Probe resume_dir {probe_rdir} fingerprint mismatch; remove it or pass a new --resume-dir."
                )
            last_p = int(rstate_p.get("last_completed_layer", -1))
            if 0 <= last_p < config.num_layers:
                sensitivity_stats.update(rstate_p.get("sensitivity_stats", {}))
                if use_calib_p and last_p + 1 < config.num_layers:
                    assert samples_fp_p is not None
                    samples_fp_p, _ = _restore_calib_hidden_state(
                        probe_rdir,
                        last_p,
                        samples_fp_p,
                        None,
                        pure_ldlq=True,
                        expected_sha256=rstate_p.get("calib_hidden_sha256"),
                        require_sha256=True,
                    )
                probe_start_layer = last_p + 1
                logging.info(
                    "Resuming --probe-only from layer %02d/%02d (%d saved sensitivity entries) via %s",
                    probe_start_layer + 1,
                    config.num_layers,
                    len(sensitivity_stats),
                    probe_rdir,
                )

        probe_mode = "probe_teacher_routed" if use_calib_p else "probe_rtn"
        probe_approx = "bf16_teacher_routed_top_expert" if use_calib_p else "unweighted_expert0_rtn"
        probe_dev = enc_dev or exec_dev
        probe_cuda_workers = [d for d in enc_devices if d.type == "cuda"]
        if len(probe_cuda_workers) > 1:
            _prewarm_fitq_cuda_runtime(probe_cuda_workers, interop, beam=16)

        for l_idx in range(probe_start_layer, config.num_layers):
            layer_t0 = time.perf_counter()
            l_keys = by_layer_p.get(l_idx, [])
            core_keys = [k for k in l_keys if not is_routed_expert_key(k)]
            is_moe_layer = bool(config.moe.enabled and l_idx in config.moe.moe_layers)

            raw_core = _load_keys_subset(wmap, core_keys)
            canon_core = canonicalize_core_layer_state_dict(raw_core, config.variant)
            del raw_core

            prefix_l = f"block.layers.{l_idx}."
            selected_p: dict[str, tuple[str, torch.Tensor]] = {}
            for ck, tensor in canon_core.items():
                sel = select_core_linear_code(ck, tuple(tensor.shape), config, preset, code_map=resolved_code_map)
                if sel is not None:
                    local_mod = ck[len(prefix_l) : -len(".weight")]
                    selected_p[local_mod] = (ck, tensor)

            if use_calib_p:
                assert samples_fp_p is not None
                layer_mod = _load_single_layer_core_strict(config, l_idx, canon_core, dtype=torch.bfloat16)
                head_loader_p = (
                    (lambda h_idx, _l=l_idx: extract_canonical_head_experts_from_weight_map(wmap, _l, h_idx, config))
                    if is_moe_layer
                    else None
                )
                h_cnt = config.moe.num_heads if is_moe_layer else 0
                sens_w13_recs: list[Optional[dict[str, Any]]] = [None] * h_cnt
                sens_w2_recs: list[Optional[dict[str, Any]]] = [None] * h_cnt
                on_head_probe = None

                if is_moe_layer:
                    moe_mod = layer_mod.mlp.moe_mlp
                    e_cnt = config.moe.num_experts
                    d_head = config.moe_d_head
                    d_exp = config.moe.expert_intermediate_size
                    comp_dt = _infer_layer_dtype(layer_mod)

                    def _probe_head_cb(
                        h_idx: int,
                        gpu_dev: torch.device,
                        rw_h: torch.Tensor,
                        eb_h: torch.Tensor,
                        w13_h: torch.Tensor,
                        w2_h: torch.Tensor,
                        moe_in_list_cb: list[torch.Tensor],
                    ) -> None:
                        xh_list = [mi.view(-1, h_cnt, d_head)[:, h_idx] for mi in moe_in_list_cb]
                        use_gpu_acc = gpu_dev.type == "cuda"
                        acc_dev = gpu_dev if use_gpu_acc else torch.device("cpu")
                        h_head_sum = torch.zeros((d_head, d_head), dtype=torch.float64, device=acc_dev)
                        head_tokens = 0
                        counts = torch.zeros((e_cnt,), dtype=torch.int64)
                        routed_per_sample: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                        for xh in xh_list:
                            xh_dev = xh.to(device=gpu_dev, dtype=comp_dt)
                            if use_gpu_acc:
                                xf = xh_dev.float()
                                h_head_sum.add_((xf.t() @ xf).to(torch.float64))
                                del xf
                            else:
                                h_head_sum.add_(_syrk_f64_cpu(xh_dev, device=gpu_dev))
                            head_tokens += int(xh_dev.shape[0])
                            g_ids, _probs, offs = route_head_tokens(
                                xh_dev,
                                rw_h,
                                eb_h,
                                top_k=moe_mod.top_k,
                                route_scale=moe_mod.route_scale,
                                score_func=moe_mod.score_func,
                                route_norm=moe_mod.route_norm,
                                norm_eps=moe_mod.norm_eps,
                            )
                            counts.add_(offs.diff().detach().cpu().to(torch.int64))
                            routed_per_sample.append((xh, g_ids.detach().cpu(), offs.detach().cpu()))
                            del xh_dev, g_ids, _probs, offs

                        top_e = int(torch.argmax(counts).item()) if int(counts.sum().item()) > 0 else 0
                        top_cnt = int(counts[top_e].item())
                        h_e_sum = torch.zeros((d_head, d_head), dtype=torch.float64, device=acc_dev)
                        routed_x_chunks: list[torch.Tensor] = []
                        for xh, g_ids_c, offs_c in routed_per_sample:
                            st_e = int(offs_c[top_e].item())
                            en_e = int(offs_c[top_e + 1].item())
                            if en_e > st_e:
                                idx_e = g_ids_c[st_e:en_e].long()
                                x_sel = xh.index_select(0, idx_e)
                                routed_x_chunks.append(x_sel)
                                if use_gpu_acc:
                                    xf = x_sel.to(device=gpu_dev, dtype=torch.float32)
                                    h_e_sum.add_((xf.t() @ xf).to(torch.float64))
                                    del xf
                                else:
                                    h_e_sum.add_(_syrk_f64_cpu(x_sel.to(device=gpu_dev, dtype=comp_dt), device=gpu_dev))
                        h_head_cpu = h_head_sum.cpu()
                        h_e_cpu = h_e_sum.cpu()
                        del h_head_sum, h_e_sum
                        h_head_norm = (
                            h_head_cpu / float(head_tokens)
                            if head_tokens > 0
                            else torch.eye(d_head, dtype=torch.float64)
                        )
                        h13_mat, _ = shrink_single_expert_hessian(
                            h_e_cpu if top_cnt > 0 else None,
                            None,
                            float(top_cnt),
                            h_head_norm,
                            min_tokens=min_tokens_shrink,
                        )
                        del h_head_cpu, h_head_norm, h_e_cpu, routed_per_sample

                        w13_rep = w13_h[top_e].detach().cpu().clone()
                        w2_rep = w2_h[top_e].detach().cpu().clone()

                        h2_mat: Optional[torch.Tensor] = None
                        if gptaq_w2 == "full":
                            w13_rep_dev = w13_rep.to(device=gpu_dev, dtype=comp_dt)
                            h2_e_sum = torch.zeros((d_exp, d_exp), dtype=torch.float64, device=acc_dev)
                            h2_head_sum = torch.zeros((d_exp, d_exp), dtype=torch.float64, device=acc_dev)
                            h2_head_tokens = 0
                            for x_sel in routed_x_chunks:
                                for r0 in range(0, int(x_sel.shape[0]), 4096):
                                    r1 = min(r0 + 4096, int(x_sel.shape[0]))
                                    xb = x_sel[r0:r1].to(device=gpu_dev, dtype=comp_dt)
                                    gu = torch.matmul(xb, w13_rep_dev.t())
                                    g_p, u_p = gu.chunk(2, dim=-1)
                                    act = swiglu7_pair(
                                        g_p,
                                        u_p,
                                        alpha=config.swiglu_alpha,
                                        limit=config.swiglu_limit,
                                        bias=config.swiglu_bias,
                                    ).to(comp_dt)
                                    if use_gpu_acc:
                                        af = act.float()
                                        h2_e_sum.add_((af.t() @ af).to(torch.float64))
                                        del af
                                    else:
                                        h2_e_sum.add_(_syrk_f64_cpu(act, device=gpu_dev))
                                    del xb, gu, g_p, u_p, act
                            for xh in xh_list:
                                for r0 in range(0, int(xh.shape[0]), 4096):
                                    r1 = min(r0 + 4096, int(xh.shape[0]))
                                    xb = xh[r0:r1].to(device=gpu_dev, dtype=comp_dt)
                                    gu = torch.matmul(xb, w13_rep_dev.t())
                                    g_p, u_p = gu.chunk(2, dim=-1)
                                    act = swiglu7_pair(
                                        g_p,
                                        u_p,
                                        alpha=config.swiglu_alpha,
                                        limit=config.swiglu_limit,
                                        bias=config.swiglu_bias,
                                    ).to(comp_dt)
                                    if use_gpu_acc:
                                        af = act.float()
                                        h2_head_sum.add_((af.t() @ af).to(torch.float64))
                                        del af
                                    else:
                                        h2_head_sum.add_(_syrk_f64_cpu(act, device=gpu_dev))
                                    h2_head_tokens += int(act.shape[0])
                                    del xb, gu, g_p, u_p, act
                            del w13_rep_dev
                            h2_e_cpu = h2_e_sum.cpu()
                            h2_head_cpu = h2_head_sum.cpu()
                            del h2_e_sum, h2_head_sum
                            h2_head_norm = (
                                h2_head_cpu / float(h2_head_tokens)
                                if h2_head_tokens > 0
                                else torch.eye(d_exp, dtype=torch.float64)
                            )
                            h2_mat, _ = shrink_single_expert_hessian(
                                h2_e_cpu if top_cnt > 0 else None,
                                None,
                                float(top_cnt),
                                h2_head_norm,
                                min_tokens=min_tokens_shrink,
                            )
                            del h2_e_cpu, h2_head_cpu, h2_head_norm
                        del routed_x_chunks

                        sens_w13_recs[h_idx] = probe_core_linear_sensitivity(
                            w13_rep,
                            h13_mat,
                            low_code="fq1p75",
                            high_code="fq4",
                            rot_in_max=rot_in_max,
                            beam=8,
                            device=gpu_dev,
                            interop=interop,
                        )
                        sens_w2_recs[h_idx] = probe_core_linear_sensitivity(
                            w2_rep,
                            h2_mat if gptaq_w2 == "full" else None,
                            low_code="fq1p75",
                            high_code="fq4",
                            rot_in_max=rot_in_max,
                            beam=8,
                            device=gpu_dev,
                            interop=interop,
                        )
                        del w13_rep, h13_mat, w2_rep, h2_mat

                    on_head_probe = _probe_head_cb

                prev_tf32_probe = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    cap_fp, y_fp_true, moe_in_fp_list, _merge_in_fp_list = capture_layer_inputs(
                        layer_mod,
                        samples_fp_p,
                        set(selected_p.keys()),
                        device=exec_dev,
                        head_loader_fn=head_loader_p,
                        head_devices=enc_devices if len(enc_devices) > 1 else None,
                        on_head_loaded=on_head_probe,
                    )
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32_probe

                core_probe_items = [
                    (local_mod, selected_p[local_mod][0], selected_p[local_mod][1], cap_fp.pop(local_mod))
                    for local_mod in sorted(selected_p.keys())
                ]
                if len(probe_cuda_workers) > 1 and len(core_probe_items) > 1:
                    q_core_p: queue.Queue[tuple[str, str, torch.Tensor, list[torch.Tensor]]] = queue.Queue()
                    for item in core_probe_items:
                        q_core_p.put(item)
                    core_p_out: dict[str, dict[str, Any]] = {}
                    core_p_lock = threading.Lock()
                    core_p_abort = threading.Event()
                    core_p_errs: list[BaseException] = []

                    def _core_probe_worker(gdev: torch.device) -> None:
                        try:
                            with torch.cuda.device(gdev):
                                while not core_p_abort.is_set():
                                    try:
                                        _lm, ck_i, tensor_i, inputs_i = q_core_p.get_nowait()
                                    except queue.Empty:
                                        return
                                    h_i = compute_linear_hessian_only(inputs_i, device=gdev)
                                    rec_i = probe_core_linear_sensitivity(
                                        tensor_i,
                                        h_i,
                                        rot_in_max=rot_in_max,
                                        beam=8,
                                        device=gdev,
                                        interop=interop,
                                    )
                                    del h_i, inputs_i
                                    with core_p_lock:
                                        core_p_out[ck_i] = rec_i
                                    if gdev != exec_dev:
                                        torch.cuda.empty_cache()
                        except BaseException as exc:
                            core_p_abort.set()
                            with core_p_lock:
                                core_p_errs.append(exc)

                    c_threads = [
                        threading.Thread(
                            target=_core_probe_worker, args=(gd,), name=f"magi2-core-probe-gpu{gd.index}", daemon=True
                        )
                        for gd in probe_cuda_workers[: len(core_probe_items)]
                    ]
                    started_ct: list[threading.Thread] = []
                    try:
                        for t in c_threads:
                            t.start()
                            started_ct.append(t)
                        for t in started_ct:
                            t.join()
                    except BaseException:
                        core_p_abort.set()
                        raise
                    finally:
                        for t in started_ct:
                            t.join()
                    if core_p_errs:
                        raise core_p_errs[0]
                    sensitivity_stats.update(core_p_out)
                else:
                    for _lm, ck, tensor, inputs_i in core_probe_items:
                        h_mat = compute_linear_hessian_only(inputs_i, device=exec_dev)
                        sensitivity_stats[ck] = probe_core_linear_sensitivity(
                            tensor, h_mat, rot_in_max=rot_in_max, beam=8, device=probe_dev, interop=interop
                        )
                        del h_mat, inputs_i
                del core_probe_items

                if is_moe_layer:
                    d_head = config.moe_d_head
                    d_exp = config.moe.expert_intermediate_size
                    for role_name, recs, n_r, k_r in (
                        ("w13", sens_w13_recs, 2 * d_exp, d_head),
                        ("w2", sens_w2_recs, d_head, d_exp),
                    ):
                        valid_recs = [r for r in recs if r is not None]
                        if not valid_recs:
                            raise RuntimeError(f"Probe-only MoE layer {l_idx} {role_name} returned no head records")
                        err_lo = sum(float(r["err_low"]) for r in valid_recs) / len(valid_recs)
                        err_hi = sum(float(r["err_high"]) for r in valid_recs) / len(valid_recs)
                        total_rows = int(h_cnt) * int(config.moe.num_experts) * int(n_r)
                        sensitivity_stats[moe_bank_code_key(l_idx, role_name)] = {
                            "numel": int(total_rows * int(k_r)),
                            "shape": [int(total_rows), int(k_r)],
                            "rot_in": int(select_rot_in(k_r, rot_in_max)),
                            "rot_out": 1,
                            "err_low": err_lo,
                            "err_high": err_hi,
                            "sensitivity": max(0.0, err_lo - err_hi),
                            "low_code": "fq1p75",
                            "high_code": "fq4",
                            "probed_experts": len(valid_recs),
                        }
                    del sens_w13_recs, sens_w2_recs

                samples_fp_p = [
                    Block0CalibrationSample(
                        y_fp,
                        s_fp.rope,
                        s_fp.modality,
                        s_fp.valid,
                        s_fp.sigma_video,
                        s_fp.sigma_audio,
                        local_attn_spec=s_fp.local_attn_spec,
                    )
                    for s_fp, y_fp in zip(samples_fp_p, y_fp_true)
                ]
                del cap_fp, y_fp_true, moe_in_fp_list, _merge_in_fp_list, layer_mod
                if exec_dev.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                for local_mod in sorted(selected_p.keys()):
                    ck, tensor = selected_p[local_mod]
                    sensitivity_stats[ck] = probe_core_linear_sensitivity(
                        tensor, None, rot_in_max=rot_in_max, device=probe_dev, interop=interop
                    )
                if is_moe_layer:
                    h_cnt = config.moe.num_heads
                    d_head = config.moe_d_head
                    d_exp = config.moe.expert_intermediate_size
                    sens_w13_w = []
                    sens_w2_w = []
                    for h_idx in range(h_cnt):
                        w13_h, w2_h = extract_canonical_head_experts_from_weight_map(wmap, l_idx, h_idx, config)
                        sens_w13_w.append(w13_h[0].detach().cpu().clone())
                        sens_w2_w.append(w2_h[0].detach().cpu().clone())
                        del w13_h, w2_h
                    sensitivity_stats[moe_bank_code_key(l_idx, "w13")] = probe_moe_bank_sensitivity(
                        sens_w13_w,
                        None,
                        total_heads=h_cnt,
                        total_experts=config.moe.num_experts,
                        n_out=2 * d_exp,
                        k_in=d_head,
                        rot_in_max=rot_in_max,
                        device=probe_dev,
                        interop=interop,
                    )
                    sensitivity_stats[moe_bank_code_key(l_idx, "w2")] = probe_moe_bank_sensitivity(
                        sens_w2_w,
                        None,
                        total_heads=h_cnt,
                        total_experts=config.moe.num_experts,
                        n_out=d_head,
                        k_in=d_exp,
                        rot_in_max=rot_in_max,
                        device=probe_dev,
                        interop=interop,
                    )
                    del sens_w13_w, sens_w2_w

            del canon_core, selected_p
            if probe_rdir is not None and probe_fp_sig is not None:
                saved_h_sha: Optional[str] = None
                if use_calib_p and samples_fp_p is not None and l_idx + 1 < config.num_layers:
                    saved_h, saved_h_sha = _save_calib_hidden_state(probe_rdir, l_idx, samples_fp_p, None, pure_ldlq=True)
                    probe_owned_files.add(saved_h.name)
                _atomic_write_json(
                    {
                        "fingerprint": probe_fp_sig,
                        "last_completed_layer": int(l_idx),
                        "calib_hidden_sha256": saved_h_sha,
                        "sensitivity_stats": sensitivity_stats,
                        "owned_files": sorted(probe_owned_files),
                    },
                    probe_rdir / _RESUME_STATE_NAME,
                )
                if l_idx > 0:
                    _unlink_calib_hidden_files(probe_rdir, l_idx - 1)
            logging.info(
                "Probe-only layer %02d/%02d done in %.1fs (total entries=%d)",
                l_idx + 1,
                config.num_layers,
                time.perf_counter() - layer_t0,
                len(sensitivity_stats),
            )

        sens_out = Path(save_sensitivity_path)
        _validate_auxiliary_output_path(src, sens_out, overwrite=overwrite, label="save_sensitivity_path")
        sens_out.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(
            {
                "variant": config.variant,
                "mode": probe_mode,
                "probe_approximation": probe_approx,
                "gptaq_alpha": float(gptaq_alpha),
                "layer_stats": sensitivity_stats,
            },
            sens_out,
        )
        if probe_rdir is not None and probe_rdir.is_dir():
            for li_clean in range(config.num_layers):
                probe_owned_files.add(_calib_hidden_filename(li_clean))
                probe_owned_files.add(_calib_hidden_legacy_filename(li_clean))
            _cleanup_owned_resume_files(
                probe_rdir,
                sorted(probe_owned_files),
                remove_dir_if_empty=True,
                kind="probe",
            )
        logging.info(
            "Probe-only sensitivity finished in %.1fs (%d entries, mode=%s) -> %s",
            time.perf_counter() - started_probe,
            len(sensitivity_stats),
            probe_mode,
            sens_out,
        )
        return {
            "dry_run": False,
            "probe_only": True,
            "mode": probe_mode,
            "sensitivity_path": str(sens_out),
            "entries": len(sensitivity_stats),
            "plan": plan,
        }

    dst.parent.mkdir(parents=True, exist_ok=True)
    lock_fd, lock_path = _acquire_destination_lock(dst)
    staging_dir: Optional[Path] = None
    preserve_staging_on_abort = False
    resume_fp_sig: Optional[str] = None
    started = time.perf_counter()

    try:
        # Re-validate destination under the exclusive lock before creating staging dir.
        _validate_output_destination(src, dst, overwrite=(overwrite or resuming_published_local))
        owned_resume_files: set[str] = {_RESUME_STATE_NAME}
        owned_resume_identities: dict[str, list[int]] = {}
        if resume_dir is not None:
            preserve_staging_on_abort = True
            staging_dir = _claim_owned_resume_dir(
                src,
                dst,
                Path(resume_dir),
                kind="quantize",
                aux_outputs=(
                    ([Path(save_sensitivity_path)] if save_sensitivity_path is not None else [])
                    + [Path(p) for p in extra_output_files]
                ),
            )
            _cleanup_stray_resume_temps(staging_dir)
            resume_fp_sig = _compute_resume_fingerprint(
                config=config,
                preset=preset,
                rot_in_max=rot_in_max,
                starts=starts,
                gptaq_alpha=gptaq_alpha,
                gptaq_w2=gptaq_w2,
                min_tokens_shrink=min_tokens_shrink,
                probe_only=False,
                resolved_code_map=resolved_code_map,
                wmap=wmap,
                calib_samples_path=calib_samples_path,
                calib_samples=calib_samples,
                source_dir=src,
                collect_sensitivity=(save_sensitivity_path is not None),
            )
        else:
            staging_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}.staging-", dir=str(dst.parent)))

        by_layer: dict[int, list[str]] = defaultdict(list)
        non_layer_keys: list[str] = []
        for k in sorted(wmap.keys()):
            l_idx, _ = parse_layer_key(k)
            if l_idx is None:
                non_layer_keys.append(k)
            else:
                by_layer[l_idx].append(k)

        core_part_paths: list[Path] = []
        raw_non_layer = _load_keys_subset(wmap, non_layer_keys)
        canon_non_layer = canonicalize_core_layer_state_dict(raw_non_layer, config.variant)
        del raw_non_layer

        samples_fp: Optional[list[Block0CalibrationSample]] = None
        samples_q: Optional[list[Block0CalibrationSample]] = None
        if calib_samples is not None:
            samples_fp = list(calib_samples)
            samples_q = list(calib_samples)
        elif calib_samples_path is not None:
            samples_fp = _load_calibration_bundle(Path(calib_samples_path), config, canon_non_layer, device=exec_dev)
            samples_q = list(samples_fp)
        if samples_fp:
            _validate_calib_samples_for_config(samples_fp, config)
            actual_tokens = sum(int(s.hidden.shape[0]) for s in samples_fp)
            actual_max_sample = max(int(s.hidden.shape[0]) for s in samples_fp)
            plan = estimate_quantized_plan(
                config,
                preset_name,
                expert_code_override=expert_code,
                calib_tokens=actual_tokens,
                max_sample_tokens=actual_max_sample,
                rot_in_max=rot_in_max,
                num_workers=resolved_workers,
                source_dtypes=source_core_dtypes,
                interop=interop,
            )

        non_layer_part = staging_dir / ".core_part_non_layer.safetensors"
        use_gptaq = samples_fp is not None and samples_q is not None and len(samples_fp) > 0
        pure_ldlq = use_gptaq and (float(gptaq_alpha) == 0.0)
        moe_shards_meta: list[dict[str, Any]] = []
        quant_layers_stats: dict[str, Any] = {
            "core_fitq2_linears": 0,
            "moe_layers": 0,
            "mode": ("ldlq" if pure_ldlq else "gptaq") if use_gptaq else "rtn",
        }
        start_layer = 0
        already_merged_and_verified = False
        already_published_local = False
        saved_sens_out_sha256: Optional[str] = None
        staged_manifest_sha256: Optional[str] = None
        core_part_sizes: dict[str, int] = {}
        core_part_sha256: dict[str, str] = {}

        def _record_owned_artifact(name: str, path_obj: Optional[Path] = None) -> None:
            sname = str(name)
            if not _is_allowed_magi2_owned_artifact(sname):
                return
            owned_resume_files.add(sname)
            if staging_dir is not None:
                ident = _stat_file_identity(path_obj if path_obj is not None else (staging_dir / sname))
                if ident is not None:
                    owned_resume_identities[sname] = ident

        def _refresh_owned_identities() -> dict[str, list[int]]:
            if staging_dir is not None:
                for fn in list(owned_resume_files):
                    if fn not in owned_resume_identities:
                        ident = _stat_file_identity(staging_dir / fn)
                        if ident is not None:
                            owned_resume_identities[fn] = ident
            return dict(owned_resume_identities)

        if resume_dir is not None and (staging_dir / _RESUME_STATE_NAME).exists():
            state_file_p = staging_dir / _RESUME_STATE_NAME
            rstate = _read_json_nofollow(state_file_p)
            if not isinstance(rstate, dict):
                raise ValueError(f"Corrupted resume state file: {state_file_p}")
            if rstate.get("fingerprint") != resume_fp_sig:
                raise ValueError(
                    f"Resume directory {staging_dir} belongs to a different quantization config "
                    f"(fingerprint mismatch). Delete it or pass a fresh --resume-dir."
                )
            if isinstance(rstate.get("owned_files"), list):
                owned_resume_files.update(
                    str(fn) for fn in rstate["owned_files"] if _is_allowed_magi2_owned_artifact(str(fn))
                )
            if isinstance(rstate.get("owned_identities"), dict):
                for k_id, v_id in rstate["owned_identities"].items():
                    if (
                        _is_allowed_magi2_owned_artifact(str(k_id))
                        and isinstance(v_id, list)
                        and len(v_id) == 2
                        and all(isinstance(x, int) and not isinstance(x, bool) for x in v_id)
                    ):
                        owned_resume_identities[str(k_id)] = [int(v_id[0]), int(v_id[1])]
            # Record the verified current inode of `resume_state.json` itself (its previous write replaced it).
            _record_owned_artifact(_RESUME_STATE_NAME, state_file_p)
            if isinstance(rstate.get("sensitivity_out_sha256"), str):
                saved_sens_out_sha256 = str(rstate["sensitivity_out_sha256"])
            if isinstance(rstate.get("staged_manifest_sha256"), str):
                staged_manifest_sha256 = str(rstate["staged_manifest_sha256"])
            phase = str(rstate.get("phase", "layers"))
            recovered_published_from_rename_window = (
                phase in ("publishing_local", "merged_and_verified")
                and _dst_matches_resume_manifest(rstate)
            )
            if phase == "published_local" or recovered_published_from_rename_window:
                # Recover directly from the already-published local checkpoint under exclusive locks
                # (including crashes between `os.rename(..., dst)` and writing `phase="published_local"`!).
                if not dst.is_dir() or dst.is_symlink():
                    raise ValueError(
                        f"Resume state is in {phase} phase, but destination {dst} is missing or a symlink"
                    )
                pub_dir_rec = rstate.get("published_dir")
                if isinstance(pub_dir_rec, str) and pub_dir_rec and pub_dir_rec != str(dst.resolve()):
                    raise ValueError(
                        f"Resume {phase} dir mismatch ({pub_dir_rec!r} != {str(dst.resolve())!r})"
                    )
                man_dst = dst / MANIFEST_NAME
                if not man_dst.is_file() or man_dst.is_symlink():
                    raise ValueError(f"Published destination {dst} missing regular {MANIFEST_NAME}")
                exp_man_sha = str(
                    rstate.get("published_manifest_sha256")
                    or rstate.get("staged_manifest_sha256")
                    or ""
                )
                if not exp_man_sha or sha256_file(man_dst) != exp_man_sha:
                    raise ValueError(
                        f"Published destination {dst} manifest SHA-256 mismatch against {phase} resume state"
                    )
                rep_pub = verify_manifest(dst, verify_hashes=True)
                if not rep_pub["ok"]:
                    raise ValueError(
                        f"Published destination {dst} failed full manifest verification: {rep_pub['errors']}"
                    )
                validate_checkpoint_structure(dst, interop=interop)
                pub_man = _read_json_nofollow(man_dst)
                dst_resolved = dst.resolve()
                for vm in sorted(pub_man.get("moe_shards", []), key=lambda m: int(m["layer_idx"])):
                    li_v = int(vm["layer_idx"])
                    expected_fn = moe_shard_name(li_v)
                    if str(vm.get("file", "")) != expected_fn:
                        raise ValueError(f"Published manifest non-canonical shard {vm.get('file')!r} != {expected_fn!r}")
                    sp = dst / expected_fn
                    if sp.is_symlink() or not sp.is_file() or sp.parent.resolve() != dst_resolved:
                        raise ValueError(f"Published destination invalid/symlinked shard {sp}")
                    moe_shards_meta.append(dict(vm))
                    if on_moe_shard_written is not None:
                        on_moe_shard_written(li_v, sp, dict(vm))
                if isinstance(rstate.get("quant_layers_stats"), dict):
                    quant_layers_stats.update(rstate["quant_layers_stats"])
                if sensitivity_stats is not None and isinstance(rstate.get("sensitivity_stats"), dict):
                    sensitivity_stats.update(rstate["sensitivity_stats"])
                already_merged_and_verified = True
                already_published_local = True
                start_layer = config.num_layers
                if phase != "published_local":
                    # Promote crash-window state to durable `published_local` and drop hardlink aliases safely.
                    _atomic_write_json(
                        {
                            "phase": "published_local",
                            "fingerprint": resume_fp_sig,
                            "last_completed_layer": int(config.num_layers - 1),
                            "published_dir": str(dst.resolve()),
                            "published_manifest_sha256": exp_man_sha,
                            "quant_layers_stats": quant_layers_stats,
                            "sensitivity_stats": sensitivity_stats if sensitivity_stats is not None else {},
                            "sensitivity_out_sha256": saved_sens_out_sha256,
                            "owned_files": sorted(owned_resume_files),
                            "owned_identities": _refresh_owned_identities(),
                        },
                        staging_dir / _RESUME_STATE_NAME,
                    )
                    _record_owned_artifact(_RESUME_STATE_NAME)
                logging.info(
                    "Resuming from published_local checkpoint %s directly to post-publish verification/upload (0 layers re-encoded)",
                    dst,
                )
                del canon_non_layer
            elif phase in ("merged_and_verified", "publishing_local"):
                rep_prev = verify_manifest(staging_dir, verify_hashes=True)
                if not rep_prev["ok"]:
                    raise ValueError(
                        f"Resume directory {staging_dir} in {phase} phase failed manifest verification: {rep_prev['errors']}"
                    )
                validate_checkpoint_structure(staging_dir, interop=interop)
                # Derive canonical MoE shard metadata EXCLUSIVELY from the verified manifest and cross-check
                # `resume_state.json` so stale/malformed resume metadata can never omit or redirect shards!
                verified_manifest = _read_json_nofollow(staging_dir / MANIFEST_NAME)
                staged_manifest_sha256 = sha256_file(staging_dir / MANIFEST_NAME)
                verified_moe_entries = sorted(
                    verified_manifest.get("moe_shards", []), key=lambda m: int(m["layer_idx"])
                )
                canonical_moe_list: list[dict[str, Any]] = []
                manifest_by_layer: dict[int, tuple[str, int, str]] = {}
                for vm in verified_moe_entries:
                    li_v = int(vm["layer_idx"])
                    expected_fname = moe_shard_name(li_v)
                    actual_fname = str(vm.get("file", ""))
                    if actual_fname != expected_fname:
                        raise ValueError(
                            f"Verified manifest has non-canonical MoE shard filename {actual_fname!r} != {expected_fname!r}"
                        )
                    canonical_moe_list.append(dict(vm))
                    manifest_by_layer[li_v] = (expected_fname, int(vm["bytes"]), str(vm["sha256"]))
                saved_moe_raw = rstate.get("moe_shards_meta")
                if not isinstance(saved_moe_raw, list):
                    raise ValueError(
                        f"Resume state {staging_dir / _RESUME_STATE_NAME} missing valid moe_shards_meta list for merged_and_verified phase"
                    )
                saved_by_layer: dict[int, tuple[str, int, str]] = {}
                for sm in saved_moe_raw:
                    if not isinstance(sm, dict) or "layer_idx" not in sm or "file" not in sm:
                        raise ValueError(f"Malformed moe_shards_meta entry in resume state: {sm!r}")
                    li_s = int(sm["layer_idx"])
                    if li_s in saved_by_layer:
                        raise ValueError(f"Duplicate moe_shards_meta entry for layer_idx={li_s} in resume state")
                    fn_s = str(sm["file"])
                    if fn_s != moe_shard_name(li_s):
                        raise ValueError(
                            f"Resume state has non-canonical MoE shard filename {fn_s!r} != {moe_shard_name(li_s)!r}"
                        )
                    saved_by_layer[li_s] = (fn_s, int(sm.get("bytes", -1)), str(sm.get("sha256", "")))
                if saved_by_layer != manifest_by_layer:
                    raise ValueError(
                        f"Resume state moe_shards_meta disagrees with verified manifest in {staging_dir} "
                        f"(resume_layers={sorted(saved_by_layer.keys())}, manifest_layers={sorted(manifest_by_layer.keys())})"
                    )
                staging_resolved = staging_dir.resolve()
                for vm in canonical_moe_list:
                    moe_shards_meta.append(vm)
                    sp = staging_dir / str(vm["file"])
                    if sp.is_symlink() or not sp.is_file() or sp.parent.resolve() != staging_resolved:
                        raise ValueError(f"Verified manifest shard {sp} is missing or a symlink")
                    owned_resume_files.add(str(vm["file"]))
                    if on_moe_shard_written is not None:
                        on_moe_shard_written(int(vm["layer_idx"]), sp, dict(vm))
                if isinstance(rstate.get("quant_layers_stats"), dict):
                    quant_layers_stats.update(rstate["quant_layers_stats"])
                if sensitivity_stats is not None and isinstance(rstate.get("sensitivity_stats"), dict):
                    sensitivity_stats.update(rstate["sensitivity_stats"])
                if isinstance(rstate.get("core_part_sizes"), dict):
                    for cp_name in rstate["core_part_sizes"]:
                        if _is_allowed_magi2_owned_artifact(str(cp_name)):
                            owned_resume_files.add(str(cp_name))
                owned_resume_files.update({CORE_SHARD_NAME, "config.json", MANIFEST_NAME})
                already_merged_and_verified = True
                start_layer = config.num_layers
                logging.info(
                    "Resuming verified merged checkpoint directly to publication from %s (0 layers re-encoded)",
                    staging_dir,
                )
                del canon_non_layer
            else:
                last_done = int(rstate.get("last_completed_layer", -1))
                if not (-1 <= last_done < config.num_layers):
                    raise ValueError(f"Corrupt resume state in {staging_dir}: invalid last_completed_layer={last_done}")
                saved_sizes = rstate.get("core_part_sizes", {})
                saved_sha256 = rstate.get("core_part_sha256", {})
                if (
                    non_layer_part.is_symlink()
                    or not non_layer_part.is_file()
                    or non_layer_part.name not in saved_sizes
                    or int(non_layer_part.stat().st_size) != int(saved_sizes[non_layer_part.name])
                    or non_layer_part.name not in saved_sha256
                    or sha256_file(non_layer_part) != str(saved_sha256[non_layer_part.name])
                ):
                    raise ValueError(f"Resume state corrupt: missing, symlinked, or hash/size-mismatched {non_layer_part}")
                core_part_paths.append(non_layer_part)
                core_part_sizes[non_layer_part.name] = int(non_layer_part.stat().st_size)
                core_part_sha256[non_layer_part.name] = str(saved_sha256[non_layer_part.name])
                owned_resume_files.add(non_layer_part.name)

                raw_moe_list = rstate.get("moe_shards_meta", [])
                if not isinstance(raw_moe_list, list):
                    raise ValueError(f"Resume state corrupt: moe_shards_meta must be a list in {staging_dir}")
                saved_moe_by_layer: dict[int, dict[str, Any]] = {}
                for m_entry in raw_moe_list:
                    if not isinstance(m_entry, dict) or "layer_idx" not in m_entry or "file" not in m_entry:
                        raise ValueError(f"Resume state corrupt: malformed moe_shards_meta entry {m_entry!r}")
                    li_m = int(m_entry["layer_idx"])
                    if li_m in saved_moe_by_layer:
                        raise ValueError(f"Resume state corrupt: duplicate moe_shards_meta for layer {li_m}")
                    expected_fn_m = moe_shard_name(li_m)
                    actual_fn_m = str(m_entry["file"])
                    if actual_fn_m != expected_fn_m:
                        raise ValueError(
                            f"Resume state corrupt: non-canonical MoE shard filename {actual_fn_m!r} != {expected_fn_m!r}"
                        )
                    saved_moe_by_layer[li_m] = dict(m_entry)

                staging_resolved = staging_dir.resolve()
                verified_resumed_moe: list[tuple[int, Path, dict[str, Any]]] = []
                for prev_l in range(last_done + 1):
                    lp = staging_dir / f".core_part_layer_{prev_l:02d}.safetensors"
                    if (
                        lp.is_symlink()
                        or not lp.is_file()
                        or lp.name not in saved_sizes
                        or int(lp.stat().st_size) != int(saved_sizes[lp.name])
                        or lp.name not in saved_sha256
                        or sha256_file(lp) != str(saved_sha256[lp.name])
                    ):
                        raise ValueError(f"Resume state corrupt: missing, symlinked, or hash/size-mismatched {lp}")
                    core_part_paths.append(lp)
                    core_part_sizes[lp.name] = int(lp.stat().st_size)
                    core_part_sha256[lp.name] = str(saved_sha256[lp.name])
                    owned_resume_files.add(lp.name)
                    if config.moe.enabled and prev_l in config.moe.moe_layers:
                        if prev_l not in saved_moe_by_layer:
                            raise ValueError(f"Resume state corrupt: missing MoE metadata for completed layer {prev_l}")
                        sm = saved_moe_by_layer[prev_l]
                        expected_fn_l = moe_shard_name(prev_l)
                        if str(sm["file"]) != expected_fn_l:
                            raise ValueError(
                                f"Resume state corrupt: non-canonical MoE shard {sm['file']!r} != {expected_fn_l!r}"
                            )
                        sp = staging_dir / expected_fn_l
                        if sp.is_symlink():
                            raise ValueError(f"Resume state corrupt: refusing symlinked MoE shard {sp}")
                        if not sp.is_file() or sp.parent.resolve() != staging_resolved:
                            raise ValueError(f"Resume state corrupt: MoE shard {sp} missing or escapes staging_dir")
                        st_sp = os.stat(sp, follow_symlinks=False)
                        if not stat.S_ISREG(st_sp.st_mode):
                            raise ValueError(f"Resume state corrupt: MoE shard {sp} is not a regular file")
                        if int(st_sp.st_size) != int(sm["bytes"]) or sha256_file(sp) != str(sm["sha256"]):
                            raise ValueError(f"Resume state corrupt: MoE shard {sp} failed size/SHA-256 verification")
                        moe_shards_meta.append(sm)
                        owned_resume_files.add(expected_fn_l)
                        verified_resumed_moe.append((prev_l, sp, dict(sm)))

                if isinstance(rstate.get("quant_layers_stats"), dict):
                    quant_layers_stats.update(rstate["quant_layers_stats"])
                if sensitivity_stats is not None and isinstance(rstate.get("sensitivity_stats"), dict):
                    sensitivity_stats.update(rstate["sensitivity_stats"])
                if use_gptaq and last_done >= 0 and last_done + 1 < config.num_layers:
                    assert samples_q is not None
                    samples_q, samples_fp = _restore_calib_hidden_state(
                        staging_dir,
                        last_done,
                        samples_q,
                        samples_fp,
                        pure_ldlq=pure_ldlq,
                        expected_sha256=rstate.get("calib_hidden_sha256"),
                        require_sha256=True,
                    )
                # Invoke upload callbacks ONLY AFTER ALL resumed parts, shards, and activation snapshots validate!
                if on_moe_shard_written is not None:
                    for prev_l, sp, sm_dict in verified_resumed_moe:
                        on_moe_shard_written(prev_l, sp, sm_dict)
                start_layer = last_done + 1
                logging.info(
                    "Resuming quantization from layer %02d/%02d (%d completed layers verified in %s)",
                    start_layer + 1 if start_layer < config.num_layers else config.num_layers,
                    config.num_layers,
                    start_layer,
                    staging_dir,
                )
                del canon_non_layer
        else:
            nl_sha, nl_sz = _atomic_save_safetensors(canon_non_layer, non_layer_part)
            core_part_paths.append(non_layer_part)
            core_part_sizes[non_layer_part.name] = int(nl_sz)
            core_part_sha256[non_layer_part.name] = nl_sha
            _record_owned_artifact(non_layer_part.name, non_layer_part)
            del canon_non_layer
            if resume_dir is not None and resume_fp_sig is not None:
                _atomic_write_json(
                    {
                        "phase": "layers",
                        "fingerprint": resume_fp_sig,
                        "last_completed_layer": -1,
                        "core_part_sizes": core_part_sizes,
                        "core_part_sha256": core_part_sha256,
                        "moe_shards_meta": [],
                        "quant_layers_stats": quant_layers_stats,
                        "sensitivity_stats": sensitivity_stats if sensitivity_stats is not None else {},
                        "owned_files": sorted(owned_resume_files),
                        "owned_identities": _refresh_owned_identities(),
                    },
                    staging_dir / _RESUME_STATE_NAME,
                )
                _record_owned_artifact(_RESUME_STATE_NAME)

        def _checkpoint_layer_progress(done_layer_idx: int) -> None:
            if resume_dir is None or resume_fp_sig is None:
                return
            saved_h_sha: Optional[str] = None
            if use_gptaq and samples_q is not None and done_layer_idx + 1 < config.num_layers:
                saved_h, saved_h_sha = _save_calib_hidden_state(
                    staging_dir, done_layer_idx, samples_q, samples_fp, pure_ldlq=pure_ldlq
                )
                _record_owned_artifact(saved_h.name, saved_h)
            for cp_p in core_part_paths:
                _record_owned_artifact(cp_p.name, cp_p)
            for sm_item in moe_shards_meta:
                _record_owned_artifact(str(sm_item["file"]))
            _atomic_write_json(
                {
                    "phase": "layers",
                    "fingerprint": resume_fp_sig,
                    "last_completed_layer": int(done_layer_idx),
                    "calib_hidden_sha256": saved_h_sha,
                    "core_part_sizes": core_part_sizes,
                    "core_part_sha256": core_part_sha256,
                    "moe_shards_meta": moe_shards_meta,
                    "quant_layers_stats": quant_layers_stats,
                    "sensitivity_stats": sensitivity_stats if sensitivity_stats is not None else {},
                    "owned_files": sorted(owned_resume_files),
                    "owned_identities": _refresh_owned_identities(),
                },
                staging_dir / _RESUME_STATE_NAME,
            )
            _record_owned_artifact(_RESUME_STATE_NAME)
            if done_layer_idx > 0:
                _unlink_calib_hidden_files(staging_dir, done_layer_idx - 1)

        for l_idx in range(start_layer, config.num_layers):
            layer_t0 = time.perf_counter()
            l_keys = by_layer.get(l_idx, [])
            core_keys = [k for k in l_keys if not is_routed_expert_key(k)]
            exp_keys = [k for k in l_keys if is_routed_expert_key(k)]
            is_moe_layer = bool(config.moe.enabled and l_idx in config.moe.moe_layers)
            if is_moe_layer and not exp_keys:
                raise ValueError(f"MoE layer {l_idx} has no routed expert keys in source index")
            layer_code_w13 = (
                resolved_code_map.get(moe_bank_code_key(l_idx, "w13"), preset.expert_code)
                if resolved_code_map is not None
                else preset.expert_code
            )
            layer_code_w2 = (
                resolved_code_map.get(moe_bank_code_key(l_idx, "w2"), preset.expert_code)
                if resolved_code_map is not None
                else preset.expert_code
            )

            raw_core = _load_keys_subset(wmap, core_keys)
            canon_core = canonicalize_core_layer_state_dict(raw_core, config.variant)
            del raw_core
            layer_core_out: dict[str, torch.Tensor] = {}

            if use_gptaq:
                assert samples_fp is not None and samples_q is not None
                prefix_l = f"block.layers.{l_idx}."
                layer_mod = _load_single_layer_core_strict(config, l_idx, canon_core, dtype=torch.bfloat16)

                selected: dict[str, tuple[str, torch.Tensor, str]] = {}
                for ck, tensor in canon_core.items():
                    sel = select_core_linear_code(ck, tuple(tensor.shape), config, preset, code_map=resolved_code_map)
                    if sel is None:
                        layer_core_out[ck] = tensor
                    else:
                        local_mod = ck[len(prefix_l) : -len(".weight")]
                        selected[local_mod] = (ck, tensor, sel)

                head_loader = (
                    (lambda h_idx, _l=l_idx: extract_canonical_head_experts_from_weight_map(wmap, _l, h_idx, config))
                    if is_moe_layer
                    else None
                )

                # 1. Capture TRUE unquantized BF16 teacher trajectory ONLY when gptaq_alpha > 0!
                # When gptaq_alpha == 0.0 (pure Sequential Block LDLQ), C is identically zero so we skip
                # the dense BF16 expert teacher pass entirely (0 extra BF16 expert passes, half RAM!).
                if pure_ldlq:
                    cap_fp: dict[str, list[torch.Tensor]] = {}
                    y_fp_true: list[torch.Tensor] = []
                    moe_in_fp_list: list[torch.Tensor] = []
                    merge_in_fp_list: list[torch.Tensor] = []
                else:
                    cap_fp, y_fp_true, moe_in_fp_list, merge_in_fp_list = capture_layer_inputs(
                        layer_mod, samples_fp, set(selected.keys()), device=exec_dev, head_loader_fn=head_loader
                    )

                # 2. Causal stage-1: attention.linear_qkv (0 SDPA) -> attention.linear_proj (1 single SDPA!)
                #    Then compute & cache post-attention residual ONCE for all subsequent MLP/MoE/propagation stages!
                post_attn_cache: Optional[
                    list[tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]]
                ] = None

                if "attention.linear_qkv" in selected:
                    qkv_in_list = _capture_qkv_inputs(
                        layer_mod, samples_q, exec_dev, devices=enc_devices, interop=interop
                    )
                    ck, tensor, code = selected["attention.linear_qkv"]
                    if pure_ldlq:
                        h_mat = compute_linear_hessian_only(qkv_in_list, device=exec_dev, devices=enc_devices)
                        c_mat = None
                    else:
                        st = compute_linear_stats_from_pairs(cap_fp.pop("attention.linear_qkv"), qkv_in_list)
                        h_mat, c_mat = st.normalized()
                        del st
                    if sensitivity_stats is not None:
                        sensitivity_stats[ck] = probe_core_linear_sensitivity(
                            tensor, h_mat, rot_in_max=rot_in_max, device=enc_dev or exec_dev, interop=interop
                        )
                    _quantize_and_record_core_linear(
                        layer_core_out,
                        layer_mod,
                        ck,
                        "attention.linear_qkv",
                        tensor,
                        code,
                        h_mat=h_mat,
                        c_mat=c_mat,
                        rot_in_max=rot_in_max,
                        beam=preset.core_beam,
                        starts=starts,
                        gptaq_alpha=gptaq_alpha,
                        enc_dev=enc_dev,
                        exec_dev=exec_dev,
                        interop=interop,
                    )
                    del qkv_in_list, h_mat, c_mat
                    quant_layers_stats["core_fitq2_linears"] += 1

                if "attention.linear_proj" in selected:
                    proj_in_list, attn_mhc_cache = _capture_proj_inputs_and_attn_state(
                        layer_mod, samples_q, exec_dev, devices=enc_devices, interop=interop
                    )
                    ck, tensor, code = selected["attention.linear_proj"]
                    if pure_ldlq:
                        h_mat = compute_linear_hessian_only(proj_in_list, device=exec_dev, devices=enc_devices)
                        c_mat = None
                    else:
                        st = compute_linear_stats_from_pairs(cap_fp.pop("attention.linear_proj"), proj_in_list)
                        h_mat, c_mat = st.normalized()
                        del st
                    if sensitivity_stats is not None:
                        sensitivity_stats[ck] = probe_core_linear_sensitivity(
                            tensor, h_mat, rot_in_max=rot_in_max, device=enc_dev or exec_dev, interop=interop
                        )
                    _quantize_and_record_core_linear(
                        layer_core_out,
                        layer_mod,
                        ck,
                        "attention.linear_proj",
                        tensor,
                        code,
                        h_mat=h_mat,
                        c_mat=c_mat,
                        rot_in_max=rot_in_max,
                        beam=preset.core_beam,
                        starts=starts,
                        gptaq_alpha=gptaq_alpha,
                        enc_dev=enc_dev,
                        exec_dev=exec_dev,
                        interop=interop,
                    )
                    del h_mat, c_mat
                    quant_layers_stats["core_fitq2_linears"] += 1
                    post_attn_cache = _build_post_attn_cache_from_proj_inputs(
                        layer_mod,
                        samples_q,
                        proj_in_list,
                        attn_mhc_cache,
                        exec_dev,
                        devices=enc_devices,
                        interop=interop,
                    )
                    del proj_in_list, attn_mhc_cache
                elif selected or is_moe_layer:
                    post_attn_cache = _build_post_attn_cache_direct(
                        layer_mod, samples_q, exec_dev, devices=enc_devices, interop=interop
                    )

                t_attn_done = time.perf_counter()

                # 3. Causal stage-2: MLP pre-MoE (`split_linear`, `shared_gate_up_proj`, or dense `gate_up_proj`)
                #    All `mid_names` share the exact same `x_norm_list`: compute H ONCE & quantize in parallel!
                post_stage_names = {"mlp.merge_linear", "mlp.shared_down_proj", "mlp.down_proj"}
                mid_names = {n for n in selected if not n.startswith("attention.") and n not in post_stage_names}
                if mid_names:
                    assert post_attn_cache is not None
                    x_norm_list = [entry[4] for entry in post_attn_cache]
                    h_mid_shared: Optional[torch.Tensor] = (
                        compute_linear_hessian_only(x_norm_list, device=exec_dev, devices=enc_devices)
                        if pure_ldlq
                        else None
                    )
                    mid_jobs: list[tuple[str, str, torch.Tensor, str, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
                    for local_mod in sorted(mid_names):
                        ck, tensor, code = selected[local_mod]
                        if pure_ldlq:
                            h_mat = h_mid_shared
                            c_mat = None
                        else:
                            st = compute_linear_stats_from_pairs(cap_fp.pop(local_mod), x_norm_list)
                            h_mat, c_mat = st.normalized()
                            del st
                        if sensitivity_stats is not None:
                            sensitivity_stats[ck] = probe_core_linear_sensitivity(
                                tensor, h_mat, rot_in_max=rot_in_max, device=enc_dev or exec_dev, interop=interop
                            )
                        mid_jobs.append((ck, local_mod, tensor, code, h_mat, c_mat))
                    _quantize_and_record_core_linears_parallel(
                        layer_core_out,
                        layer_mod,
                        mid_jobs,
                        rot_in_max=rot_in_max,
                        beam=preset.core_beam,
                        starts=starts,
                        gptaq_alpha=gptaq_alpha,
                        enc_devices=enc_devices,
                        exec_dev=exec_dev,
                        interop=interop,
                    )
                    quant_layers_stats["core_fitq2_linears"] += len(mid_jobs)
                    del mid_jobs, h_mid_shared, x_norm_list

                t_mid_done = time.perf_counter()

                # 4. Causal stage-3: MoE routed experts (1 head + 1 expert at a time, streamed causal W13 -> W2!)
                layer_moe_metrics: dict[str, float] = {}
                reusable_merge_in_q: Optional[list[torch.Tensor]] = None
                reusable_sd_in_q: Optional[list[torch.Tensor]] = None
                if is_moe_layer:
                    assert head_loader is not None and post_attn_cache is not None
                    _move_layer_core_to_device(layer_mod, exec_dev)
                    comp_dtype = _infer_layer_dtype(layer_mod)
                    moe_in_q_list = _capture_moe_split_inputs_from_cache(
                        layer_mod, post_attn_cache, exec_dev, devices=enc_devices, interop=interop
                    )
                    heads, _, _, layer_moe_metrics = quantize_moe_layer_sequential_gptaq(
                        layer_mod,
                        samples_fp,
                        samples_q,
                        code_w13=layer_code_w13,
                        code_w2=layer_code_w2,
                        rot_in_max=rot_in_max,
                        beam=preset.expert_beam,
                        starts=starts,
                        min_tokens_shrink=min_tokens_shrink,
                        gptaq_alpha=gptaq_alpha,
                        collect_w2=(gptaq_w2 == "full"),
                        device=exec_dev,
                        encoder_device=enc_dev,
                        encoder_devices=enc_devices if len(enc_devices) > 1 else None,
                        allow_cpu_encoder=_allow_cpu_encoder,
                        head_loader_fn=head_loader,
                        precomputed_y_fp_list=None if pure_ldlq else y_fp_true,
                        precomputed_moe_in_fp_list=None if pure_ldlq else moe_in_fp_list,
                        precomputed_moe_in_q_list=moe_in_q_list,
                        propagate_samples=False,
                        sensitivity_collector=sensitivity_stats,
                        interop=interop,
                    )
                    del moe_in_fp_list
                    shard_meta = write_moe_layer_shard(
                        staging_dir,
                        l_idx,
                        heads,
                        num_experts=config.moe.num_experts,
                        d_head=config.moe_d_head,
                        d_expert=config.moe.expert_intermediate_size,
                    )
                    moe_shards_meta.append(shard_meta)
                    quant_layers_stats["moe_layers"] += 1
                    if on_moe_shard_written is not None:
                        on_moe_shard_written(l_idx, staging_dir / shard_meta["file"], dict(shard_meta))

                    # Evaluate quantized FITQ2 MoE heads ONCE across all available GPUs (reused by BOTH
                    # `mlp.merge_linear` LDLQ and Step 5 sample propagation — eliminates a redundant full MoE pass!).
                    reusable_merge_in_q = eval_fitq2_moe_heads_multi_gpu(
                        layer_mod,
                        heads,
                        moe_in_q_list,
                        devices=enc_devices if enc_devices else [exec_dev],
                        comp_dtype=comp_dtype,
                        interop=interop,
                    )
                    del heads

                    post_jobs: list[tuple[str, str, torch.Tensor, str, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
                    if "mlp.shared_down_proj" in selected:
                        reusable_sd_in_q = _capture_shared_down_inputs_from_cache(
                            layer_mod, post_attn_cache, exec_dev, devices=enc_devices, interop=interop
                        )
                        ck, tensor, code = selected["mlp.shared_down_proj"]
                        if pure_ldlq:
                            h_mat = compute_linear_hessian_only(reusable_sd_in_q, device=exec_dev, devices=enc_devices)
                            c_mat = None
                        else:
                            st = compute_linear_stats_from_pairs(
                                cap_fp.pop("mlp.shared_down_proj"), reusable_sd_in_q
                            )
                            h_mat, c_mat = st.normalized()
                            del st
                        if sensitivity_stats is not None:
                            sensitivity_stats[ck] = probe_core_linear_sensitivity(
                                tensor, h_mat, rot_in_max=rot_in_max, device=enc_dev or exec_dev, interop=interop
                            )
                        post_jobs.append((ck, "mlp.shared_down_proj", tensor, code, h_mat, c_mat))

                    if "mlp.merge_linear" in selected:
                        ck, tensor, code = selected["mlp.merge_linear"]
                        if pure_ldlq:
                            h_mat = compute_linear_hessian_only(reusable_merge_in_q, device=exec_dev, devices=enc_devices)
                            c_mat = None
                        else:
                            st = compute_linear_stats_from_pairs(merge_in_fp_list, reusable_merge_in_q)
                            h_mat, c_mat = st.normalized()
                            del st
                        if sensitivity_stats is not None:
                            sensitivity_stats[ck] = probe_core_linear_sensitivity(
                                tensor, h_mat, rot_in_max=rot_in_max, device=enc_dev or exec_dev, interop=interop
                            )
                        post_jobs.append((ck, "mlp.merge_linear", tensor, code, h_mat, c_mat))

                    if post_jobs:
                        _quantize_and_record_core_linears_parallel(
                            layer_core_out,
                            layer_mod,
                            post_jobs,
                            rot_in_max=rot_in_max,
                            beam=preset.core_beam,
                            starts=starts,
                            gptaq_alpha=gptaq_alpha,
                            enc_devices=enc_devices,
                            exec_dev=exec_dev,
                            interop=interop,
                        )
                        quant_layers_stats["core_fitq2_linears"] += len(post_jobs)
                        del post_jobs
                    del moe_in_q_list, merge_in_fp_list
                else:
                    del moe_in_fp_list, merge_in_fp_list
                    if "mlp.down_proj" in selected:
                        assert post_attn_cache is not None
                        down_in_list = _capture_dense_down_inputs_from_cache(
                            layer_mod, samples_q, post_attn_cache, exec_dev
                        )
                        ck, tensor, code = selected["mlp.down_proj"]
                        if pure_ldlq:
                            h_mat = compute_linear_hessian_only(down_in_list, device=exec_dev, devices=enc_devices)
                            c_mat = None
                        else:
                            st = compute_linear_stats_from_pairs(cap_fp.pop("mlp.down_proj"), down_in_list)
                            h_mat, c_mat = st.normalized()
                            del st
                        if sensitivity_stats is not None:
                            sensitivity_stats[ck] = probe_core_linear_sensitivity(
                                tensor, h_mat, rot_in_max=rot_in_max, device=enc_dev or exec_dev, interop=interop
                            )
                        _quantize_and_record_core_linear(
                            layer_core_out,
                            layer_mod,
                            ck,
                            "mlp.down_proj",
                            tensor,
                            code,
                            h_mat=h_mat,
                            c_mat=c_mat,
                            rot_in_max=rot_in_max,
                            beam=preset.core_beam,
                            starts=starts,
                            gptaq_alpha=gptaq_alpha,
                            enc_dev=enc_dev,
                            exec_dev=exec_dev,
                            interop=interop,
                        )
                        del down_in_list, h_mat, c_mat
                        quant_layers_stats["core_fitq2_linears"] += 1

                t_post_done = time.perf_counter()

                # Incrementally flush this layer's core weights to staging disk atomically.
                layer_part = staging_dir / f".core_part_layer_{l_idx:02d}.safetensors"
                _atomic_save_safetensors(layer_core_out, layer_part)
                core_part_paths.append(layer_part)
                core_part_sizes[layer_part.name] = int(layer_part.stat().st_size)
                core_part_sha256[layer_part.name] = sha256_file(layer_part)
                owned_resume_files.add(layer_part.name)
                del layer_core_out

                # 5. Propagate quantized `y_q` (and TRUE BF16 `y_fp_true` when gptaq_alpha > 0) to layer `l_idx + 1`!
                #    Reuses `post_attn_cache` (0 extra SDPA passes) AND `reusable_merge_in_q` (0 extra MoE passes!)
                #    and distributes all samples across all available GPUs (8x PCIe + compute throughput).
                y_q_list = _propagate_layer_samples(
                    layer_mod,
                    samples_q,
                    post_attn_cache=post_attn_cache,
                    is_moe_layer=is_moe_layer,
                    reusable_merge_in_q=reusable_merge_in_q,
                    reusable_sd_in_q=reusable_sd_in_q,
                    dev=exec_dev,
                    devices=enc_devices,
                    interop=interop,
                )
                next_fp: list[Block0CalibrationSample] = []
                next_q: list[Block0CalibrationSample] = []
                for idx_s, s_q in enumerate(samples_q):
                    q_next = Block0CalibrationSample(
                        y_q_list[idx_s],
                        s_q.rope,
                        s_q.modality,
                        s_q.valid,
                        s_q.sigma_video,
                        s_q.sigma_audio,
                        local_attn_spec=s_q.local_attn_spec,
                    )
                    next_q.append(q_next)
                    if pure_ldlq:
                        next_fp.append(q_next)
                    else:
                        s_fp = samples_fp[idx_s]
                        y_fp = y_fp_true[idx_s]
                        next_fp.append(
                            Block0CalibrationSample(
                                y_fp,
                                s_fp.rope,
                                s_fp.modality,
                                s_fp.valid,
                                s_fp.sigma_video,
                                s_fp.sigma_audio,
                                local_attn_spec=s_fp.local_attn_spec,
                            )
                        )
                del y_q_list
                t_prop_done = time.perf_counter()
                samples_fp, samples_q = next_fp, next_q
                del post_attn_cache, reusable_merge_in_q, reusable_sd_in_q, cap_fp, y_fp_true, canon_core, selected, layer_mod
                if exec_dev.type == "cuda":
                    torch.cuda.empty_cache()
                _checkpoint_layer_progress(l_idx)
                t_save_done = time.perf_counter()
                layer_dt = t_save_done - layer_t0
                total_dt = t_save_done - started
                done_this_run = max(1, l_idx - start_layer + 1)
                eta_s = (total_dt / done_this_run) * (config.num_layers - l_idx - 1)
                moe_note = (
                    f" codes={layer_code_w13}/{layer_code_w2} "
                    f"sqnr={layer_moe_metrics.get('mean_sqnr_w13_db', 0.0):.2f}/{layer_moe_metrics.get('mean_sqnr_w2_db', 0.0):.2f}dB"
                    if is_moe_layer
                    else " (dense)"
                )
                logging.info(
                    "Layer %02d/%02d done in %.1fs [attn=%.0fs mid=%.0fs moe+post=%.0fs prop=%.0fs save=%.0fs] (elapsed %.1fm, ETA %.1fm)%s",
                    l_idx + 1,
                    config.num_layers,
                    layer_dt,
                    t_attn_done - layer_t0,
                    t_mid_done - t_attn_done,
                    t_post_done - t_mid_done,
                    t_prop_done - t_post_done,
                    t_save_done - t_prop_done,
                    total_dt / 60.0,
                    eta_s / 60.0,
                    moe_note,
                )
                continue

            # Streaming RTN path (preflighted header shapes + incremental core part + 1 head sliced at a time!)
            for ck, tensor in canon_core.items():
                sel = select_core_linear_code(ck, tuple(tensor.shape), config, preset, code_map=resolved_code_map)
                if sel is None:
                    layer_core_out[ck] = tensor
                    continue
                if sensitivity_stats is not None:
                    sensitivity_stats[ck] = probe_core_linear_sensitivity(
                        tensor, None, rot_in_max=rot_in_max, device=enc_dev or exec_dev, interop=interop
                    )
                local_mod = ck[len(f"block.layers.{l_idx}.") : -len(".weight")]
                _quantize_and_record_core_linear(
                    layer_core_out,
                    None,
                    ck,
                    local_mod,
                    tensor,
                    sel,
                    h_mat=None,
                    c_mat=None,
                    rot_in_max=rot_in_max,
                    beam=preset.core_beam,
                    starts=starts,
                    gptaq_alpha=0.0,
                    enc_dev=enc_dev,
                    exec_dev=exec_dev,
                    interop=interop,
                )
                quant_layers_stats["core_fitq2_linears"] += 1
            layer_part = staging_dir / f".core_part_layer_{l_idx:02d}.safetensors"
            _atomic_save_safetensors(layer_core_out, layer_part)
            core_part_paths.append(layer_part)
            core_part_sizes[layer_part.name] = int(layer_part.stat().st_size)
            core_part_sha256[layer_part.name] = sha256_file(layer_part)
            owned_resume_files.add(layer_part.name)
            del canon_core, layer_core_out

            if is_moe_layer:
                h_total = config.moe.num_heads
                rtn_results: list[Optional[tuple[Any, float, float, Optional[torch.Tensor], Optional[torch.Tensor]]]] = [
                    None
                ] * h_total
                rtn_io_lock = threading.Lock()

                def _rtn_one_head(h_idx: int, head_enc_dev: Optional[torch.device]):
                    with rtn_io_lock:
                        w13, w2 = extract_canonical_head_experts_from_weight_map(wmap, l_idx, h_idx, config)
                    sw13 = w13[0].detach().cpu().clone() if sensitivity_stats is not None else None
                    sw2 = w2[0].detach().cpu().clone() if sensitivity_stats is not None else None
                    hw, hm = quantize_head_expert_bank(
                        w13,
                        w2,
                        layer_idx=l_idx,
                        head_idx=h_idx,
                        code_w13=layer_code_w13,
                        code_w2=layer_code_w2,
                        rot_in_max=rot_in_max,
                        beam=preset.expert_beam,
                        starts=starts,
                        compute_device=head_enc_dev,
                        allow_cpu_encoder=_allow_cpu_encoder,
                        interop=interop,
                    )
                    del w13, w2
                    return hw, float(hm.get("mean_sqnr_w13_db", 0.0)), float(hm.get("mean_sqnr_w2_db", 0.0)), sw13, sw2

                cuda_rtn_workers = [d for d in enc_devices if d.type == "cuda"]
                if len(cuda_rtn_workers) > 1 and h_total > 1:
                    active_rtn_workers = cuda_rtn_workers[:h_total]
                    _prewarm_fitq_cuda_runtime(active_rtn_workers, interop, beam=preset.expert_beam)
                    q_rtn: queue.Queue[int] = queue.Queue()
                    for h_i in range(h_total):
                        q_rtn.put(h_i)
                    rtn_abort = threading.Event()
                    rtn_errors: list[BaseException] = []
                    rtn_err_lock = threading.Lock()

                    def _rtn_worker(gpu_dev: torch.device) -> None:
                        try:
                            with torch.cuda.device(gpu_dev):
                                while not rtn_abort.is_set():
                                    try:
                                        hi = q_rtn.get_nowait()
                                    except queue.Empty:
                                        return
                                    rtn_results[hi] = _rtn_one_head(hi, gpu_dev)
                        except BaseException as exc:
                            rtn_abort.set()
                            with rtn_err_lock:
                                rtn_errors.append(exc)

                    r_threads = [
                        threading.Thread(target=_rtn_worker, args=(wd,), name=f"magi2-rtn-gpu{wd.index}", daemon=True)
                        for wd in active_rtn_workers
                    ]
                    started_rtn: list[threading.Thread] = []
                    try:
                        for t in r_threads:
                            t.start()
                            started_rtn.append(t)
                        for t in started_rtn:
                            t.join()
                    except BaseException:
                        rtn_abort.set()
                        raise
                    finally:
                        for t in started_rtn:
                            t.join()
                    if rtn_errors:
                        raise rtn_errors[0]
                else:
                    for h_i in range(h_total):
                        rtn_results[h_i] = _rtn_one_head(h_i, enc_dev)

                heads = []
                sq13_l: list[float] = []
                sq2_l: list[float] = []
                sens_w13_w: list[torch.Tensor] = []
                sens_w2_w: list[torch.Tensor] = []
                for h_i in range(h_total):
                    rr = rtn_results[h_i]
                    assert rr is not None
                    hw, s13_v, s2_v, sw13, sw2 = rr
                    heads.append(hw)
                    sq13_l.append(s13_v)
                    sq2_l.append(s2_v)
                    if sw13 is not None and sw2 is not None:
                        sens_w13_w.append(sw13)
                        sens_w2_w.append(sw2)
                if sensitivity_stats is not None and sens_w13_w:
                    sensitivity_stats[moe_bank_code_key(l_idx, "w13")] = probe_moe_bank_sensitivity(
                        sens_w13_w,
                        None,
                        total_heads=config.moe.num_heads,
                        total_experts=config.moe.num_experts,
                        n_out=2 * config.moe.expert_intermediate_size,
                        k_in=config.moe_d_head,
                        rot_in_max=rot_in_max,
                        device=enc_dev or exec_dev,
                        interop=interop,
                    )
                    sensitivity_stats[moe_bank_code_key(l_idx, "w2")] = probe_moe_bank_sensitivity(
                        sens_w2_w,
                        None,
                        total_heads=config.moe.num_heads,
                        total_experts=config.moe.num_experts,
                        n_out=config.moe_d_head,
                        k_in=config.moe.expert_intermediate_size,
                        rot_in_max=rot_in_max,
                        device=enc_dev or exec_dev,
                        interop=interop,
                    )
                shard_meta = write_moe_layer_shard(
                    staging_dir,
                    l_idx,
                    heads,
                    num_experts=config.moe.num_experts,
                    d_head=config.moe_d_head,
                    d_expert=config.moe.expert_intermediate_size,
                )
                moe_shards_meta.append(shard_meta)
                quant_layers_stats["moe_layers"] += 1
                del heads
                if on_moe_shard_written is not None:
                    on_moe_shard_written(l_idx, staging_dir / shard_meta["file"], dict(shard_meta))
                _checkpoint_layer_progress(l_idx)
                layer_dt = time.perf_counter() - layer_t0
                total_dt = time.perf_counter() - started
                eta_s = (total_dt / (l_idx + 1)) * (config.num_layers - l_idx - 1)
                logging.info(
                    "Layer %02d/%02d RTN done in %.1fs (elapsed %.1fm, ETA %.1fm) codes=%s/%s sqnr=%.2f/%.2fdB",
                    l_idx + 1,
                    config.num_layers,
                    layer_dt,
                    total_dt / 60.0,
                    eta_s / 60.0,
                    layer_code_w13,
                    layer_code_w2,
                    sum(sq13_l) / max(1, len(sq13_l)),
                    sum(sq2_l) / max(1, len(sq2_l)),
                )
            else:
                _checkpoint_layer_progress(l_idx)
                layer_dt = time.perf_counter() - layer_t0
                total_dt = time.perf_counter() - started
                eta_s = (total_dt / (l_idx + 1)) * (config.num_layers - l_idx - 1)
                logging.info(
                    "Layer %02d/%02d RTN done in %.1fs (elapsed %.1fm, ETA %.1fm) (dense)",
                    l_idx + 1,
                    config.num_layers,
                    layer_dt,
                    total_dt / 60.0,
                    eta_s / 60.0,
                )

        # Assemble single `core.safetensors` from per-layer part files using O(1) RAM streaming I/O.
        # CRITICAL (P1-05): Keep core_part_* files and resume_state.json completely intact until
        # manifest verification, structural validation, callbacks, and atomic publication ALL succeed!
        if not already_merged_and_verified:
            core_path = staging_dir / CORE_SHARD_NAME
            _merge_safetensors_streaming(
                core_part_paths,
                core_path,
                metadata={"format": FORMAT_VERSION, "role": "core"},
            )
            _record_owned_artifact(CORE_SHARD_NAME, core_path)
            core_meta = {
                "file": CORE_SHARD_NAME,
                "bytes": int(core_path.stat().st_size),
                "sha256": sha256_file(core_path),
            }
            elapsed = time.perf_counter() - started
            quant_layers_stats["elapsed_seconds"] = round(elapsed, 2)
            quant_layers_stats["preset"] = preset.name
            quant_layers_stats["gptaq_alpha"] = float(gptaq_alpha)
            quant_layers_stats["gptaq_w2"] = str(gptaq_w2)
            quant_layers_stats["code_map_entries"] = len(resolved_code_map) if resolved_code_map else 0
            write_manifest(staging_dir, config, core_meta, moe_shards_meta, quant_summary=quant_layers_stats)
            _record_owned_artifact("config.json")
            _record_owned_artifact(MANIFEST_NAME)

            # Verify complete staged checkpoint (canonical names, sizes, SHA-256 + full meta-model schema) before publishing!
            rep = verify_manifest(staging_dir, verify_hashes=True)
            if not rep["ok"]:
                raise RuntimeError(f"Staged checkpoint failed verification: {rep['errors']}")
            validate_checkpoint_structure(staging_dir, interop=interop)
            staged_manifest_sha256 = sha256_file(staging_dir / MANIFEST_NAME)

            if resume_dir is not None and resume_fp_sig is not None:
                for sm_item in moe_shards_meta:
                    _record_owned_artifact(str(sm_item["file"]))
                _atomic_write_json(
                    {
                        "phase": "merged_and_verified",
                        "fingerprint": resume_fp_sig,
                        "last_completed_layer": int(config.num_layers - 1),
                        "published_dir": str(dst.resolve()),
                        "staged_manifest_sha256": staged_manifest_sha256,
                        "core_part_sizes": core_part_sizes,
                        "core_part_sha256": core_part_sha256,
                        "moe_shards_meta": moe_shards_meta,
                        "quant_layers_stats": quant_layers_stats,
                        "sensitivity_stats": sensitivity_stats if sensitivity_stats is not None else {},
                        "owned_files": sorted(owned_resume_files),
                        "owned_identities": _refresh_owned_identities(),
                    },
                    staging_dir / _RESUME_STATE_NAME,
                )
                _record_owned_artifact(_RESUME_STATE_NAME)

        if sensitivity_stats is not None and save_sensitivity_path is not None:
            sens_out = Path(save_sensitivity_path)
            sens_already_matches = (
                (already_merged_and_verified or already_published_local)
                and saved_sens_out_sha256 is not None
                and sens_out.is_file()
                and not sens_out.is_symlink()
                and sha256_file(sens_out) == saved_sens_out_sha256
            )
            if not sens_already_matches:
                _validate_auxiliary_output_path(
                    src,
                    sens_out,
                    overwrite=overwrite,
                    label="save_sensitivity_path",
                    forbidden_dirs=aux_forbidden_dirs,
                    forbidden_files=aux_forbidden_files,
                )
                sens_out.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write_json(
                    {
                        "variant": config.variant,
                        "mode": quant_layers_stats["mode"],
                        "gptaq_alpha": float(gptaq_alpha),
                        "layer_stats": sensitivity_stats,
                    },
                    sens_out,
                )
                saved_sens_out_sha256 = sha256_file(sens_out)
                if resume_dir is not None and resume_fp_sig is not None and not already_published_local:
                    _atomic_write_json(
                        {
                            "phase": "merged_and_verified",
                            "fingerprint": resume_fp_sig,
                            "last_completed_layer": int(config.num_layers - 1),
                            "published_dir": str(dst.resolve()),
                            "staged_manifest_sha256": staged_manifest_sha256,
                            "core_part_sizes": core_part_sizes,
                            "core_part_sha256": core_part_sha256,
                            "moe_shards_meta": moe_shards_meta,
                            "quant_layers_stats": quant_layers_stats,
                            "sensitivity_stats": sensitivity_stats,
                            "sensitivity_out_sha256": saved_sens_out_sha256,
                            "owned_files": sorted(owned_resume_files),
                            "owned_identities": _refresh_owned_identities(),
                        },
                        staging_dir / _RESUME_STATE_NAME,
                    )
                    _record_owned_artifact(_RESUME_STATE_NAME)
                logging.info("Saved FITQ 2.0 2-point sensitivity map (%d entries) to %s", len(sensitivity_stats), sens_out)

        if not already_published_local:
            # Re-validate destination immediately before publishing under exclusive lock (eliminates TOCTOU race).
            _validate_output_destination(src, dst, overwrite=overwrite)
            if on_before_publish is not None:
                on_before_publish(staging_dir)

            publish_source_dir = staging_dir
            ephemeral_publish_dir: Optional[Path] = None
            pub_canonical_names: list[str] = []
            if resume_dir is not None:
                # Stage ONLY canonical checkpoint files derived exclusively from the verified manifest
                # into a fresh sibling publish dir, then run FULL hash + structural verification AFTER
                # `on_before_publish` AND assembly so callback mutations are impossible to slip through!
                man_stage = staging_dir / MANIFEST_NAME
                if man_stage.is_symlink() or not man_stage.is_file():
                    raise RuntimeError(f"Missing or symlinked manifest in staging_dir: {man_stage}")
                pub_manifest_doc = _read_json_nofollow(man_stage)
                pub_moe_names: list[str] = []
                for pm in sorted(pub_manifest_doc.get("moe_shards", []), key=lambda s: int(s["layer_idx"])):
                    expected_fn = moe_shard_name(int(pm["layer_idx"]))
                    actual_fn = str(pm.get("file", ""))
                    if actual_fn != expected_fn:
                        raise RuntimeError(
                            f"Manifest contains non-canonical MoE shard filename {actual_fn!r} != {expected_fn!r}"
                        )
                    pub_moe_names.append(expected_fn)
                pub_canonical_names = [CORE_SHARD_NAME, "config.json", MANIFEST_NAME] + pub_moe_names
                ephemeral_publish_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}.publish-", dir=str(dst.parent)))
                pub_dir_resolved = ephemeral_publish_dir.resolve()
                try:
                    for cname in pub_canonical_names:
                        if not _is_allowed_magi2_owned_artifact(cname):
                            raise RuntimeError(f"Refusing to publish non-canonical artifact: {cname!r}")
                        src_c = staging_dir / cname
                        if not src_c.is_file() or src_c.is_symlink():
                            raise RuntimeError(f"Missing or symlinked canonical source artifact: {src_c}")
                        dst_c = ephemeral_publish_dir / cname
                        if dst_c.parent.resolve() != pub_dir_resolved or dst_c.exists() or dst_c.is_symlink():
                            raise RuntimeError(f"Invalid canonical publish destination: {dst_c}")
                        try:
                            os.link(src_c, dst_c)
                        except OSError:
                            shutil.copy2(src_c, dst_c)
                    pub_rep = verify_manifest(ephemeral_publish_dir, verify_hashes=True)
                    if not pub_rep["ok"]:
                        raise RuntimeError(
                            f"Assembled publication directory failed full manifest verification: {pub_rep['errors']}"
                        )
                    validate_checkpoint_structure(ephemeral_publish_dir, interop=interop)
                except BaseException:
                    shutil.rmtree(ephemeral_publish_dir, ignore_errors=True)
                    raise
                publish_source_dir = ephemeral_publish_dir
            else:
                # Non-resume ephemeral staging dir: drop temporary core parts and re-verify AFTER callback!
                for part in core_part_paths:
                    part.unlink(missing_ok=True)
                pub_rep = verify_manifest(publish_source_dir, verify_hashes=True)
                if not pub_rep["ok"]:
                    raise RuntimeError(
                        f"Staged checkpoint failed post-callback full manifest verification: {pub_rep['errors']}"
                    )
                validate_checkpoint_structure(publish_source_dir, interop=interop)

            # Persist `publishing_local` + expected manifest SHA-256 BEFORE `os.rename(publish_source_dir, dst)`
            # so a crash right after rename is 100% recoverable without `overwrite=True`!
            published_man_sha = sha256_file(publish_source_dir / MANIFEST_NAME)
            if resume_dir is not None and resume_fp_sig is not None:
                _atomic_write_json(
                    {
                        "phase": "publishing_local",
                        "fingerprint": resume_fp_sig,
                        "last_completed_layer": int(config.num_layers - 1),
                        "published_dir": str(dst.resolve()),
                        "published_manifest_sha256": published_man_sha,
                        "staged_manifest_sha256": published_man_sha,
                        "core_part_sizes": core_part_sizes,
                        "core_part_sha256": core_part_sha256,
                        "moe_shards_meta": moe_shards_meta,
                        "quant_layers_stats": quant_layers_stats,
                        "sensitivity_stats": sensitivity_stats if sensitivity_stats is not None else {},
                        "sensitivity_out_sha256": saved_sens_out_sha256,
                        "owned_files": sorted(owned_resume_files),
                        "owned_identities": _refresh_owned_identities(),
                    },
                    staging_dir / _RESUME_STATE_NAME,
                )
                _record_owned_artifact(_RESUME_STATE_NAME)

            try:
                if not overwrite:
                    if dst.exists():
                        # Only an empty directory could have passed `_validate_output_destination(overwrite=False)`.
                        # `os.rmdir` fails atomically (ENOTEMPTY) if another process populated `dst` concurrently.
                        try:
                            os.rmdir(dst)
                        except OSError as exc:
                            raise FileExistsError(
                                f"Destination {dst} was populated during quantization; refusing to overwrite without overwrite=True."
                            ) from exc
                    # `os.rename(publish_source_dir, dst)` atomically refuses to overwrite any non-empty directory or file.
                    try:
                        os.rename(publish_source_dir, dst)
                    except OSError as exc:
                        raise FileExistsError(
                            f"Destination {dst} appeared or became non-empty during publication; refusing to overwrite."
                        ) from exc
                else:
                    if dst.exists():
                        has_entries = any(dst.iterdir())
                        if not has_entries:
                            os.rmdir(dst)
                            os.rename(publish_source_dir, dst)
                        else:
                            backup = dst.parent / f".{dst.name}.backup-{os.getpid()}-{uuid.uuid4().hex}"
                            if backup.exists():
                                raise FileExistsError(f"Unexpected backup collision at {backup}")
                            # Pin directory + canonical file identities BEFORE displacement so inode recycling is impossible.
                            backup_snapshot = _snapshot_verified_owned_checkpoint(dst)
                            try:
                                try:
                                    os.rename(dst, backup)
                                    os.rename(publish_source_dir, dst)
                                except BaseException as pub_exc:
                                    # Recover strictly from observed filesystem state (no flag-assignment interruption window).
                                    if backup.exists():
                                        if not dst.exists():
                                            try:
                                                os.rename(backup, dst)
                                            except BaseException as rb_exc:
                                                raise RuntimeError(
                                                    f"Publication failed ({pub_exc!r}) and rollback of {backup} -> {dst} did not complete ({rb_exc!r}); "
                                                    f"previous checkpoint remains preserved intact at {backup}"
                                                ) from pub_exc
                                        else:
                                            raise RuntimeError(
                                                f"Publication failed ({pub_exc!r}) while {dst} is occupied; "
                                                f"previous checkpoint remains preserved intact at {backup}"
                                            ) from pub_exc
                                    raise
                                # Descriptor-pinned, quarantine-verified cleanup (never rmtree, never deletes replaced files).
                                if keep_backup:
                                    logging.info("Preserving displaced previous checkpoint at %s (keep_backup=True)", backup)
                                else:
                                    _remove_verified_owned_backup(backup, backup_snapshot)
                            finally:
                                if backup_snapshot is not None:
                                    backup_snapshot.close()
                    else:
                        os.rename(publish_source_dir, dst)
                _fsync_dir(dst.parent)
            except BaseException:
                if ephemeral_publish_dir is not None and ephemeral_publish_dir.exists():
                    shutil.rmtree(ephemeral_publish_dir, ignore_errors=True)
                raise

            # Immediately drop writable hardlink aliases in `staging_dir` once `dst` is published AND
            # persist durable `published_local` state BEFORE invoking `on_after_publish(dst)` so if
            # remote HF publication or single-file merge fails, retrying with `--resume` recovers cleanly!
            if on_after_publish is not None and resume_dir is not None and resume_fp_sig is not None:
                _atomic_write_json(
                    {
                        "phase": "published_local",
                        "fingerprint": resume_fp_sig,
                        "last_completed_layer": int(config.num_layers - 1),
                        "published_dir": str(dst.resolve()),
                        "published_manifest_sha256": published_man_sha,
                        "quant_layers_stats": quant_layers_stats,
                        "sensitivity_stats": sensitivity_stats if sensitivity_stats is not None else {},
                        "sensitivity_out_sha256": saved_sens_out_sha256,
                        "owned_files": sorted(owned_resume_files),
                        "owned_identities": _refresh_owned_identities(),
                    },
                    staging_dir / _RESUME_STATE_NAME,
                )
                _record_owned_artifact(_RESUME_STATE_NAME)
                for cname in pub_canonical_names:
                    alias_p = staging_dir / cname
                    if alias_p.is_file() and not alias_p.is_symlink():
                        alias_p.unlink(missing_ok=True)
                for part in core_part_paths:
                    if part.is_file() and not part.is_symlink():
                        part.unlink(missing_ok=True)

        # Invoke optional post-publish hook (e.g. unified single-file merge + HF remote publication)
        # STILL HOLDING BOTH EXCLUSIVE LOCKS (`destination_lock` + `resume_lock`) and BEFORE cleaning up `resume_dir`!
        if on_after_publish is not None:
            on_after_publish(dst)

        # ALL local and requested post-publish operations succeeded! Safely unlink ONLY owned resume artifacts
        # matching recorded inode identities in `staging_dir` and `rmdir()` if empty.
        if resume_dir is not None and staging_dir.exists():
            owned_resume_files.update({_HF_STREAM_GEN_NAME, _POST_PUBLISH_JOURNAL_NAME})
            for li_clean in range(config.num_layers):
                owned_resume_files.add(_calib_hidden_filename(li_clean))
                owned_resume_files.add(_calib_hidden_legacy_filename(li_clean))
            _cleanup_owned_resume_files(
                staging_dir,
                sorted(owned_resume_files),
                remove_dir_if_empty=True,
                kind="quantize",
                owned_identities=owned_resume_identities,
            )
    except BaseException:
        if on_abort is not None:
            try:
                on_abort()
            except Exception:
                logging.warning("on_abort cleanup callback raised during quantization abort", exc_info=True)
        if resume_dir is None and staging_dir is not None and staging_dir.exists() and not preserve_staging_on_abort:
            shutil.rmtree(staging_dir, ignore_errors=True)
        elif staging_dir is not None and (preserve_staging_on_abort or resume_dir is not None):
            if _verify_resume_owner_marker(staging_dir, kind="quantize"):
                _cleanup_stray_resume_temps(staging_dir)
            logging.info("Preserved intermediate resume checkpoint at %s; re-run with --resume to continue.", staging_dir)
        raise
    finally:
        _release_destination_lock(lock_fd, lock_path)

    return {
        "dry_run": False,
        "manifest": str(dst / MANIFEST_NAME),
        "plan": plan,
        "stats": quant_layers_stats,
    }


def _to_normal_cpu(t: torch.Tensor) -> torch.Tensor:
    """Copy a GPU tensor computed inside `inference_mode()` to a normal (non-inference) CPU tensor."""
    with torch.inference_mode(False):
        return t.detach().to(device="cpu", copy=True)


@torch.no_grad()
def _run_layer_core_samples_multi_gpu(
    layer_mod: Magi2TransformerLayer,
    n_samples: int,
    dev: torch.device,
    *,
    devices: Optional[Sequence[torch.device | str]] = None,
    interop: Optional[FitqInterop] = None,
    sample_fn: Callable[[Magi2TransformerLayer, torch.device, torch.dtype, int], Any],
) -> list[Any]:
    """Execute read-only per-sample `layer_mod` core forward across all available CUDA GPUs in parallel.

    - Runs each worker inside `torch.inference_mode()` so `comfyui-fitq`'s `fitq_linear` bypasses
      its global non-locked `_ACT_CACHE` / `_HALF_SCALE_CACHE` cleanly (100% lock-free & thread-safe).
    - Detaches MoE banks/experts before cloning `layer_mod` core (~500 MB/GPU) onto secondary GPUs,
      and frees secondary replicas + empties cache in `finally:` so 0 MB remains allocated on GPUs 1..N.
    """
    _move_layer_core_to_device(layer_mod, dev)
    comp_dtype = _infer_layer_dtype(layer_mod)
    if n_samples <= 0:
        return []

    cuda_devs: list[torch.device] = []
    if devices is not None:
        seen_d: set[torch.device] = set()
        for d in devices:
            td = torch.device(d)
            if td.type == "cuda":
                if td.index is None and torch.cuda.is_available():
                    td = torch.device("cuda", torch.cuda.current_device())
                if td not in seen_d:
                    seen_d.add(td)
                    cuda_devs.append(td)

    if len(cuda_devs) <= 1 or n_samples <= 1:
        return [sample_fn(layer_mod, dev, comp_dtype, i) for i in range(n_samples)]

    active = cuda_devs[:n_samples]
    if interop is not None:
        _prewarm_fitq_cuda_runtime(active, interop, beam=32)
        dec_fn = getattr(interop.ops, "_decode_stream", None)
        if callable(dec_fn):
            for wd in active:
                with torch.cuda.device(wd):
                    try:
                        dec_fn(wd)
                    except Exception:
                        pass

    moe_mod = layer_mod.mlp.moe_mlp if layer_mod.is_moe else None
    saved_w13 = saved_w2 = saved_bank = saved_streamer = None
    if moe_mod is not None:
        saved_w13 = moe_mod._parameters.get("W_gate_up")
        saved_w2 = moe_mod._parameters.get("W_down")
        saved_bank = getattr(moe_mod, "_fitq2_bank", None)
        saved_streamer = getattr(moe_mod, "_layer_streamer", None)
        moe_mod._parameters["W_gate_up"] = None
        moe_mod._parameters["W_down"] = None
        moe_mod._fitq2_bank = None
        moe_mod._layer_streamer = None

    replicas: list[tuple[torch.device, Magi2TransformerLayer, bool]] = []
    try:
        for gd in active:
            if gd == dev:
                replicas.append((gd, layer_mod, False))
            else:
                with torch.cuda.device(gd):
                    rep = copy.deepcopy(layer_mod).to(gd).eval()
                replicas.append((gd, rep, True))

        results: list[Any] = [None] * n_samples
        q_idx: queue.Queue[int] = queue.Queue()
        for i in range(n_samples):
            q_idx.put(i)
        abort_ev = threading.Event()
        errs: list[BaseException] = []
        err_lock = threading.Lock()

        def _worker(gdev: torch.device, mod: Magi2TransformerLayer) -> None:
            try:
                with torch.cuda.device(gdev):
                    while not abort_ev.is_set():
                        try:
                            si = q_idx.get_nowait()
                        except queue.Empty:
                            return
                        with torch.inference_mode():
                            res = sample_fn(mod, gdev, comp_dtype, si)
                        results[si] = res
            except BaseException as exc:
                abort_ev.set()
                with err_lock:
                    errs.append(exc)

        threads = [
            threading.Thread(
                target=_worker, args=(gd, mod), name=f"magi2-sample-gpu{gd.index}", daemon=True
            )
            for gd, mod, _ in replicas
        ]
        started_t: list[threading.Thread] = []
        try:
            for t in threads:
                t.start()
                started_t.append(t)
            for t in started_t:
                t.join()
        except BaseException:
            abort_ev.set()
            raise
        finally:
            for t in started_t:
                t.join()
        if errs:
            raise errs[0]
        return results
    finally:
        for gd, mod, is_copy in replicas:
            if is_copy:
                del mod
                with torch.cuda.device(gd):
                    torch.cuda.empty_cache()
        replicas.clear()
        if moe_mod is not None:
            moe_mod._parameters["W_gate_up"] = saved_w13
            moe_mod._parameters["W_down"] = saved_w2
            moe_mod._fitq2_bank = saved_bank
            moe_mod._layer_streamer = saved_streamer


@torch.no_grad()
def _capture_qkv_inputs(
    layer_mod: Magi2TransformerLayer,
    samples: list[Block0CalibrationSample],
    dev: torch.device,
    *,
    devices: Optional[Sequence[torch.device | str]] = None,
    interop: Optional[FitqInterop] = None,
) -> list[torch.Tensor]:
    """Capture exact `attention.linear_qkv` inputs (`pre_norm(inp_a)`) with ZERO SDPA execution."""
    def _one(mod: Magi2TransformerLayer, gd: torch.device, comp_dtype: torch.dtype, si: int) -> torch.Tensor:
        s_item = samples[si]
        x = s_item.hidden.to(device=gd, dtype=comp_dtype)
        ctx = s_item.make_ctx(gd)
        if not mod.mhc_enabled:
            attn_in = x
        else:
            s = x.view(x.shape[0], mod.num_stream, -1)
            _, _, attn_in = mod.mhc_pre_attn(s, ctx)
        out_t = _to_normal_cpu(mod.attention.pre_norm(attn_in, ctx.sizes))
        del x, attn_in, ctx
        return out_t

    return _run_layer_core_samples_multi_gpu(
        layer_mod, len(samples), dev, devices=devices, interop=interop, sample_fn=_one
    )


@torch.no_grad()
def _capture_proj_inputs_and_attn_state(
    layer_mod: Magi2TransformerLayer,
    samples: list[Block0CalibrationSample],
    dev: torch.device,
    *,
    devices: Optional[Sequence[torch.device | str]] = None,
    interop: Optional[FitqInterop] = None,
) -> tuple[list[torch.Tensor], list[tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]]:
    """Run attention ONCE per sample (across all GPUs when multi-GPU) to capture `linear_proj` inputs + mHC state."""
    def _one(
        mod: Magi2TransformerLayer, gd: torch.device, comp_dtype: torch.dtype, si: int
    ) -> tuple[torch.Tensor, tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]:
        s_item = samples[si]
        x = s_item.hidden.to(device=gd, dtype=comp_dtype)
        rope = s_item.rope.to(gd)
        ctx = s_item.make_ctx(gd)
        if not mod.mhc_enabled:
            proj_in = mod.attention.forward_before_proj(
                x, rope, ctx, local_attn_spec=s_item.local_attn_spec
            )
            mhc_st: tuple[Optional[torch.Tensor], Optional[torch.Tensor]] = (None, None)
        else:
            s = x.view(x.shape[0], mod.num_stream, -1)
            h_post_a, h_res_a, attn_in = mod.mhc_pre_attn(s, ctx)
            proj_in = mod.attention.forward_before_proj(
                attn_in, rope, ctx, local_attn_spec=s_item.local_attn_spec
            )
            mhc_st = (_to_normal_cpu(h_post_a), _to_normal_cpu(h_res_a))
            del h_post_a, h_res_a, attn_in
        proj_cpu = _to_normal_cpu(proj_in)
        del x, rope, ctx, proj_in
        return proj_cpu, mhc_st

    pairs = _run_layer_core_samples_multi_gpu(
        layer_mod, len(samples), dev, devices=devices, interop=interop, sample_fn=_one
    )
    return [p[0] for p in pairs], [p[1] for p in pairs]


@torch.no_grad()
def _build_post_attn_cache_from_proj_inputs(
    layer_mod: Magi2TransformerLayer,
    samples: list[Block0CalibrationSample],
    proj_in_list: list[torch.Tensor],
    attn_mhc_cache: list[tuple[Optional[torch.Tensor], Optional[torch.Tensor]]],
    dev: torch.device,
    *,
    devices: Optional[Sequence[torch.device | str]] = None,
    interop: Optional[FitqInterop] = None,
) -> list[tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]]:
    """Apply quantized `linear_proj` + residual/mHC + `mlp.pre_norm` ONCE across all GPUs with ZERO SDPA."""
    def _one(
        mod: Magi2TransformerLayer, gd: torch.device, comp_dtype: torch.dtype, si: int
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        s_item = samples[si]
        proj_in_cpu = proj_in_list[si]
        hp_a, hr_a = attn_mhc_cache[si]
        x = s_item.hidden.to(device=gd, dtype=comp_dtype)
        ctx = s_item.make_ctx(gd)
        attn_out = mod.attention.linear_proj(proj_in_cpu.to(device=gd, dtype=comp_dtype), ctx.sizes)
        state, h_post_m, h_res_m, mlp_in = mod.finish_attention_residual(
            x,
            attn_out,
            None if hp_a is None else hp_a.to(gd),
            None if hr_a is None else hr_a.to(gd),
            ctx,
        )
        x_norm = mod.mlp.pre_norm(mlp_in, ctx.sizes)
        entry = (
            _to_normal_cpu(state),
            None if h_post_m is None else _to_normal_cpu(h_post_m),
            None if h_res_m is None else _to_normal_cpu(h_res_m),
            _to_normal_cpu(mlp_in),
            _to_normal_cpu(x_norm),
        )
        del x, ctx, attn_out, state, h_post_m, h_res_m, mlp_in, x_norm
        return entry

    return _run_layer_core_samples_multi_gpu(
        layer_mod, len(samples), dev, devices=devices, interop=interop, sample_fn=_one
    )


@torch.no_grad()
def _build_post_attn_cache_direct(
    layer_mod: Magi2TransformerLayer,
    samples: list[Block0CalibrationSample],
    dev: torch.device,
    *,
    devices: Optional[Sequence[torch.device | str]] = None,
    interop: Optional[FitqInterop] = None,
) -> list[tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]]:
    """Compute `(state, h_post_m, h_res_m, mlp_in, x_norm)` once across all GPUs when `linear_proj` was not quantized."""
    def _one(
        mod: Magi2TransformerLayer, gd: torch.device, comp_dtype: torch.dtype, si: int
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        s_item = samples[si]
        x = s_item.hidden.to(device=gd, dtype=comp_dtype)
        rope = s_item.rope.to(gd)
        ctx = s_item.make_ctx(gd)
        state, h_post_m, h_res_m, mlp_in = mod.forward_attention_residual(
            x, rope, ctx, local_attn_spec=s_item.local_attn_spec
        )
        x_norm = mod.mlp.pre_norm(mlp_in, ctx.sizes)
        entry = (
            _to_normal_cpu(state),
            None if h_post_m is None else _to_normal_cpu(h_post_m),
            None if h_res_m is None else _to_normal_cpu(h_res_m),
            _to_normal_cpu(mlp_in),
            _to_normal_cpu(x_norm),
        )
        del x, rope, ctx, state, h_post_m, h_res_m, mlp_in, x_norm
        return entry

    return _run_layer_core_samples_multi_gpu(
        layer_mod, len(samples), dev, devices=devices, interop=interop, sample_fn=_one
    )


@torch.no_grad()
def _capture_moe_split_inputs_from_cache(
    layer_mod: Magi2TransformerLayer,
    post_attn_cache: list[tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]],
    dev: torch.device,
    *,
    devices: Optional[Sequence[torch.device | str]] = None,
    interop: Optional[FitqInterop] = None,
) -> list[torch.Tensor]:
    """Compute `mlp.split_linear(x_norm)` across all available GPUs."""
    def _one(mod: Magi2TransformerLayer, gd: torch.device, comp_dtype: torch.dtype, si: int) -> torch.Tensor:
        x_norm = post_attn_cache[si][4].to(device=gd, dtype=comp_dtype)
        out_t = _to_normal_cpu(mod.mlp.split_linear(x_norm))
        del x_norm
        return out_t

    return _run_layer_core_samples_multi_gpu(
        layer_mod, len(post_attn_cache), dev, devices=devices, interop=interop, sample_fn=_one
    )


@torch.no_grad()
def _capture_shared_down_inputs_from_cache(
    layer_mod: Magi2TransformerLayer,
    post_attn_cache: list[tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]],
    dev: torch.device,
    *,
    devices: Optional[Sequence[torch.device | str]] = None,
    interop: Optional[FitqInterop] = None,
) -> list[torch.Tensor]:
    """Compute `mlp.shared_down_proj` inputs directly from cached `x_norm` across all GPUs with ZERO SDPA."""
    def _one(mod: Magi2TransformerLayer, gd: torch.device, comp_dtype: torch.dtype, si: int) -> torch.Tensor:
        _, _, _, mlp_in_cpu, x_norm_cpu = post_attn_cache[si]
        x_norm = x_norm_cpu.to(device=gd, dtype=comp_dtype)
        shared_act = swiglu7(
            mod.mlp.shared_gate_up_proj(x_norm),
            layout=mod.mlp.swiglu_layout,
            alpha=mod.mlp.swiglu_alpha,
            limit=mod.mlp.swiglu_limit,
            bias=mod.mlp.swiglu_bias,
            out_dtype=mlp_in_cpu.dtype,
        )
        out_t = _to_normal_cpu(shared_act)
        del x_norm, shared_act
        return out_t

    return _run_layer_core_samples_multi_gpu(
        layer_mod, len(post_attn_cache), dev, devices=devices, interop=interop, sample_fn=_one
    )


@torch.no_grad()
def _propagate_layer_samples(
    layer_mod: Magi2TransformerLayer,
    samples_q: list[Block0CalibrationSample],
    *,
    post_attn_cache: Optional[
        list[tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]]
    ],
    is_moe_layer: bool,
    reusable_merge_in_q: Optional[list[torch.Tensor]],
    reusable_sd_in_q: Optional[list[torch.Tensor]],
    dev: torch.device,
    devices: Optional[Sequence[torch.device | str]] = None,
    interop: Optional[FitqInterop] = None,
) -> list[torch.Tensor]:
    """Propagate quantized `y_q` to `l_idx + 1` across all GPUs (reusing `post_attn_cache` + `reusable_merge_in_q`)."""
    post_fn = FlagshipHyperConnection.post if layer_mod.mhc_style == "flagship" else preview_mhc_post

    if post_attn_cache is not None and is_moe_layer and reusable_merge_in_q is not None:
        def _one_moe(mod: Magi2TransformerLayer, gd: torch.device, comp_dtype: torch.dtype, si: int) -> torch.Tensor:
            st_cpu, hp_cpu, hr_cpu, mlp_in_cpu, x_norm_cpu = post_attn_cache[si]
            ctx_q = samples_q[si].make_ctx(gd)
            moe_layer = mod.mlp
            x_norm_dev = x_norm_cpu.to(device=gd, dtype=comp_dtype)
            routed_out = moe_layer.merge_linear(
                reusable_merge_in_q[si].to(device=gd, dtype=comp_dtype)
            )
            if reusable_sd_in_q is not None:
                shared_act = reusable_sd_in_q[si].to(device=gd, dtype=mlp_in_cpu.dtype)
            else:
                shared_act = swiglu7(
                    moe_layer.shared_gate_up_proj(x_norm_dev),
                    layout=moe_layer.swiglu_layout,
                    alpha=moe_layer.swiglu_alpha,
                    limit=moe_layer.swiglu_limit,
                    bias=moe_layer.swiglu_bias,
                    out_dtype=mlp_in_cpu.dtype,
                )
            shared_out = moe_layer.shared_down_proj(shared_act)
            del shared_act
            spec_act = swiglu7(
                moe_layer.modality_gate_up_proj(x_norm_dev, ctx_q.sizes),
                layout=moe_layer.swiglu_layout,
                alpha=moe_layer.swiglu_alpha,
                limit=moe_layer.swiglu_limit,
                bias=moe_layer.swiglu_bias,
                out_dtype=mlp_in_cpu.dtype,
            )
            spec_out = moe_layer.modality_down_proj(spec_act, ctx_q.sizes)
            del spec_act, x_norm_dev
            mlp_out = routed_out + (shared_out + spec_out)
            del routed_out, shared_out, spec_out
            if not mod.mhc_enabled:
                if mod.mlp_post_norm is not None:
                    mlp_out = mod.mlp_post_norm(mlp_out, ctx_q.sizes)
                y_q = _to_normal_cpu(st_cpu.to(gd) + mlp_out)
            else:
                assert hp_cpu is not None and hr_cpu is not None
                y_q = _to_normal_cpu(
                    post_fn(
                        st_cpu.to(gd),
                        mlp_out,
                        hp_cpu.to(gd),
                        hr_cpu.to(gd),
                    ).reshape(st_cpu.shape[0], -1)
                )
            del mlp_out, ctx_q
            return y_q

        return _run_layer_core_samples_multi_gpu(
            layer_mod, len(samples_q), dev, devices=devices, interop=interop, sample_fn=_one_moe
        )

    if post_attn_cache is not None:
        def _one_dense(mod: Magi2TransformerLayer, gd: torch.device, comp_dtype: torch.dtype, si: int) -> torch.Tensor:
            st_cpu, hp_cpu, hr_cpu, mlp_in_cpu, _ = post_attn_cache[si]
            y_q = _to_normal_cpu(
                mod.forward_mlp_from_residual(
                    st_cpu.to(gd),
                    None if hp_cpu is None else hp_cpu.to(gd),
                    None if hr_cpu is None else hr_cpu.to(gd),
                    mlp_in_cpu.to(gd),
                    samples_q[si].make_ctx(gd),
                )
            )
            return y_q

        return _run_layer_core_samples_multi_gpu(
            layer_mod, len(samples_q), dev, devices=devices, interop=interop, sample_fn=_one_dense
        )

    # Full-layer fallback (rare: no post_attn_cache)
    _move_layer_core_to_device(layer_mod, dev)
    comp_dtype = _infer_layer_dtype(layer_mod)
    out_list: list[torch.Tensor] = []
    for s_q in samples_q:
        out_list.append(
            layer_mod(
                s_q.hidden.to(device=dev, dtype=comp_dtype),
                s_q.rope.to(dev),
                s_q.make_ctx(dev),
                local_attn_spec=s_q.local_attn_spec,
            ).detach().cpu()
        )
    return out_list


@torch.no_grad()
def _capture_dense_down_inputs_from_cache(
    layer_mod: Magi2TransformerLayer,
    samples: list[Block0CalibrationSample],
    post_attn_cache: list[tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]],
    dev: torch.device,
) -> list[torch.Tensor]:
    """Compute dense `mlp.down_proj` inputs directly from cached `x_norm` with ZERO SDPA."""
    from ..model.mhc import swiglu7

    _move_layer_core_to_device(layer_mod, dev)
    comp_dtype = _infer_layer_dtype(layer_mod)
    out: list[torch.Tensor] = []
    for s_item, (_, _, _, mlp_in_cpu, x_norm_cpu) in zip(samples, post_attn_cache):
        ctx = s_item.make_ctx(dev)
        x_norm = x_norm_cpu.to(device=dev, dtype=comp_dtype)
        h = swiglu7(
            layer_mod.mlp.gate_up_proj(x_norm, ctx.sizes),
            layout=layer_mod.mlp.swiglu_layout,
            alpha=layer_mod.mlp.swiglu_alpha,
            limit=layer_mod.mlp.swiglu_limit,
            bias=layer_mod.mlp.swiglu_bias,
            out_dtype=mlp_in_cpu.dtype,
        )
        out.append(h.detach().cpu())
    return out


@torch.no_grad()
def _capture_attention_inputs(
    layer_mod: Magi2TransformerLayer,
    samples: list[Block0CalibrationSample],
    target_names: set[str],
    dev: torch.device,
) -> dict[str, list[torch.Tensor]]:
    """Capture inputs to `attention.*` linears without executing the MLP/MoE branch."""
    _move_layer_core_to_device(layer_mod, dev)
    comp_dtype = _infer_layer_dtype(layer_mod)
    captured: dict[str, list[torch.Tensor]] = {name: [] for name in target_names}

    targets = {name: layer_mod.get_submodule(name) for name in target_names}
    for s_item in samples:
        cur_chunks: dict[str, list[torch.Tensor]] = {}
        hooks = []
        for name, mod in targets.items():
            def _mk(key: str):
                def _hk(_m, inputs):
                    cur_chunks.setdefault(key, []).append(inputs[0].detach().cpu())
                return _hk
            hooks.append(mod.register_forward_pre_hook(_mk(name)))
        try:
            x = s_item.hidden.to(device=dev, dtype=comp_dtype)
            rope = s_item.rope.to(dev)
            ctx = s_item.make_ctx(dev)
            if not layer_mod.mhc_enabled:
                _ = layer_mod.attention(x, rope, ctx, local_attn_spec=s_item.local_attn_spec)
            else:
                s = x.view(x.shape[0], layer_mod.num_stream, -1)
                _, _, attn_in = layer_mod.mhc_pre_attn(s, ctx)
                _ = layer_mod.attention(attn_in, rope, ctx, local_attn_spec=s_item.local_attn_spec)
        finally:
            for hk in hooks:
                hk.remove()
        for name in target_names:
            chunks = cur_chunks.get(name)
            if chunks:
                captured[name].append(chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0))
    return captured


@torch.no_grad()
def _capture_mlp_pre_inputs(
    layer_mod: Magi2TransformerLayer,
    samples: list[Block0CalibrationSample],
    target_names: set[str],
    dev: torch.device,
) -> dict[str, list[torch.Tensor]]:
    """Capture inputs to MLP pre-MoE / shared / dense `gate_up_proj` using exact attention + post-norm residual."""
    from ..model.mhc import swiglu7

    _move_layer_core_to_device(layer_mod, dev)
    comp_dtype = _infer_layer_dtype(layer_mod)
    captured: dict[str, list[torch.Tensor]] = {name: [] for name in target_names}

    for s_item in samples:
        x = s_item.hidden.to(device=dev, dtype=comp_dtype)
        rope = s_item.rope.to(dev)
        ctx = s_item.make_ctx(dev)
        _, _, _, mlp_in = layer_mod.forward_attention_residual(
            x, rope, ctx, local_attn_spec=s_item.local_attn_spec
        )

        x_norm = layer_mod.mlp.pre_norm(mlp_in, ctx.sizes)
        x_norm_cpu = x_norm.detach().cpu()
        if "mlp.split_linear" in captured:
            captured["mlp.split_linear"].append(x_norm_cpu)
        if "mlp.shared_gate_up_proj" in captured:
            captured["mlp.shared_gate_up_proj"].append(x_norm_cpu)
        if "mlp.gate_up_proj" in captured:
            captured["mlp.gate_up_proj"].append(x_norm_cpu)
        if "mlp.shared_down_proj" in captured:
            shared_act = swiglu7(
                layer_mod.mlp.shared_gate_up_proj(x_norm),
                layout=layer_mod.mlp.swiglu_layout,
                alpha=layer_mod.mlp.swiglu_alpha,
                limit=layer_mod.mlp.swiglu_limit,
                bias=layer_mod.mlp.swiglu_bias,
                out_dtype=mlp_in.dtype,
            )
            captured["mlp.shared_down_proj"].append(shared_act.detach().cpu())
    return captured
