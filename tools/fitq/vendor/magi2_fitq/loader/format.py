# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Layer-sharded FITQ 2.0 checkpoint format (`core.safetensors` + `moe_layer_XX.safetensors`)."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile
from typing import Any, Mapping, Optional, Sequence
import uuid

from safetensors import safe_open
from safetensors.torch import load as load_safetensors_bytes, save_file
import torch

from ..config import Magi2Config, config_from_dict, require_strict_int
from ..fitq_interop import get_fitq_interop
from ..kernels.fitq2_moe_bank import Fitq2HeadWeights

MANIFEST_NAME = "magi2_fitq_manifest.json"
CORE_SHARD_NAME = "core.safetensors"
FORMAT_VERSION = "magi2-fitq2-v1"
UNIFIED_SINGLE_FILE_LAYOUT = "unified_single_file"

_MOE_HEAD_PREFIX_RE = re.compile(r"^block\.layers\.(\d+)\.mlp\.heads\.")


def moe_shard_name(layer_idx: int) -> str:
    return f"moe_layer_{int(layer_idx):02d}.safetensors"


def parse_moe_head_bank_layer(key: str) -> Optional[int]:
    """Return layer index if `key` belongs to a routed MoE head bank (`block.layers.{L}.mlp.heads.*`), else None."""
    m = _MOE_HEAD_PREFIX_RE.match(key)
    return int(m.group(1)) if m is not None else None


def is_moe_head_bank_key(key: str) -> bool:
    """Return True iff `key` belongs to a routed MoE head bank (`block.layers.{L}.mlp.heads.*`)."""
    return _MOE_HEAD_PREFIX_RE.match(key) is not None


def _safe_shard_path(base_dir: Path, filename: str) -> Path:
    """Resolve `filename` strictly as a direct non-symlink child of `base_dir` (prevents path traversal & symlink escape)."""
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"Invalid shard filename: {filename!r}")
    p = Path(filename)
    if p.is_absolute() or p.name != filename or filename in (".", "..") or "/" in filename or "\\" in filename:
        raise ValueError(f"Unsafe shard filename (must be a plain basename): {filename!r}")
    candidate = base_dir / filename
    if candidate.is_symlink():
        raise ValueError(f"Refusing symlink checkpoint artifact: {filename!r}")
    resolved_base = base_dir.resolve()
    resolved_file = (resolved_base / filename).resolve()
    if resolved_file.parent != resolved_base:
        raise ValueError(f"Shard path escapes checkpoint directory: {filename!r}")
    return candidate


def _fsync_fd_strict(fd: int) -> None:
    """Fsync an open file descriptor, ignoring only unsupported-fs errors and never swallowing I/O errors."""
    try:
        os.fsync(fd)
    except OSError as exc:
        ignored = {errno.EINVAL, errno.EROFS}
        for attr in ("EOPNOTSUPP", "ENOTSUP"):
            val = getattr(errno, attr, None)
            if val is not None:
                ignored.add(val)
        if exc.errno not in ignored:
            raise


def _fsync_dir(directory: Path) -> None:
    """Best-effort POSIX directory fsync for durable atomic `os.replace` transitions."""
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            _fsync_fd_strict(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        ignored = {errno.EINVAL, errno.EROFS, errno.EACCES, errno.EPERM}
        for attr in ("EOPNOTSUPP", "ENOTSUP"):
            val = getattr(errno, attr, None)
            if val is not None:
                ignored.add(val)
        if exc.errno not in ignored:
            raise


_TORCH_DTYPE_TO_ST: dict[torch.dtype, str] = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
}
for _st_attr, _st_code in (
    ("float8_e4m3fn", "F8_E4M3"),
    ("float8_e5m2", "F8_E5M2"),
    ("uint16", "U16"),
    ("uint32", "U32"),
    ("uint64", "U64"),
):
    _dt_obj = getattr(torch, _st_attr, None)
    if _dt_obj is not None:
        _TORCH_DTYPE_TO_ST[_dt_obj] = _st_code


def _tensor_raw_uint8_view(t: torch.Tensor) -> memoryview:
    """Zero-copy contiguous CPU byte view for safetensors streaming serialization."""
    cpu_t = t.detach().cpu().contiguous()
    if cpu_t.numel() == 0:
        return memoryview(b"")
    raw_u8 = cpu_t.reshape(-1).view(torch.uint8)
    return memoryview(raw_u8.numpy())


def _write_safetensors_to_open_fd(
    fd: int,
    tensors: dict[str, torch.Tensor],
    metadata: Optional[dict[str, str]] = None,
) -> tuple[str, int]:
    """Stream safetensors directly through an already-open exclusive `fd` (zero path reopen, O(1) extra RAM).

    Takes ownership of `fd` (closes it before returning or raising), computes streaming SHA-256 over the
    exact bytes written, flushes and fsyncs strictly, and returns `(sha256_hex, total_bytes)`.
    """
    fd_owned = True
    try:
        items: list[tuple[str, torch.Tensor, str, list[int], int]] = []
        header: dict[str, Any] = {}
        if metadata:
            header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
        cursor = 0
        for key in sorted(tensors.keys()):
            val = tensors[key]
            st_dt = _TORCH_DTYPE_TO_ST.get(val.dtype)
            if st_dt is None:
                raise ValueError(f"Unsupported safetensors dtype {val.dtype} for tensor {key!r}")
            nbytes = int(val.numel()) * int(val.element_size())
            shape = [int(d) for d in val.shape]
            header[key] = {
                "dtype": st_dt,
                "shape": shape,
                "data_offsets": [cursor, cursor + nbytes],
            }
            items.append((key, val, st_dt, shape, nbytes))
            cursor += nbytes

        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(header_bytes)) % 8
        if pad:
            header_bytes += b" " * pad
        prefix = struct.pack("<Q", len(header_bytes))

        hasher = hashlib.sha256()
        total_bytes = 0
        chunk_bytes = 8 << 20
        with os.fdopen(fd, "wb") as fh:
            fd_owned = False
            fh.write(prefix)
            hasher.update(prefix)
            total_bytes += len(prefix)
            fh.write(header_bytes)
            hasher.update(header_bytes)
            total_bytes += len(header_bytes)
            for _, val, _, _, nbytes in items:
                if nbytes == 0:
                    continue
                mv = _tensor_raw_uint8_view(val)
                if len(mv) != nbytes:
                    raise RuntimeError(f"Safetensors byte view length mismatch: {len(mv)} != {nbytes}")
                off = 0
                while off < nbytes:
                    sub = mv[off : off + chunk_bytes]
                    fh.write(sub)
                    hasher.update(sub)
                    off += len(sub)
                total_bytes += nbytes
            fh.flush()
            _fsync_fd_strict(fh.fileno())
        return hasher.hexdigest(), total_bytes
    finally:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass


def _create_exclusive_temp_file(dst_path: Path) -> tuple[int, Path]:
    """Atomically create a unique private temporary file (`O_CREAT|O_EXCL|O_NOFOLLOW`) sibling to `dst_path`."""
    if dst_path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink path: {dst_path}")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow
    for _ in range(16):
        tmp = dst_path.parent / f".{dst_path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
        try:
            fd = os.open(str(tmp), flags, 0o600)
            return fd, tmp
        except FileExistsError:
            continue
    raise FileExistsError(f"Failed to create unique temporary file for {dst_path}")


def _atomic_save_safetensors_exclusive(
    dst_path: Path,
    tensors: dict[str, torch.Tensor],
    metadata: Optional[dict[str, str]] = None,
    *,
    overwrite: bool = True,
) -> tuple[str, int]:
    """Write safetensors through a single pinned exclusive fd and publish atomically (returns `(sha256, bytes)`)."""
    fd, tmp = _create_exclusive_temp_file(dst_path)
    try:
        digest, nbytes = _write_safetensors_to_open_fd(fd, tensors, metadata=metadata)
        _publish_temp_file_atomic(tmp, dst_path, overwrite=overwrite)
        _fsync_dir(dst_path.parent)
        return digest, nbytes
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_text_exclusive(dst_path: Path, text: str, *, overwrite: bool = True) -> None:
    """Atomically write UTF-8 text via an exclusive unique temp file with strict file + directory fsync."""
    raw = text.encode("utf-8")
    fd, tmp = _create_exclusive_temp_file(dst_path)
    fd_owned = True
    try:
        with os.fdopen(fd, "wb") as fh:
            fd_owned = False
            fh.write(raw)
            fh.flush()
            _fsync_fd_strict(fh.fileno())
        _publish_temp_file_atomic(tmp, dst_path, overwrite=overwrite)
        _fsync_dir(dst_path.parent)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)
        raise


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_fd(fd: int, chunk_bytes: int = 1 << 23) -> str:
    """Hash a pinned open file descriptor via `os.pread` (does not perturb fd offset)."""
    h = hashlib.sha256()
    size = os.fstat(fd).st_size
    offset = 0
    while offset < size:
        chunk = os.pread(fd, min(chunk_bytes, size - offset), offset)
        if not chunk:
            break
        h.update(chunk)
        offset += len(chunk)
    return h.hexdigest()


def read_fd_bytes(fd: int, *, max_bytes: int = 16 << 20) -> bytes:
    """Read a small regular file descriptor via `os.pread` without perturbing fd offset."""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Pinned fd={fd} is not a regular file")
    size = int(st.st_size)
    if size > max_bytes:
        raise ValueError(f"Pinned metadata file fd={fd} exceeds limit ({size} > {max_bytes} bytes)")
    buf = bytearray(size)
    mv = memoryview(buf)
    offset = 0
    while offset < size:
        chunk = os.pread(fd, min(1 << 20, size - offset), offset)
        if not chunk:
            raise EOFError(f"Unexpected short read on fd={fd}: read {offset} of {size} bytes")
        mv[offset : offset + len(chunk)] = chunk
        offset += len(chunk)
    return bytes(buf)


def acquire_checkpoint_lock(checkpoint_dir: Path, *, exclusive: bool) -> Optional[int]:
    """Acquire non-blocking exclusive (writer) or shared (reader) OS lock on `.{name}.publish.lock`.

    Keeps a stable regular lockfile inode (never unlinked on release) so concurrent readers and
    writers synchronize cleanly without open-before-lock inode races.
    """
    lock_path = checkpoint_dir.parent / f".{checkpoint_dir.name}.publish.lock"
    if lock_path.is_symlink():
        raise ValueError(f"Refusing to use symlink lock path: {lock_path}")
    if sys.platform == "win32":
        if not exclusive:
            return None
        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(str(lock_path), flags, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Lock path is not a regular file: {lock_path}")
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except BaseException as exc:
            os.close(fd)
            if isinstance(exc, OSError):
                raise BlockingIOError(
                    f"Another MAGI2-FITQ process holds the publication lock for {checkpoint_dir} ({lock_path})"
                ) from exc
            raise
        return fd

    import fcntl

    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if exclusive:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | nofollow, 0o600)
    else:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | nofollow, 0o600)
        except OSError as exc:
            if exc.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
                raise
            # Read-only filesystem fallback: lock existing lockfile if present, else rely on pinned fds.
            try:
                fd = os.open(str(lock_path), os.O_RDONLY | nofollow)
            except OSError:
                return None

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Lock path is not a regular file: {lock_path}")
        mode = (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB
        fcntl.flock(fd, mode)
    except BaseException as exc:
        os.close(fd)
        if isinstance(exc, OSError):
            role = "exclusive publication" if exclusive else "shared reader"
            raise BlockingIOError(
                f"Unable to acquire {role} lock for {checkpoint_dir} ({lock_path}): "
                "another MAGI2-FITQ reader or writer is active on this checkpoint"
            ) from exc
        raise
    return fd


def release_checkpoint_lock(fd: Optional[int]) -> None:
    """Release OS lock by closing the descriptor WITHOUT unlinking the stable lockfile inode."""
    if fd is None:
        return
    try:
        if sys.platform == "win32":
            import msvcrt

            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _encode_json_u8(obj: dict[str, Any]) -> torch.Tensor:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8)


def _decode_json_u8(tensor: torch.Tensor) -> dict[str, Any]:
    return json.loads(bytes(tensor.detach().cpu().to(torch.uint8).tolist()).decode("utf-8"))


def write_moe_layer_shard(
    out_dir: str | Path,
    layer_idx: int,
    heads: list[Fitq2HeadWeights],
    *,
    num_experts: int,
    d_head: int,
    d_expert: int,
) -> dict[str, Any]:
    """Write all `H` heads' FITQ 2.0 3D banks for one MoE layer into `moe_layer_{L:02d}.safetensors`."""
    out_path = Path(out_dir) / moe_shard_name(layer_idx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}

    for h_idx, hw in enumerate(heads):
        p = f"block.layers.{layer_idx}.mlp.heads.{h_idx}"
        tensors[f"{p}.w13.streams"] = hw.w13_streams.detach().cpu().contiguous()
        tensors[f"{p}.w13.s_row"] = hw.w13_s_row.detach().cpu().to(torch.float32).contiguous()
        if hw.w13_sign_in is not None:
            tensors[f"{p}.w13.sign_in"] = hw.w13_sign_in.detach().cpu().to(torch.int32).contiguous()
        tensors[f"{p}.w13.comfy_quant"] = _encode_json_u8({
            "format": "fitq2",
            "version": "2.0",
            "kind": "mhl_moe_bank",
            "code": hw.code_w13,
            "unit": float(hw.unit_w13),
            "rot_in": int(hw.rot_in_w13),
            "rot_out": 1,
            "num_experts": int(num_experts),
            "out_features": int(2 * d_expert),
            "in_features": int(d_head),
        })

        tensors[f"{p}.w2.streams"] = hw.w2_streams.detach().cpu().contiguous()
        tensors[f"{p}.w2.s_row"] = hw.w2_s_row.detach().cpu().to(torch.float32).contiguous()
        if hw.w2_sign_in is not None:
            tensors[f"{p}.w2.sign_in"] = hw.w2_sign_in.detach().cpu().to(torch.int32).contiguous()
        tensors[f"{p}.w2.comfy_quant"] = _encode_json_u8({
            "format": "fitq2",
            "version": "2.0",
            "kind": "mhl_moe_bank",
            "code": hw.code_w2,
            "unit": float(hw.unit_w2),
            "rot_in": int(hw.rot_in_w2),
            "rot_out": 1,
            "num_experts": int(num_experts),
            "out_features": int(d_head),
            "in_features": int(d_expert),
        })

    shard_sha256, shard_bytes = _atomic_save_safetensors_exclusive(
        out_path,
        tensors,
        metadata={
            "format": FORMAT_VERSION,
            "layer_idx": str(layer_idx),
            "num_heads": str(len(heads)),
        },
        overwrite=True,
    )
    return {
        "layer_idx": int(layer_idx),
        "file": out_path.name,
        "bytes": int(shard_bytes),
        "sha256": shard_sha256,
        "num_heads": len(heads),
        "code_w13": heads[0].code_w13 if heads else None,
        "code_w2": heads[0].code_w2 if heads else None,
    }


def _is_power_of_2(v: int) -> bool:
    return v > 0 and (v & (v - 1)) == 0


def validate_moe_bank_entry(
    label: str,
    conf: dict[str, Any],
    *,
    stream_dtype: str,
    stream_shape: tuple[int, ...],
    s_row: torch.Tensor,
    sign_in_meta: Optional[tuple[str, tuple[int, ...]]],
    interop: Any = None,
    expected_num_experts: Optional[int] = None,
    expected_out_features: Optional[int] = None,
    expected_in_features: Optional[int] = None,
) -> tuple[str, float, int, int, int, int]:
    """Shared strict FITQ2 3D MoE bank validator executed identically by BOTH staging and runtime loading."""
    interop = interop or get_fitq_interop()
    if conf.get("format") != "fitq2" or conf.get("kind") != "mhl_moe_bank":
        raise ValueError(f"Invalid FITQ2 MoE bank metadata at {label}: {conf!r}")
    code = str(conf.get("code", ""))
    if not interop.spec.is_v2_code(code):
        raise ValueError(f"Unsupported FITQ2 code at {label}: {code!r}")
    raw_unit = conf.get("unit", 0.0)
    if isinstance(raw_unit, bool) or not isinstance(raw_unit, (int, float)):
        raise ValueError(f"Invalid unit type at {label}: {raw_unit!r}")
    unit = float(raw_unit)
    if not math.isfinite(unit) or unit <= 0.0:
        raise ValueError(f"Invalid non-positive/non-finite unit at {label}: {unit!r}")
    rot_in = require_strict_int(conf.get("rot_in"), f"{label}.rot_in")
    rot_out = require_strict_int(conf.get("rot_out", 1), f"{label}.rot_out")
    e_exp = require_strict_int(conf.get("num_experts"), f"{label}.num_experts")
    n_exp = require_strict_int(conf.get("out_features"), f"{label}.out_features")
    k_exp = require_strict_int(conf.get("in_features"), f"{label}.in_features")
    if e_exp <= 0 or n_exp <= 0 or k_exp <= 0 or (n_exp % 16) != 0 or (k_exp % 16) != 0:
        raise ValueError(
            f"Corrupt {label} tile dimensions (must be positive multiples of 16): E={e_exp}, N={n_exp}, K={k_exp}"
        )
    if rot_out != 1 or not _is_power_of_2(rot_in) or rot_in > 4096 or (k_exp % rot_in) != 0:
        raise ValueError(f"Invalid rotation at {label}: rot_in={rot_in}, rot_out={rot_out} for K={k_exp}")
    if expected_num_experts is not None and e_exp != expected_num_experts:
        raise ValueError(f"{label}: num_experts {e_exp} != configured {expected_num_experts}")
    if expected_out_features is not None and n_exp != expected_out_features:
        raise ValueError(f"{label}: out_features {n_exp} != configured {expected_out_features}")
    if expected_in_features is not None and k_exp != expected_in_features:
        raise ValueError(f"{label}: in_features {k_exp} != configured {expected_in_features}")

    spec = interop.spec._spec(code)
    expected_words = (k_exp // 16) * int(spec.W)
    if stream_dtype not in ("I32", "U32"):
        raise ValueError(f"Corrupt {label}.streams dtype {stream_dtype} != I32/U32")
    if len(stream_shape) != 3 or tuple(stream_shape) != (e_exp, n_exp // 16, expected_words):
        raise ValueError(
            f"Corrupt {label}.streams shape {tuple(stream_shape)} != {(e_exp, n_exp // 16, expected_words)}"
        )
    if s_row.dtype != torch.float32 or s_row.ndim != 2 or tuple(s_row.shape) != (e_exp, n_exp):
        raise ValueError(
            f"Corrupt {label}.s_row dtype/shape {s_row.dtype} {tuple(s_row.shape)} != float32 {(e_exp, n_exp)}"
        )
    if not torch.isfinite(s_row).all() or bool((s_row <= 0.0).any()):
        raise ValueError(f"Invalid non-finite or non-positive s_row tensor at {label}")

    exp_si = ((k_exp + 31) // 32,)
    if rot_in > 1 and sign_in_meta is None:
        raise ValueError(f"Missing required {label}.sign_in for rot_in={rot_in}")
    if sign_in_meta is not None:
        si_dt, si_shp = sign_in_meta
        if si_dt not in ("I32", "U32") or tuple(si_shp) != exp_si:
            raise ValueError(f"Corrupt {label}.sign_in dtype/shape {si_dt} {si_shp} != I32 {exp_si}")
    return code, unit, rot_in, e_exp, n_exp, k_exp


def _tensor_i32_tag(t: torch.Tensor) -> str:
    if t.dtype == torch.int32:
        return "I32"
    if t.dtype == torch.uint32:
        return "U32"
    return str(t.dtype)


def _parse_heads_from_dict(
    tensors: dict[str, torch.Tensor],
    layer_idx: int,
    num_heads: int,
    *,
    expected_num_experts: Optional[int] = None,
    expected_d_head: Optional[int] = None,
    expected_d_expert: Optional[int] = None,
) -> list[Fitq2HeadWeights]:
    heads: list[Fitq2HeadWeights] = []
    interop = get_fitq_interop()
    for h_idx in range(num_heads):
        p = f"block.layers.{layer_idx}.mlp.heads.{h_idx}"
        c13 = _decode_json_u8(tensors[f"{p}.w13.comfy_quant"])
        c2 = _decode_json_u8(tensors[f"{p}.w2.comfy_quant"])
        s13 = tensors[f"{p}.w13.streams"]
        s2 = tensors[f"{p}.w2.streams"]
        r13 = tensors[f"{p}.w13.s_row"]
        r2 = tensors[f"{p}.w2.s_row"]
        si13 = tensors.get(f"{p}.w13.sign_in")
        si2 = tensors.get(f"{p}.w2.sign_in")

        code13, u13, rot13, e13, n13, k13 = validate_moe_bank_entry(
            f"{p}.w13",
            c13,
            stream_dtype=_tensor_i32_tag(s13),
            stream_shape=tuple(s13.shape),
            s_row=r13,
            sign_in_meta=None if si13 is None else (_tensor_i32_tag(si13), tuple(si13.shape)),
            interop=interop,
            expected_num_experts=expected_num_experts,
            expected_out_features=None if expected_d_expert is None else 2 * expected_d_expert,
            expected_in_features=expected_d_head,
        )
        code2, u2, rot2, e2, n2, k2 = validate_moe_bank_entry(
            f"{p}.w2",
            c2,
            stream_dtype=_tensor_i32_tag(s2),
            stream_shape=tuple(s2.shape),
            s_row=r2,
            sign_in_meta=None if si2 is None else (_tensor_i32_tag(si2), tuple(si2.shape)),
            interop=interop,
            expected_num_experts=expected_num_experts,
            expected_out_features=expected_d_head,
            expected_in_features=expected_d_expert,
        )
        if e13 != e2 or n13 != 2 * k2 or k13 != n2:
            raise ValueError(f"Mismatched w13/w2 metadata dimensions at {p}: w13={c13}, w2={c2}")

        if s13.dtype == torch.uint32:
            s13 = s13.view(torch.int32)
        if s2.dtype == torch.uint32:
            s2 = s2.view(torch.int32)

        heads.append(
            Fitq2HeadWeights(
                code_w13=code13,
                unit_w13=u13,
                rot_in_w13=rot13,
                w13_streams=s13,
                w13_s_row=r13.to(torch.float32),
                w13_sign_in=None if si13 is None else si13.view(torch.int32),
                code_w2=code2,
                unit_w2=u2,
                rot_in_w2=rot2,
                w2_streams=s2,
                w2_s_row=r2.to(torch.float32),
                w2_sign_in=None if si2 is None else si2.view(torch.int32),
            )
        )
    return heads


def read_moe_layer_shard(
    path: str | Path,
    layer_idx: int,
    num_heads: int,
    *,
    expected_num_experts: Optional[int] = None,
    expected_d_head: Optional[int] = None,
    expected_d_expert: Optional[int] = None,
) -> list[Fitq2HeadWeights]:
    """Read a `moe_layer_{L:02d}.safetensors` shard from disk via `safe_open`."""
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        for k in fh.keys():
            tensors[k] = fh.get_tensor(k)
    return _parse_heads_from_dict(
        tensors,
        layer_idx,
        num_heads,
        expected_num_experts=expected_num_experts,
        expected_d_head=expected_d_head,
        expected_d_expert=expected_d_expert,
    )


def read_moe_layer_shard_bytes(
    raw_bytes: bytes,
    layer_idx: int,
    num_heads: int,
    *,
    expected_num_experts: Optional[int] = None,
    expected_d_head: Optional[int] = None,
    expected_d_expert: Optional[int] = None,
) -> list[Fitq2HeadWeights]:
    """Parse an in-memory safetensors shard buffer (used by sequential `pread` NVMe streaming)."""
    tensors = load_safetensors_bytes(raw_bytes)
    return _parse_heads_from_dict(
        tensors,
        layer_idx,
        num_heads,
        expected_num_experts=expected_num_experts,
        expected_d_head=expected_d_head,
        expected_d_expert=expected_d_expert,
    )


def write_manifest(
    out_dir: str | Path,
    config: Magi2Config,
    core_meta: dict[str, Any],
    moe_shards: list[dict[str, Any]],
    *,
    quant_summary: dict[str, Any] | None = None,
) -> Path:
    """Write canonical `magi2_fitq_manifest.json` + companion `config.json` atomically."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    total_moe_bytes = sum(int(s["bytes"]) for s in moe_shards)
    manifest = {
        "format": FORMAT_VERSION,
        "variant": config.variant,
        "model_config": config.to_dict(),
        "core_shard": core_meta,
        "moe_shards": sorted(moe_shards, key=lambda s: int(s["layer_idx"])),
        "total_bytes": int(core_meta["bytes"]) + total_moe_bytes,
        "total_moe_bytes": total_moe_bytes,
        "quant_summary": quant_summary or {},
    }
    man_path = d / MANIFEST_NAME
    _atomic_write_text_exclusive(man_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    cfg_path = d / "config.json"
    cfg_doc = dict(config.to_dict())
    cfg_doc["quantization_config"] = {
        "quant_method": "fitq2_mhl_moe",
        "version": "2.0",
        "manifest": MANIFEST_NAME,
    }
    _atomic_write_text_exclusive(cfg_path, json.dumps(cfg_doc, indent=2, sort_keys=True) + "\n")
    return man_path


def verify_manifest(
    checkpoint_dir: str | Path,
    *,
    verify_hashes: bool = True,
    manifest_doc: Optional[dict[str, Any]] = None,
    pinned_core_fd: Optional[int] = None,
    pinned_moe_fds: Optional[Mapping[int, int]] = None,
    require_pinned: bool = False,
) -> dict[str, Any]:
    """Verify manifest integrity, canonical shard filenames, uniqueness, sizes, and SHA-256 digests.

    Returns `verified_core_path` and `verified_moe_paths` bound directly to the hashed files.
    When `manifest_doc` / `pinned_core_fd` / `pinned_moe_fds` are provided, verification runs
    directly against those pinned snapshots & descriptors (eliminating verify-vs-open races).
    When `require_pinned=True`, missing pinned descriptors fail closed instead of falling back to pathnames.
    """
    d = Path(checkpoint_dir)
    if manifest_doc is not None:
        doc = manifest_doc
    else:
        man_path = d / MANIFEST_NAME
        if not man_path.is_file():
            raise FileNotFoundError(f"Missing {MANIFEST_NAME} in {d}")
        doc = json.loads(man_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("format") != FORMAT_VERSION:
        raise ValueError(f"Unsupported manifest format {doc.get('format') if isinstance(doc, dict) else type(doc).__name__!r} != {FORMAT_VERSION!r}")
    cfg = config_from_dict(doc["model_config"])
    errors: list[str] = []
    seen_files: set[str] = set()

    def _check_shard(
        entry: Any,
        label: str,
        expected_filename: str,
        pinned_fd: Optional[int] = None,
    ) -> tuple[int, Optional[Path]]:
        if not isinstance(entry, dict):
            errors.append(f"{label}: shard manifest entry must be a dict, got {type(entry).__name__}")
            return 0, None
        fname = entry.get("file", "")
        if fname != expected_filename:
            errors.append(f"{label}: non-canonical filename {fname!r} != {expected_filename!r}")
        if fname in seen_files:
            errors.append(f"{label}: duplicate shard filename {fname!r}")
        seen_files.add(fname)
        try:
            sp = _safe_shard_path(d, fname)
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
            return 0, None
        if pinned_fd is None:
            if require_pinned:
                errors.append(f"{label}: missing pinned descriptor for {fname} (pathname fallback prohibited)")
                return 0, None
            if not sp.is_file():
                errors.append(f"{label}: missing file {fname}")
                return 0, None
        try:
            expected_bytes = require_strict_int(entry.get("bytes"), f"{label}.bytes", min_val=0)
        except ValueError as exc:
            errors.append(str(exc))
            return 0, None
        sz = os.fstat(pinned_fd).st_size if pinned_fd is not None else sp.stat().st_size
        if sz != expected_bytes:
            errors.append(f"{label}: size {sz} != {expected_bytes}")
        if verify_hashes:
            exp_sha = entry.get("sha256")
            if not isinstance(exp_sha, str) or not exp_sha:
                errors.append(f"{label}: missing or non-string sha256")
            else:
                got = sha256_fd(pinned_fd) if pinned_fd is not None else sha256_file(sp)
                if got != exp_sha:
                    errors.append(f"{label}: sha256 mismatch ({got[:12]} != {exp_sha[:12]})")
        return sz, sp

    core_sz, core_path = _check_shard(doc.get("core_shard"), "core", CORE_SHARD_NAME, pinned_fd=pinned_core_fd)
    moe_entries = doc.get("moe_shards", [])
    if not isinstance(moe_entries, list):
        errors.append(f"moe_shards must be a list, got {type(moe_entries).__name__}")
        moe_entries = []
    seen_layers: set[int] = set()
    moe_paths: dict[int, Path] = {}
    moe_sz_sum = 0
    for idx_e, entry in enumerate(moe_entries):
        if not isinstance(entry, dict):
            errors.append(f"moe_shards[{idx_e}]: expected dict, got {type(entry).__name__}")
            continue
        try:
            l_idx = require_strict_int(entry.get("layer_idx"), f"moe_shards[{idx_e}].layer_idx", min_val=0)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if l_idx in seen_layers:
            errors.append(f"duplicate moe_shards entry for layer {l_idx}")
        seen_layers.add(l_idx)
        p_fd = pinned_moe_fds.get(l_idx) if pinned_moe_fds is not None else None
        sz, sp = _check_shard(entry, f"moe_layer_{l_idx:02d}", moe_shard_name(l_idx), pinned_fd=p_fd)
        moe_sz_sum += sz
        if sp is not None:
            moe_paths[l_idx] = sp
    expected_moe = set(cfg.moe.moe_layers) if cfg.moe.enabled else set()
    if seen_layers != expected_moe:
        errors.append(f"moe layer set {sorted(seen_layers)} != expected {sorted(expected_moe)}")

    expected_total = core_sz + moe_sz_sum
    reported_total = 0
    try:
        reported_total = require_strict_int(doc.get("total_bytes"), "total_bytes", min_val=0)
        if len(errors) == 0 and reported_total != expected_total:
            errors.append(f"total_bytes {reported_total} != actual sum {expected_total}")
    except ValueError as exc:
        errors.append(str(exc))

    return {
        "ok": len(errors) == 0,
        "variant": cfg.variant,
        "checkpoint_dir": str(d),
        "total_bytes": reported_total,
        "num_moe_shards": len(moe_entries),
        "verified_core_path": str(core_path) if core_path is not None else None,
        "verified_moe_paths": {k: str(v) for k, v in sorted(moe_paths.items())},
        "errors": errors,
    }


def _publish_temp_file_atomic(tmp_path: Path, out_path: Path, *, overwrite: bool) -> None:
    """Publish a uniquely-created temp file with atomic no-clobber (`overwrite=False`) or `os.replace`."""
    if out_path.is_symlink():
        raise ValueError(f"Refusing to publish over symlink: {out_path}")
    if out_path.exists() and out_path.is_dir():
        raise ValueError(f"Output path is a directory, expected file path: {out_path}")
    if overwrite:
        os.replace(tmp_path, out_path)
        _fsync_dir(out_path.parent)
        return
    try:
        os.link(tmp_path, out_path)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Destination file already exists: {out_path}; pass overwrite=True to replace."
        ) from exc
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
            raise
        # Kernel-enforced atomic no-clobber fallback on filesystems without hardlink support:
        # create `out_path` strictly via `O_CREAT|O_EXCL|O_NOFOLLOW` instead of racy `exists()+replace()`.
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        try:
            dst_fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow, 0o600)
        except FileExistsError as exists_exc:
            raise FileExistsError(
                f"Destination file already exists: {out_path}; pass overwrite=True to replace."
            ) from exists_exc
        dst_fd_owned = True
        try:
            src_fd = os.open(str(tmp_path), os.O_RDONLY | nofollow)
            try:
                with os.fdopen(dst_fd, "wb") as dst_fh:
                    dst_fd_owned = False
                    while True:
                        buf = os.read(src_fd, 8 << 20)
                        if not buf:
                            break
                        dst_fh.write(buf)
                    dst_fh.flush()
                    _fsync_fd_strict(dst_fh.fileno())
            finally:
                os.close(src_fd)
            _fsync_dir(out_path.parent)
        except BaseException:
            if dst_fd_owned:
                try:
                    os.close(dst_fd)
                except OSError:
                    pass
            out_path.unlink(missing_ok=True)
            raise
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return
    _fsync_dir(out_path.parent)
    try:
        os.unlink(tmp_path)
    except OSError:
        pass


def _merge_safetensors_streaming(
    part_paths: list[Path],
    out_path: Path,
    metadata: dict[str, str],
    *,
    pinned_part_fds: Optional[list[tuple[int, tuple[int, int, int, int, int]]]] = None,
    overwrite: bool = True,
) -> str:
    """Merge multiple safetensors files into one safetensors file using O(1) RAM (8 MiB stream buffer).

    Uses strict safetensors header validation (header size bounds, duplicate-key rejection, dtype/shape
    byte-count verification, non-overlapping spans), descriptor-pinned `os.pread` copies when `os.pread`
    is available, exclusive `tempfile.mkstemp`, streaming SHA-256 computation, pre-publication header
    validation of the finished temp file, and atomic no-clobber publication when `overwrite=False`.
    Returns the hex SHA-256 digest of the published file.
    """
    from .nvme_streamer import (
        _MAX_SAFETENSORS_HEADER_BYTES,
        _ST_DTYPE_TO_TORCH,
        _SUPPORTS_PREAD,
        _PinnedSafeTensorsReader,
        _parse_json_no_duplicates,
        _stat_identity,
    )

    if out_path.is_symlink():
        raise ValueError(f"Refusing to write merged safetensors to symlink: {out_path}")
    if out_path.exists() and out_path.is_dir():
        raise ValueError(f"Output path is a directory, expected file path: {out_path}")
    if not overwrite and out_path.exists():
        raise FileExistsError(
            f"Output safetensors already exists: {out_path}; pass overwrite=True to replace."
        )

    header: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    # Each span: (part_idx, file_offset, nbytes)
    spans: list[tuple[int, int, int]] = []
    out_cursor = 0

    opened_internal_fds: list[int] = []
    pinned_readers: list[_PinnedSafeTensorsReader] = []
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    use_pinned = _SUPPORTS_PREAD and (pinned_part_fds is not None or True)

    try:
        if use_pinned:
            fd_pairs: list[tuple[int, Optional[tuple[int, int, int, int, int]]]] = []
            if pinned_part_fds is not None:
                if len(pinned_part_fds) != len(part_paths):
                    raise ValueError(
                        f"pinned_part_fds length ({len(pinned_part_fds)}) != part_paths length ({len(part_paths)})"
                    )
                for fd_p, st_p in pinned_part_fds:
                    fd_pairs.append((int(fd_p), st_p))
            else:
                for part in part_paths:
                    fd_i = os.open(str(part), os.O_RDONLY | nofollow)
                    try:
                        st_i = os.fstat(fd_i)
                        if not stat.S_ISREG(st_i.st_mode):
                            raise ValueError(f"Safetensors part is not a regular file: {part}")
                    except BaseException:
                        os.close(fd_i)
                        raise
                    opened_internal_fds.append(fd_i)
                    fd_pairs.append((fd_i, _stat_identity(st_i)))

            for part_idx, (fd_p, st_p) in enumerate(fd_pairs):
                reader = _PinnedSafeTensorsReader(fd_p, expected_stat=st_p)
                pinned_readers.append(reader)
                entries = [(k, reader.get_meta(k)) for k in reader.keys()]
                entries.sort(key=lambda kv: kv[1][2])
                for key, (dt_name, shape, s0, s1) in entries:
                    if key in header:
                        raise ValueError(f"Duplicate tensor key during streaming safetensors merge: {key!r}")
                    nbytes = s1 - s0
                    header[key] = {
                        "dtype": dt_name,
                        "shape": list(shape),
                        "data_offsets": [out_cursor, out_cursor + nbytes],
                    }
                    spans.append((part_idx, reader.data_base + s0, nbytes))
                    out_cursor += nbytes
        else:
            for part_idx, part in enumerate(part_paths):
                part_size = part.stat().st_size
                with open(part, "rb") as fh:
                    hdr_len_raw = fh.read(8)
                    if len(hdr_len_raw) != 8:
                        raise ValueError(f"Corrupt safetensors part file (truncated length): {part}")
                    hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
                    if hdr_len <= 0 or hdr_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > part_size:
                        raise ValueError(
                            f"Invalid safetensors header length {hdr_len} in {part} (size={part_size})"
                        )
                    part_hdr = _parse_json_no_duplicates(fh.read(hdr_len).decode("utf-8"))
                    if not isinstance(part_hdr, dict):
                        raise ValueError(f"Corrupt safetensors header in {part}")
                    data_base = 8 + hdr_len
                data_limit = part_size - data_base
                raw_entries = [(k, v) for k, v in part_hdr.items() if k != "__metadata__"]
                validated: list[tuple[str, str, list[int], int, int]] = []
                for key, info in raw_entries:
                    if not isinstance(info, dict):
                        raise ValueError(f"Corrupt safetensors metadata for {key!r} in {part}")
                    dt_name = info.get("dtype")
                    if dt_name not in _ST_DTYPE_TO_TORCH:
                        raise ValueError(f"Unsupported safetensors dtype {dt_name!r} for {key!r} in {part}")
                    raw_shape = info.get("shape")
                    if not isinstance(raw_shape, list):
                        raise ValueError(f"Invalid safetensors shape for {key!r} in {part}")
                    shape = [require_strict_int(d, f"{key}.shape[{i}]", min_val=0) for i, d in enumerate(raw_shape)]
                    offsets = info.get("data_offsets")
                    if not isinstance(offsets, list) or len(offsets) != 2:
                        raise ValueError(f"Invalid safetensors data_offsets for {key!r} in {part}")
                    s0 = require_strict_int(offsets[0], f"{key}.data_offsets[0]", min_val=0)
                    s1 = require_strict_int(offsets[1], f"{key}.data_offsets[1]", min_val=s0, max_val=data_limit)
                    exp_nb = int(math.prod(shape)) * int(_ST_DTYPE_TO_TORCH[dt_name].itemsize)
                    if (s1 - s0) != exp_nb:
                        raise ValueError(f"Safetensors byte span mismatch for {key!r} in {part}: {s1 - s0} != {exp_nb}")
                    validated.append((key, str(dt_name), shape, s0, s1))
                validated.sort(key=lambda item: (item[3], item[4]))
                prev_end = 0
                for key, dt_name, shape, s0, s1 in validated:
                    if s0 < prev_end:
                        raise ValueError(f"Overlapping safetensors spans in {part} near {key!r}")
                    prev_end = s1
                    if key in header:
                        raise ValueError(f"Duplicate tensor key during streaming safetensors merge: {key!r}")
                    nbytes = s1 - s0
                    header[key] = {
                        "dtype": dt_name,
                        "shape": shape,
                        "data_offsets": [out_cursor, out_cursor + nbytes],
                    }
                    spans.append((part_idx, data_base + s0, nbytes))
                    out_cursor += nbytes

        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(header_bytes)) % 8
        if pad:
            header_bytes += b" " * pad
        hdr_prefix = struct.pack("<Q", len(header_bytes))

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_path = _create_exclusive_temp_file(out_path)
        buf_size = 8 << 20
        hasher = hashlib.sha256()
        try:
            with os.fdopen(tmp_fd, "wb") as out_fh:
                tmp_fd = -1
                out_fh.write(hdr_prefix)
                hasher.update(hdr_prefix)
                out_fh.write(header_bytes)
                hasher.update(header_bytes)

                if use_pinned:
                    for part_idx, file_off, rem in spans:
                        reader = pinned_readers[part_idx]
                        off = file_off
                        left = rem
                        while left > 0:
                            chunk = os.pread(reader.fd, min(buf_size, left), off)
                            if not chunk:
                                raise EOFError(
                                    f"Unexpected short read streaming pinned part {part_paths[part_idx]} "
                                    f"(remaining {left} of {rem} bytes)"
                                )
                            out_fh.write(chunk)
                            hasher.update(chunk)
                            off += len(chunk)
                            left -= len(chunk)
                    for reader in pinned_readers:
                        reader.verify_unchanged()
                else:
                    idx = 0
                    while idx < len(spans):
                        p_idx = spans[idx][0]
                        part = part_paths[p_idx]
                        with open(part, "rb") as in_fh:
                            while idx < len(spans) and spans[idx][0] == p_idx:
                                _, file_off, rem = spans[idx]
                                in_fh.seek(file_off)
                                while rem > 0:
                                    chunk = in_fh.read(min(buf_size, rem))
                                    if not chunk:
                                        raise IOError(f"Unexpected EOF streaming {part}")
                                    out_fh.write(chunk)
                                    hasher.update(chunk)
                                    rem -= len(chunk)
                                idx += 1
                out_fh.flush()
                _fsync_fd_strict(out_fh.fileno())

            # Validate the completed temporary safetensors file header strictly before publication!
            expected_tensor_count = len(header) - 1
            if _SUPPORTS_PREAD:
                vfd = os.open(str(tmp_path), os.O_RDONLY | nofollow)
                try:
                    v_reader = _PinnedSafeTensorsReader(vfd)
                    if len(v_reader.keys()) != expected_tensor_count:
                        raise RuntimeError(
                            f"Merged safetensors temp file key count mismatch: "
                            f"{len(v_reader.keys())} != {expected_tensor_count}"
                        )
                finally:
                    os.close(vfd)
            else:
                with safe_open(str(tmp_path), framework="pt", device="cpu") as v_fh:
                    if len(list(v_fh.keys())) != expected_tensor_count:
                        raise RuntimeError("Merged safetensors temp file key count mismatch")

            _publish_temp_file_atomic(tmp_path, out_path, overwrite=overwrite)
            return hasher.hexdigest()
        except BaseException:
            if tmp_fd >= 0:
                try:
                    os.close(tmp_fd)
                except OSError:
                    pass
            tmp_path.unlink(missing_ok=True)
            raise
    finally:
        for fd_i in opened_internal_fds:
            try:
                os.close(fd_i)
            except OSError:
                pass


def merge_sharded_to_single_safetensors(
    checkpoint_dir: str | Path,
    output_file: str | Path,
    *,
    overwrite: bool = False,
    verify_hashes: bool = False,
    write_sha256_sidecar: bool = False,
    extra_forbidden_dirs: Sequence[str | Path] = (),
    extra_forbidden_files: Sequence[str | Path] = (),
    _src_lock_held: bool = False,
    _dst_lock_held: bool = False,
) -> dict[str, Any]:
    """Merge a verified sharded MAGI-2 FITQ 2.0 directory into ONE unified `.safetensors` file using O(1) RAM.

    Acquires a shared source checkpoint lock + exclusive destination lock, pins all source shards via
    `O_NOFOLLOW` + `S_ISREG`, verifies manifest/hashes and copies bytes strictly through those pinned
    descriptors (immune to pathname replacement), validates the completed temporary file, and publishes
    atomically with no-clobber semantics when `overwrite=False`.
    """
    from .nvme_streamer import _SUPPORTS_DIRFD_OPEN, _SUPPORTS_PREAD, _stat_identity

    src_dir = Path(checkpoint_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source checkpoint directory does not exist: {src_dir}")
    src_dir_res = src_dir.resolve()

    out_path = Path(output_file)
    if out_path.is_symlink():
        raise ValueError(f"Refusing to write unified safetensors to symlink: {out_path}")
    if out_path.exists():
        if out_path.is_dir():
            raise ValueError(f"Output path is a directory, expected file path: {out_path}")
        if not overwrite:
            raise FileExistsError(
                f"Unified safetensors output already exists: {out_path}; pass overwrite=True to replace."
            )

    out_res = out_path.parent.resolve() / out_path.name
    src_lock_path = src_dir_res.parent / f".{src_dir_res.name}.publish.lock"
    out_lock_path = out_res.parent / f".{out_res.name}.publish.lock"
    sidecar_path = Path(f"{out_path}.sha256")
    sidecar_res = out_res.parent / f"{out_res.name}.sha256"

    forbidden_dirs = [src_dir_res] + [Path(d).resolve() for d in extra_forbidden_dirs if d is not None]
    forbidden_files = {src_lock_path, out_lock_path}
    for fdir in forbidden_dirs:
        forbidden_files.add(fdir.parent / f".{fdir.name}.publish.lock")
        forbidden_files.add(fdir.parent / f".{fdir.name}.resume.lock")
    for ff in extra_forbidden_files:
        if ff is not None:
            fp = Path(ff)
            forbidden_files.add(fp.parent.resolve() / fp.name)

    check_targets: list[tuple[str, Path]] = [("unified safetensors", out_res)]
    if write_sha256_sidecar:
        check_targets.append(("SHA-256 sidecar", sidecar_res))
    for label, target_res in check_targets:
        if target_res in forbidden_files:
            raise ValueError(f"Refusing to overwrite reserved/protected file with {label}: {target_res}")
        for fdir in forbidden_dirs:
            if target_res == fdir or fdir in target_res.parents:
                raise ValueError(
                    f"Refusing to write {label} inside protected directory {fdir}: {target_res}"
                )

    if write_sha256_sidecar:
        if sidecar_path.is_symlink() or (sidecar_path.exists() and sidecar_path.is_dir()):
            raise ValueError(f"Invalid SHA-256 sidecar path: {sidecar_path}")
        if sidecar_path.exists() and not overwrite:
            raise FileExistsError(
                f"SHA-256 sidecar already exists: {sidecar_path}; pass overwrite=True to replace."
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    src_lock_fd: Optional[int] = None
    dst_lock_fd: Optional[int] = None
    dir_fd: Optional[int] = None
    core_fd: Optional[int] = None
    moe_fds: dict[int, int] = {}
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    use_pinned = _SUPPORTS_PREAD
    use_dirfd = _SUPPORTS_DIRFD_OPEN and use_pinned

    def _open_reg(name_or_path: str | Path, *, parent_dir_fd: Optional[int] = None) -> tuple[int, tuple[int, int, int, int, int]]:
        fd = (
            os.open(str(name_or_path), os.O_RDONLY | nofollow, dir_fd=parent_dir_fd)
            if parent_dir_fd is not None
            else os.open(str(name_or_path), os.O_RDONLY | nofollow)
        )
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Checkpoint shard is not a regular file: {name_or_path}")
            return fd, _stat_identity(st)
        except BaseException:
            os.close(fd)
            raise

    try:
        src_lock_fd = None if _src_lock_held else acquire_checkpoint_lock(src_dir_res, exclusive=False)
        dst_lock_fd = None if _dst_lock_held else acquire_checkpoint_lock(out_res, exclusive=True)

        core_stat: Optional[tuple[int, int, int, int, int]] = None
        moe_stats: dict[int, tuple[int, int, int, int, int]] = {}

        if use_dirfd:
            dir_fd = os.open(str(src_dir_res), os.O_RDONLY | os.O_DIRECTORY)
            try:
                mfd_j = os.open(MANIFEST_NAME, os.O_RDONLY | nofollow, dir_fd=dir_fd)
            except FileNotFoundError as exc:
                raise FileNotFoundError(f"Missing {MANIFEST_NAME} in {src_dir}") from exc
            try:
                manifest_doc = json.loads(read_fd_bytes(mfd_j).decode("utf-8"))
            finally:
                os.close(mfd_j)
            if not isinstance(manifest_doc, dict) or "model_config" not in manifest_doc:
                raise ValueError(f"Malformed {MANIFEST_NAME} in {src_dir}")
            cfg = config_from_dict(manifest_doc["model_config"])
            core_fd, core_stat = _open_reg(CORE_SHARD_NAME, parent_dir_fd=dir_fd)
            if cfg.moe.enabled and cfg.moe.moe_layers:
                for l_idx in cfg.moe.moe_layers:
                    li = int(l_idx)
                    mfd, mst = _open_reg(moe_shard_name(li), parent_dir_fd=dir_fd)
                    moe_fds[li] = mfd
                    moe_stats[li] = mst
            os.close(dir_fd)
            dir_fd = None
        else:
            man_path = src_dir / MANIFEST_NAME
            if not man_path.is_file() or man_path.is_symlink():
                raise FileNotFoundError(f"Missing {MANIFEST_NAME} in {src_dir}")
            manifest_doc = json.loads(man_path.read_text(encoding="utf-8"))
            if not isinstance(manifest_doc, dict) or "model_config" not in manifest_doc:
                raise ValueError(f"Malformed {MANIFEST_NAME} in {src_dir}")
            cfg = config_from_dict(manifest_doc["model_config"])
            if use_pinned:
                core_fd, core_stat = _open_reg(src_dir_res / CORE_SHARD_NAME)
                if cfg.moe.enabled and cfg.moe.moe_layers:
                    for l_idx in cfg.moe.moe_layers:
                        li = int(l_idx)
                        mfd, mst = _open_reg(src_dir_res / moe_shard_name(li))
                        moe_fds[li] = mfd
                        moe_stats[li] = mst

        rep = verify_manifest(
            src_dir,
            verify_hashes=verify_hashes,
            manifest_doc=manifest_doc,
            pinned_core_fd=core_fd,
            pinned_moe_fds=moe_fds if use_pinned else None,
            require_pinned=use_pinned,
        )
        if not rep["ok"]:
            raise ValueError(f"Refusing to merge invalid sharded checkpoint {src_dir}: {rep['errors']}")

        core_path = Path(rep["verified_core_path"])
        moe_paths = {int(k): Path(v) for k, v in rep["verified_moe_paths"].items()}
        sorted_moe_layers = sorted(moe_paths)
        part_paths = [core_path] + [moe_paths[l_idx] for l_idx in sorted_moe_layers]
        pinned_parts = None
        if use_pinned:
            assert core_fd is not None and core_stat is not None
            pinned_parts = [(core_fd, core_stat)] + [(moe_fds[l_idx], moe_stats[l_idx]) for l_idx in sorted_moe_layers]

        quant_summary = manifest_doc.get("quant_summary")
        if not isinstance(quant_summary, dict):
            quant_summary = {}

        metadata = {
            "format": FORMAT_VERSION,
            "layout": UNIFIED_SINGLE_FILE_LAYOUT,
            "variant": cfg.variant,
            "model_config": json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":")),
            "quant_summary": json.dumps(quant_summary, sort_keys=True, separators=(",", ":")),
        }
        out_sha256 = _merge_safetensors_streaming(
            part_paths,
            out_path,
            metadata=metadata,
            pinned_part_fds=pinned_parts,
            overwrite=overwrite,
        )

        sidecar_written: Optional[str] = None
        if write_sha256_sidecar:
            s_fd, s_tmp = tempfile.mkstemp(dir=str(sidecar_path.parent), prefix=f".{sidecar_path.name}.tmp-")
            s_tmp_path = Path(s_tmp)
            try:
                with os.fdopen(s_fd, "w", encoding="utf-8") as sfh:
                    s_fd = -1
                    sfh.write(f"{out_sha256}  {out_path.name}\n")
                    sfh.flush()
                    _fsync_fd_strict(sfh.fileno())
                _publish_temp_file_atomic(s_tmp_path, sidecar_path, overwrite=overwrite)
                sidecar_written = str(sidecar_path)
            except BaseException:
                if s_fd >= 0:
                    try:
                        os.close(s_fd)
                    except OSError:
                        pass
                s_tmp_path.unlink(missing_ok=True)
                raise

        out_doc: dict[str, Any] = {
            "output_file": str(out_path),
            "variant": cfg.variant,
            "format": FORMAT_VERSION,
            "layout": UNIFIED_SINGLE_FILE_LAYOUT,
            "num_parts": len(part_paths),
            "num_moe_shards": len(moe_paths),
            "bytes": int(out_path.stat().st_size),
            "sha256": out_sha256,
        }
        if sidecar_written is not None:
            out_doc["sha256_file"] = sidecar_written
        return out_doc
    finally:
        if dir_fd is not None:
            try:
                os.close(dir_fd)
            except OSError:
                pass
        if core_fd is not None:
            try:
                os.close(core_fd)
            except OSError:
                pass
        for fd_m in moe_fds.values():
            try:
                os.close(fd_m)
            except OSError:
                pass
        release_checkpoint_lock(dst_lock_fd)
        release_checkpoint_lock(src_lock_fd)
