# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Dual-mode (Resident RAM / Bounded Sharded NVMe Streaming) FITQ 2.0 MoE layer streamer."""

from __future__ import annotations

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import errno
import gc
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import stat
import struct
import threading
import time
from typing import Any, Iterator, Literal, Mapping, Optional
import weakref

from safetensors import safe_open
from safetensors.torch import load as load_safetensors_bytes
import torch

from ..fitq_interop import FitqInterop, get_fitq_interop
from ..kernels.fitq2_moe_bank import FITQMHLMoEBank, Fitq2HeadWeights
from ..runtime_policy import (
    PlacementPolicy,
    default_io_threads,
    plan_tiered_moe_placement,
    resolve_auto_load_mode,
)
from .format import (
    _parse_heads_from_dict,
    acquire_checkpoint_lock,
    moe_shard_name,
    read_moe_layer_shard,
    release_checkpoint_lock,
    require_strict_int,
    sha256_fd,
)

LoadMode = Literal["auto", "resident", "hybrid", "nvme_streaming"]

_PREAD_POOL_LOCK = threading.Lock()
_PREAD_POOL: Optional[ThreadPoolExecutor] = None
_PARALLEL_PREAD_THRESHOLD_BYTES = 64 << 20  # 64 MiB: parallel stripe pread for large MoE/Core tensors
_DIRECT_ALIGN = 4096
_DIRECT_STRIPE_BYTES = 4 << 20  # 4 MiB per parallel O_DIRECT request
_DIRECT_THREADS = 12  # Sweet spot on Gen4/Gen5 NVMe
_COALESCE_MAX_GAP_BYTES = 4 << 20  # Merge adjacent tensor spans separated by <= 4 MiB

_LIBC_LOCK = threading.Lock()
_LIBC_PREAD: Optional[Any] = None
_LIBC_MADVISE: Optional[Any] = None
_LIBC_PREAD_PROBED: bool = False
_MADV_POPULATE_WRITE = 23  # Linux >= 5.14: pre-fault anonymous pages in parallel without zero-fill stalls
_REUSABLE_SLAB_MIN_BYTES = 64 << 20  # Pool slabs >= 64 MiB (MoE layers); tiny metadata stays unpooled
_SLAB_ROUND_BYTES = 64 << 20  # Round pooled slab capacity up to 64 MiB so 3.3-3.9 GiB layers share slots


def _get_libc_pread() -> Optional[Any]:
    """Lazily resolve GIL-releasing `ctypes` binding to POSIX `pread(fd, buf, count, offset)`."""
    global _LIBC_PREAD, _LIBC_MADVISE, _LIBC_PREAD_PROBED
    if _LIBC_PREAD_PROBED:
        return _LIBC_PREAD
    with _LIBC_LOCK:
        if _LIBC_PREAD_PROBED:
            return _LIBC_PREAD
        _LIBC_PREAD_PROBED = True
        if os.name != "posix":
            return None
        for lib_name in ("libc.so.6", "libc.so", None):
            try:
                libc = ctypes.CDLL(lib_name, use_errno=True)
                fn = libc.pread
                fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
                fn.restype = ctypes.c_ssize_t
                _LIBC_PREAD = fn
                try:
                    madv = libc.madvise
                    madv.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                    madv.restype = ctypes.c_int
                    _LIBC_MADVISE = madv
                except AttributeError:
                    _LIBC_MADVISE = None
                break
            except (OSError, AttributeError):
                continue
        return _LIBC_PREAD


def _get_pread_pool() -> ThreadPoolExecutor:
    global _PREAD_POOL
    with _PREAD_POOL_LOCK:
        if _PREAD_POOL is None:
            _PREAD_POOL = ThreadPoolExecutor(max_workers=12, thread_name_prefix="magi2-pread")
        return _PREAD_POOL


def _libc_pread_range_exact(
    pread_fn: Any,
    fd: int,
    base_addr: int,
    file_offset: int,
    start: int,
    end: int,
    *,
    chunk_bytes: int = _DIRECT_STRIPE_BYTES,
    stop_event: Optional[threading.Event] = None,
) -> None:
    """Zero-copy, GIL-free `libc.pread` directly into `[base_addr + start, base_addr + end)`."""
    done = start
    while done < end:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError(f"Aborted direct/libc pread on fd={fd}")
        n_req = min(chunk_bytes, end - done)
        got = int(pread_fn(fd, ctypes.c_void_p(base_addr + done), n_req, file_offset + done))
        if got < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if got == 0:
            raise EOFError(f"Unexpected short pread on fd={fd}: read {done} of {end} bytes")
        done += got


def _alloc_aligned_mmap(size: int, *, prefault: bool = False) -> tuple[mmap.mmap, int]:
    """Allocate a 4096B-aligned anonymous mmap with best-effort `MADV_HUGEPAGE` + parallel `MADV_POPULATE_WRITE`."""
    alloc_sz = max(_DIRECT_ALIGN, ((int(size) + _DIRECT_ALIGN - 1) // _DIRECT_ALIGN) * _DIRECT_ALIGN)
    mm = mmap.mmap(-1, alloc_sz, access=mmap.ACCESS_WRITE)
    if hasattr(mm, "madvise") and hasattr(mmap, "MADV_HUGEPAGE"):
        try:
            mm.madvise(mmap.MADV_HUGEPAGE)
        except OSError:
            pass
    base_addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    if prefault and alloc_sz >= _REUSABLE_SLAB_MIN_BYTES:
        _get_libc_pread()
        madv = _LIBC_MADVISE
        if madv is not None:
            part = max(64 << 20, ((alloc_sz + 7) // 8 + _DIRECT_ALIGN - 1) & ~(_DIRECT_ALIGN - 1))
            pool = _get_pread_pool()
            futs = [
                pool.submit(
                    madv,
                    ctypes.c_void_p(base_addr + off),
                    ctypes.c_size_t(min(part, alloc_sz - off)),
                    ctypes.c_int(_MADV_POPULATE_WRITE),
                )
                for off in range(0, alloc_sz, part)
            ]
            for f in futs:
                try:
                    f.result()
                except Exception:
                    pass
    return mm, base_addr


class _SlabLease:
    """Exclusive checkout handle for a pre-faulted 4096B-aligned mmap slab (zero mmap/munmap per step)."""

    __slots__ = ("_pool", "mm", "base_addr", "capacity", "_released")

    def __init__(self, pool: "_ReusableAlignedSlabPool", mm: mmap.mmap, base_addr: int, capacity: int) -> None:
        self._pool = pool
        self.mm = mm
        self.base_addr = base_addr
        self.capacity = capacity
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        mm = self.mm
        self.mm = None  # type: ignore[assignment]
        if mm is not None:
            self._pool._checkin(mm, self.base_addr, self.capacity)


class _ReusableAlignedSlabPool:
    """Bounded pool (2 slots: active + prefetched layer) of pre-faulted aligned mmap slabs."""

    def __init__(self, max_slots: int = 2) -> None:
        self._lock = threading.Lock()
        self._free: list[tuple[mmap.mmap, int, int]] = []
        self._max_slots = max(1, int(max_slots))
        self._closed = False
        self._finalizer = weakref.finalize(self, _close_slab_list, self._free)

    def checkout(self, min_size: int) -> _SlabLease:
        need = max(_DIRECT_ALIGN, ((int(min_size) + _DIRECT_ALIGN - 1) // _DIRECT_ALIGN) * _DIRECT_ALIGN)
        mm: Optional[mmap.mmap] = None
        addr = 0
        cap = 0
        evict_mm: Optional[mmap.mmap] = None
        with self._lock:
            if not self._closed and self._free:
                best_i = -1
                best_cap = -1
                for i, (_, _, c) in enumerate(self._free):
                    if c >= need and (best_i < 0 or c < best_cap):
                        best_i = i
                        best_cap = c
                if best_i >= 0:
                    mm, addr, cap = self._free.pop(best_i)
                else:
                    small_i = min(range(len(self._free)), key=lambda i: self._free[i][2])
                    evict_mm, _, _ = self._free.pop(small_i)
        if evict_mm is not None:
            try:
                evict_mm.close()
            except (BufferError, OSError):
                pass
        if mm is None:
            cap = ((need + _SLAB_ROUND_BYTES - 1) // _SLAB_ROUND_BYTES) * _SLAB_ROUND_BYTES
            mm, addr = _alloc_aligned_mmap(cap, prefault=True)
        return _SlabLease(self, mm, addr, cap)

    def _checkin(self, mm: mmap.mmap, base_addr: int, capacity: int) -> None:
        should_close = False
        with self._lock:
            if self._closed or len(self._free) >= self._max_slots:
                should_close = True
            else:
                self._free.append((mm, base_addr, capacity))
        if should_close:
            try:
                mm.close()
            except (BufferError, OSError):
                pass

    def close(self) -> None:
        self._finalizer.detach()
        with self._lock:
            self._closed = True
            to_close = list(self._free)
            self._free.clear()
        for mm, _, _ in to_close:
            try:
                mm.close()
            except (BufferError, OSError):
                pass


def _close_slab_list(slabs: list[tuple[mmap.mmap, int, int]]) -> None:
    while slabs:
        mm, _, _ = slabs.pop()
        try:
            mm.close()
        except (BufferError, OSError):
            pass


class _LeasedHeadsList(list):
    """`list[Fitq2HeadWeights]` carrying optional reusable slab leases for zero-overhead cleanup."""

    __slots__ = ("leases",)

    def __init__(self, items: list[Fitq2HeadWeights], leases: list[_SlabLease]) -> None:
        super().__init__(items)
        self.leases: list[_SlabLease] = leases


def _try_open_direct_fd(fd: int, expected_stat: tuple[int, int, int, int, int]) -> Optional[int]:
    """Open an `O_DIRECT` descriptor to the exact same inode via `/proc/self/fd/{fd}` with strict validation."""
    o_direct = getattr(os, "O_DIRECT", 0)
    if not o_direct or os.name != "posix" or _get_libc_pread() is None:
        return None
    proc_fd = f"/proc/self/fd/{int(fd)}"
    if not os.path.exists(proc_fd):
        return None
    dfd = -1
    try:
        dfd = os.open(proc_fd, os.O_RDONLY | o_direct)
        st = os.fstat(dfd)
        if _stat_identity(st) != expected_stat:
            os.close(dfd)
            return None
        # Probe a single 4096B aligned read so tmpfs/FUSE filesystems that reject O_DIRECT fall back cleanly.
        if int(st.st_size) >= _DIRECT_ALIGN:
            mm, addr = _alloc_aligned_mmap(_DIRECT_ALIGN)
            try:
                fn = _get_libc_pread()
                got = int(fn(dfd, ctypes.c_void_p(addr), _DIRECT_ALIGN, 0))
                if got <= 0:
                    os.close(dfd)
                    return None
            finally:
                mm.close()
        return dfd
    except OSError:
        if dfd >= 0:
            try:
                os.close(dfd)
            except OSError:
                pass
        return None


def _close_optional_fd(box: list[Optional[int]]) -> None:
    dfd = box[0]
    box[0] = None
    if dfd is not None:
        try:
            os.close(dfd)
        except OSError:
            pass

_ST_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "U32": torch.uint32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}

_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
_SUPPORTS_PREAD: bool = hasattr(os, "pread")
_SUPPORTS_DIRFD_OPEN: bool = (
    _SUPPORTS_PREAD
    and hasattr(os, "O_DIRECTORY")
    and os.open in os.supports_dir_fd
)


def _stat_identity(st: os.stat_result) -> tuple[int, int, int, int, int]:
    """Kernel-enforced file identity including `st_ctime_ns` (catches same-size writes even with restored mtime)."""
    return (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))


def _pread_range_exact(
    fd: int,
    mv: memoryview,
    file_offset: int,
    start: int,
    end: int,
    *,
    chunk_bytes: int = 16 << 20,
    stop_event: Optional[threading.Event] = None,
) -> None:
    done = start
    while done < end:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError(f"Aborted pinned shard read on fd={fd}")
        n_req = min(chunk_bytes, end - done)
        chunk = os.pread(fd, n_req, file_offset + done)
        if not chunk:
            raise EOFError(f"Unexpected short read on pinned fd={fd}: read {done} of {end} bytes")
        mv[done : done + len(chunk)] = chunk
        done += len(chunk)


def _pread_exact_into(
    fd: int,
    mv: memoryview,
    file_offset: int,
    *,
    chunk_bytes: int = 16 << 20,
    stop_event: Optional[threading.Event] = None,
    io_threads: int = 1,
) -> None:
    total = len(mv)
    if total == 0:
        return
    workers = max(1, min(8, int(io_threads)))
    if workers <= 1 or total < _PARALLEL_PREAD_THRESHOLD_BYTES:
        _pread_range_exact(
            fd, mv, file_offset, 0, total, chunk_bytes=chunk_bytes, stop_event=stop_event
        )
        return

    # Parallel stateless `os.pread` stripes into disjoint slices of the same preallocated bytearray!
    # Increases NVMe queue depth (1 -> 4..8) with ZERO extra host RAM copy and full stop_event support.
    stripe_size = max(chunk_bytes, (total + workers - 1) // workers)
    # Align stripe size up to 4 KiB page boundary
    stripe_size = ((stripe_size + 4095) // 4096) * 4096
    ranges: list[tuple[int, int]] = []
    pos = 0
    while pos < total:
        end = min(pos + stripe_size, total)
        ranges.append((pos, end))
        pos = end

    if len(ranges) <= 1:
        _pread_range_exact(
            fd, mv, file_offset, 0, total, chunk_bytes=chunk_bytes, stop_event=stop_event
        )
        return

    pool = _get_pread_pool()
    futs = [
        pool.submit(
            _pread_range_exact,
            fd,
            mv,
            file_offset,
            s0,
            s1,
            chunk_bytes=chunk_bytes,
            stop_event=stop_event,
        )
        for s0, s1 in ranges
    ]
    first_err: Optional[BaseException] = None
    for f in futs:
        try:
            f.result()
        except BaseException as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


def _parse_json_no_duplicates(raw_text: str) -> Any:
    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate key in safetensors header: {k!r}")
            out[k] = v
        return out

    return json.loads(raw_text, object_pairs_hook=_reject_dups)


class _PinnedSafeTensorsReader:
    """Descriptor-pinned, zero-mmap `os.pread` safetensors reader immune to path replacement.

    Verifies `(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)` before and after reading so both
    directory replacement and in-place shard mutation are caught deterministically.
    """

    def __init__(
        self,
        fd: int,
        *,
        expected_stat: Optional[tuple[int, int, int, int, int]] = None,
        stop_event: Optional[threading.Event] = None,
        io_threads: Optional[int] = None,
    ) -> None:
        self.fd = fd
        self.stop_event = stop_event
        self.io_threads = default_io_threads(io_threads)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Pinned safetensors fd={fd} is not a regular file")
        cur_id = _stat_identity(st)
        if expected_stat is not None and cur_id != expected_stat:
            raise RuntimeError(
                f"Pinned checkpoint shard fd={fd} was modified in-place after load "
                f"(expected {expected_stat}, observed {cur_id})"
            )
        self.expected_stat = expected_stat if expected_stat is not None else cur_id
        self.file_size = int(st.st_size)
        if self.file_size < 8:
            raise ValueError(f"Truncated safetensors shard on fd={fd}: size={self.file_size}")

        hdr_len_buf = bytearray(8)
        _pread_exact_into(fd, memoryview(hdr_len_buf), 0, stop_event=stop_event)
        header_len = struct.unpack("<Q", hdr_len_buf)[0]
        if header_len <= 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > self.file_size:
            raise ValueError(f"Invalid safetensors header length {header_len} for file_size={self.file_size}")

        hdr_buf = bytearray(header_len)
        _pread_exact_into(fd, memoryview(hdr_buf), 8, stop_event=stop_event)
        raw_hdr = _parse_json_no_duplicates(hdr_buf.decode("utf-8"))
        if not isinstance(raw_hdr, dict):
            raise ValueError("Corrupt safetensors header (expected JSON object)")
        self.data_base = 8 + header_len
        raw_meta = raw_hdr.get("__metadata__")
        if raw_meta is None:
            self.metadata: dict[str, str] = {}
        elif isinstance(raw_meta, dict) and all(isinstance(mk, str) and isinstance(mv, str) for mk, mv in raw_meta.items()):
            self.metadata = dict(raw_meta)
        else:
            raise ValueError("Corrupt safetensors __metadata__ (expected mapping of str -> str)")
        self._entries: dict[str, tuple[torch.dtype, tuple[int, ...], int, int]] = {}
        self._dtype_names: dict[str, str] = {}
        data_limit = self.file_size - self.data_base
        spans: list[tuple[int, int, str]] = []
        for k, meta in raw_hdr.items():
            if k == "__metadata__":
                continue
            if not isinstance(meta, dict):
                raise ValueError(f"Corrupt safetensors entry metadata for {k!r}")
            dt_name = meta.get("dtype")
            if dt_name not in _ST_DTYPE_TO_TORCH:
                raise ValueError(f"Unsupported safetensors dtype {dt_name!r} for {k!r}")
            dt = _ST_DTYPE_TO_TORCH[dt_name]
            raw_shape = meta.get("shape")
            if not isinstance(raw_shape, list):
                raise ValueError(f"Invalid safetensors shape for {k!r}: {raw_shape!r}")
            shape = tuple(require_strict_int(d, f"{k}.shape[{i}]", min_val=0) for i, d in enumerate(raw_shape))
            offsets = meta.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"Invalid safetensors data_offsets for {k!r}: {offsets!r}")
            start = require_strict_int(offsets[0], f"{k}.data_offsets[0]", min_val=0)
            end = require_strict_int(offsets[1], f"{k}.data_offsets[1]", min_val=start, max_val=data_limit)
            expected_nbytes = int(math.prod(shape)) * int(dt.itemsize)
            if (end - start) != expected_nbytes:
                raise ValueError(
                    f"Safetensors byte span mismatch for {k!r}: span={end - start} != expected {expected_nbytes}"
                )
            self._entries[k] = (dt, shape, start, end)
            self._dtype_names[k] = str(dt_name)
            if end > start:
                spans.append((start, end, k))
        spans.sort(key=lambda item: (item[0], item[1]))
        for i in range(1, len(spans)):
            if spans[i][0] < spans[i - 1][1]:
                raise ValueError(
                    f"Overlapping safetensors data spans between {spans[i - 1][2]!r} "
                    f"[{spans[i - 1][0]}, {spans[i - 1][1]}) and {spans[i][2]!r} [{spans[i][0]}, {spans[i][1]})"
                )
        self._direct_fd_box: list[Optional[int]] = [_try_open_direct_fd(fd, self.expected_stat)]
        self._direct_fd_finalizer = weakref.finalize(self, _close_optional_fd, self._direct_fd_box)

    @property
    def has_direct_io(self) -> bool:
        return self._direct_fd_box[0] is not None

    def close_direct_fd(self) -> None:
        self._direct_fd_finalizer.detach()
        _close_optional_fd(self._direct_fd_box)

    def _parallel_pread_into_addr(
        self,
        base_addr: int,
        file_offset: int,
        length: int,
        *,
        use_direct: bool,
        workers: int,
    ) -> bool:
        """Fill `[base_addr, base_addr + length)` from `[file_offset, file_offset + length)` via GIL-free `libc.pread`.

        Returns True if `O_DIRECT` was used for the read, False if regular buffered fd was used.
        """
        pread_fn = _get_libc_pread()
        assert pread_fn is not None
        dfd = self._direct_fd_box[0] if use_direct else None
        aligned_io = (
            dfd is not None
            and (base_addr % _DIRECT_ALIGN) == 0
            and (file_offset % _DIRECT_ALIGN) == 0
            and (length % _DIRECT_ALIGN) == 0
        )
        active_fd = dfd if aligned_io else self.fd
        used_direct = aligned_io

        def _dispatch(target_fd: int, req_workers: int) -> None:
            if req_workers <= 1 or length < (_DIRECT_STRIPE_BYTES * 2):
                _libc_pread_range_exact(
                    pread_fn,
                    target_fd,
                    base_addr,
                    file_offset,
                    0,
                    length,
                    chunk_bytes=_DIRECT_STRIPE_BYTES,
                    stop_event=self.stop_event,
                )
                return
            stripe = max(_DIRECT_STRIPE_BYTES, (length + req_workers - 1) // req_workers)
            stripe = ((stripe + _DIRECT_ALIGN - 1) // _DIRECT_ALIGN) * _DIRECT_ALIGN
            ranges: list[tuple[int, int]] = []
            pos = 0
            while pos < length:
                end = min(pos + stripe, length)
                ranges.append((pos, end))
                pos = end
            pool = _get_pread_pool()
            futs = [
                pool.submit(
                    _libc_pread_range_exact,
                    pread_fn,
                    target_fd,
                    base_addr,
                    file_offset,
                    s0,
                    s1,
                    chunk_bytes=_DIRECT_STRIPE_BYTES,
                    stop_event=self.stop_event,
                )
                for s0, s1 in ranges
            ]
            first_err: Optional[BaseException] = None
            for f in futs:
                try:
                    f.result()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
            if first_err is not None:
                raise first_err

        try:
            _dispatch(active_fd, workers)
            return used_direct
        except OSError:
            if not used_direct:
                raise
            # Graceful fallback if O_DIRECT fails mid-run (e.g. filesystem quirk)
            self.close_direct_fd()
            _dispatch(self.fd, workers)
            return False

    def read_tensors_coalesced(
        self,
        keys: list[str],
        *,
        hash_updater: Optional[Any] = None,
        slab_pool: Optional[_ReusableAlignedSlabPool] = None,
        leases_out: Optional[list[_SlabLease]] = None,
    ) -> tuple[dict[str, torch.Tensor], bool]:
        """Bulk-read `keys` using coalesced 4096B-aligned `MADV_HUGEPAGE` slabs + 12-thread GIL-free `O_DIRECT`.

        Returns `(tensors_dict, all_reads_used_direct_io)`. When `hash_updater` is supplied, updates
        SHA-256 over the exact read bytes in `keys` order with zero extra buffer copies.
        """
        pread_fn = _get_libc_pread()
        if pread_fn is None or not keys:
            out: dict[str, torch.Tensor] = {}
            for k in keys:
                if self.stop_event is not None and self.stop_event.is_set():
                    raise InterruptedError(f"Aborted pinned read on fd={self.fd}")
                if hash_updater is not None:
                    dt, shp, _, _ = self._entries[k]
                    raw_b = self.read_raw_span(k)
                    hash_updater.update(k.encode("utf-8"))
                    hash_updater.update(b"\x00")
                    hash_updater.update(raw_b)
                    out[k] = (
                        torch.empty(shp, dtype=dt)
                        if len(raw_b) == 0
                        else torch.frombuffer(bytearray(raw_b), dtype=dt).reshape(shp)
                    )
                else:
                    out[k] = self.get_tensor(k)
            return out, False

        # Sort keys by file offset so adjacent tensors coalesce into one multi-GB parallel O_DIRECT read!
        items: list[tuple[int, int, str, torch.dtype, tuple[int, ...]]] = []
        tensors: dict[str, torch.Tensor] = {}
        raw_views: dict[str, memoryview] = {}
        for k in keys:
            dt, shp, start, end = self._entries[k]
            if end == start:
                tensors[k] = torch.empty(shp, dtype=dt)
                if hash_updater is not None:
                    raw_views[k] = memoryview(b"")
            else:
                items.append((start, end, k, dt, shp))

        items.sort(key=lambda x: x[0])
        slabs: list[list[tuple[int, int, str, torch.dtype, tuple[int, ...]]]] = []
        for it in items:
            if not slabs or (it[0] - slabs[-1][-1][1]) > _COALESCE_MAX_GAP_BYTES:
                slabs.append([it])
            else:
                slabs[-1].append(it)

        all_direct = bool(items)
        # Use 12 NVMe threads on bulk O_DIRECT slabs (or configured io_threads if larger)
        bulk_workers = max(_DIRECT_THREADS if self.has_direct_io else int(self.io_threads), int(self.io_threads))
        bulk_workers = max(1, min(12, bulk_workers))

        for slab in slabs:
            if self.stop_event is not None and self.stop_event.is_set():
                raise InterruptedError(f"Aborted coalesced read on fd={self.fd}")
            abs_start = self.data_base + slab[0][0]
            abs_end = self.data_base + slab[-1][1]
            a_start = abs_start & ~(_DIRECT_ALIGN - 1)
            a_end_aligned = ((abs_end + _DIRECT_ALIGN - 1) // _DIRECT_ALIGN) * _DIRECT_ALIGN
            # Split unaligned EOF tail (< 4096B) cleanly when reading up to the very end of the file.
            direct_end = min(a_end_aligned, self.file_size & ~(_DIRECT_ALIGN - 1))
            read_end = min(a_end_aligned, self.file_size)
            alloc_len = max(read_end - a_start, abs_end - a_start)
            lease: Optional[_SlabLease] = None
            if slab_pool is not None and leases_out is not None and alloc_len >= _REUSABLE_SLAB_MIN_BYTES:
                lease = slab_pool.checkout(alloc_len)
                mm, base_addr = lease.mm, lease.base_addr
            else:
                mm, base_addr = _alloc_aligned_mmap(alloc_len, prefault=(alloc_len >= _REUSABLE_SLAB_MIN_BYTES))
            try:
                used_direct_slab = False
                if self.has_direct_io and direct_end > a_start:
                    used_direct_slab = self._parallel_pread_into_addr(
                        base_addr,
                        a_start,
                        direct_end - a_start,
                        use_direct=True,
                        workers=bulk_workers,
                    )
                    if read_end > direct_end:
                        tail_off = direct_end - a_start
                        _libc_pread_range_exact(
                            pread_fn,
                            self.fd,
                            base_addr + tail_off,
                            direct_end,
                            0,
                            read_end - direct_end,
                            chunk_bytes=_DIRECT_STRIPE_BYTES,
                            stop_event=self.stop_event,
                        )
                else:
                    self._parallel_pread_into_addr(
                        base_addr,
                        a_start,
                        read_end - a_start,
                        use_direct=False,
                        workers=bulk_workers,
                    )
                if not used_direct_slab:
                    all_direct = False

                # `torch.frombuffer(mm)` holds a Python buffer ref to `mm` until every sliced view is freed!
                slab_u8 = torch.frombuffer(mm, dtype=torch.uint8)
                mm_mv = memoryview(mm) if hash_updater is not None else None
                for t_start, t_end, k, dt, shp in slab:
                    rel0 = (self.data_base + t_start) - a_start
                    rel1 = (self.data_base + t_end) - a_start
                    t_slice = slab_u8[rel0:rel1]
                    if (rel0 % int(dt.itemsize)) != 0:
                        t_slice = t_slice.clone()
                    tensors[k] = t_slice.view(dt).reshape(shp)
                    if mm_mv is not None:
                        raw_views[k] = mm_mv[rel0:rel1]
                del slab_u8
                if lease is not None and leases_out is not None:
                    leases_out.append(lease)
            except BaseException:
                if lease is not None:
                    lease.release()
                else:
                    mm.close()
                raise

        if hash_updater is not None:
            for k in keys:
                hash_updater.update(k.encode("utf-8"))
                hash_updater.update(b"\x00")
                hash_updater.update(raw_views[k])
            raw_views.clear()

        return tensors, all_direct

    def keys(self) -> list[str]:
        return list(self._entries.keys())

    def get_meta(self, key: str) -> tuple[str, tuple[int, ...], int, int]:
        """Return `(safetensors_dtype_str, shape, start_offset, end_offset)` without reading tensor payload."""
        _, shape, start, end = self._entries[key]
        return self._dtype_names[key], shape, start, end

    def read_raw_span(self, key: str) -> bytes:
        _, _, start, end = self._entries[key]
        nbytes = end - start
        if nbytes == 0:
            return b""
        buf = bytearray(nbytes)
        _pread_exact_into(
            self.fd,
            memoryview(buf),
            self.data_base + start,
            stop_event=self.stop_event,
            io_threads=self.io_threads,
        )
        return bytes(buf)

    def advise_dontneed_range(self, start: int, end: int) -> None:
        if end > start and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(self.fd, self.data_base + start, end - start, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    def get_tensor(self, key: str) -> torch.Tensor:
        dt, shape, start, end = self._entries[key]
        nbytes = end - start
        if nbytes == 0:
            return torch.empty(shape, dtype=dt)
        buf = bytearray(nbytes)
        _pread_exact_into(
            self.fd,
            memoryview(buf),
            self.data_base + start,
            stop_event=self.stop_event,
            io_threads=self.io_threads,
        )
        return torch.frombuffer(buf, dtype=dt).reshape(shape)

    def verify_unchanged(self) -> None:
        cur_id = _stat_identity(os.fstat(self.fd))
        if cur_id != self.expected_stat:
            raise RuntimeError(
                f"Pinned checkpoint shard fd={self.fd} was modified in-place during read "
                f"(expected {self.expected_stat}, observed {cur_id})"
            )


def _read_heads_from_pinned_fd(
    fd: int,
    layer_idx: int,
    num_heads: int,
    *,
    expected_stat: Optional[tuple[int, int, int, int, int]] = None,
    expected_sha256: Optional[str] = None,
    expected_layer_digest: Optional[str] = None,
    expected_num_experts: Optional[int] = None,
    expected_d_head: Optional[int] = None,
    expected_d_expert: Optional[int] = None,
    stop_event: Optional[threading.Event] = None,
    reader: Optional[_PinnedSafeTensorsReader] = None,
    key_prefix: Optional[str] = None,
    io_threads: Optional[int] = None,
    slab_pool: Optional[_ReusableAlignedSlabPool] = None,
) -> list[Fitq2HeadWeights]:
    """Read MoE layer heads directly from a pinned file descriptor (1x private RAM, zero path reopen).

    Always enforces `(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)` before & after reading;
    when `expected_sha256` (sharded file) or `expected_layer_digest` (unified single file) is supplied,
    also verifies cryptographic SHA-256 content integrity on the pinned descriptor.
    """
    if reader is None:
        reader = _PinnedSafeTensorsReader(
            fd, expected_stat=expected_stat, stop_event=stop_event, io_threads=io_threads
        )
    else:
        reader.verify_unchanged()

    if key_prefix is None:
        if hasattr(os, "POSIX_FADV_SEQUENTIAL"):
            _advise_fd(fd, reader.file_size, os.POSIX_FADV_SEQUENTIAL)
        if expected_sha256 is not None:
            got_sha = sha256_fd(fd)
            if got_sha != expected_sha256:
                raise RuntimeError(
                    f"Pinned MoE shard for layer {layer_idx} failed SHA-256 integrity check on read "
                    f"({got_sha[:12]} != {expected_sha256[:12]})"
                )
        keys_to_read = sorted(reader.keys())
    else:
        keys_to_read = sorted(k for k in reader.keys() if k.startswith(key_prefix))

    h_check = hashlib.sha256() if expected_layer_digest is not None else None
    span_starts: list[int] = []
    span_ends: list[int] = []
    for k in keys_to_read:
        _, _, st_off, en_off = reader.get_meta(k)
        span_starts.append(st_off)
        span_ends.append(en_off)
    leases: list[_SlabLease] = []
    try:
        tensors, used_direct = reader.read_tensors_coalesced(
            keys_to_read,
            hash_updater=h_check,
            slab_pool=slab_pool,
            leases_out=leases if slab_pool is not None else None,
        )
        reader.verify_unchanged()
        if h_check is not None:
            got_dig = h_check.hexdigest()
            if got_dig != expected_layer_digest:
                raise RuntimeError(
                    f"Pinned MoE layer {layer_idx} failed per-layer SHA-256 verification "
                    f"({got_dig[:12]} != {expected_layer_digest[:12]})"
                )
        heads = _parse_heads_from_dict(
            tensors,
            layer_idx,
            num_heads,
            expected_num_experts=expected_num_experts,
            expected_d_head=expected_d_head,
            expected_d_expert=expected_d_expert,
        )
        del tensors
    except BaseException:
        for ls in leases:
            ls.release()
        raise
    if not used_direct:
        if key_prefix is None:
            if hasattr(os, "POSIX_FADV_DONTNEED"):
                _advise_fd(fd, reader.file_size, os.POSIX_FADV_DONTNEED)
        elif span_starts and span_ends:
            reader.advise_dontneed_range(min(span_starts), max(span_ends))
    return _LeasedHeadsList(heads, leases) if leases else heads


def _close_pinned_resources(shard_fds: dict[int, int], lock_box: list[Optional[int]]) -> None:
    for fd in set(shard_fds.values()):
        try:
            os.close(fd)
        except OSError:
            pass
    shard_fds.clear()
    if lock_box and lock_box[0] is not None:
        release_checkpoint_lock(lock_box[0])
        lock_box[0] = None


def _available_host_ram_bytes() -> int | None:
    """Return conservative available host RAM in bytes via `/proc/meminfo` (Linux) or None."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _advise_fd(fd: int, size: int, advice: int) -> None:
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, 0, size, advice)
        except OSError:
            pass


def _read_file_sequential_evict(
    path: Path,
    chunk_bytes: int = 16 << 20,
    stop_event: Optional[threading.Event] = None,
) -> bytes:
    """Read a shard file via `os.pread` with abort checks, short-read guard, and best-effort `POSIX_FADV_DONTNEED`."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if hasattr(os, "POSIX_FADV_SEQUENTIAL"):
            _advise_fd(fd, size, os.POSIX_FADV_SEQUENTIAL)
        buf = bytearray(size)
        mv = memoryview(buf)
        offset = 0
        while offset < size:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError(f"Aborted sequential shard read of {path}")
            end = min(offset + chunk_bytes, size)
            chunk = os.pread(fd, end - offset, offset)
            if not chunk:
                raise EOFError(f"Unexpected short read on {path}: read {offset} of {size} bytes")
            mv[offset : offset + len(chunk)] = chunk
            offset += len(chunk)
        if hasattr(os, "POSIX_FADV_DONTNEED"):
            _advise_fd(fd, size, os.POSIX_FADV_DONTNEED)
        return bytes(buf)
    finally:
        os.close(fd)


def _read_heads_eager_evict(
    path: Path,
    layer_idx: int,
    num_heads: int,
    *,
    expected_sha256: Optional[str] = None,
    expected_num_experts: Optional[int] = None,
    expected_d_head: Optional[int] = None,
    expected_d_expert: Optional[int] = None,
    stop_event: Optional[threading.Event] = None,
    key_prefix: Optional[str] = None,
) -> list[Fitq2HeadWeights]:
    """Eagerly materialize shard tensors into private RAM, checking `stop_event` and optional SHA-256.

    When `expected_sha256` is provided (non-`pread` platforms such as Windows with `verify_hashes=True`),
    reads the exact file bytes once into memory, verifies their SHA-256 digest, and parses tensors directly
    from that verified in-memory buffer so verified and consumed bytes are identical.
    """
    if expected_sha256 is not None and key_prefix is None:
        h = hashlib.sha256()
        chunks: list[bytes] = []
        with open(path, "rb") as fh:
            while True:
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError(f"Aborted shard load of {path}")
                chunk = fh.read(16 << 20)
                if not chunk:
                    break
                h.update(chunk)
                chunks.append(chunk)
        got_sha = h.hexdigest()
        if got_sha != expected_sha256:
            raise RuntimeError(
                f"MoE shard {path.name} (layer {layer_idx}) failed SHA-256 integrity check on read "
                f"({got_sha[:12]} != {expected_sha256[:12]})"
            )
        raw_bytes = b"".join(chunks)
        del chunks
        tensors = load_safetensors_bytes(raw_bytes)
        del raw_bytes
        heads = _parse_heads_from_dict(
            tensors,
            layer_idx,
            num_heads,
            expected_num_experts=expected_num_experts,
            expected_d_head=expected_d_head,
            expected_d_expert=expected_d_expert,
        )
        del tensors
        return heads

    fd = os.open(str(path), os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if key_prefix is None and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
            _advise_fd(fd, size, os.POSIX_FADV_SEQUENTIAL)
        tensors = {}
        with safe_open(str(path), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                if key_prefix is not None and not k.startswith(key_prefix):
                    continue
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError(f"Aborted shard load of {path}")
                # `.clone()` forces eager physical read into anonymous RAM so page eviction is decoupled from mmap.
                tensors[k] = fh.get_tensor(k).clone()
        heads = _parse_heads_from_dict(
            tensors,
            layer_idx,
            num_heads,
            expected_num_experts=expected_num_experts,
            expected_d_head=expected_d_head,
            expected_d_expert=expected_d_expert,
        )
        del tensors
        if key_prefix is None and hasattr(os, "POSIX_FADV_DONTNEED"):
            _advise_fd(fd, size, os.POSIX_FADV_DONTNEED)
        return heads
    finally:
        os.close(fd)


class Magi2MoELayerStreamer:
    """Streams `moe_layer_XX.safetensors` FITQ 2.0 banks with bounded host RAM or full RAM residency.

    In `nvme_streaming` mode:
      - Serializes layer acquisition and drains any stale prefetch before starting a synchronous read,
        strictly bounding live residency to at most 2 MoE layers (active layer + 1 prefetched next layer).
      - Eagerly materializes each tensor into private RAM and issues best-effort `POSIX_FADV_DONTNEED`
        so OS page cache is advised to drop stale shards.
      - Thread-safe and exception/`KeyboardInterrupt`-safe across the entire acquisition lifecycle.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        moe_layers: tuple[int, ...],
        num_heads: int,
        *,
        mode: LoadMode = "auto",
        head_buffer_slots: int = 2,
        prefetch_next: bool = True,
        verified_shard_paths: Optional[Mapping[int, str | Path]] = None,
        pinned_shard_fds: Optional[Mapping[int, int]] = None,
        pinned_shard_stats: Optional[Mapping[int, tuple[int, int, int, int, int]]] = None,
        expected_shard_sha256: Optional[Mapping[int, str]] = None,
        expected_layer_digests: Optional[Mapping[int, str]] = None,
        unified_single_file: bool = False,
        shared_lock_fd: Optional[int] = None,
        owns_fds: bool = True,
        owns_lock: bool = True,
        expected_num_experts: Optional[int] = None,
        expected_d_head: Optional[int] = None,
        expected_d_expert: Optional[int] = None,
        ram_cache_bytes: int = 0,
        ram_reserve_bytes: int = 0,
        gpu_resident_layers: tuple[int, ...] = (),
        placement: PlacementPolicy = "spaced",
        io_threads: Optional[int] = None,
        interop: Optional[FitqInterop] = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.moe_layers = tuple(require_strict_int(i, "moe_layers[]", min_val=0) for i in moe_layers)
        if len(set(self.moe_layers)) != len(self.moe_layers):
            raise ValueError(f"Duplicate layer indices in moe_layers are not allowed: {self.moe_layers!r}")
        self.num_heads = int(num_heads)
        self.head_buffer_slots = max(1, min(2, int(head_buffer_slots)))
        self.prefetch_next = bool(prefetch_next)
        self.expected_num_experts = expected_num_experts
        self.expected_d_head = expected_d_head
        self.expected_d_expert = expected_d_expert
        self.io_threads = default_io_threads(io_threads)
        self.placement: PlacementPolicy = placement
        self._ram_cache_budget = max(0, int(ram_cache_bytes))
        self._ram_reserve_bytes = max(0, int(ram_reserve_bytes))
        self._gpu_resident_plan: set[int] = {int(l) for l in gpu_resident_layers}
        self._gpu_cached_active: set[int] = set()
        self.interop = interop or get_fitq_interop()
        self._owns_fds = bool(owns_fds)
        self._owns_lock = bool(owns_lock)
        self._unified_single_file = bool(unified_single_file)
        self._unified_reader: Optional[_PinnedSafeTensorsReader] = None
        self._slab_pool: Optional[_ReusableAlignedSlabPool] = _ReusableAlignedSlabPool(max_slots=2)

        self._shard_paths: dict[int, Path] = {}
        self._shard_fds: dict[int, int] = {}
        self._shard_stats: dict[int, tuple[int, int, int, int, int]] = {}
        self._expected_shard_sha256: dict[int, str] = (
            {int(k): str(v) for k, v in expected_shard_sha256.items()} if expected_shard_sha256 else {}
        )
        self._expected_layer_digests: dict[int, str] = (
            {int(k): str(v) for k, v in expected_layer_digests.items()} if expected_layer_digests else {}
        )
        self._lock_box: list[Optional[int]] = [shared_lock_fd if self._owns_lock else None]
        self._resource_finalizer: Optional[weakref.finalize] = None

        if pinned_shard_fds is not None:
            missing_pinned = [l_idx for l_idx in self.moe_layers if l_idx not in pinned_shard_fds]
            if missing_pinned:
                raise ValueError(
                    f"Incomplete pinned_shard_fds mapping for Magi2MoELayerStreamer: missing layers {missing_pinned}"
                )
        elif not self._owns_fds and _SUPPORTS_PREAD:
            raise ValueError(
                "Magi2MoELayerStreamer: owns_fds=False requires caller-supplied pinned_shard_fds "
                "(otherwise internally opened descriptors would leak)."
            )

        acquired_lock_here = False
        internally_opened_fds: list[int] = []
        dir_fd: Optional[int] = None
        try:
            d_resolved = self.checkpoint_dir.resolve()
            if self._lock_box[0] is None and pinned_shard_fds is None and self._owns_lock:
                self._lock_box[0] = acquire_checkpoint_lock(d_resolved, exclusive=False)
                acquired_lock_here = True

            if (
                not self._unified_single_file
                and pinned_shard_fds is None
                and verified_shard_paths is None
                and _SUPPORTS_DIRFD_OPEN
                and _SUPPORTS_PREAD
            ):
                dir_fd = os.open(str(d_resolved), os.O_RDONLY | os.O_DIRECTORY)

            total_bytes = 0
            self.layer_bytes: dict[int, int] = {}
            nofollow = getattr(os, "O_NOFOLLOW", 0)
            if self._unified_single_file:
                single_path = d_resolved
                single_fd: Optional[int] = None
                single_stat: Optional[tuple[int, int, int, int, int]] = None
                if pinned_shard_fds is not None and self.moe_layers:
                    single_fd = int(pinned_shard_fds[self.moe_layers[0]])
                    single_stat = (
                        pinned_shard_stats[self.moe_layers[0]]
                        if (pinned_shard_stats is not None and self.moe_layers[0] in pinned_shard_stats)
                        else _stat_identity(os.fstat(single_fd))
                    )
                elif _SUPPORTS_PREAD:
                    if not single_path.is_file():
                        raise FileNotFoundError(f"Missing unified safetensors checkpoint {single_path}")
                    single_fd = os.open(str(single_path), os.O_RDONLY | nofollow)
                    try:
                        st = os.fstat(single_fd)
                        if not stat.S_ISREG(st.st_mode):
                            raise ValueError(f"Unified checkpoint is not a regular file: {single_path}")
                        single_stat = _stat_identity(st)
                    except BaseException:
                        os.close(single_fd)
                        raise
                    internally_opened_fds.append(single_fd)
                elif not single_path.is_file():
                    raise FileNotFoundError(f"Missing unified safetensors checkpoint {single_path}")

                for l_idx in self.moe_layers:
                    self._shard_paths[l_idx] = single_path
                    if single_fd is not None:
                        self._shard_fds[l_idx] = single_fd
                        assert single_stat is not None
                        self._shard_stats[l_idx] = single_stat

                self._stop_event = threading.Event()
                if single_fd is not None and _SUPPORTS_PREAD:
                    self._unified_reader = _PinnedSafeTensorsReader(
                        single_fd,
                        expected_stat=single_stat,
                        stop_event=self._stop_event,
                        io_threads=self.io_threads,
                    )
                    for l_idx in self.moe_layers:
                        pref = f"block.layers.{l_idx}.mlp.heads."
                        l_sz = 0
                        for k in self._unified_reader.keys():
                            if k.startswith(pref):
                                _, _, s0, s1 = self._unified_reader.get_meta(k)
                                l_sz += (s1 - s0)
                        self.layer_bytes[l_idx] = l_sz
                        total_bytes += l_sz
                else:
                    total_bytes = int(single_path.stat().st_size)
                    per_l = total_bytes // max(1, len(self.moe_layers))
                    for l_idx in self.moe_layers:
                        self.layer_bytes[l_idx] = per_l
            else:
                self._stop_event = threading.Event()
                for l_idx in self.moe_layers:
                    if l_idx in self._shard_fds:
                        raise ValueError(f"Duplicate pinned descriptor for MoE layer {l_idx}")
                    if verified_shard_paths is not None and l_idx in verified_shard_paths:
                        p = Path(verified_shard_paths[l_idx])
                    else:
                        p = self.checkpoint_dir / moe_shard_name(l_idx)
                    self._shard_paths[l_idx] = p
                    if pinned_shard_fds is not None:
                        fd = int(pinned_shard_fds[l_idx])
                        st = os.fstat(fd)
                        self._shard_fds[l_idx] = fd
                        self._shard_stats[l_idx] = (
                            pinned_shard_stats[l_idx]
                            if (pinned_shard_stats is not None and l_idx in pinned_shard_stats)
                            else _stat_identity(st)
                        )
                        l_sz = int(st.st_size)
                        self.layer_bytes[l_idx] = l_sz
                        total_bytes += l_sz
                    else:
                        if _SUPPORTS_PREAD:
                            if dir_fd is not None:
                                try:
                                    fd = os.open(moe_shard_name(l_idx), os.O_RDONLY | nofollow, dir_fd=dir_fd)
                                except FileNotFoundError as exc:
                                    raise FileNotFoundError(f"Missing MoE shard {p}") from exc
                            else:
                                if not p.is_file():
                                    raise FileNotFoundError(f"Missing MoE shard {p}")
                                fd = os.open(str(p), os.O_RDONLY | nofollow)
                            try:
                                st = os.fstat(fd)
                                if not stat.S_ISREG(st.st_mode):
                                    raise ValueError(f"MoE shard is not a regular file: {p}")
                            except BaseException:
                                os.close(fd)
                                raise
                            internally_opened_fds.append(fd)
                            self._shard_fds[l_idx] = fd
                            self._shard_stats[l_idx] = _stat_identity(st)
                            l_sz = int(st.st_size)
                            self.layer_bytes[l_idx] = l_sz
                            total_bytes += l_sz
                        else:
                            if not p.is_file():
                                raise FileNotFoundError(f"Missing MoE shard {p}")
                            l_sz = p.stat().st_size
                            self.layer_bytes[l_idx] = l_sz
                            total_bytes += l_sz
            self.total_moe_bytes = total_bytes

            max_layer_b = max(self.layer_bytes.values()) if self.layer_bytes else 0
            if mode == "auto":
                avail = _available_host_ram_bytes()
                resolved_mode = resolve_auto_load_mode(
                    total_moe_bytes=total_bytes,
                    max_layer_bytes=max_layer_b,
                    ram_cache_bytes=self._ram_cache_budget,
                    ram_reserve_bytes=self._ram_reserve_bytes,
                    avail_ram_bytes=avail,
                    has_gpu_resident_plan=bool(self._gpu_resident_plan),
                )
            elif mode in ("resident", "hybrid", "nvme_streaming"):
                resolved_mode = mode
            else:
                raise ValueError(f"Unsupported load mode {mode!r}; expected auto|resident|hybrid|nvme_streaming")
            self.mode = resolved_mode

            self._lock = threading.Lock()
            self._acquire_lock = threading.Lock()
            self._closing = False
            self._closed = False
            self._closed_event = threading.Event()
            self._resident_banks: dict[int, FITQMHLMoEBank] = {}
            self._resident_bytes: int = 0
            self._ram_resident_plan: set[int] = set()
            self._disk_plan: set[int] = set(self.moe_layers)
            self._executor: Optional[ThreadPoolExecutor] = None
            self._prefetch_layer: Optional[int] = None
            self._prefetch_future: Optional[Future[list[Fitq2HeadWeights]]] = None
            self._next_map: dict[int, int] = {
                self.moe_layers[i]: self.moe_layers[i + 1]
                for i in range(len(self.moe_layers) - 1)
            }
            self.stats: dict[str, Any] = {
                "disk_reads": 0,
                "disk_bytes_read": 0,
                "ram_cache_hits": 0,
                "ram_cache_hit_bytes": 0,
                "gpu_cache_hits": 0,
                "gpu_cache_hit_bytes": 0,
                "prefetch_hits": 0,
                "prefetch_wait_s": 0.0,
                "ram_evictions": 0,
                "layers_released": 0,
            }

            if self.mode == "hybrid":
                non_gpu_layers = tuple(l for l in self.moe_layers if l not in self._gpu_resident_plan)
                plan = plan_tiered_moe_placement(
                    non_gpu_layers,
                    self.layer_bytes,
                    gpu_budget_bytes=0,
                    ram_budget_bytes=self._ram_cache_budget,
                    placement=self.placement,
                )
                self._ram_resident_plan = set(plan.ram_layers)
                self._disk_plan = set(plan.disk_layers)

            if self.mode == "resident":
                avail_for_pin = _available_host_ram_bytes()
                pin_headroom = max(8 << 30, self._ram_reserve_bytes)
                can_pin_resident = (
                    torch.cuda.is_available()
                    and avail_for_pin is not None
                    and avail_for_pin >= int(total_bytes * 1.5) + pin_headroom
                )
                for l_idx in self.moe_layers:
                    kp = f"block.layers.{l_idx}.mlp.heads." if self._unified_single_file else None
                    if l_idx in self._shard_fds and _SUPPORTS_PREAD:
                        heads = _read_heads_from_pinned_fd(
                            self._shard_fds[l_idx],
                            l_idx,
                            self.num_heads,
                            expected_stat=self._shard_stats.get(l_idx),
                            expected_sha256=None if self._unified_single_file else self._expected_shard_sha256.get(l_idx),
                            expected_layer_digest=self._expected_layer_digests.get(l_idx),
                            expected_num_experts=self.expected_num_experts,
                            expected_d_head=self.expected_d_head,
                            expected_d_expert=self.expected_d_expert,
                            reader=self._unified_reader,
                            key_prefix=kp,
                        )
                    elif self._unified_single_file or l_idx in self._expected_shard_sha256:
                        heads = _read_heads_eager_evict(
                            self._shard_paths[l_idx],
                            l_idx,
                            self.num_heads,
                            expected_sha256=None if self._unified_single_file else self._expected_shard_sha256.get(l_idx),
                            expected_num_experts=self.expected_num_experts,
                            expected_d_head=self.expected_d_head,
                            expected_d_expert=self.expected_d_expert,
                            key_prefix=kp,
                        )
                    else:
                        heads = read_moe_layer_shard(
                            self._shard_paths[l_idx],
                            l_idx,
                            self.num_heads,
                            expected_num_experts=self.expected_num_experts,
                            expected_d_head=self.expected_d_head,
                            expected_d_expert=self.expected_d_expert,
                        )
                    if can_pin_resident:
                        try:
                            heads = [h.pin_memory() for h in heads]
                        except RuntimeError:
                            can_pin_resident = False
                    self._resident_banks[l_idx] = FITQMHLMoEBank(
                        heads, head_buffer_slots=self.head_buffer_slots, interop=self.interop
                    )
                self._unified_reader = None
                # All weights are now resident in private RAM; release owned shard fds and owned shared lock.
                if self._owns_fds:
                    _close_pinned_resources(self._shard_fds, self._lock_box if self._owns_lock else [None])
                else:
                    self._shard_fds.clear()
                    if self._owns_lock:
                        _close_pinned_resources({}, self._lock_box)
            else:
                if self.prefetch_next and len(self.moe_layers) > 1:
                    self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi2-nvme")
                if self._owns_fds or self._owns_lock:
                    self._resource_finalizer = weakref.finalize(
                        self,
                        _close_pinned_resources,
                        self._shard_fds if self._owns_fds else {},
                        self._lock_box if self._owns_lock else [None],
                    )
        except BaseException:
            # Close every descriptor acquired internally on ANY constructor failure (leave caller-passed fds to caller).
            for fd in internally_opened_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if pinned_shard_fds is None:
                self._shard_fds.clear()
            if acquired_lock_here and self._lock_box[0] is not None:
                release_checkpoint_lock(self._lock_box[0])
                self._lock_box[0] = None
            raise
        finally:
            if dir_fd is not None:
                try:
                    os.close(dir_fd)
                except OSError:
                    pass

    def _load_heads_from_disk(self, layer_idx: int) -> list[Fitq2HeadWeights]:
        fd = self._shard_fds.get(layer_idx)
        kp = f"block.layers.{layer_idx}.mlp.heads." if self._unified_single_file else None
        is_ephemeral = (
            self.mode == "nvme_streaming"
            or (
                self.mode == "hybrid"
                and layer_idx not in self._ram_resident_plan
                and layer_idx not in self._gpu_resident_plan
            )
        )
        use_pool = self._slab_pool if is_ephemeral else None
        if fd is not None and _SUPPORTS_PREAD:
            heads = _read_heads_from_pinned_fd(
                fd,
                layer_idx,
                self.num_heads,
                expected_stat=self._shard_stats.get(layer_idx),
                expected_sha256=None if self._unified_single_file else self._expected_shard_sha256.get(layer_idx),
                expected_layer_digest=self._expected_layer_digests.get(layer_idx),
                expected_num_experts=self.expected_num_experts,
                expected_d_head=self.expected_d_head,
                expected_d_expert=self.expected_d_expert,
                stop_event=self._stop_event,
                reader=self._unified_reader,
                key_prefix=kp,
                io_threads=self.io_threads,
                slab_pool=use_pool,
            )
        else:
            heads = _read_heads_eager_evict(
                self._shard_paths[layer_idx],
                layer_idx,
                self.num_heads,
                expected_sha256=None if self._unified_single_file else self._expected_shard_sha256.get(layer_idx),
                expected_num_experts=self.expected_num_experts,
                expected_d_head=self.expected_d_head,
                expected_d_expert=self.expected_d_expert,
                stop_event=self._stop_event,
                key_prefix=kp,
            )
        with self._lock:
            self.stats["disk_reads"] += 1
            self.stats["disk_bytes_read"] += int(self.layer_bytes.get(layer_idx, 0))
        return heads

    @staticmethod
    def _drain_future(fut: Optional[Future[list[Fitq2HeadWeights]]], *, wait: bool = True) -> None:
        if fut is None:
            return
        fut.cancel()
        if wait or fut.done():
            try:
                res = fut.result()
                leases = getattr(res, "leases", None)
                del res
                if leases:
                    for ls in leases:
                        ls.release()
            except (CancelledError, InterruptedError, Exception):
                pass

    def _cancel_prefetch(self, *, wait: bool = True) -> None:
        with self._lock:
            fut = self._prefetch_future
            self._prefetch_layer = None
            self._prefetch_future = None
        self._drain_future(fut, wait=wait)

    def _next_disk_layer(self, layer_idx: int) -> Optional[int]:
        """Find the next layer in sequence that is NOT currently cached in RAM or active GPU cache."""
        next_idx = self._next_map.get(layer_idx)
        while next_idx is not None:
            if next_idx not in self._resident_banks and next_idx not in self._gpu_cached_active:
                return next_idx
            next_idx = self._next_map.get(next_idx)
        return None

    def set_gpu_cached_layers(self, cached_layers: set[int]) -> None:
        """Synchronize the set of complete layers currently resident in GPU VRAM cache."""
        with self._lock:
            self._gpu_cached_active = set(int(l) for l in cached_layers)

    def notify_gpu_cache_hit(self, layer_idx: int) -> None:
        """Record a GPU cache hit and trigger cache-aware prefetch for the next uncached disk layer."""
        with self._lock:
            self.stats["gpu_cache_hits"] += 1
            self.stats["gpu_cache_hit_bytes"] += int(self.layer_bytes.get(layer_idx, 0))
        next_disk = self._next_disk_layer(layer_idx)
        if next_disk is not None:
            self._schedule_prefetch(next_disk)

    def shrink_ram_cache(self, target_free_bytes: Optional[int] = None) -> int:
        """Safely evict hybrid RAM-cached banks under host memory pressure (returning evicted layer count)."""
        if self.mode != "hybrid":
            return 0
        evicted = 0
        with self._lock:
            while self._resident_banks:
                if target_free_bytes is not None:
                    avail = _available_host_ram_bytes()
                    if avail is not None and avail >= target_free_bytes:
                        break
                # Evict highest-index cached layer first (preserves leading layers for step-start overlap)
                vict = max(self._resident_banks.keys())
                self._resident_banks.pop(vict, None)
                self._resident_bytes = max(0, self._resident_bytes - int(self.layer_bytes.get(vict, 0)))
                self.stats["ram_evictions"] += 1
                evicted += 1
                if target_free_bytes is None:
                    break
        if evicted > 0:
            gc.collect()
        return evicted

    def _schedule_prefetch(self, layer_idx: int) -> None:
        while True:
            with self._lock:
                if self._closing or self._closed or self._executor is None or self.mode not in ("hybrid", "nvme_streaming"):
                    return
                if layer_idx in self._resident_banks or layer_idx in self._gpu_cached_active:
                    return
                if self._prefetch_layer == layer_idx and self._prefetch_future is not None:
                    return
                old_future = self._prefetch_future
                self._prefetch_layer = None
                self._prefetch_future = None
            if old_future is not None:
                self._drain_future(old_future, wait=True)
            with self._lock:
                if self._closing or self._closed or self._executor is None or self.mode not in ("hybrid", "nvme_streaming"):
                    return
                if layer_idx in self._resident_banks or layer_idx in self._gpu_cached_active:
                    return
                if self._prefetch_layer == layer_idx and self._prefetch_future is not None:
                    return
                if self._prefetch_future is not None:
                    # Another concurrent scheduler installed a fresh future while we drained; loop to coordinate cleanly.
                    continue
                self._prefetch_layer = layer_idx
                self._prefetch_future = self._executor.submit(self._load_heads_from_disk, layer_idx)
                return

    @contextmanager
    def acquire_layer(self, layer_idx: int) -> Iterator[FITQMHLMoEBank]:
        """Yield a `FITQMHLMoEBank` for `layer_idx`, using RAM cache if hit and cache-aware prefetching next disk layer.

        `_acquire_lock` serializes disk loading and RAM admission ONLY — it is released BEFORE `yield` so
        same-thread `close()` or nested uncached acquisitions can NEVER deadlock!
        """
        with self._lock:
            if self._closing or self._closed:
                raise RuntimeError("Magi2MoELayerStreamer is closed")
            resident_bank = self._resident_banks.get(layer_idx)
            if resident_bank is not None:
                self.stats["ram_cache_hits"] += 1
                self.stats["ram_cache_hit_bytes"] += int(self.layer_bytes.get(layer_idx, 0))

        if resident_bank is not None:
            if self.mode == "hybrid":
                next_disk = self._next_disk_layer(layer_idx)
                if next_disk is not None:
                    self._schedule_prefetch(next_disk)
            yield resident_bank
            return

        heads: Optional[list[Fitq2HeadWeights]] = None
        bank: Optional[FITQMHLMoEBank] = None
        admitted_to_ram = False
        reused_resident = False

        with self._acquire_lock:
            # Re-check RAM cache AFTER acquiring `_acquire_lock` so two concurrent callers that both missed
            # outside the lock NEVER load twice or double-increment `_resident_bytes`!
            with self._lock:
                if self._closing or self._closed:
                    raise RuntimeError("Magi2MoELayerStreamer is closed")
                resident_bank = self._resident_banks.get(layer_idx)
                if resident_bank is not None:
                    self.stats["ram_cache_hits"] += 1
                    self.stats["ram_cache_hit_bytes"] += int(self.layer_bytes.get(layer_idx, 0))
            if resident_bank is not None:
                bank = resident_bank
                reused_resident = True
            else:
                with self._lock:
                    if self._closing or self._closed:
                        raise RuntimeError("Magi2MoELayerStreamer is closed")
                    if self._prefetch_layer == layer_idx and self._prefetch_future is not None:
                        fut: Optional[Future[list[Fitq2HeadWeights]]] = self._prefetch_future
                        self._prefetch_layer = None
                        self._prefetch_future = None
                    else:
                        fut = None

                if fut is not None:
                    t_pw = time.perf_counter()
                    heads = fut.result()
                    wait_dt = time.perf_counter() - t_pw
                    with self._lock:
                        self.stats["prefetch_hits"] += 1
                        self.stats["prefetch_wait_s"] += wait_dt
                else:
                    # Wait-drain any stale in-flight prefetch before loading synchronously so <= 2 layers stay live.
                    self._cancel_prefetch(wait=True)
                    heads = self._load_heads_from_disk(layer_idx)

                bank = FITQMHLMoEBank(heads, head_buffer_slots=self.head_buffer_slots, interop=self.interop)

                # Hybrid static RAM admission (strictly disjoint from GPU-cached layers, guarded by live MemAvailable!)
                if (
                    self.mode == "hybrid"
                    and layer_idx in self._ram_resident_plan
                    and layer_idx not in self._gpu_cached_active
                ):
                    l_bytes = int(self.layer_bytes.get(layer_idx, 0))
                    avail_now = _available_host_ram_bytes()
                    if self._ram_reserve_bytes > 0 and avail_now is not None and avail_now < self._ram_reserve_bytes:
                        self.shrink_ram_cache(target_free_bytes=self._ram_reserve_bytes)
                        avail_now = _available_host_ram_bytes()
                    # Fail closed whenever a positive RAM reserve is configured and host availability is unknown!
                    reserve_ok = (
                        self._ram_reserve_bytes == 0
                        or (avail_now is not None and avail_now >= self._ram_reserve_bytes)
                    )
                    if reserve_ok:
                        with self._lock:
                            if (
                                layer_idx not in self._resident_banks
                                and (self._resident_bytes + l_bytes) <= self._ram_cache_budget
                            ):
                                self._resident_banks[layer_idx] = bank
                                self._resident_bytes += l_bytes
                                admitted_to_ram = True

        # `_acquire_lock` is now released! Schedule prefetch & yield safely without risking deadlock.
        if reused_resident:
            if self.mode == "hybrid":
                next_disk = self._next_disk_layer(layer_idx)
                if next_disk is not None:
                    self._schedule_prefetch(next_disk)
            assert bank is not None
            yield bank
            return

        had_error = False
        try:
            next_disk = self._next_disk_layer(layer_idx)
            if next_disk is not None:
                self._schedule_prefetch(next_disk)
            assert bank is not None
            yield bank
        except BaseException:
            had_error = True
            raise
        finally:
            leases = getattr(heads, "leases", None)
            if (
                not had_error
                and not admitted_to_ram
                and not leases
                and bank is not None
                and self.mode == "hybrid"
                and layer_idx in self._gpu_resident_plan
            ):
                l_bytes = int(self.layer_bytes.get(layer_idx, 0))
                avail_now = _available_host_ram_bytes()
                reserve_ok = (
                    self._ram_reserve_bytes == 0
                    or (avail_now is not None and avail_now >= self._ram_reserve_bytes)
                )
                if reserve_ok:
                    with self._lock:
                        if (
                            layer_idx not in self._gpu_cached_active
                            and layer_idx not in self._resident_banks
                            and (self._resident_bytes + l_bytes) <= self._ram_cache_budget
                        ):
                            self._resident_banks[layer_idx] = bank
                            self._resident_bytes += l_bytes
                            admitted_to_ram = True

            if not admitted_to_ram:
                bank = None
                heads = None
                if leases:
                    for ls in leases:
                        ls.release()
            if had_error:
                self._cancel_prefetch(wait=True)
            with self._lock:
                self.stats["layers_released"] += 1
            if not admitted_to_ram and not leases and layer_idx == (self.moe_layers[-1] if self.moe_layers else -1):
                gc.collect()

    def close(self) -> None:
        is_owner = False
        fut = None
        executor = None
        with self._lock:
            if not self._closing:
                self._closing = True
                self._stop_event.set()
                fut = self._prefetch_future
                self._prefetch_layer = None
                self._prefetch_future = None
                executor = self._executor
                self._executor = None
                is_owner = True
        if not is_owner:
            # Wait for the active closer to finish draining prefetch + `_acquire_lock` before returning so
            # CheckpointResources can never close borrowed FDs while reads are still draining.
            self._closed_event.wait()
            return
        try:
            self._drain_future(fut, wait=True)
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
            with self._acquire_lock:
                with self._lock:
                    self._closed = True
                    self._resident_banks.clear()
                    if self._unified_reader is not None:
                        self._unified_reader.close_direct_fd()
                    self._unified_reader = None
                    slab_pool = self._slab_pool
                    self._slab_pool = None
                if slab_pool is not None:
                    slab_pool.close()
                if self._resource_finalizer is not None:
                    self._resource_finalizer.detach()
                if self._owns_fds:
                    _close_pinned_resources(self._shard_fds, self._lock_box if self._owns_lock else [None])
                else:
                    self._shard_fds.clear()
                    if self._owns_lock:
                        _close_pinned_resources({}, self._lock_box)
        finally:
            self._closed_event.set()

    def __enter__(self) -> "Magi2MoELayerStreamer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
