# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Centralized checkpoint resource ownership and descriptor-pinned on-demand `core.safetensors` layer streamer."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
import threading
from typing import Any, Iterator, Optional
import weakref

import torch
from torch import nn

from ..config import Magi2Config
from ..fitq_interop import FitqInterop, get_fitq_interop
from ..model.dit import Magi2Transformer, Magi2TransformerLayer
from ..model.mhc import GroupedLinear
from .format import is_moe_head_bank_key, release_checkpoint_lock
from .key_mapper import is_protected_non_quant_key, parse_layer_key
from .nvme_streamer import _PinnedSafeTensorsReader


_FLOAT_SAFETENSOR_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})


def _close_checkpoint_resources(
    state: dict[str, Any],
) -> None:
    """Idempotent teardown: stop streamers first, close deduplicated fds once, release shared checkpoint lock LAST."""
    if state.get("closed"):
        return
    state["closed"] = True
    for streamer_key in ("head_parallel_executor", "gpu_cache", "core_streamer", "moe_streamer"):
        st_obj = state.get(streamer_key)
        state[streamer_key] = None
        if st_obj is not None:
            try:
                st_obj.close()
            except Exception:
                pass
    fds_to_close: set[int] = set()
    core_fd = state.get("core_fd")
    state["core_fd"] = None
    if core_fd is not None:
        fds_to_close.add(int(core_fd))
    moe_fds = state.get("moe_fds")
    if isinstance(moe_fds, dict):
        for fd in moe_fds.values():
            if fd is not None:
                fds_to_close.add(int(fd))
        moe_fds.clear()
    for fd in fds_to_close:
        try:
            os.close(fd)
        except OSError:
            pass
    lock_fd = state.get("shared_lock_fd")
    state["shared_lock_fd"] = None
    if lock_fd is not None:
        release_checkpoint_lock(lock_fd)


class CheckpointResources:
    """Single owner of shared checkpoint lock, pinned file descriptors, and active streamers.

    Prevents premature unlock, double-close, and descriptor-reuse hazards when combining
    resident/streamed core loading with dense-only, resident-MoE, or streamed-MoE execution.
    """

    def __init__(
        self,
        *,
        shared_lock_fd: Optional[int] = None,
        core_fd: Optional[int] = None,
        moe_fds: Optional[dict[int, int]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "closed": False,
            "shared_lock_fd": shared_lock_fd,
            "core_fd": core_fd,
            "moe_fds": dict(moe_fds) if moe_fds is not None else {},
            "core_streamer": None,
            "moe_streamer": None,
            "gpu_cache": None,
            "head_parallel_executor": None,
        }
        self._finalizer = weakref.finalize(self, _close_checkpoint_resources, self._state)

    def attach_core_streamer(self, streamer: Optional["Magi2CoreLayerStreamer"]) -> None:
        with self._lock:
            self._state["core_streamer"] = streamer

    def attach_moe_streamer(self, streamer: Optional[Any]) -> None:
        with self._lock:
            self._state["moe_streamer"] = streamer

    def attach_gpu_cache(self, gpu_cache: Optional[Any]) -> None:
        with self._lock:
            self._state["gpu_cache"] = gpu_cache

    def attach_head_parallel_executor(self, executor: Optional[Any]) -> None:
        with self._lock:
            self._state["head_parallel_executor"] = executor

    def release_core_fd_if_unused(self) -> None:
        """Close `core_fd` once resident core loading finishes (unless shared with active streamed MoE fds)."""
        with self._lock:
            if self._state["core_streamer"] is None and self._state["core_fd"] is not None:
                fd = int(self._state["core_fd"])
                self._state["core_fd"] = None
                still_shared = fd in set(self._state["moe_fds"].values())
                if not still_shared:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

    def release_moe_fds_if_unused(self) -> None:
        """Close MoE shard fds once resident MoE loading finishes (keep open for hybrid & nvme_streaming)."""
        with self._lock:
            moe_st = self._state["moe_streamer"]
            if moe_st is None or getattr(moe_st, "mode", None) == "resident":
                fds = self._state["moe_fds"]
                unique_fds = set(fds.values())
                fds.clear()
                core_fd = self._state["core_fd"]
                for fd in unique_fds:
                    if core_fd is not None and int(fd) == int(core_fd):
                        continue
                    try:
                        os.close(fd)
                    except OSError:
                        pass

    def release_lock_if_all_resident(self) -> None:
        """Release the shared reader lock ONLY when neither core nor MoE retains any open streamed fd."""
        with self._lock:
            has_core = self._state["core_streamer"] is not None or self._state["core_fd"] is not None
            moe_st = self._state["moe_streamer"]
            has_moe = bool(self._state["moe_fds"]) or (
                moe_st is not None and getattr(moe_st, "mode", None) in ("hybrid", "nvme_streaming")
            )
            if not has_core and not has_moe and self._state["shared_lock_fd"] is not None:
                lock_fd = self._state["shared_lock_fd"]
                self._state["shared_lock_fd"] = None
                release_checkpoint_lock(lock_fd)

    @property
    def is_closed(self) -> bool:
        return bool(self._state.get("closed"))

    def close(self) -> None:
        with self._lock:
            self._finalizer.detach()
            _close_checkpoint_resources(self._state)


class Magi2CoreLayerStreamer:
    """Descriptor-pinned on-demand `core.safetensors` layer streamer with two-phase strict validation.

    - **Load time**: Validates every canonical key, dense shape/dtype, `.comfy_quant` / `weight_scale` /
      `weight_sign_in|out` contract, and (when `verify_hashes=True`) records per-layer SHA-256 digests
      without retaining any layer tensor payload in host RAM.
    - **Acquire time**: Materializes one independent CPU `Magi2TransformerLayer` at a time via `os.pread`
      from the borrowed pinned `core_fd`, verifies `_stat_identity` (+ per-layer SHA-256 when verified),
      binds `moe_streamer`, asserts zero meta tensors on the acquired layer, and advises
      `POSIX_FADV_DONTNEED` on exit.
    """

    def __init__(
        self,
        core_fd: int,
        config: Magi2Config,
        *,
        expected_stat: Optional[tuple[int, int, int, int, int]] = None,
        dtype: torch.dtype = torch.bfloat16,
        strict: bool = True,
        verify_layer_digests: bool = False,
        ignore_moe_head_keys: bool = False,
        prefetch_next: bool = True,
        io_threads: Optional[int] = None,
        interop: Optional[FitqInterop] = None,
    ) -> None:
        from .model_loader import _validate_fitq2_linear_contract

        self.config = config
        self.dtype = dtype
        self.strict = bool(strict)
        self.prefetch_next = bool(prefetch_next)
        self.io_threads = io_threads
        self.interop = interop or get_fitq_interop()
        self._lock = threading.Lock()
        self._acquire_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closing = False
        self._closed = False
        self._closed_event = threading.Event()
        self._moe_streamer: Optional[Any] = None
        self._gpu_cache: Optional[Any] = None
        self._runtime_policy: Optional[Any] = None
        self._head_parallel_executor: Optional[Any] = None
        self._executor: Optional[ThreadPoolExecutor] = None
        self._prefetch_layer: Optional[int] = None
        self._prefetch_future: Optional[Future[Magi2TransformerLayer]] = None
        self._next_map: dict[int, int] = {i: i + 1 for i in range(config.num_layers - 1)}
        self.stats = {"layer_reads": 0, "prefetch_hits": 0, "layers_released": 0}

        self._reader = _PinnedSafeTensorsReader(
            core_fd, expected_stat=expected_stat, stop_event=self._stop_event, io_threads=io_threads
        )
        raw_all_keys = list(self._reader.keys())
        all_keys = [k for k in raw_all_keys if not (ignore_moe_head_keys and is_moe_head_bank_key(k))]
        all_key_set = set(all_keys)

        # Build meta skeleton ONCE to validate complete contract across all 40 layers at load time!
        with torch.device("meta"):
            meta_model = Magi2Transformer(config, allocate_dense_experts=False, dtype=dtype)
        model_sd = meta_model.state_dict()

        fitq_prefixes: dict[str, dict[str, Any]] = {}
        for k in all_keys:
            if k.endswith(".comfy_quant"):
                raw = self._reader.get_tensor(k)
                conf = json.loads(bytes(raw.to(torch.uint8).tolist()).decode("utf-8"))
                if conf.get("format") not in ("fitq", "fitq2"):
                    raise ValueError(f"Unsupported .comfy_quant format at {k!r}: {conf.get('format')!r}")
                fitq_prefixes[k[: -len(".comfy_quant")]] = conf

        fitq_owned_keys: set[str] = set()
        self._layer_fitq_confs: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
        self._layer_dense_keys: dict[int, list[str]] = defaultdict(list)
        self._layer_spans: dict[int, tuple[int, int]] = {}
        self.non_layer_fitq_confs: dict[str, dict[str, Any]] = {}
        self.non_layer_dense_keys: list[str] = []

        # Validate every FITQ2 2D linear contract strictly at load time WITHOUT loading packed streams!
        for mod_path, conf in fitq_prefixes.items():
            if is_protected_non_quant_key(f"{mod_path}.weight"):
                raise ValueError(f"Refusing quantized FITQ2 weight on protected module {mod_path!r}")
            parent_path, _, attr_name = mod_path.rpartition(".")
            try:
                parent = meta_model.get_submodule(parent_path) if parent_path else meta_model
            except AttributeError as exc:
                raise ValueError(f"Unknown quantized module path {mod_path!r}") from exc
            if not hasattr(parent, attr_name):
                raise ValueError(f"Unknown quantized module path {mod_path!r}")
            target = getattr(parent, attr_name)
            if isinstance(target, GroupedLinear):
                if target.num_modality != 1:
                    raise ValueError(
                        f"Cannot attach FITQ2 2D linear to per-modality module {mod_path!r} "
                        f"(num_modality={target.num_modality} != 1)"
                    )
            elif not isinstance(target, nn.Linear):
                raise ValueError(f"Unsupported quantized target module {mod_path!r} of type {type(target).__name__}")

            orig_shape = tuple(getattr(target, "_orig_shape", tuple(target.weight.shape)))
            w_key = f"{mod_path}.weight"
            sc_key = f"{mod_path}.weight_scale"
            sin_key = f"{mod_path}.weight_sign_in"
            sout_key = f"{mod_path}.weight_sign_out"
            if w_key not in all_key_set or sc_key not in all_key_set:
                raise ValueError(f"Incomplete FITQ2 linear tensors for {mod_path!r}")
            st_dt, st_shp, _, _ = self._reader.get_meta(w_key)
            s_row = self._reader.get_tensor(sc_key)
            sin_meta = self._reader.get_meta(sin_key)[:2] if sin_key in all_key_set else None
            sout_meta = self._reader.get_meta(sout_key)[:2] if sout_key in all_key_set else None
            _validate_fitq2_linear_contract(
                mod_path,
                orig_shape,
                dict(conf),
                stream_dtype=st_dt,
                stream_shape=st_shp,
                s_row=s_row,
                sign_in_meta=sin_meta,
                sign_out_meta=sout_meta,
                interop=self.interop,
            )
            del s_row
            fitq_owned_keys.update({
                w_key,
                f"{mod_path}.weight_streams",
                sc_key,
                sin_key,
                sout_key,
                f"{mod_path}.comfy_quant",
            })
            l_idx, _ = parse_layer_key(w_key)
            if l_idx is not None:
                self._layer_fitq_confs[l_idx][mod_path] = dict(conf)
            else:
                self.non_layer_fitq_confs[mod_path] = dict(conf)

        expected_non_fitq = {k for k in model_sd.keys() if k not in fitq_owned_keys}
        loaded_non_fitq: set[str] = set()
        unexpected: list[str] = []

        for k in all_keys:
            if k in fitq_owned_keys or k.endswith(".comfy_quant"):
                continue
            if k not in expected_non_fitq:
                unexpected.append(k)
                continue
            dt_name, shp, _, _ = self._reader.get_meta(k)
            tgt = model_sd[k]
            if tuple(shp) != tuple(tgt.shape):
                raise ValueError(
                    f"Core tensor {k!r} shape mismatch: checkpoint {tuple(shp)} != model {tuple(tgt.shape)}"
                )
            if tgt.is_floating_point() and dt_name not in _FLOAT_SAFETENSOR_DTYPES:
                raise ValueError(f"Core floating tensor {k!r} has non-float dtype {dt_name!r}")
            loaded_non_fitq.add(k)
            l_idx, _ = parse_layer_key(k)
            if l_idx is not None:
                self._layer_dense_keys[l_idx].append(k)
            else:
                self.non_layer_dense_keys.append(k)

        missing = sorted(expected_non_fitq - loaded_non_fitq)
        if self.strict and (missing or unexpected):
            raise ValueError(
                f"Streamed core checkpoint key mismatch: "
                f"missing={missing[:8]} (total {len(missing)}), "
                f"unexpected={unexpected[:8]} (total {len(unexpected)})"
            )
        self._missing_layer_keys: dict[int, list[str]] = defaultdict(list)
        self.missing_non_layer_keys: list[str] = []
        for k in missing:
            l_idx, _ = parse_layer_key(k)
            if l_idx is not None:
                self._missing_layer_keys[l_idx].append(k)
            else:
                self.missing_non_layer_keys.append(k)

        # Record byte spans and optional per-layer SHA-256 digests for verified per-layer acquisitions!
        self._layer_all_keys: dict[int, list[str]] = {}
        self._layer_digests: dict[int, str] = {}
        for l_idx in range(config.num_layers):
            lkeys: list[str] = list(self._layer_dense_keys.get(l_idx, ()))
            for mod_path in self._layer_fitq_confs.get(l_idx, ()):
                for suf in (".weight", ".weight_scale", ".weight_sign_in", ".weight_sign_out"):
                    fk = mod_path + suf
                    if fk in all_key_set:
                        lkeys.append(fk)
            lkeys.sort()
            self._layer_all_keys[l_idx] = lkeys
            if lkeys:
                starts = [self._reader.get_meta(k)[2] for k in lkeys]
                ends = [self._reader.get_meta(k)[3] for k in lkeys]
                self._layer_spans[l_idx] = (min(starts), max(ends))
            if verify_layer_digests:
                h_l = hashlib.sha256()
                for k in lkeys:
                    h_l.update(k.encode("utf-8"))
                    h_l.update(b"\x00")
                    h_l.update(self._reader.read_raw_span(k))
                self._layer_digests[l_idx] = h_l.hexdigest()
                if l_idx in self._layer_spans:
                    sp0, sp1 = self._layer_spans[l_idx]
                    self._reader.advise_dontneed_range(sp0, sp1)

        self._reader.verify_unchanged()
        self._all_key_set = all_key_set
        del meta_model, model_sd
        if self.prefetch_next and config.num_layers > 1:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi2-core-nvme")

    def attach_moe_streamer(self, moe_streamer: Optional[Any]) -> None:
        self._moe_streamer = moe_streamer

    def attach_gpu_cache(self, gpu_cache: Optional[Any]) -> None:
        self._gpu_cache = gpu_cache

    def attach_runtime_policy(self, policy: Optional[Any]) -> None:
        self._runtime_policy = policy

    def attach_head_parallel_executor(self, executor: Optional[Any]) -> None:
        self._head_parallel_executor = executor

    def read_non_layer_tensor(self, key: str) -> torch.Tensor:
        with self._acquire_lock:
            if self._closing or self._closed:
                raise RuntimeError("Magi2CoreLayerStreamer is closed")
            self._reader.verify_unchanged()
            return self._reader.get_tensor(key)

    @staticmethod
    def _drain_future(fut: Optional[Future[Magi2TransformerLayer]], *, wait: bool = True) -> None:
        if fut is None:
            return
        fut.cancel()
        if wait or fut.done():
            try:
                _ = fut.result()
            except (CancelledError, InterruptedError, Exception):
                pass

    def _cancel_prefetch(self, *, wait: bool = True) -> None:
        with self._lock:
            fut = self._prefetch_future
            self._prefetch_layer = None
            self._prefetch_future = None
        self._drain_future(fut, wait=wait)

    def _schedule_prefetch(self, layer_idx: int) -> None:
        with self._lock:
            if self._closing or self._closed or self._executor is None:
                return
            if self._prefetch_layer == layer_idx and self._prefetch_future is not None:
                return
            old_future = self._prefetch_future
            self._prefetch_layer = None
            self._prefetch_future = None
        self._drain_future(old_future, wait=True)
        with self._lock:
            if self._closing or self._closed or self._executor is None:
                return
            self._prefetch_layer = layer_idx
            self._prefetch_future = self._executor.submit(self._materialize_layer, layer_idx)

    def _materialize_layer(self, li: int) -> Magi2TransformerLayer:
        from .model_loader import _attach_fitq2_linear, _materialize_meta_tensor

        with torch.inference_mode(False), torch.no_grad():
            self._reader.verify_unchanged()
            with torch.device("meta"):
                layer = Magi2TransformerLayer(
                    self.config, li, allocate_dense_experts=False, dtype=self.dtype
                )

            prefix = f"block.layers.{li}."
            raw_tensors: dict[str, torch.Tensor] = {}
            h_check = hashlib.sha256() if li in self._layer_digests else None
            for k in self._layer_all_keys[li]:
                if self._stop_event.is_set():
                    raise InterruptedError(f"Aborted streamed core load for layer {li}")
                if h_check is not None:
                    raw_bytes = self._reader.read_raw_span(k)
                    h_check.update(k.encode("utf-8"))
                    h_check.update(b"\x00")
                    h_check.update(raw_bytes)
                    dt_str, shp, _, _ = self._reader.get_meta(k)
                    from .nvme_streamer import _ST_DTYPE_TO_TORCH

                    dt_t = _ST_DTYPE_TO_TORCH[dt_str]
                    raw_tensors[k] = (
                        torch.empty(shp, dtype=dt_t)
                        if len(raw_bytes) == 0
                        else torch.frombuffer(bytearray(raw_bytes), dtype=dt_t).reshape(shp)
                    )
                else:
                    raw_tensors[k] = self._reader.get_tensor(k)
            self._reader.verify_unchanged()
            if h_check is not None:
                got_dig = h_check.hexdigest()
                if got_dig != self._layer_digests[li]:
                    raise RuntimeError(
                        f"Streamed core layer {li} failed SHA-256 content verification "
                        f"({got_dig[:12]} != {self._layer_digests[li][:12]})"
                    )

            # Attach FITQ2 plain modules (Fitq2LinearModule) on CPU
            for full_mod_path, conf in self._layer_fitq_confs.get(li, {}).items():
                local_mod_path = full_mod_path[len(prefix) :]
                w = raw_tensors.pop(f"{full_mod_path}.weight").clone()
                sc = raw_tensors.pop(f"{full_mod_path}.weight_scale").clone()
                sin = (
                    raw_tensors.pop(f"{full_mod_path}.weight_sign_in").clone()
                    if f"{full_mod_path}.weight_sign_in" in raw_tensors
                    else None
                )
                sout = (
                    raw_tensors.pop(f"{full_mod_path}.weight_sign_out").clone()
                    if f"{full_mod_path}.weight_sign_out" in raw_tensors
                    else None
                )
                _attach_fitq2_linear(
                    layer,
                    local_mod_path,
                    w,
                    sc,
                    conf,
                    sin,
                    sout,
                    self.interop,
                    torch.device("cpu"),
                    prefer_plain_module=True,
                )

            layer_sd = layer.state_dict()
            for full_k in self._layer_dense_keys.get(li, ()):
                local_k = full_k[len(prefix) :]
                val = raw_tensors.pop(full_k)
                _materialize_meta_tensor(layer, local_k, val, layer_sd[local_k], torch.device("cpu"))
            for full_k in self._missing_layer_keys.get(li, ()):
                local_k = full_k[len(prefix) :]
                tgt = layer_sd[local_k]
                _materialize_meta_tensor(
                    layer, local_k, torch.zeros(tgt.shape, dtype=tgt.dtype), tgt, torch.device("cpu")
                )
            raw_tensors.clear()

            leftover = [
                n
                for n, t in list(layer.named_parameters()) + list(layer.named_buffers())
                if t is not None and t.device.type == "meta"
            ]
            if leftover:
                raise RuntimeError(f"Streamed core layer {li} has unmaterialized meta tensors: {leftover[:6]}")

            layer.eval()
            with self._lock:
                self.stats["layer_reads"] += 1
            return layer

    @contextmanager
    def acquire_layer(self, layer_idx: int) -> Iterator[Magi2TransformerLayer]:
        """Materialize one independent CPU `Magi2TransformerLayer` from pinned `core_fd`, prefetching next layer."""
        li = int(layer_idx)
        if li < 0 or li >= self.config.num_layers:
            raise ValueError(f"Layer index {li} out of range [0, {self.config.num_layers})")

        with self._acquire_lock:
            layer: Optional[Magi2TransformerLayer] = None
            had_error = False
            try:
                with self._lock:
                    if self._closing or self._closed:
                        raise RuntimeError("Magi2CoreLayerStreamer is closed")
                    if self._prefetch_layer == li and self._prefetch_future is not None:
                        fut: Optional[Future[Magi2TransformerLayer]] = self._prefetch_future
                        self._prefetch_layer = None
                        self._prefetch_future = None
                    else:
                        fut = None

                if fut is not None:
                    layer = fut.result()
                    # Re-check file identity on handoff so mid-run mutations after prefetch still fail closed.
                    self._reader.verify_unchanged()
                    with self._lock:
                        self.stats["prefetch_hits"] += 1
                else:
                    self._cancel_prefetch(wait=True)
                    layer = self._materialize_layer(li)

                if layer.is_moe:
                    if self._moe_streamer is not None:
                        layer.mlp.moe_mlp.attach_streamer(self._moe_streamer)
                    if self._gpu_cache is not None:
                        layer.mlp.moe_mlp.attach_gpu_cache(self._gpu_cache)
                    if self._runtime_policy is not None:
                        layer.mlp.moe_mlp.attach_runtime_policy(self._runtime_policy)
                    if self._head_parallel_executor is not None:
                        layer.mlp.moe_mlp.attach_head_parallel_executor(self._head_parallel_executor)

                next_l = self._next_map.get(li)
                if next_l is not None:
                    self._schedule_prefetch(next_l)

                yield layer
            except BaseException:
                had_error = True
                raise
            finally:
                layer = None
                if had_error:
                    self._cancel_prefetch(wait=True)
                if li in self._layer_spans:
                    sp0, sp1 = self._layer_spans[li]
                    self._reader.advise_dontneed_range(sp0, sp1)
                with self._lock:
                    self.stats["layers_released"] += 1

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
            # Wait for the active closer to finish draining `_acquire_lock` before returning so
            # CheckpointResources can never close borrowed `core_fd` while a read is still draining.
            self._closed_event.wait()
            return
        try:
            self._drain_future(fut, wait=True)
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
            with self._acquire_lock:
                with self._lock:
                    self._closed = True
                    self._moe_streamer = None
        finally:
            self._closed_event.set()
