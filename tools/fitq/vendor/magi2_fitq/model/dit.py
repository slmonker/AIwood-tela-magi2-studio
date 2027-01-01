# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Unified MAGI-2 Diffusion Transformer supporting Preview (114B), Refiner (30L), and Flagship (482B)."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import math
import threading
from typing import Any, Iterator, Optional
import weakref

import torch
from torch import nn
import torch.nn.functional as F

from ..config import Magi2Config
from ..loader.lora import get_active_lora_stack
from .attention import LocalAttnSpec, Magi2Attention, validate_local_attn_spec
from .mhc import (
    AUDIO,
    NUM_MODALITY,
    TEXT,
    VIDEO,
    FlagshipHyperConnection,
    ForwardContext,
    ModalityRMSNorm,
    _slice_modality_sizes,
    preview_mhc_post,
    preview_mhc_post_inplace_chunked,
    preview_mhc_pre_branch,
    rms_norm,
)
from .mhl_moe import Magi2DenseMLP, Magi2MoELayer
from .rope import FourierRope


_ADAPTER_TOKEN_CHUNK = 4096
_CORE_STAGE_PIN_CHUNK_BYTES = 64 << 20  # 2x64 MiB alternating pinned slabs -> 128 MiB max pinned RAM
_CORE_PREFETCH_MIN_HEADROOM_BYTES = 2 << 30  # Only async-prefetch next Core layer when >= 2 GiB free VRAM


def _collect_cpu_module_leaves(
    module: nn.Module,
) -> tuple[list[tuple[nn.Module, str, nn.Parameter]], list[tuple[nn.Module, str, torch.Tensor]], int]:
    """Collect all CPU parameters & buffers in `module` without mutating any tensor."""
    params: list[tuple[nn.Module, str, nn.Parameter]] = []
    bufs: list[tuple[nn.Module, str, torch.Tensor]] = []
    seen_ids: set[int] = set()
    total_bytes = 0
    for mod in module.modules():
        for name, p in mod._parameters.items():
            if p is not None and p.device.type == "cpu":
                params.append((mod, name, p))
                pid = id(p)
                if pid not in seen_ids:
                    seen_ids.add(pid)
                    total_bytes += int(p.numel()) * int(p.element_size())
        for name, b in mod._buffers.items():
            if b is not None and b.device.type == "cpu":
                bufs.append((mod, name, b))
                bid = id(b)
                if bid not in seen_ids:
                    seen_ids.add(bid)
                    total_bytes += int(b.numel()) * int(b.element_size())
    return params, bufs, total_bytes


class _ZeroD2HCoreStager:
    """Zero-D2H, non-mutating async Core layer stager for CUDA `core_offload='layer'`.

    Keeps original read-only CPU weights permanently untouched on CPU, streams each layer's
    weights onto CUDA via 2x64 MiB alternating pinned staging buffers on a dedicated copy stream
    (overlapping Layer `L+1` H2D with Layer `L` GPU compute when VRAM allows), swaps parameter/buffer
    references for O(1) mount, and unconditionally restores CPU references on exit (ZERO D2H copy!).
    """

    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)
        self._copy_stream = torch.cuda.Stream(device=self.device)
        self._pin_slots: list[torch.Tensor] = []
        self._pin_events: list[torch.cuda.Event] = []
        self._pin_busy: list[bool] = [False, False]
        self._pin_cursor: int = 0
        self._pin_failed: bool = False
        self._executor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="magi2-core-h2d"
        )
        self._prefetch_idx: Optional[int] = None
        self._prefetch_fut: Optional[Future[Optional[tuple[dict[int, torch.Tensor], torch.cuda.Event]]]] = None
        self._lock = threading.Lock()
        self._finalizer = weakref.finalize(self, _shutdown_core_stager_executor, self._executor)

    def drain_prefetch(self) -> None:
        with self._lock:
            fut = self._prefetch_fut
            self._prefetch_fut = None
            self._prefetch_idx = None
        if fut is not None:
            try:
                _ = fut.result()
            except Exception:
                pass

    def _ensure_pin_slots(self) -> bool:
        if self._pin_failed:
            return False
        if not self._pin_slots:
            try:
                self._pin_slots = [
                    torch.empty((_CORE_STAGE_PIN_CHUNK_BYTES,), dtype=torch.uint8, pin_memory=True),
                    torch.empty((_CORE_STAGE_PIN_CHUNK_BYTES,), dtype=torch.uint8, pin_memory=True),
                ]
                self._pin_events = [torch.cuda.Event(), torch.cuda.Event()]
                self._pin_busy = [False, False]
            except RuntimeError:
                self._pin_failed = True
                return False
        return True

    def _copy_tensor_to_gpu(self, cpu_t: torch.Tensor) -> torch.Tensor:
        # Plain contiguous dense tensors >= 1 MiB stream through alternating pinned slabs at full PCIe DMA speed.
        nbytes = int(cpu_t.numel()) * int(cpu_t.element_size())
        if (
            type(cpu_t) is torch.Tensor
            and not cpu_t.is_pinned()
            and nbytes >= (1 << 20)
            and self._ensure_pin_slots()
        ):
            src = cpu_t.detach()
            if not src.is_contiguous():
                src = src.contiguous()
            src_u8 = src.view(torch.uint8).reshape(-1)
            with torch.cuda.stream(self._copy_stream):
                gpu_u8 = torch.empty((nbytes,), dtype=torch.uint8, device=self.device)
            off = 0
            while off < nbytes:
                chunk = min(_CORE_STAGE_PIN_CHUNK_BYTES, nbytes - off)
                slot_i = self._pin_cursor
                self._pin_cursor = 1 - slot_i
                if self._pin_busy[slot_i]:
                    self._pin_events[slot_i].synchronize()
                    self._pin_busy[slot_i] = False
                pin_v = self._pin_slots[slot_i][:chunk]
                pin_v.copy_(src_u8[off : off + chunk])
                with torch.cuda.stream(self._copy_stream):
                    gpu_u8[off : off + chunk].copy_(pin_v, non_blocking=True)
                    self._pin_events[slot_i].record(self._copy_stream)
                self._pin_busy[slot_i] = True
                off += chunk
            return gpu_u8.view(src.dtype).view(src.shape)
        with torch.cuda.stream(self._copy_stream):
            return cpu_t.detach().to(device=self.device, non_blocking=True)

    def _stage_module_sync(
        self,
        module: nn.Module,
        *,
        catch_oom: bool = False,
    ) -> Optional[tuple[dict[int, torch.Tensor], torch.cuda.Event]]:
        params, bufs, _ = _collect_cpu_module_leaves(module)
        gpu_map: dict[int, torch.Tensor] = {}
        try:
            with torch.cuda.device(self.device), torch.inference_mode(False), torch.no_grad():
                for _, _, p in params:
                    pid = id(p)
                    if pid not in gpu_map:
                        gpu_map[pid] = self._copy_tensor_to_gpu(p.data)
                for _, _, b in bufs:
                    bid = id(b)
                    if bid not in gpu_map:
                        gpu_map[bid] = self._copy_tensor_to_gpu(b)
                ready_ev = torch.cuda.Event()
                ready_ev.record(self._copy_stream)
            return gpu_map, ready_ev
        except torch.cuda.OutOfMemoryError:
            gpu_map.clear()
            if catch_oom:
                return None
            raise

    def schedule_prefetch(self, layer_idx: int, module: nn.Module) -> None:
        if self._executor is None:
            return
        _, _, need_b = _collect_cpu_module_leaves(module)
        try:
            free_b, _ = torch.cuda.mem_get_info(self.device)
            cached_unused = max(
                0,
                int(torch.cuda.memory_reserved(self.device)) - int(torch.cuda.memory_allocated(self.device)),
            )
            if (int(free_b) + cached_unused) < (need_b + _CORE_PREFETCH_MIN_HEADROOM_BYTES):
                return
        except RuntimeError:
            return
        with self._lock:
            if self._prefetch_fut is not None:
                if self._prefetch_idx == int(layer_idx):
                    return
                stale = self._prefetch_fut
                self._prefetch_fut = None
                self._prefetch_idx = None
            else:
                stale = None
        if stale is not None:
            try:
                _ = stale.result()
            except Exception:
                pass
        with self._lock:
            if self._prefetch_fut is not None or self._executor is None:
                return
            self._prefetch_idx = int(layer_idx)
            self._prefetch_fut = self._executor.submit(self._stage_module_sync, module, catch_oom=True)

    @contextmanager
    def mount_module(
        self,
        module: nn.Module,
        *,
        layer_idx: Optional[int] = None,
        next_layer: Optional[tuple[int, nn.Module]] = None,
    ) -> Iterator[None]:
        staged: Optional[tuple[dict[int, torch.Tensor], torch.cuda.Event]] = None
        fut = None
        with self._lock:
            if layer_idx is not None and self._prefetch_idx == int(layer_idx) and self._prefetch_fut is not None:
                fut = self._prefetch_fut
                self._prefetch_idx = None
                self._prefetch_fut = None
        if fut is not None:
            staged = fut.result()
        if staged is None:
            staged = self._stage_module_sync(module, catch_oom=False)
        assert staged is not None
        gpu_map, ready_ev = staged
        params, bufs, _ = _collect_cpu_module_leaves(module)
        compute_stream = torch.cuda.current_stream(self.device)
        compute_stream.wait_event(ready_ev)
        for gt in gpu_map.values():
            if gt.is_cuda:
                gt.record_stream(compute_stream)

        saved_params: list[tuple[nn.Module, str, nn.Parameter]] = []
        saved_bufs: list[tuple[nn.Module, str, torch.Tensor]] = []
        had_err = False
        try:
            with torch.inference_mode(False), torch.no_grad():
                for mod, name, orig_p in params:
                    saved_params.append((mod, name, orig_p))
                    mod._parameters[name] = nn.Parameter(gpu_map[id(orig_p)], requires_grad=False)
                for mod, name, orig_b in bufs:
                    saved_bufs.append((mod, name, orig_b))
                    mod._buffers[name] = gpu_map[id(orig_b)]
            if next_layer is not None:
                self.schedule_prefetch(next_layer[0], next_layer[1])
            yield
        except BaseException:
            had_err = True
            raise
        finally:
            with torch.inference_mode(False), torch.no_grad():
                for mod, name, orig_p in saved_params:
                    mod._parameters[name] = orig_p
                for mod, name, orig_b in saved_bufs:
                    mod._buffers[name] = orig_b
            gpu_map.clear()
            if had_err:
                self.drain_prefetch()

    def close(self) -> None:
        self._finalizer.detach()
        self.drain_prefetch()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        try:
            self._copy_stream.synchronize()
        except Exception:
            pass
        self._pin_slots.clear()
        self._pin_events.clear()


def _shutdown_core_stager_executor(executor: Optional[ThreadPoolExecutor]) -> None:
    if executor is not None:
        try:
            executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


def estimate_activation_vram_bytes(
    config: Magi2Config,
    total_tokens: int,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Conservative minimum GPU activation VRAM (bytes) for a single forward pass of `total_tokens`."""
    t = max(1, int(total_tokens))
    itemsize = 4 if dtype == torch.float32 else 2
    # Persistent hidden state [T, adapter_width] + post-attn residual + attention QKV/output + chunked FP32 mHC scratch
    qkv_w = (config.num_heads_q + 2 * config.num_heads_kv) * config.head_dim
    main_states = t * (2 * config.adapter_width + config.hidden_size + qkv_w) * itemsize
    chunk_t = min(t, _ADAPTER_TOKEN_CHUNK)
    fp32_chunk = chunk_t * (2 * config.adapter_width + config.hidden_size) * 4
    return int(main_states + fp32_chunk)


class Magi2PreAdapter(nn.Module):
    """FP32 per-modality input embedders + Fourier RoPE generator (row-chunked for low VRAM)."""

    def __init__(self, config: Magi2Config) -> None:
        super().__init__()
        self.width = config.adapter_width
        self.video_in_channels = config.video_in_channels
        self.audio_in_channels = config.audio_in_channels
        self.text_in_channels = config.text_in_channels
        self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        self.video_embedder._lora_path = "pre_adapter.video_embedder"
        self.text_embedder._lora_path = "pre_adapter.text_embedder"
        self.audio_embedder._lora_path = "pre_adapter.audio_embedder"
        # Matches SandAI official PreAdapter across all 3 variants:
        # Preview 3072//24=128 (16 bands -> 96ch), Refiner 4096//32=128 (16 bands -> 96ch),
        # Flagship 6144//64=96 (12 bands -> 96ch, leaving head_dim channels 96..127 unrotated).
        rope_dim = config.hidden_size // config.num_heads_q
        self.rope = FourierRope(rope_dim, multimodal=config.use_multimodal_rope)

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        modality: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        out = torch.zeros((x.shape[0], self.width), dtype=out_dtype, device=x.device)
        lora_stack = get_active_lora_stack()
        text_rows = (modality == TEXT).nonzero(as_tuple=False).flatten()
        if text_rows.numel() > 0:
            t_w = self.text_embedder.weight.float()
            t_b = None if self.text_embedder.bias is None else self.text_embedder.bias.float()
            t_lp = getattr(self.text_embedder, "_lora_path", None)
            for r0 in range(0, int(text_rows.numel()), _ADAPTER_TOKEN_CHUNK):
                r1 = min(r0 + _ADAPTER_TOKEN_CHUNK, int(text_rows.numel()))
                tx = text[r0:r1].float()
                ty = F.linear(tx, t_w, t_b)
                if lora_stack is not None and t_lp:
                    lora_stack.apply_linear_inplace(ty, tx, t_lp)
                out[text_rows[r0:r1]] = ty.to(out_dtype)
        for mod_id, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            rows = (modality == mod_id).nonzero(as_tuple=False).flatten()
            if rows.numel() > 0:
                l_w = linear.weight.float()
                l_b = None if linear.bias is None else linear.bias.float()
                l_lp = getattr(linear, "_lora_path", None)
                for r0 in range(0, int(rows.numel()), _ADAPTER_TOKEN_CHUNK):
                    r1 = min(r0 + _ADAPTER_TOKEN_CHUNK, int(rows.numel()))
                    r_idx = rows[r0:r1]
                    lx = x[r_idx, : linear.in_features].float()
                    ly = F.linear(lx, l_w, l_b)
                    if lora_stack is not None and l_lp:
                        lora_stack.apply_linear_inplace(ly, lx, l_lp)
                    out[r_idx] = ly.to(out_dtype)
        return out

    def forward_activation_offload(
        self,
        x_cpu: torch.Tensor,
        text_cpu: torch.Tensor,
        coords_cpu: torch.Tensor,
        modality_cpu: torch.Tensor,
        time_features_cpu: Optional[torch.Tensor],
        ctx: ForwardContext,
        exec_device: torch.device,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        chunk_rows: int = 1024,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Low-VRAM PreAdapter: keeps `text_embedder` on CPU (480 MiB FP32 on Flagship), stages VIDEO/AUDIO
        in `chunk_rows` chunks on `exec_device`, writes directly into modality-sorted CPU `hidden_sorted_cpu`,
        injects `time_features_cpu`, and computes `rope_cpu` on CPU.
        """
        x_c = x_cpu.detach().cpu()
        text_c = text_cpu.detach().cpu()
        coords_c = coords_cpu.detach().cpu()
        mod_c = modality_cpu.detach().cpu()
        perm_c = ctx.perm.detach().cpu()
        inv_perm_c = ctx.inv_perm.detach().cpu()
        step = max(1, int(chunk_rows))

        lora_stack = get_active_lora_stack()
        with torch.inference_mode(False), torch.no_grad():
            hidden_sorted_cpu = torch.zeros((int(x_c.shape[0]), self.width), dtype=out_dtype, device="cpu")

            # TEXT stays strictly on CPU (avoids staging 480 MiB FP32 text_embedder onto 4 GB VRAM!).
            text_rows = (mod_c == TEXT).nonzero(as_tuple=False).flatten()
            if text_rows.numel() > 0:
                t_w = self.text_embedder.weight.detach().to(device="cpu", dtype=torch.float32)
                t_b = (
                    None
                    if self.text_embedder.bias is None
                    else self.text_embedder.bias.detach().to(device="cpu", dtype=torch.float32)
                )
                t_lp = getattr(self.text_embedder, "_lora_path", None)
                for r0 in range(0, int(text_rows.numel()), step):
                    r1 = min(r0 + step, int(text_rows.numel()))
                    dest_sorted = inv_perm_c[text_rows[r0:r1]]
                    tx = text_c[r0:r1].float()
                    yb = F.linear(tx, t_w, t_b)
                    if lora_stack is not None and t_lp:
                        lora_stack.apply_linear_inplace(yb, tx, t_lp)
                    hidden_sorted_cpu[dest_sorted] = yb.to(out_dtype)
                    del tx, yb
                del t_w, t_b

            # AUDIO & VIDEO run in bounded FP32 chunks on exec_device with transactional staging.
            for mod_id, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
                rows = (mod_c == mod_id).nonzero(as_tuple=False).flatten()
                if rows.numel() == 0:
                    continue
                l_w = None
                l_b = None
                l_lp = getattr(linear, "_lora_path", None)
                l_ctx = (
                    lora_stack.stage_linear_on_device(l_lp, exec_device)
                    if (lora_stack is not None and l_lp)
                    else None
                )
                staged_l = l_ctx.__enter__() if l_ctx is not None else None
                try:
                    l_w = linear.weight.detach().to(device=exec_device, dtype=torch.float32)
                    l_b = (
                        None
                        if linear.bias is None
                        else linear.bias.detach().to(device=exec_device, dtype=torch.float32)
                    )
                    for r0 in range(0, int(rows.numel()), step):
                        r1 = min(r0 + step, int(rows.numel()))
                        r_idx = rows[r0:r1]
                        xb = x_c[r_idx, : linear.in_features].to(device=exec_device, dtype=torch.float32)
                        yb = F.linear(xb, l_w, l_b)
                        if lora_stack is not None and staged_l:
                            lora_stack.apply_linear_inplace(yb, xb, l_lp, staged_adapters=staged_l)
                        dest_sorted = inv_perm_c[r_idx]
                        hidden_sorted_cpu[dest_sorted] = yb.to(device="cpu", dtype=out_dtype)
                        del xb, yb
                finally:
                    l_w = None
                    l_b = None
                    if l_ctx is not None:
                        l_ctx.__exit__(None, None, None)

            if time_features_cpu is not None and time_features_cpu.shape[-1] > 0:
                tf_c = time_features_cpu.detach().cpu()
                td = int(tf_c.shape[-1])
                hidden_sorted_cpu[:, :td] = tf_c[perm_c].to(dtype=out_dtype)
                del tf_c

            if self.rope.bands.device.type != "cpu":
                self.rope.to(torch.device("cpu"))
            rope_cpu = self.rope(coords_c)
            return hidden_sorted_cpu, rope_cpu


class Magi2PostAdapter(nn.Module):
    """FP32 output heads for video and audio streams (with optional learned final norms, row-chunked)."""

    def __init__(self, config: Magi2Config) -> None:
        super().__init__()
        width = config.adapter_width
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.has_final_norm = config.has_post_final_norm
        if self.has_final_norm:
            wb = config.rms_norm_weight_bias
            self.final_norm_video: Optional[ModalityRMSNorm] = ModalityRMSNorm(
                width, num_modality=1, out_dtype=torch.float32, weight_bias=wb
            )
            self.final_norm_audio: Optional[ModalityRMSNorm] = ModalityRMSNorm(
                width, num_modality=1, out_dtype=torch.float32, weight_bias=wb
            )
        else:
            self.final_norm_video = None
            self.final_norm_audio = None
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_video._lora_path = "post_adapter.final_linear_video"
        self.final_linear_audio._lora_path = "post_adapter.final_linear_audio"

    def forward(self, x: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((x.shape[0], self.out_dim), dtype=torch.float32, device=x.device)
        lora_stack = get_active_lora_stack()
        for mod_id, norm, linear in (
            (VIDEO, self.final_norm_video, self.final_linear_video),
            (AUDIO, self.final_norm_audio, self.final_linear_audio),
        ):
            rows = (modality == mod_id).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            l_w = linear.weight.float()
            l_lp = getattr(linear, "_lora_path", None)
            for r0 in range(0, int(rows.numel()), _ADAPTER_TOKEN_CHUNK):
                r1 = min(r0 + _ADAPTER_TOKEN_CHUNK, int(rows.numel()))
                r_idx = rows[r0:r1]
                h = x[r_idx]
                if norm is not None:
                    h_norm = norm(h, [h.shape[0]])
                else:
                    h_norm = rms_norm(h, None, [], 1e-6, torch.float32)
                hf = h_norm.float()
                yb = F.linear(hf, l_w)
                if lora_stack is not None and l_lp:
                    lora_stack.apply_linear_inplace(yb, hf, l_lp)
                out[r_idx, : linear.out_features] = yb
        return out

    def forward_activation_offload(
        self,
        hidden_sorted_cpu: torch.Tensor,
        modality_cpu: torch.Tensor,
        ctx: ForwardContext,
        exec_device: torch.device,
        *,
        chunk_rows: int = 1024,
    ) -> torch.Tensor:
        """Low-VRAM PostAdapter: gathers from modality-sorted CPU `hidden_sorted_cpu` via `ctx.inv_perm`
        in `chunk_rows` chunks, runs FP32 norm+linear on `exec_device`, and returns CPU `[T, out_dim]`
        with exact zeros for TEXT rows and unused output channels.
        """
        rows = int(hidden_sorted_cpu.shape[0])
        out_cpu = torch.zeros((rows, self.out_dim), dtype=torch.float32, device="cpu")
        if rows == 0:
            return out_cpu
        mod_c = modality_cpu.detach().cpu()
        inv_perm_c = ctx.inv_perm.detach().cpu()
        step = max(1, int(chunk_rows))

        lora_stack = get_active_lora_stack()
        with torch.inference_mode(False), torch.no_grad():
            for mod_id, norm, linear in (
                (VIDEO, self.final_norm_video, self.final_linear_video),
                (AUDIO, self.final_norm_audio, self.final_linear_audio),
            ):
                orig_rows = (mod_c == mod_id).nonzero(as_tuple=False).flatten()
                if orig_rows.numel() == 0:
                    continue
                l_w = None
                n_w = None
                l_lp = getattr(linear, "_lora_path", None)
                l_ctx = (
                    lora_stack.stage_linear_on_device(l_lp, exec_device)
                    if (lora_stack is not None and l_lp)
                    else None
                )
                staged_l = l_ctx.__enter__() if l_ctx is not None else None
                try:
                    l_w = linear.weight.detach().to(device=exec_device, dtype=torch.float32)
                    n_w = (
                        None
                        if norm is None
                        else norm.weight.detach().to(device=exec_device, dtype=torch.float32)
                    )
                    for r0 in range(0, int(orig_rows.numel()), step):
                        r1 = min(r0 + step, int(orig_rows.numel()))
                        r_orig = orig_rows[r0:r1]
                        r_sorted = inv_perm_c[r_orig]
                        hb = hidden_sorted_cpu[r_sorted].to(device=exec_device)
                        if norm is not None:
                            h_norm = rms_norm(
                                hb, n_w, [hb.shape[0]], norm.eps, torch.float32, weight_bias=norm.weight_bias
                            )
                        else:
                            h_norm = rms_norm(hb, None, [], 1e-6, torch.float32)
                        del hb
                        hf = h_norm.float()
                        yb = F.linear(hf, l_w)
                        if lora_stack is not None and staged_l:
                            lora_stack.apply_linear_inplace(yb, hf, l_lp, staged_adapters=staged_l)
                        out_cpu[r_orig, : linear.out_features] = yb.to(device="cpu", dtype=torch.float32)
                        del h_norm, hf, yb
                finally:
                    l_w = None
                    n_w = None
                    if l_ctx is not None:
                        l_ctx.__exit__(None, None, None)
        return out_cpu


class Magi2TransformerLayer(nn.Module):
    """Single MAGI-2 transformer layer supporting Flagship mHC, Preview mHC, or standard residual (Refiner)."""

    def __init__(
        self,
        config: Magi2Config,
        layer_idx: int,
        *,
        allocate_dense_experts: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self._compute_dtype = dtype
        self.mhc_enabled = config.mhc.enabled
        self.mhc_style = config.mhc.style
        self.num_stream = config.mhc.num_stream if config.mhc.enabled else 1
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        use_local = layer_idx in config.local_attn_layers
        self.post_norm = layer_idx in config.post_norm_layers

        self.attention = Magi2Attention(config, num_modality, use_local_attn=use_local, dtype=dtype)
        self.is_moe = config.moe.enabled and (layer_idx in config.moe.moe_layers)
        if self.is_moe:
            self.mlp: nn.Module = Magi2MoELayer(
                config, layer_idx, allocate_dense_experts=allocate_dense_experts, dtype=dtype
            )
        else:
            self.mlp = Magi2DenseMLP(config, num_modality, dtype=dtype)

        if self.post_norm:
            wb = config.rms_norm_weight_bias
            self.attn_post_norm: Optional[ModalityRMSNorm] = ModalityRMSNorm(
                config.hidden_size, num_modality=num_modality, weight_bias=wb
            )
            self.mlp_post_norm: Optional[ModalityRMSNorm] = ModalityRMSNorm(
                config.hidden_size, num_modality=num_modality, weight_bias=wb
            )
        else:
            self.attn_post_norm = None
            self.mlp_post_norm = None

        if self.mhc_enabled and self.mhc_style == "flagship":
            self.mhc_attn: Optional[FlagshipHyperConnection] = FlagshipHyperConnection(
                self.num_stream,
                config.hidden_size,
                num_modality,
                sinkhorn_iters=config.mhc.sinkhorn_iters,
                sinkhorn_eps=config.mhc.sinkhorn_eps,
            )
            self.mhc_mlp: Optional[FlagshipHyperConnection] = FlagshipHyperConnection(
                self.num_stream,
                config.hidden_size,
                num_modality,
                sinkhorn_iters=config.mhc.sinkhorn_iters,
                sinkhorn_eps=config.mhc.sinkhorn_eps,
            )
        elif self.mhc_enabled and self.mhc_style == "preview":
            self.mhc_attn = None
            self.mhc_mlp = None
            # Register Preview mHC parameters directly on the layer so state_dict() matches
            # official `sand-ai/MAGI-2-preview` HF keys (`block.layers.{L}.mhc_*`) 1:1.
            n = self.num_stream
            c = config.hidden_size
            alpha = float(config.mhc.alpha_init)
            self._mhc_matmul_scale = 1.0 / math.sqrt(float(n * c))
            self._mhc_sinkhorn_iters = config.mhc.sinkhorn_iters
            self._mhc_sinkhorn_eps = config.mhc.sinkhorn_eps
            self.mhc_alpha_pre_attn = nn.Parameter(torch.full((1,), alpha, dtype=torch.float32))
            self.mhc_alpha_post_attn = nn.Parameter(torch.full((1,), alpha, dtype=torch.float32))
            self.mhc_alpha_res_attn = nn.Parameter(torch.full((1,), alpha, dtype=torch.float32))
            self.mhc_alpha_pre_mlp = nn.Parameter(torch.full((1,), alpha, dtype=torch.float32))
            self.mhc_alpha_post_mlp = nn.Parameter(torch.full((1,), alpha, dtype=torch.float32))
            self.mhc_alpha_res_mlp = nn.Parameter(torch.full((1,), alpha, dtype=torch.float32))
            self.mhc_bias_pre_attn = nn.Parameter(torch.zeros(n, dtype=torch.float32))
            self.mhc_bias_post_attn = nn.Parameter(torch.zeros(n, dtype=torch.float32))
            self.mhc_bias_pre_mlp = nn.Parameter(torch.zeros(n, dtype=torch.float32))
            self.mhc_bias_post_mlp = nn.Parameter(torch.zeros(n, dtype=torch.float32))
            self.mhc_bias_res_attn = nn.Parameter(torch.zeros(n, n, dtype=torch.float32))
            self.mhc_bias_res_mlp = nn.Parameter(torch.zeros(n, n, dtype=torch.float32))
            fused_dim = 2 * n + n * n
            self.mhc_phi_fused_attn = nn.Parameter(torch.zeros(n * c, fused_dim, dtype=torch.float32))
            self.mhc_phi_fused_mlp = nn.Parameter(torch.zeros(n * c, fused_dim, dtype=torch.float32))
            self.mhc_norm = ModalityRMSNorm(
                n * c,
                num_modality=num_modality,
                out_dtype=torch.float32,
                weight_bias=config.rms_norm_weight_bias,
            )
        else:
            self.mhc_attn = None
            self.mhc_mlp = None

        lp = f"block.layers.{layer_idx}"
        self.attention.linear_g._lora_path = f"{lp}.attention.linear_g"
        self.attention.linear_qkv._lora_path = f"{lp}.attention.linear_qkv"
        self.attention.linear_proj._lora_path = f"{lp}.attention.linear_proj"
        if self.is_moe:
            assert isinstance(self.mlp, Magi2MoELayer)
            self.mlp.split_linear._lora_path = f"{lp}.mlp.split_linear"
            self.mlp.merge_linear._lora_path = f"{lp}.mlp.merge_linear"
            self.mlp.shared_gate_up_proj._lora_path = f"{lp}.mlp.shared_gate_up_proj"
            self.mlp.shared_down_proj._lora_path = f"{lp}.mlp.shared_down_proj"
            self.mlp.modality_gate_up_proj._lora_path = f"{lp}.mlp.modality_gate_up_proj"
            self.mlp.modality_down_proj._lora_path = f"{lp}.mlp.modality_down_proj"
        else:
            assert isinstance(self.mlp, Magi2DenseMLP)
            self.mlp.gate_up_proj._lora_path = f"{lp}.mlp.gate_up_proj"
            self.mlp.down_proj._lora_path = f"{lp}.mlp.down_proj"
        if self.mhc_attn is not None:
            self.mhc_attn.proj._lora_path = f"{lp}.mhc_attn.proj"
        if self.mhc_mlp is not None:
            self.mhc_mlp.proj._lora_path = f"{lp}.mhc_mlp.proj"

    def mhc_pre_attn(
        self,
        s: torch.Tensor,
        ctx: ForwardContext,
        *,
        chunk_rows: Optional[int] = None,
        exec_device: Optional[torch.device] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mhc_style == "flagship":
            assert self.mhc_attn is not None
            return self.mhc_attn.pre(s, ctx, chunk_rows=chunk_rows, exec_device=exec_device)
        return preview_mhc_pre_branch(
            s,
            ctx,
            mhc_norm=self.mhc_norm,
            phi_fused=self.mhc_phi_fused_attn,
            alpha_pre=self.mhc_alpha_pre_attn,
            bias_pre=self.mhc_bias_pre_attn,
            alpha_post=self.mhc_alpha_post_attn,
            bias_post=self.mhc_bias_post_attn,
            alpha_res=self.mhc_alpha_res_attn,
            bias_res=self.mhc_bias_res_attn,
            num_stream=self.num_stream,
            matmul_scale=self._mhc_matmul_scale,
            sinkhorn_iters=self._mhc_sinkhorn_iters,
            sinkhorn_eps=self._mhc_sinkhorn_eps,
            chunk_rows=chunk_rows,
            exec_device=exec_device,
        )

    def mhc_pre_mlp(
        self,
        s: torch.Tensor,
        ctx: ForwardContext,
        *,
        chunk_rows: Optional[int] = None,
        exec_device: Optional[torch.device] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mhc_style == "flagship":
            assert self.mhc_mlp is not None
            return self.mhc_mlp.pre(s, ctx, chunk_rows=chunk_rows, exec_device=exec_device)
        return preview_mhc_pre_branch(
            s,
            ctx,
            mhc_norm=self.mhc_norm,
            phi_fused=self.mhc_phi_fused_mlp,
            alpha_pre=self.mhc_alpha_pre_mlp,
            bias_pre=self.mhc_bias_pre_mlp,
            alpha_post=self.mhc_alpha_post_mlp,
            bias_post=self.mhc_bias_post_mlp,
            alpha_res=self.mhc_alpha_res_mlp,
            bias_res=self.mhc_bias_res_mlp,
            num_stream=self.num_stream,
            matmul_scale=self._mhc_matmul_scale,
            sinkhorn_iters=self._mhc_sinkhorn_iters,
            sinkhorn_eps=self._mhc_sinkhorn_eps,
            chunk_rows=chunk_rows,
            exec_device=exec_device,
        )

    def finish_attention_residual(
        self,
        x: torch.Tensor,
        attn_out: torch.Tensor,
        h_post_a: Optional[torch.Tensor],
        h_res_a: Optional[torch.Tensor],
        ctx: ForwardContext,
        *,
        inplace_state: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """Finish the attention residual/mHC/post-norm given `attn_out`, returning `(state, h_post_m, h_res_m, mlp_in)`."""
        if not self.mhc_enabled:
            if self.attn_post_norm is not None:
                attn_out = self.attn_post_norm(attn_out, ctx.sizes)
            x_mid = x + attn_out
            return x_mid, None, None, x_mid

        s = x.view(x.shape[0], self.num_stream, -1)
        assert h_post_a is not None and h_res_a is not None
        if inplace_state and self.mhc_style == "flagship" and not torch.is_grad_enabled():
            s = FlagshipHyperConnection.post_inplace_chunked(
                s, attn_out, h_post_a, h_res_a, chunk_rows=4096
            )
        else:
            post_fn = FlagshipHyperConnection.post if self.mhc_style == "flagship" else preview_mhc_post
            s = post_fn(s, attn_out, h_post_a, h_res_a)
        h_post_m, h_res_m, inp_m = self.mhc_pre_mlp(s, ctx)
        return s, h_post_m, h_res_m, inp_m

    def forward_attention_residual(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        *,
        local_attn_spec: Optional[LocalAttnSpec] = None,
        allow_unmasked_local: bool = False,
        inplace_state: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """Run the attention branch + residual/mHC/post-norm, returning `(state_after_attn, h_post_mlp, h_res_mlp, mlp_in)`."""
        if not self.mhc_enabled:
            attn_out = self.attention(
                x, rope, ctx, local_attn_spec=local_attn_spec, allow_unmasked_local=allow_unmasked_local
            )
            return self.finish_attention_residual(x, attn_out, None, None, ctx, inplace_state=inplace_state)

        s = x.view(x.shape[0], self.num_stream, -1)
        h_post_a, h_res_a, inp_a = self.mhc_pre_attn(s, ctx)
        attn_out = self.attention(
            inp_a, rope, ctx, local_attn_spec=local_attn_spec, allow_unmasked_local=allow_unmasked_local
        )
        return self.finish_attention_residual(
            x, attn_out, h_post_a, h_res_a, ctx, inplace_state=inplace_state
        )

    def forward_mlp_from_residual(
        self,
        state: torch.Tensor,
        h_post_m: Optional[torch.Tensor],
        h_res_m: Optional[torch.Tensor],
        mlp_in: torch.Tensor,
        ctx: ForwardContext,
        *,
        inplace_state: bool = False,
    ) -> torch.Tensor:
        """Run only the MLP + residual/mHC/post-norm branch from cached post-attention state."""
        mlp_out = self.mlp(mlp_in, ctx)
        if not self.mhc_enabled:
            if self.mlp_post_norm is not None:
                mlp_out = self.mlp_post_norm(mlp_out, ctx.sizes)
            return state + mlp_out
        assert h_post_m is not None and h_res_m is not None
        if inplace_state and self.mhc_style == "flagship" and not torch.is_grad_enabled():
            out_s = FlagshipHyperConnection.post_inplace_chunked(
                state, mlp_out, h_post_m, h_res_m, chunk_rows=4096
            )
            return out_s.reshape(state.shape[0], -1)
        post_fn = FlagshipHyperConnection.post if self.mhc_style == "flagship" else preview_mhc_post
        return post_fn(state, mlp_out, h_post_m, h_res_m).reshape(state.shape[0], -1)

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        *,
        local_attn_spec: Optional[LocalAttnSpec] = None,
        allow_unmasked_local: bool = False,
        inplace_state: bool = False,
    ) -> torch.Tensor:
        state, h_post_m, h_res_m, mlp_in = self.forward_attention_residual(
            x,
            rope,
            ctx,
            local_attn_spec=local_attn_spec,
            allow_unmasked_local=allow_unmasked_local,
            inplace_state=inplace_state,
        )
        return self.forward_mlp_from_residual(
            state, h_post_m, h_res_m, mlp_in, ctx, inplace_state=inplace_state
        )

    def forward_activation_offload(
        self,
        hidden_cpu: torch.Tensor,
        rope_cpu: torch.Tensor,
        ctx: ForwardContext,
        exec_device: torch.device,
        *,
        local_attn_spec: Optional[LocalAttnSpec] = None,
        allow_unmasked_local: bool = False,
        offload_config: Optional[dict[str, int]] = None,
    ) -> torch.Tensor:
        """Single-buffer CPU `hidden_cpu` transformer layer following strict allocation-lifetime schedule."""
        cfg = offload_config or {}
        attn_proj_chunk = int(cfg.get("attn_proj_chunk_rows", 2048))
        flash_q_chunk = int(cfg.get("flash_q_chunk_rows", 4096))
        online_q_tile = int(cfg.get("online_q_tile", 128))
        online_kv_tile = int(cfg.get("online_kv_tile", 512))
        dense_mlp_chunk = int(cfg.get("dense_mlp_chunk_rows", 1024))
        shared_mlp_chunk = int(cfg.get("shared_mlp_chunk_rows", 2048))
        mhc_chunk = int(cfg.get("mhc_chunk_rows", 2048))
        moe_ws_bytes = int(cfg.get("moe_workspace_bytes", 256 << 20))
        max_kv_vram_bytes = int(cfg.get("max_kv_vram_bytes", 512 << 20))

        with torch.inference_mode(False), torch.no_grad():
            rows = int(hidden_cpu.shape[0])
            if not self.mhc_enabled:
                attn_out = self.attention.forward_activation_offload(
                    hidden_cpu,
                    rope_cpu,
                    ctx,
                    exec_device,
                    local_attn_spec=local_attn_spec,
                    allow_unmasked_local=allow_unmasked_local,
                    proj_chunk_rows=attn_proj_chunk,
                    flash_q_chunk_rows=flash_q_chunk,
                    online_q_tile=online_q_tile,
                    online_kv_tile=online_kv_tile,
                    max_kv_vram_bytes=max_kv_vram_bytes,
                )
                for t0 in range(0, rows, mhc_chunk):
                    t1 = min(t0 + mhc_chunk, rows)
                    if self.attn_post_norm is not None:
                        blk_sizes = (
                            _slice_modality_sizes(ctx.sizes, t0, t1)
                            if self.attn_post_norm.num_modality > 1
                            else [t1 - t0]
                        )
                        normed = self.attn_post_norm(attn_out[t0:t1], blk_sizes)
                        hidden_cpu[t0:t1].add_(normed.to(hidden_cpu.dtype))
                        del normed
                    else:
                        hidden_cpu[t0:t1].add_(attn_out[t0:t1].to(hidden_cpu.dtype))
                del attn_out

                if self.is_moe:
                    assert isinstance(self.mlp, Magi2MoELayer)
                    mlp_out = self.mlp.forward_activation_offload(
                        hidden_cpu,
                        ctx,
                        exec_device,
                        shared_chunk_rows=shared_mlp_chunk,
                        moe_workspace_bytes=moe_ws_bytes,
                    )
                else:
                    assert isinstance(self.mlp, Magi2DenseMLP)
                    mlp_out = self.mlp.forward_activation_offload(
                        hidden_cpu, ctx, exec_device, chunk_rows=dense_mlp_chunk
                    )
                for t0 in range(0, rows, mhc_chunk):
                    t1 = min(t0 + mhc_chunk, rows)
                    if self.mlp_post_norm is not None:
                        blk_sizes = (
                            _slice_modality_sizes(ctx.sizes, t0, t1)
                            if self.mlp_post_norm.num_modality > 1
                            else [t1 - t0]
                        )
                        normed = self.mlp_post_norm(mlp_out[t0:t1], blk_sizes)
                        hidden_cpu[t0:t1].add_(normed.to(hidden_cpu.dtype))
                        del normed
                    else:
                        hidden_cpu[t0:t1].add_(mlp_out[t0:t1].to(hidden_cpu.dtype))
                del mlp_out
                return hidden_cpu

            # Flagship / Preview 4-stream mHC with zero duplicate full-sequence hidden buffer!
            s = hidden_cpu.view(rows, self.num_stream, -1)
            post_inplace = (
                FlagshipHyperConnection.post_inplace_chunked
                if self.mhc_style == "flagship"
                else preview_mhc_post_inplace_chunked
            )

            h_post_a, h_res_a, inp_a = self.mhc_pre_attn(
                s, ctx, chunk_rows=mhc_chunk, exec_device=exec_device
            )
            attn_out = self.attention.forward_activation_offload(
                inp_a,
                rope_cpu,
                ctx,
                exec_device,
                local_attn_spec=local_attn_spec,
                allow_unmasked_local=allow_unmasked_local,
                proj_chunk_rows=attn_proj_chunk,
                flash_q_chunk_rows=flash_q_chunk,
                online_q_tile=online_q_tile,
                online_kv_tile=online_kv_tile,
                max_kv_vram_bytes=max_kv_vram_bytes,
            )
            del inp_a
            post_inplace(s, attn_out, h_post_a, h_res_a, chunk_rows=mhc_chunk, exec_device=exec_device)
            del attn_out, h_post_a, h_res_a

            h_post_m, h_res_m, inp_m = self.mhc_pre_mlp(
                s, ctx, chunk_rows=mhc_chunk, exec_device=exec_device
            )
            if self.is_moe:
                assert isinstance(self.mlp, Magi2MoELayer)
                mlp_out = self.mlp.forward_activation_offload(
                    inp_m,
                    ctx,
                    exec_device,
                    shared_chunk_rows=shared_mlp_chunk,
                    moe_workspace_bytes=moe_ws_bytes,
                )
            else:
                assert isinstance(self.mlp, Magi2DenseMLP)
                mlp_out = self.mlp.forward_activation_offload(
                    inp_m, ctx, exec_device, chunk_rows=dense_mlp_chunk
                )
            del inp_m
            post_inplace(s, mlp_out, h_post_m, h_res_m, chunk_rows=mhc_chunk, exec_device=exec_device)
            del mlp_out, h_post_m, h_res_m, s
            return hidden_cpu


class _BlockContainer(nn.Module):
    def __init__(
        self,
        config: Magi2Config,
        *,
        allocate_dense_experts: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                Magi2TransformerLayer(
                    config, i, allocate_dense_experts=allocate_dense_experts, dtype=dtype
                )
                for i in range(config.num_layers)
            ]
        )


def build_local_attn_spec_for_config(
    config: Magi2Config,
    coords: torch.Tensor,
    modality: torch.Tensor,
    valid: int,
) -> Optional[LocalAttnSpec]:
    """Build O(1)-mask-memory `LocalAttnSpec` for Refiner local-attention layers (`frame_window`, `block_grid`, `block_scan`)."""
    if not config.local_attn_layers:
        return None
    if valid <= 0:
        raise ValueError(f"Refiner local attention requires valid > 0, got {valid}")
    if int(modality[0].item()) != VIDEO:
        raise ValueError(
            f"Refiner local-attention layers require leading VIDEO tokens, got leading modality={int(modality[0].item())}"
        )
    size_col = 4 if config.use_multimodal_rope else 3
    lead_t = int(round(float(coords[0, size_col].item())))
    lead_h = int(round(float(coords[0, size_col + 1].item())))
    lead_w = int(round(float(coords[0, size_col + 2].item())))
    num_vid = lead_t * lead_h * lead_w
    if lead_t <= 0 or lead_h <= 0 or lead_w <= 0 or num_vid <= 0 or num_vid > valid:
        raise ValueError(
            f"Invalid Refiner leading video grid {(lead_t, lead_h, lead_w)} for valid={valid}"
        )
    if not bool((modality[:num_vid] == VIDEO).all()):
        raise ValueError("Refiner local attention requires leading generated video tokens to have VIDEO modality")
    rw = config.refiner_window
    mode = config.refiner_attn_mode
    spec = LocalAttnSpec(
        num_video_tokens=num_vid,
        num_frames=lead_t,
        frame_receptive_field=int(config.frame_receptive_field),
        mode=mode,
        grid_thw=(lead_t, lead_h, lead_w),
        block_sizes=(rw.block_t_size, rw.block_h_size, rw.block_w_size),
        block_radii=(rw.block_t_radius, rw.block_h_radius, rw.block_w_radius),
        win_size=int(rw.win_size),
        valid_tokens=int(valid),
    )
    validate_local_attn_spec(spec, valid)
    return spec


class Magi2Transformer(nn.Module):
    """Unified single-stream Audio+Video+Text Diffusion Transformer for MAGI-2 & MAGI-2-preview."""

    def __init__(
        self,
        config: Magi2Config,
        *,
        allocate_dense_experts: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.config = config
        self.compute_dtype = dtype
        self._core_offload_device: Optional[torch.device] = None
        self._activation_offload: bool = False
        self._core_streamer: Optional[Any] = None
        self._gpu_cache: Optional[Any] = None
        self._runtime_policy: Optional[Any] = None
        self._head_parallel_executor: Optional[Any] = None
        self._streamed_core_layers: set[int] = set()
        self._offload_config: dict[str, int] = {
            "adapter_chunk_rows": 1024,
            "attn_proj_chunk_rows": 2048,
            "flash_q_chunk_rows": 4096,
            "online_q_tile": 128,
            "online_kv_tile": 512,
            "dense_mlp_chunk_rows": 1024,
            "shared_mlp_chunk_rows": 2048,
            "mhc_chunk_rows": 2048,
            "moe_workspace_bytes": 256 << 20,
            "max_kv_vram_bytes": 512 << 20,
        }
        self.pre_adapter = Magi2PreAdapter(config)
        self.post_adapter = Magi2PostAdapter(config)
        self.block = _BlockContainer(
            config, allocate_dense_experts=allocate_dense_experts, dtype=dtype
        )

    @property
    def core_offload_enabled(self) -> bool:
        return self._core_offload_device is not None

    @property
    def activation_offload_enabled(self) -> bool:
        return self._activation_offload

    @property
    def core_streaming_enabled(self) -> bool:
        return self._core_streamer is not None

    @property
    def execution_device(self) -> torch.device:
        if self._core_offload_device is not None:
            return self._core_offload_device
        for p in self.parameters():
            if p.device.type != "meta":
                return p.device
        for b in self.buffers():
            if b.device.type != "meta":
                return b.device
        return torch.device("cpu")

    @property
    def activation_device(self) -> torch.device:
        return torch.device("cpu") if self._activation_offload else self.execution_device

    @property
    def sampling_device(self) -> torch.device:
        return self.activation_device

    def _unwrap_fitq_layouts_for_offload(self) -> None:
        """Convert any `FITQLayout` QuantizedTensor linears into `Fitq2LinearModule` so per-layer CPU<->GPU moves are non-blocking."""
        from ..fitq_interop import get_fitq_interop
        from ..loader.model_loader import Fitq2LinearModule

        replacements: list[tuple[nn.Module, str, Fitq2LinearModule]] = []
        interop = None
        for mod_name, mod in list(self.named_modules()):
            w = getattr(mod, "weight", None)
            if w is None or not (hasattr(w, "_qdata") and hasattr(w, "_params") and hasattr(w._params, "code")):
                continue
            if interop is None:
                interop = get_fitq_interop()
            p = w._params
            parent_path, _, attr_name = mod_name.rpartition(".")
            parent = self.get_submodule(parent_path) if parent_path else self
            replacements.append(
                (
                    parent,
                    attr_name,
                    Fitq2LinearModule(
                        w._qdata.detach().cpu().clone(),
                        p.scale.detach().cpu().float().clone(),
                        str(p.code),
                        float(p.unit),
                        int(p.rot_in),
                        int(p.rot_out),
                        None if p.sign_in is None else p.sign_in.detach().cpu().clone(),
                        None if p.sign_out is None else p.sign_out.detach().cpu().clone(),
                        interop=interop,
                        a8_block_size=getattr(p, "a8_block_size", None),
                        lora_path=getattr(mod, "_lora_path", None) or mod_name,
                    ),
                )
            )
        for parent, attr_name, plain_mod in replacements:
            setattr(parent, attr_name, plain_mod)

    def enable_core_offload(self, exec_device: torch.device | str) -> None:
        """Keep Core weights in CPU RAM and stream one transformer layer at a time to `exec_device`."""
        dev = torch.device(exec_device)
        if dev.type == "cpu":
            self._core_offload_device = None
            return
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        with torch.inference_mode(False), torch.no_grad():
            if self._core_streamer is not None:
                self.pre_adapter.to(torch.device("cpu"))
                self.post_adapter.to(torch.device("cpu"))
            else:
                self._unwrap_fitq_layouts_for_offload()
                super().to(torch.device("cpu"))
        self._core_offload_device = dev

    def disable_core_offload(self) -> None:
        self._core_offload_device = None

    def enable_activation_offload(self, exec_device: torch.device | str) -> None:
        """Keep full-sequence activations & master weights on CPU while running chunked compute on `exec_device`."""
        dev = torch.device(exec_device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        with torch.inference_mode(False), torch.no_grad():
            if self._core_streamer is not None:
                self.pre_adapter.to(torch.device("cpu"))
                self.post_adapter.to(torch.device("cpu"))
            else:
                self._unwrap_fitq_layouts_for_offload()
                super().to(torch.device("cpu"))
        self._core_offload_device = dev if dev.type != "cpu" else None
        self._activation_offload = True

    def disable_activation_offload(self) -> None:
        self._activation_offload = False

    def attach_core_streamer(
        self,
        core_streamer: Optional[Any],
        *,
        streamed_layers: Optional[set[int]] = None,
    ) -> None:
        """Attach an on-demand `Magi2CoreLayerStreamer` whose layers remain dormant meta shells on `self.block`."""
        self._core_streamer = core_streamer
        if core_streamer is not None:
            self._streamed_core_layers = (
                set(range(self.config.num_layers)) if streamed_layers is None else set(streamed_layers)
            )
        else:
            self._streamed_core_layers.clear()

    def reset_buffers(self) -> None:
        self.pre_adapter.rope.reset_buffers()
        stager = getattr(self, "_core_stager", None)
        if stager is not None:
            stager.close()
            self._core_stager = None

    def to(self, *args, **kwargs):
        device, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
        if self._core_streamer is not None:
            if device is None and dtype is None:
                return self
            raise RuntimeError(
                "Cannot call .to(device/dtype) directly on a core-streamed Magi2Transformer "
                "(transformer layers are dormant meta shells streamed on demand from disk)."
            )
        res = super().to(*args, **kwargs)
        if dtype is not None and dtype.is_floating_point:
            res.compute_dtype = dtype
        if device is not None:
            res._core_offload_device = None
            if device.type != "cpu":
                res._activation_offload = False
        return res

    def float(self):
        if self._core_streamer is not None:
            raise RuntimeError("Cannot call .float() directly on a core-streamed Magi2Transformer")
        res = super().float()
        res.compute_dtype = torch.float32
        return res

    def half(self):
        if self._core_streamer is not None:
            raise RuntimeError("Cannot call .half() directly on a core-streamed Magi2Transformer")
        res = super().half()
        res.compute_dtype = torch.float16
        return res

    def bfloat16(self):
        if self._core_streamer is not None:
            raise RuntimeError("Cannot call .bfloat16() directly on a core-streamed Magi2Transformer")
        res = super().bfloat16()
        res.compute_dtype = torch.bfloat16
        return res

    def attach_moe_streamer(self, streamer) -> None:
        """Bind a layer streamer to every MoE layer (and to the active core streamer if attached)."""
        for layer in self.block.layers:
            if layer.is_moe:
                layer.mlp.moe_mlp.attach_streamer(streamer)
        if self._core_streamer is not None:
            self._core_streamer.attach_moe_streamer(streamer)

    def attach_gpu_cache(self, gpu_cache: Optional[Any]) -> None:
        """Bind an optional static GPU packed MoE cache (High-VRAM path only; strictly None in 4GB Legacy)."""
        self._gpu_cache = gpu_cache
        for layer in self.block.layers:
            if layer.is_moe:
                layer.mlp.moe_mlp.attach_gpu_cache(gpu_cache)
        if self._core_streamer is not None:
            self._core_streamer.attach_gpu_cache(gpu_cache)

    def attach_runtime_policy(self, policy: Optional[Any]) -> None:
        """Bind the resolved `Magi2RuntimePolicy` to all MoE layers & core streamer."""
        self._runtime_policy = policy
        for layer in self.block.layers:
            if layer.is_moe:
                layer.mlp.moe_mlp.attach_runtime_policy(policy)
        if self._core_streamer is not None:
            self._core_streamer.attach_runtime_policy(policy)

    def attach_head_parallel_executor(self, executor: Optional[Any]) -> None:
        """Bind an optional single-process multi-GPU `HeadParallelMoEExecutor` to all MoE layers."""
        self._head_parallel_executor = executor
        for layer in self.block.layers:
            if layer.is_moe:
                layer.mlp.moe_mlp.attach_head_parallel_executor(executor)
        if self._core_streamer is not None:
            self._core_streamer.attach_head_parallel_executor(executor)

    def _reevaluate_gpu_cache_for_sequence(self, seq_tokens: int) -> None:
        """Cap/shrink GPU MoE cache proactively (even before Step 1 admission!) for high-res sequences."""
        cache = self._gpu_cache
        pol = self._runtime_policy
        if cache is None or pol is None or not getattr(pol, "high_vram", False):
            return
        dev = cache.device
        if dev.type != "cuda":
            return
        act_need = estimate_activation_vram_bytes(self.config, int(seq_tokens), dtype=self.compute_dtype)
        reserve = int(getattr(pol, "reserve_vram_bytes", 0))
        ws_need = int(getattr(pol, "workspace_bytes", 0) or 0)
        moe_working = 0
        if self.config.moe.enabled and self.config.moe.moe_layers:
            per_head_w13 = int(self.config.moe.num_experts) * (
                2 * int(self.config.moe.expert_intermediate_size) * int(self.config.moe_d_head)
            )
            per_head_w2 = int(self.config.moe.num_experts) * (
                int(self.config.moe_d_head) * int(self.config.moe.expert_intermediate_size)
            )
            moe_working = per_head_w13 * 2 + per_head_w2
        try:
            free_b, _ = torch.cuda.mem_get_info(dev)
            cached_unused = max(
                0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev))
            )
            # Conservative alpha_cache=0.5 prevents fragmented unused blocks from masking 720p OOM pressure!
            eff_free = int(free_b) + (cached_unused // 2)
        except RuntimeError:
            return
        prim_used = int(getattr(cache, "primary_used_bytes", cache.used_bytes))
        needed_now = act_need + moe_working + ws_need + reserve
        max_safe_primary = max(0, eff_free + prim_used - needed_now)
        evicted = 0
        if hasattr(cache, "cap_primary_budget"):
            evicted = int(cache.cap_primary_budget(max_safe_primary))
        elif cache.used_bytes > 0 and eff_free < needed_now:
            deficit = needed_now - eff_free
            if hasattr(cache, "free_primary_vram"):
                evicted = int(cache.free_primary_vram(deficit))
            else:
                evicted = int(cache.reevaluate_budget(max(0, cache.used_bytes - deficit)))
        if evicted > 0:
            for layer in self.block.layers:
                if layer.is_moe and layer.mlp.moe_mlp._layer_streamer is not None:
                    if hasattr(layer.mlp.moe_mlp._layer_streamer, "set_gpu_cached_layers"):
                        layer.mlp.moe_mlp._layer_streamer.set_gpu_cached_layers(cache.cached_layer_ids)
                    break

    def prepare_block0_inputs(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
    ) -> tuple[torch.Tensor, torch.Tensor, ForwardContext]:
        """Run PreAdapter + optional time feature injection and sort rows into modality order for `block.layers[0]`."""
        offload_dev = self._core_offload_device
        if offload_dev is not None:
            x = x.to(offload_dev)
            text = text.to(offload_dev)
            coords = coords.to(offload_dev)
            modality = modality.to(offload_dev)
            if time_features is not None:
                time_features = time_features.to(offload_dev)
            if offload_dev.type == "cuda" and not torch.is_grad_enabled():
                stager = getattr(self, "_core_stager", None)
                if stager is None or stager.device != offload_dev:
                    if stager is not None:
                        stager.close()
                    stager = _ZeroD2HCoreStager(offload_dev)
                    self._core_stager = stager
                with stager.mount_module(self.pre_adapter):
                    rope = self.pre_adapter.rope(coords)
                    hidden = self.pre_adapter(x, text, modality, out_dtype=self.compute_dtype)
            else:
                try:
                    with torch.inference_mode(False), torch.no_grad():
                        self.pre_adapter.to(offload_dev)
                    rope = self.pre_adapter.rope(coords)
                    hidden = self.pre_adapter(x, text, modality, out_dtype=self.compute_dtype)
                finally:
                    with torch.inference_mode(False), torch.no_grad():
                        self.pre_adapter.to(torch.device("cpu"))
        else:
            rope = self.pre_adapter.rope(coords)
            hidden = self.pre_adapter(x, text, modality, out_dtype=self.compute_dtype)
        # Refiner (`time_channel_dim == 0`) does NOT overwrite leading hidden channels with time_features.
        if time_features is not None and time_features.shape[-1] > 0:
            hidden[:, : time_features.shape[-1]] = time_features.to(hidden.dtype)
        ctx = ForwardContext(modality, valid)
        return hidden[ctx.perm], rope, ctx

    def build_local_attn_spec(
        self, coords: torch.Tensor, modality: torch.Tensor, valid: int
    ) -> Optional[LocalAttnSpec]:
        """Build O(1)-memory `LocalAttnSpec` for Refiner local-attention layers (ZERO `[S, S]` allocation)."""
        return build_local_attn_spec_for_config(self.config, coords, modality, valid)

    def _run_one_offloaded_layer(
        self,
        layer_idx: int,
        hidden_cpu: torch.Tensor,
        rope_cpu: torch.Tensor,
        ctx: ForwardContext,
        exec_device: torch.device,
        local_spec: Optional[LocalAttnSpec],
    ) -> torch.Tensor:
        """Execute one activation-offloaded layer in its own frame so streamed `layer_mod` drops immediately."""
        if self._core_streamer is not None:
            with self._core_streamer.acquire_layer(layer_idx) as layer_mod:
                return layer_mod.forward_activation_offload(
                    hidden_cpu,
                    rope_cpu,
                    ctx,
                    exec_device,
                    local_attn_spec=local_spec,
                    offload_config=self._offload_config,
                )
        return self.block.layers[layer_idx].forward_activation_offload(
            hidden_cpu,
            rope_cpu,
            ctx,
            exec_device,
            local_attn_spec=local_spec,
            offload_config=self._offload_config,
        )

    def _run_one_streamed_layer_eager(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        exec_device: torch.device,
        local_spec: Optional[LocalAttnSpec],
    ) -> torch.Tensor:
        """Execute one NVMe-streamed core layer in eager (non-activation-offloaded) mode, dropping `layer_mod` on exit."""
        assert self._core_streamer is not None
        with self._core_streamer.acquire_layer(layer_idx) as layer_mod:
            if exec_device.type != "cpu":
                try:
                    with torch.inference_mode(False), torch.no_grad():
                        layer_mod.to(exec_device)
                    return layer_mod(hidden, rope, ctx, local_attn_spec=local_spec)
                finally:
                    with torch.inference_mode(False), torch.no_grad():
                        layer_mod.to(torch.device("cpu"))
            return layer_mod(hidden, rope, ctx, local_attn_spec=local_spec)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        # Mode (a): Activation offload (with or without on-demand core layer streaming)
        if self._activation_offload:
            exec_dev = self.execution_device
            with torch.inference_mode(False), torch.no_grad():
                x_cpu = x.detach().cpu()
                text_cpu = text.detach().cpu()
                coords_cpu = coords.detach().cpu()
                modality_cpu = modality.detach().cpu()
                tf_cpu = None if time_features is None else time_features.detach().cpu()
                ctx = ForwardContext(modality_cpu, valid)
                local_spec = self.build_local_attn_spec(coords_cpu, modality_cpu, valid)
                hidden_cpu, rope_cpu = self.pre_adapter.forward_activation_offload(
                    x_cpu,
                    text_cpu,
                    coords_cpu,
                    modality_cpu,
                    tf_cpu,
                    ctx,
                    exec_dev,
                    out_dtype=self.compute_dtype,
                    chunk_rows=self._offload_config["adapter_chunk_rows"],
                )
                del x_cpu, text_cpu, coords_cpu, tf_cpu
                for layer_idx in range(self.config.num_layers):
                    hidden_cpu = self._run_one_offloaded_layer(
                        layer_idx, hidden_cpu, rope_cpu, ctx, exec_dev, local_spec
                    )
                del rope_cpu
                out_cpu = self.post_adapter.forward_activation_offload(
                    hidden_cpu,
                    modality_cpu,
                    ctx,
                    exec_dev,
                    chunk_rows=self._offload_config["adapter_chunk_rows"],
                )
                del hidden_cpu
                return out_cpu

        # Mode (b): On-demand core streaming WITHOUT activation offload
        self._reevaluate_gpu_cache_for_sequence(int(x.shape[0]))
        offload_dev = self._core_offload_device
        if self._core_streamer is not None:
            exec_dev = self.execution_device
            with torch.inference_mode(False), torch.no_grad():
                hidden, rope, ctx = self.prepare_block0_inputs(x, text, coords, modality, time_features, valid)
                local_spec = self.build_local_attn_spec(coords, modality, valid)
                for layer_idx in range(self.config.num_layers):
                    hidden = self._run_one_streamed_layer_eager(
                        layer_idx, hidden, rope, ctx, exec_dev, local_spec
                    )
                hidden = hidden[ctx.inv_perm]
                if offload_dev is not None:
                    modality_dev = modality.to(offload_dev)
                    try:
                        self.post_adapter.to(offload_dev)
                        return self.post_adapter(hidden, modality_dev)
                    finally:
                        self.post_adapter.to(torch.device("cpu"))
                return self.post_adapter(hidden, modality)

        # Mode (c) & Mode (d): Existing layer core offload or full resident forward
        hidden, rope, ctx = self.prepare_block0_inputs(x, text, coords, modality, time_features, valid)
        local_spec = self.build_local_attn_spec(coords, modality, valid)
        if offload_dev is not None:
            modality_dev = modality.to(offload_dev)
            if offload_dev.type == "cuda" and not torch.is_grad_enabled():
                stager = getattr(self, "_core_stager", None)
                if stager is None or stager.device != offload_dev:
                    if stager is not None:
                        stager.close()
                    stager = _ZeroD2HCoreStager(offload_dev)
                    self._core_stager = stager
                num_l = len(self.block.layers)
                for l_idx, layer in enumerate(self.block.layers):
                    nxt = (l_idx + 1, self.block.layers[l_idx + 1]) if (l_idx + 1 < num_l) else None
                    with stager.mount_module(layer, layer_idx=l_idx, next_layer=nxt):
                        hidden = layer(
                            hidden,
                            rope,
                            ctx,
                            local_attn_spec=local_spec,
                            inplace_state=True,
                        )
                hidden = hidden[ctx.inv_perm]
                with stager.mount_module(self.post_adapter):
                    return self.post_adapter(hidden, modality_dev)
            for layer in self.block.layers:
                try:
                    with torch.inference_mode(False), torch.no_grad():
                        layer.to(offload_dev)
                    hidden = layer(
                        hidden,
                        rope,
                        ctx,
                        local_attn_spec=local_spec,
                        inplace_state=(not torch.is_grad_enabled()),
                    )
                finally:
                    with torch.inference_mode(False), torch.no_grad():
                        layer.to(torch.device("cpu"))
            hidden = hidden[ctx.inv_perm]
            try:
                with torch.inference_mode(False), torch.no_grad():
                    self.post_adapter.to(offload_dev)
                return self.post_adapter(hidden, modality_dev)
            finally:
                with torch.inference_mode(False), torch.no_grad():
                    self.post_adapter.to(torch.device("cpu"))
        for layer in self.block.layers:
            hidden = layer(
                hidden,
                rope,
                ctx,
                local_attn_spec=local_spec,
                inplace_state=(not torch.is_grad_enabled()),
            )
        hidden = hidden[ctx.inv_perm]
        return self.post_adapter(hidden, modality)
