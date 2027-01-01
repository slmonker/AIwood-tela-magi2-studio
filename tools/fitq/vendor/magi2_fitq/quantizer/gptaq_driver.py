# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Block-Wise Sequential GPTAQ + Causal Expert-Streamed LDLQ driver for MAGI-2 & MAGI-2-preview."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import logging
import queue
import threading
import time
from typing import Callable, Optional, Sequence

import torch

from ..fitq_interop import FitqInterop, get_fitq_interop
from ..kernels.fitq2_moe_bank import (
    FITQMHLMoEBank,
    Fitq2HeadWeights,
    _decode_bank_s8_centered,
    _quantize_act_head,
    execute_fitq2_head,
)
from ..kernels.triton_grouped_int8 import grouped_int8_gemm, grouped_int8_gemm_swiglu7, route_head_tokens
from ..loader.nvme_streamer import _available_host_ram_bytes
from ..model.dit import Magi2TransformerLayer
from ..model.mhc import FlagshipHyperConnection, GroupedLinear, preview_mhc_post, swiglu7, swiglu7_pair
from .calib_flow import Block0CalibrationSample
from .head_ldlq import (
    quantize_head_projection_bank,
    resolve_encoder_device,
    resolve_encoder_devices,
    shrink_single_expert_hessian,
    shrink_sparse_expert_hessians,
)


_TRITON_WARMED_SHAPES: set[tuple[int, int, int, int, str, bool]] = set()
_TRITON_WARMUP_LOCK = threading.Lock()
_TF32_SCOPE_LOCK = threading.Lock()


@torch.no_grad()
def _warmup_triton_grouped_int8_once(
    gpu_dev: torch.device,
    n_out: int,
    k_in: int,
    *,
    num_experts: int = 1,
    out_dtype: torch.dtype = torch.float32,
    warm_fused_swiglu7: bool = False,
) -> None:
    """Compile Triton `grouped_int8_gemm` (and optionally fused `grouped_int8_gemm_swiglu7`) sequentially on `gpu_dev`."""
    import math as _math

    dev_idx = 0 if gpu_dev.index is None else int(gpu_dev.index)
    log2_e = 9 if num_experts <= 512 else max(1, _math.ceil(_math.log2(num_experts + 1)))
    warm_fused = bool(warm_fused_swiglu7 and (int(n_out) % 2) == 0)
    key = (dev_idx, int(n_out), int(k_in), int(log2_e), str(out_dtype), warm_fused)
    if key in _TRITON_WARMED_SHAPES:
        return
    with _TRITON_WARMUP_LOCK:
        if key in _TRITON_WARMED_SHAPES:
            return
        with torch.cuda.device(gpu_dev):
            # Compile BOTH the large `LOG2_EXPERTS` specialization (when num_experts > 512) AND the
            # standard `LOG2_EXPERTS=9` (`<= 512`) specialization used by single-expert / sliced replays!
            dummy_e_list = [1, int(num_experts)] if int(num_experts) > 512 else [1]
            for dummy_e in dummy_e_list:
                dummy_n = 32 if dummy_e > 1 else int(n_out)
                dummy_k = 16 if dummy_e > 1 else int(k_in)
                a_i8 = torch.zeros((16, dummy_k), dtype=torch.int8, device=gpu_dev)
                x_sc = torch.ones((16,), dtype=torch.float32, device=gpu_dev)
                w_s8 = torch.zeros((dummy_e, dummy_n, dummy_k), dtype=torch.int8, device=gpu_dev)
                w_sc = torch.ones((dummy_e, dummy_n), dtype=torch.float32, device=gpu_dev)
                gather = torch.arange(16, dtype=torch.int32, device=gpu_dev)
                # Pre-warm BOTH int64 and int32 expert_offsets specializations (replay uses int32, inference uses int64).
                for off_dtype in (torch.int64, torch.int32):
                    off = torch.zeros((dummy_e + 1,), dtype=off_dtype, device=gpu_dev)
                    off[1:] = 16
                    _ = grouped_int8_gemm(a_i8, x_sc, w_s8, w_sc, None, off, out_dtype=torch.float32)
                    _ = grouped_int8_gemm(a_i8, x_sc, w_s8, w_sc, gather, off, out_dtype=torch.float32)
                    if out_dtype != torch.float32:
                        _ = grouped_int8_gemm(a_i8, x_sc, w_s8, w_sc, None, off, out_dtype=out_dtype)
                        _ = grouped_int8_gemm(a_i8, x_sc, w_s8, w_sc, gather, off, out_dtype=out_dtype)
                    if warm_fused:
                        _ = grouped_int8_gemm_swiglu7(a_i8, x_sc, w_s8, w_sc, gather, off, out_dtype=out_dtype)
                        _ = grouped_int8_gemm_swiglu7(a_i8, x_sc, w_s8, w_sc, None, off, out_dtype=out_dtype)
                    del off
                del a_i8, x_sc, w_s8, w_sc, gather
        _TRITON_WARMED_SHAPES.add(key)


@torch.no_grad()
def _prewarm_fitq_cuda_runtime(
    cuda_workers: Sequence[torch.device],
    interop: FitqInterop,
    *,
    beam: int = 32,
) -> None:
    """Sequentially initialize CUDA contexts, cuSOLVER/linalg lazy wrappers, and comfyui-fitq runtimes on every GPU."""
    cuda_rt = getattr(interop, "cuda_rt", None)
    for wd in cuda_workers:
        with torch.cuda.device(wd):
            _ = torch.empty(1, device=wd)
            # Pre-warm PyTorch 2.6+ lazy-loaded cuSOLVER/cuBLAS linalg wrappers sequentially
            # so concurrent multi-GPU worker threads never race on `lazy wrapper should be called at most once`.
            for _dt in (torch.float32, torch.float64):
                _eye = torch.eye(16, dtype=_dt, device=wd).unsqueeze(0)
                _chol, _ = torch.linalg.cholesky_ex(_eye, check_errors=False)
                _ = torch.linalg.solve_triangular(_chol, _eye, upper=False)
                _ = torch.linalg.solve_triangular(_chol.transpose(-1, -2), _eye, upper=True)
                del _eye, _chol
            _a = torch.zeros((1, 16, 16), dtype=torch.float32, device=wd)
            _ = torch.bmm(_a, _a)
            del _a
            torch.cuda.synchronize(wd)
            if cuda_rt is None:
                raise RuntimeError(
                    f"FITQ 2.0 CUDA runtime prewarm failed on {wd}: interop.cuda_rt is missing"
                )
            for fn_name in (
                "is_v2_encoder_runtime_available",
                "is_v2_inference_runtime_available",
            ):
                fn = getattr(cuda_rt, fn_name, None)
                if not callable(fn):
                    raise RuntimeError(
                        f"FITQ 2.0 CUDA runtime prewarm failed on {wd}: required probe `{fn_name}` is missing or not callable"
                    )
                try:
                    ok = fn(wd)
                except Exception as exc:
                    logging.error(
                        "FITQ 2.0 CUDA runtime prewarm failed on %s during %s: %s",
                        wd,
                        fn_name,
                        exc,
                    )
                    raise RuntimeError(
                        f"FITQ 2.0 CUDA runtime initialization failed on {wd} during {fn_name}: {exc}"
                    ) from exc
                if not bool(ok):
                    raise RuntimeError(
                        f"FITQ 2.0 CUDA runtime probe {fn_name}({wd}) returned False (SM80+ NVRTC runtime unavailable)"
                    )
            legacy_fn = getattr(cuda_rt, "is_inference_runtime_available", None)
            if callable(legacy_fn):
                try:
                    legacy_fn(wd)
                except Exception as exc:
                    logging.warning(
                        "Optional legacy FITQ runtime probe `is_inference_runtime_available` raised on %s: %s",
                        wd,
                        exc,
                    )
            if int(beam) > 128 and hasattr(interop, "encoder") and hasattr(interop.encoder, "encode_tiles"):
                try:
                    spec = interop.spec._spec("fq2")
                    dummy = torch.zeros((1, 256), dtype=torch.float32, device=wd)
                    _ = interop.encoder.encode_tiles(spec, dummy, float(spec.default_unit), int(beam), starts=1)
                    del dummy
                except Exception as exc:
                    logging.error("FITQ 2.0 beam=%d encoder prewarm failed on %s: %s", int(beam), wd, exc)
                    raise RuntimeError(
                        f"FITQ 2.0 beam={int(beam)} encoder prewarm failed on {wd}: {exc}"
                    ) from exc


@dataclass
class HeadRoutingStats:
    """Single-head routed expert `H`/`C` statistics for `w13` and optionally `w2` (post-SwiGLU7)."""

    h_w13: torch.Tensor                  # [E, D, D] float64
    c_w13: torch.Tensor                  # [E, D, D] float64
    h_head: torch.Tensor                 # [D, D] float64 (summed over `head_tokens` rows)
    counts: torch.Tensor                 # [E] int64
    head_tokens: int = 0                 # Exact number of tokens S accumulated into `h_head`
    h_w2: Optional[torch.Tensor] = None  # [E, I, I] float64
    c_w2: Optional[torch.Tensor] = None  # [E, I, I] float64
    h_head_w2: Optional[torch.Tensor] = None  # [I, I] float64 (summed over `counts.sum()` routed rows)


@dataclass
class CoreLinearStats:
    """Per-linear `H` and `C` GPTAQ statistics for 2D single-modality core linears inside a layer."""

    h_sum: torch.Tensor  # [K, K] float64
    c_sum: torch.Tensor  # [K, K] float64
    n_tokens: int = 0

    def normalized(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.n_tokens <= 0:
            k = self.h_sum.shape[0]
            return torch.eye(k, dtype=torch.float64), torch.zeros((k, k), dtype=torch.float64)
        inv = 1.0 / float(self.n_tokens)
        return self.h_sum * inv, self.c_sum * inv


def _infer_layer_dtype(layer: Magi2TransformerLayer) -> torch.dtype:
    comp_dt = getattr(layer, "_compute_dtype", None)
    if isinstance(comp_dt, torch.dtype) and comp_dt.is_floating_point:
        return comp_dt
    qkv = layer.attention.linear_qkv
    if hasattr(qkv, "weight") and qkv.weight is not None and qkv.weight.is_floating_point():
        return qkv.weight.dtype
    for p in layer.parameters():
        if p.is_floating_point() and p.dtype in (torch.bfloat16, torch.float16):
            return p.dtype
    return torch.float32


def _move_layer_core_to_device(layer: Magi2TransformerLayer, device: torch.device) -> None:
    """Move all non-expert layer submodules to `device` while keeping dense BF16 experts on CPU."""
    moe_mod = layer.mlp.moe_mlp if layer.is_moe else None
    saved_w13 = None
    saved_w2 = None
    if moe_mod is not None:
        saved_w13 = moe_mod._parameters.get("W_gate_up")
        saved_w2 = moe_mod._parameters.get("W_down")
        moe_mod._parameters["W_gate_up"] = None
        moe_mod._parameters["W_down"] = None
    try:
        layer.to(device)
    finally:
        if moe_mod is not None:
            moe_mod._parameters["W_gate_up"] = saved_w13
            moe_mod._parameters["W_down"] = saved_w2


@torch.no_grad()
def execute_dense_head_streamed(
    x_h: torch.Tensor,
    rw_h: torch.Tensor,
    eb_h: torch.Tensor,
    w13_h: torch.Tensor,
    w2_h: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
    score_func: str = "sigmoid",
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    max_activation_bytes: int = 128 << 20,
) -> torch.Tensor:
    """Exact BF16/FP32 forward for ONE routing head with bounded activation scratch and 1 pass per expert."""
    s_len, d = x_h.shape
    if s_len == 0:
        return torch.zeros_like(x_h)
    d_expert = int(w13_h.shape[1]) // 2
    # Bound simultaneous gathered routed input + output + SwiGLU7 FP32 intermediates inside each expert.
    bytes_per_routed_row = (8 * d_expert * 4) + (d * 12)
    row_chunk = max(256, int(max_activation_bytes) // max(1, bytes_per_routed_row))

    # Route ALL `s_len` tokens ONCE (routing metadata is only ~4*S*top_k bytes < 5 MB!),
    # so each of the E experts is visited ONCE instead of `ceil(S / token_chunk)` times!
    gather_ids, probs_sorted, offsets = route_head_tokens(
        x_h,
        rw_h,
        eb_h,
        top_k=top_k,
        route_scale=route_scale,
        score_func=score_func,
        route_norm=route_norm,
        norm_eps=norm_eps,
    )
    if int(offsets[-1].item()) == 0:
        del gather_ids, probs_sorted, offsets
        return torch.zeros_like(x_h)

    acc = torch.zeros((s_len, d), device=x_h.device, dtype=torch.float32)
    counts = offsets.diff().tolist()
    off_list = offsets.tolist()
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        st, en = off_list[e], off_list[e + 1]
        w13_e = w13_h[e] if (w13_h.device == x_h.device and w13_h.dtype == x_h.dtype) else w13_h[e].to(device=x_h.device, dtype=x_h.dtype)
        w2_e = w2_h[e] if (w2_h.device == x_h.device and w2_h.dtype == x_h.dtype) else w2_h[e].to(device=x_h.device, dtype=x_h.dtype)
        for r0 in range(st, en, row_chunk):
            r1 = min(r0 + row_chunk, en)
            idx = gather_ids[r0:r1].long()
            rows = x_h.index_select(0, idx)
            g_part, u_part = torch.matmul(rows, w13_e.t()).chunk(2, dim=-1)
            act = swiglu7_pair(
                g_part, u_part, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias
            ).to(rows.dtype)
            y_rows = torch.matmul(act, w2_e.t()).float()
            acc.index_add_(0, idx, y_rows * probs_sorted[r0:r1, None])
            del idx, rows, g_part, u_part, act, y_rows
        del w13_e, w2_e
    out = acc.to(x_h.dtype)
    del acc, gather_ids, probs_sorted, offsets
    return out


@torch.no_grad()
def capture_layer_inputs(
    layer: Magi2TransformerLayer,
    samples: list[Block0CalibrationSample],
    target_names: set[str],
    *,
    device: torch.device | str = "cpu",
    head_loader_fn: Optional[Callable[[int], tuple[torch.Tensor, torch.Tensor]]] = None,
    head_devices: Optional[list[torch.device]] = None,
    on_head_loaded: Optional[
        Callable[[int, torch.device, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]], None]
    ] = None,
) -> tuple[dict[str, list[torch.Tensor]], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Run `layer` on `samples` (streaming MoE heads one at a time if `head_loader_fn` is set).

    Returns `(captured_by_mod, y_out_list, moe_in_list, merge_in_list)` — all CPU tensors.
    """
    dev = torch.device(device)
    _move_layer_core_to_device(layer, dev)
    comp_dtype = _infer_layer_dtype(layer)

    targets: dict[str, GroupedLinear] = {}
    for name, mod in layer.named_modules():
        if name in target_names and isinstance(mod, GroupedLinear) and mod.num_modality == 1:
            targets[name] = mod

    captured: dict[str, list[torch.Tensor]] = {name: [] for name in targets}
    y_out_list: list[torch.Tensor] = []
    moe_in_list: list[torch.Tensor] = []
    merge_in_list: list[torch.Tensor] = []

    if not layer.is_moe or head_loader_fn is None:
        for s_item in samples:
            cur_chunks: dict[str, list[torch.Tensor]] = {}
            hooks = []
            for name, mod in targets.items():
                def _mk(key: str):
                    def _hk(_m, inputs):
                        cur_chunks.setdefault(key, []).append(inputs[0].detach().cpu())
                    return _hk
                hooks.append(mod.register_forward_pre_hook(_mk(name)))
            if layer.is_moe:
                def _hk_moe(_m, inputs):
                    cur_chunks.setdefault("__moe_in__", []).append(inputs[0].detach().cpu())
                def _hk_merge(_m, inputs):
                    cur_chunks.setdefault("__merge_in__", []).append(inputs[0].detach().cpu())
                hooks.append(layer.mlp.moe_mlp.register_forward_pre_hook(_hk_moe))
                hooks.append(layer.mlp.merge_linear.register_forward_pre_hook(_hk_merge))
            try:
                x_in = s_item.hidden.to(device=dev, dtype=comp_dtype)
                y = layer(
                    x_in,
                    s_item.rope.to(dev),
                    s_item.make_ctx(dev),
                    local_attn_spec=s_item.local_attn_spec,
                )
                y_out_list.append(y.detach().cpu())
                del x_in, y
            finally:
                for hk in hooks:
                    hk.remove()
            for name in targets:
                chunks = cur_chunks.get(name)
                if chunks:
                    captured[name].append(chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0))
            if "__moe_in__" in cur_chunks:
                ch = cur_chunks["__moe_in__"]
                moe_in_list.append(ch[0] if len(ch) == 1 else torch.cat(ch, dim=0))
            if "__merge_in__" in cur_chunks:
                ch = cur_chunks["__merge_in__"]
                merge_in_list.append(ch[0] if len(ch) == 1 else torch.cat(ch, dim=0))
        return captured, y_out_list, moe_in_list, merge_in_list

    # Streaming head-by-head reference MoE execution: only 1 head in RAM at a time!
    moe_layer = layer.mlp
    moe = moe_layer.moe_mlp
    h_cnt = moe.num_heads
    e_cnt = moe.num_experts
    d_head = moe.d_head
    rw = moe.router.weight.to(dev).view(h_cnt, e_cnt, d_head)
    eb = moe.router.expert_bias.to(dev).view(h_cnt, e_cnt)

    cached_state = []
    for s_item in samples:
        cur_chunks: dict[str, list[torch.Tensor]] = {}
        hooks = []
        for name, mod in targets.items():
            if name == "mlp.merge_linear":
                continue
            def _mk2(key: str):
                def _hk(_m, inputs):
                    cur_chunks.setdefault(key, []).append(inputs[0].detach().cpu())
                return _hk
            hooks.append(mod.register_forward_pre_hook(_mk2(name)))
        try:
            x = s_item.hidden.to(device=dev, dtype=comp_dtype)
            rope = s_item.rope.to(dev)
            ctx = s_item.make_ctx(dev)
            s_after_attn, h_post_m, h_res_m, mlp_in = layer.forward_attention_residual(
                x, rope, ctx, local_attn_spec=s_item.local_attn_spec
            )

            s_after_attn_cpu = s_after_attn.detach().cpu()
            h_post_m_cpu = None if h_post_m is None else h_post_m.detach().cpu()
            h_res_m_cpu = None if h_res_m is None else h_res_m.detach().cpu()
            del x, rope, s_after_attn, h_post_m, h_res_m

            x_norm = moe_layer.pre_norm(mlp_in, ctx.sizes)
            del mlp_in
            moe_in_cpu = moe_layer.split_linear(x_norm).detach().cpu()
            shared_act = swiglu7(
                moe_layer.shared_gate_up_proj(x_norm),
                layout=moe_layer.swiglu_layout,
                alpha=moe_layer.swiglu_alpha,
                limit=moe_layer.swiglu_limit,
                bias=moe_layer.swiglu_bias,
                out_dtype=comp_dtype,
            )
            shared_out = moe_layer.shared_down_proj(shared_act)
            del shared_act
            spec_act = swiglu7(
                moe_layer.modality_gate_up_proj(x_norm, ctx.sizes),
                layout=moe_layer.swiglu_layout,
                alpha=moe_layer.swiglu_alpha,
                limit=moe_layer.swiglu_limit,
                bias=moe_layer.swiglu_bias,
                out_dtype=comp_dtype,
            )
            spec_out = moe_layer.modality_down_proj(spec_act, ctx.sizes)
            del spec_act, x_norm
            shared_plus_spec = (shared_out + spec_out).detach().cpu()
            ctx_sizes_list = list(ctx.sizes)
            del shared_out, spec_out, ctx
        finally:
            for hk in hooks:
                hk.remove()

        for name in targets:
            chunks = cur_chunks.get(name)
            if chunks:
                captured[name].append(chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0))
        moe_in_list.append(moe_in_cpu)
        cached_state.append((
            s_after_attn_cpu,
            h_post_m_cpu,
            h_res_m_cpu,
            shared_plus_spec,
            ctx_sizes_list,
        ))

    routed_accum = [
        torch.empty((mi.shape[0], h_cnt, d_head), dtype=mi.dtype)
        for mi in moe_in_list
    ]
    rw_cpu = rw.detach().cpu()
    eb_cpu = eb.detach().cpu()
    del rw, eb

    worker_devs: list[torch.device] = [dev]
    if head_devices:
        cuda_hdevs = [torch.device(d) for d in head_devices if torch.device(d).type == "cuda"]
        if len(cuda_hdevs) > 1:
            worker_devs = cuda_hdevs[:h_cnt]

    head_io_lock = threading.Lock()

    def _run_one_head(h_idx: int, gpu_dev: torch.device) -> None:
        with head_io_lock:
            w13_h, w2_h = head_loader_fn(h_idx)
        rw_h = rw_cpu[h_idx].to(device=gpu_dev)
        eb_h = eb_cpu[h_idx].to(device=gpu_dev)

        # Stage entire head (w13_h + w2_h) on gpu_dev ONCE across all calibration samples & chunks
        # whenever VRAM allows (eliminates ~30x redundant PCIe transfers per head!).
        w13_exec: torch.Tensor = w13_h
        w2_exec: torch.Tensor = w2_h
        staged_on_gpu = False
        if gpu_dev.type == "cuda":
            need_bytes = int(w13_h.nbytes + w2_h.nbytes)
            free_bytes, _ = torch.cuda.mem_get_info(gpu_dev)
            if need_bytes + (2 << 30) < free_bytes:
                try:
                    w13_exec = w13_h.to(device=gpu_dev, dtype=comp_dtype)
                    w2_exec = w2_h.to(device=gpu_dev, dtype=comp_dtype)
                    staged_on_gpu = True
                except torch.cuda.OutOfMemoryError:
                    w13_exec = w13_h
                    w2_exec = w2_h
                    torch.cuda.empty_cache()

        for s_idx, mi_cpu in enumerate(moe_in_list):
            xh = mi_cpu.view(-1, h_cnt, d_head)[:, h_idx].to(device=gpu_dev)
            routed_accum[s_idx][:, h_idx] = execute_dense_head_streamed(
                xh,
                rw_h,
                eb_h,
                w13_exec,
                w2_exec,
                top_k=moe.top_k,
                route_scale=moe.route_scale,
                score_func=moe.score_func,
                route_norm=moe.route_norm,
                norm_eps=moe.norm_eps,
                swiglu_alpha=moe.swiglu_alpha,
                swiglu_limit=moe.swiglu_limit,
                swiglu_bias=moe.swiglu_bias,
            ).detach().cpu()
            del xh

        if staged_on_gpu:
            del w13_exec, w2_exec
        if on_head_loaded is not None:
            on_head_loaded(h_idx, gpu_dev, rw_h, eb_h, w13_h, w2_h, moe_in_list)
        del w13_h, w2_h, rw_h, eb_h
        if gpu_dev.type == "cuda" and gpu_dev != dev:
            torch.cuda.empty_cache()

    if len(worker_devs) > 1 and h_cnt > 1:
        q_heads: queue.Queue[int] = queue.Queue()
        for h_i in range(h_cnt):
            q_heads.put(h_i)
        abort_ev = threading.Event()
        worker_errs: list[BaseException] = []
        err_lock = threading.Lock()

        def _worker(gdev: torch.device) -> None:
            try:
                with torch.cuda.device(gdev):
                    while not abort_ev.is_set():
                        try:
                            hi = q_heads.get_nowait()
                        except queue.Empty:
                            return
                        _run_one_head(hi, gdev)
            except BaseException as exc:
                abort_ev.set()
                with err_lock:
                    worker_errs.append(exc)

        threads = [
            threading.Thread(target=_worker, args=(gd,), name=f"magi2-capture-gpu{gd.index}", daemon=True)
            for gd in worker_devs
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
        if worker_errs:
            raise worker_errs[0]
    else:
        for h_i in range(h_cnt):
            _run_one_head(h_i, dev)

    post_fn = FlagshipHyperConnection.post if layer.mhc_style == "flagship" else preview_mhc_post
    for s_idx, (s_after_attn_c, h_post_m_c, h_res_m_c, shared_spec_c, ctx_sizes) in enumerate(cached_state):
        merge_in_cpu = routed_accum[s_idx].reshape(-1, h_cnt * d_head)
        merge_in_list.append(merge_in_cpu)
        if "mlp.merge_linear" in targets:
            captured["mlp.merge_linear"].append(merge_in_cpu)
        routed_out = moe_layer.merge_linear(merge_in_cpu.to(device=dev, dtype=comp_dtype))
        mlp_out = routed_out + shared_spec_c.to(device=dev, dtype=comp_dtype)
        if not layer.mhc_enabled:
            if layer.mlp_post_norm is not None:
                mlp_out = layer.mlp_post_norm(mlp_out, ctx_sizes)
            y_out = s_after_attn_c.to(device=dev, dtype=comp_dtype) + mlp_out
        else:
            y_s = post_fn(
                s_after_attn_c.to(device=dev, dtype=comp_dtype),
                mlp_out,
                h_post_m_c.to(device=dev, dtype=comp_dtype),
                h_res_m_c.to(device=dev, dtype=comp_dtype),
            )
            y_out = y_s.reshape(y_s.shape[0], -1)
            del y_s
        y_out_list.append(y_out.detach().cpu())
        del routed_out, mlp_out, y_out

    return captured, y_out_list, moe_in_list, merge_in_list


def _syrk_f64_cpu(x: torch.Tensor, *, device: Optional[torch.device] = None) -> torch.Tensor:
    """Compute `X^T X` returning CPU FP64; uses IEEE FP32 (TF32 disabled) on low-FP64 CUDA GPUs for 50x speedup."""
    dev = x.device if device is None else device
    if dev.type == "cuda":
        xg = x if x.device == dev else x.to(device=dev)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            xf = xg.float()
            out = (xf.t() @ xf).to(dtype=torch.float64).cpu()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return out
    xd = x.to(device=dev, dtype=torch.float64)
    return (xd.t() @ xd).cpu()


def compute_linear_hessian_only(
    q_inputs: list[torch.Tensor],
    *,
    row_chunk: int = 4096,
    device: Optional[torch.device | str] = None,
    devices: Optional[Sequence[torch.device | str]] = None,
) -> torch.Tensor:
    """Compute normalized `H = (1/N) X_q^T X_q` (FP64) for pure Block LDLQ (`gptaq_alpha == 0`).

    Accumulates `H` directly on GPU (and shards samples across multiple GPUs when `devices` is
    provided) with 1 final D2H copy per GPU instead of per-chunk D2H transfers.
    """
    if not q_inputs:
        raise ValueError("Empty input list for compute_linear_hessian_only")
    dev = torch.device(device) if device is not None else q_inputs[0].device
    k = int(q_inputs[0].shape[-1])
    step = max(1, int(row_chunk))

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

    if len(cuda_devs) > 1 and len(q_inputs) > 1:
        need_bytes = k * k * 8 + k * k * 4 + step * k * 4
        usable: list[torch.device] = []
        for cd in cuda_devs:
            try:
                free_b, _ = torch.cuda.mem_get_info(cd)
                if (need_bytes + (2 << 30)) < free_b:
                    usable.append(cd)
            except Exception:
                pass
        if len(usable) > 1:
            n_w = min(len(usable), len(q_inputs))
            active = usable[:n_w]
            shards: list[list[torch.Tensor]] = [[] for _ in range(n_w)]
            for idx_s, xq in enumerate(q_inputs):
                shards[idx_s % n_w].append(xq)
            part_h: list[Optional[torch.Tensor]] = [None] * n_w
            part_n = [0] * n_w
            errs: list[BaseException] = []
            err_l = threading.Lock()

            def _syrk_worker(w_idx: int, gdev: torch.device) -> None:
                try:
                    with torch.cuda.device(gdev):
                        hg = torch.zeros((k, k), dtype=torch.float64, device=gdev)
                        nt = 0
                        for xq in shards[w_idx]:
                            rows = int(xq.shape[0])
                            if rows == 0:
                                continue
                            for r0 in range(0, rows, step):
                                r1 = min(r0 + step, rows)
                                xf = xq[r0:r1].to(device=gdev, dtype=torch.float32)
                                hg.add_((xf.t() @ xf).to(dtype=torch.float64))
                                del xf
                            nt += rows
                        part_h[w_idx] = hg.cpu()
                        part_n[w_idx] = nt
                        del hg
                except BaseException as exc:
                    with err_l:
                        errs.append(exc)

            with _TF32_SCOPE_LOCK:
                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                started_threads: list[threading.Thread] = []
                try:
                    threads = [
                        threading.Thread(
                            target=_syrk_worker, args=(wi, gd), name=f"magi2-syrk-gpu{gd.index}", daemon=True
                        )
                        for wi, gd in enumerate(active)
                    ]
                    try:
                        for t in threads:
                            t.start()
                            started_threads.append(t)
                        for t in started_threads:
                            t.join()
                    finally:
                        for t in started_threads:
                            t.join()
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            if not errs:
                total_tok = sum(part_n)
                if total_tok <= 0:
                    return torch.eye(k, dtype=torch.float64)
                h_acc = torch.zeros((k, k), dtype=torch.float64)
                for ph in part_h:
                    if ph is not None:
                        h_acc.add_(ph)
                return h_acc * (1.0 / float(total_tok))
            non_oom_errs = [e for e in errs if not isinstance(e, torch.cuda.OutOfMemoryError)]
            if non_oom_errs:
                fatal_err = non_oom_errs[0]
                errs.clear()
                part_h.clear()
                logging.error(
                    "Multi-GPU Hessian SYRK worker failed with non-OOM error (%s: %s); re-raising",
                    type(fatal_err).__name__,
                    fatal_err,
                )
                raise fatal_err
            oom_cnt = len(errs)
            oom_msg = str(errs[0])
            # Release worker exception tracebacks and partial tensors BEFORE gc.collect() + empty_cache()!
            errs.clear()
            part_h.clear()
            gc.collect()
            for cd in active:
                try:
                    with torch.cuda.device(cd):
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            logging.warning(
                "Multi-GPU Hessian SYRK encountered recoverable CUDA OOM across %d device(s) (%s); "
                "falling back to single-device accumulation",
                oom_cnt,
                oom_msg,
            )

    def _accumulate_single_gpu_hessian() -> Optional[torch.Tensor]:
        with _TF32_SCOPE_LOCK:
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                h_gpu = torch.zeros((k, k), dtype=torch.float64, device=dev)
                n_tok_l = 0
                for xq in q_inputs:
                    rows = int(xq.shape[0])
                    if rows == 0:
                        continue
                    for r0 in range(0, rows, step):
                        r1 = min(r0 + step, rows)
                        xf = xq[r0:r1].to(device=dev, dtype=torch.float32)
                        h_gpu.add_((xf.t() @ xf).to(dtype=torch.float64))
                        del xf
                    n_tok_l += rows
                if n_tok_l <= 0:
                    del h_gpu
                    return torch.eye(k, dtype=torch.float64)
                h_out = (h_gpu * (1.0 / float(n_tok_l))).cpu()
                del h_gpu
                return h_out
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    use_gpu_acc = False
    if dev.type == "cuda":
        need_bytes = k * k * 8 + k * k * 4 + step * k * 4
        free_bytes, _ = torch.cuda.mem_get_info(dev)
        use_gpu_acc = (need_bytes + (2 << 30)) < free_bytes

    gpu_oom_occurred = False
    if use_gpu_acc:
        oom_single_msg: Optional[str] = None
        try:
            res_single = _accumulate_single_gpu_hessian()
            if res_single is not None:
                return res_single
        except torch.cuda.OutOfMemoryError as oom_exc:
            oom_single_msg = str(oom_exc)
            gpu_oom_occurred = True
        if gpu_oom_occurred:
            # Outside `except` scope so `_accumulate_single_gpu_hessian` frame & GPU tensors are freed first!
            gc.collect()
            try:
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()
            except Exception:
                pass
            logging.warning(
                "Single-GPU Hessian SYRK encountered recoverable CUDA OOM on %s (%s); falling back strictly to CPU FP64",
                dev,
                oom_single_msg,
            )

    fallback_dev = torch.device("cpu") if (gpu_oom_occurred or dev.type == "cuda") else dev
    h_sum = torch.zeros((k, k), dtype=torch.float64)
    n_tok = 0
    for xq in q_inputs:
        rows = int(xq.shape[0])
        if rows == 0:
            continue
        for r0 in range(0, rows, step):
            r1 = min(r0 + step, rows)
            h_sum.add_(_syrk_f64_cpu(xq[r0:r1], device=fallback_dev))
        n_tok += rows
    if n_tok <= 0:
        return torch.eye(k, dtype=torch.float64)
    return h_sum * (1.0 / float(n_tok))


def compute_linear_stats_from_pairs(
    fp_inputs: list[torch.Tensor],
    q_inputs: list[torch.Tensor],
    *,
    row_chunk: int = 4096,
) -> CoreLinearStats:
    if not q_inputs:
        raise ValueError("Empty input list for CoreLinearStats")
    k = int(q_inputs[0].shape[-1])
    h_sum = torch.zeros((k, k), dtype=torch.float64)
    c_sum = torch.zeros((k, k), dtype=torch.float64)
    n_tok = 0
    step = max(1, int(row_chunk))
    for xf, xq in zip(fp_inputs, q_inputs):
        rows = int(xq.shape[0])
        if rows == 0:
            continue
        for r0 in range(0, rows, step):
            r1 = min(r0 + step, rows)
            xf_d = xf[r0:r1].double()
            xq_d = xq[r0:r1].double()
            h_sum.add_(xq_d.t() @ xq_d)
            c_sum.add_((xf_d - xq_d).t() @ xq_d)
            del xf_d, xq_d
        n_tok += rows
    return CoreLinearStats(h_sum=h_sum, c_sum=c_sum, n_tokens=n_tok)


@torch.no_grad()
def collect_core_linear_stats(
    layer: Magi2TransformerLayer,
    samples_fp: list[Block0CalibrationSample],
    samples_q: list[Block0CalibrationSample],
    target_names: set[str],
    *,
    device: torch.device | str = "cpu",
    head_loader_fn: Optional[Callable[[int], tuple[torch.Tensor, torch.Tensor]]] = None,
) -> tuple[dict[str, CoreLinearStats], list[torch.Tensor]]:
    """Collect exact `(H, C)` for selected 2D `GroupedLinear` submodules inside `layer`."""
    cap_fp, y_fp_list, _, _ = capture_layer_inputs(
        layer, samples_fp, target_names, device=device, head_loader_fn=head_loader_fn
    )
    cap_q, _, _, _ = capture_layer_inputs(
        layer, samples_q, target_names, device=device, head_loader_fn=head_loader_fn
    )
    stats: dict[str, CoreLinearStats] = {}
    for name in cap_fp:
        if cap_fp[name] and cap_q[name]:
            stats[name] = compute_linear_stats_from_pairs(cap_fp[name], cap_q[name])
    return stats, y_fp_list


@torch.no_grad()
def extract_moe_inputs_for_samples(
    layer: Magi2TransformerLayer,
    samples: list[Block0CalibrationSample],
    *,
    device: torch.device | str = "cpu",
) -> list[torch.Tensor]:
    """Compute `split_linear(pre_norm(mlp_in))` on CPU for every sample using `layer`'s current attention & split_linear."""
    dev = torch.device(device)
    _move_layer_core_to_device(layer, dev)
    comp_dtype = _infer_layer_dtype(layer)
    moe_layer = layer.mlp
    out: list[torch.Tensor] = []
    for s_sample in samples:
        x = s_sample.hidden.to(device=dev, dtype=comp_dtype)
        rope = s_sample.rope.to(dev)
        ctx = s_sample.make_ctx(dev)
        _, _, _, mlp_in = layer.forward_attention_residual(
            x, rope, ctx, local_attn_spec=s_sample.local_attn_spec
        )
        x_norm = moe_layer.pre_norm(mlp_in, ctx.sizes)
        out.append(moe_layer.split_linear(x_norm).detach().cpu())
    return out


def _normalize_head_hessian(h_head_sum: torch.Tensor, denom: float) -> torch.Tensor:
    k = h_head_sum.shape[0]
    h_norm = h_head_sum.to(torch.float64)
    if denom > 0.0:
        h_norm = h_norm / float(denom)
    if float(h_norm.diagonal().sum().item()) <= 0.0:
        return torch.eye(k, dtype=torch.float64)
    return h_norm


@torch.no_grad()
def _route_head_samples(
    head_idx: int,
    moe_in_fp_list: list[torch.Tensor],
    moe_in_q_list: list[torch.Tensor],
    rw_h: torch.Tensor,
    eb_h: torch.Tensor,
    *,
    num_heads: int,
    num_experts: int,
    d_head: int,
    top_k: int,
    route_scale: float,
    score_func: str,
    route_norm: bool,
    norm_eps: float,
    device: torch.device,
    row_chunk: int = 4096,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, int]:
    """Route all calibration samples for ONE head once; returns compact int32 `(gather_ids, offsets)` + `h_head` + `counts`."""
    rw_dev = rw_h.to(device)
    eb_dev = eb_h.to(device)
    h_head = torch.zeros((d_head, d_head), dtype=torch.float64)
    h_head_gpu = torch.zeros((d_head, d_head), dtype=torch.float64, device=device) if device.type == "cuda" else None
    counts = torch.zeros((num_experts,), dtype=torch.int64)
    head_tokens = 0
    routed_indices: list[tuple[torch.Tensor, torch.Tensor]] = []
    step = max(1, int(row_chunk))

    for mi_q in moe_in_q_list:
        xq_cpu = mi_q.view(-1, num_heads, d_head)[:, head_idx]
        rows = int(xq_cpu.shape[0])
        # Fast full-sample GPU routing (zero per-chunk Python expert bucket stitching & zero per-chunk D2H syncs).
        est_route_bytes = rows * (num_experts * 12 + top_k * 24 + d_head * 6)
        if device.type == "cuda" and rows > 0 and est_route_bytes <= (512 << 20):
            xq_dev = xq_cpu.to(device=device)
            g_dev, _, off_dev = route_head_tokens(
                xq_dev,
                rw_dev,
                eb_dev,
                top_k=top_k,
                route_scale=route_scale,
                score_func=score_func,
                route_norm=route_norm,
                norm_eps=norm_eps,
            )
            assert h_head_gpu is not None
            for r0 in range(0, rows, 16384):
                r1 = min(r0 + 16384, rows)
                xf = xq_dev[r0:r1].float()
                h_head_gpu.add_((xf.t() @ xf).to(dtype=torch.float64))
                del xf
            gather_all = g_dev.to(device="cpu", dtype=torch.int32)
            offsets_all = off_dev.to(device="cpu", dtype=torch.int32)
            del xq_dev, g_dev, off_dev
            head_tokens += rows
            counts.add_(offsets_all.diff())
            routed_indices.append((gather_all, offsets_all))
            continue

        exp_buckets: list[list[torch.Tensor]] = [[] for _ in range(num_experts)]
        for r0 in range(0, rows, step):
            r1 = min(r0 + step, rows)
            xq_c = xq_cpu[r0:r1].to(device=device)
            g_c, _, off_c = route_head_tokens(
                xq_c,
                rw_dev,
                eb_dev,
                top_k=top_k,
                route_scale=route_scale,
                score_func=score_func,
                route_norm=route_norm,
                norm_eps=norm_eps,
            )
            g_cpu = g_c.detach().cpu()
            off_list = off_c.detach().cpu().tolist()
            for e in range(num_experts):
                s_e, e_e = off_list[e], off_list[e + 1]
                if e_e > s_e:
                    exp_buckets[e].append(g_cpu[s_e:e_e] + int(r0))
            if h_head_gpu is not None:
                xf = xq_c.float()
                h_head_gpu.add_((xf.t() @ xf).to(dtype=torch.float64))
                del xf
            else:
                h_head.add_(_syrk_f64_cpu(xq_c, device=device))
            del xq_c, g_c, off_c

        offsets_list = [0]
        flat_parts: list[torch.Tensor] = []
        for e in range(num_experts):
            if exp_buckets[e]:
                merged_e = exp_buckets[e][0] if len(exp_buckets[e]) == 1 else torch.cat(exp_buckets[e], dim=0)
                flat_parts.append(merged_e)
                offsets_list.append(offsets_list[-1] + int(merged_e.numel()))
            else:
                offsets_list.append(offsets_list[-1])
        gather_all = (
            torch.cat(flat_parts, dim=0).to(torch.int32)
            if flat_parts
            else torch.empty((0,), dtype=torch.int32)
        )
        offsets_all = torch.tensor(offsets_list, dtype=torch.int32)
        head_tokens += rows
        counts.add_(offsets_all.diff())
        routed_indices.append((gather_all, offsets_all))
    if h_head_gpu is not None:
        h_head.add_(h_head_gpu.cpu())
        del h_head_gpu
    return routed_indices, h_head, counts, head_tokens


@torch.no_grad()
def _replay_student_w13_expert_rows(
    xq_rows: torch.Tensor,
    *,
    w13_s8_e: torch.Tensor,
    eff13_e: torch.Tensor,
    raw_eff13_e: torch.Tensor,
    rc13: float,
    sign13_dev: Optional[torch.Tensor],
    w13_rot_in: int,
    swiglu_alpha: float,
    swiglu_limit: float,
    swiglu_bias: float,
    replay_dtype: torch.dtype,
    interop: FitqInterop,
) -> torch.Tensor:
    """Execute the EXACT runtime FITQ2 W13 + SwiGLU7 path (including `replay_dtype` rounding) for one expert's row chunk."""
    dev = xq_rows.device
    xq_cast = xq_rows.to(dtype=replay_dtype)
    a13_i8, x13_scale, sum_a13 = _quantize_act_head(xq_cast, sign13_dev, w13_rot_in, interop)
    sub_off = torch.tensor([0, int(xq_cast.shape[0])], device=dev, dtype=torch.int32)
    gu_q = grouped_int8_gemm(
        a13_i8,
        x13_scale,
        w13_s8_e.unsqueeze(0),
        eff13_e.unsqueeze(0),
        None,
        sub_off,
        rem_centre=rc13,
        sum_a=sum_a13,
        w_raw_eff_scale=raw_eff13_e.unsqueeze(0),
        out_dtype=torch.float32,
    )
    del a13_i8, x13_scale, sum_a13, sub_off
    gq, uq = gu_q.chunk(2, dim=-1)
    act_q = swiglu7_pair(gq, uq, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias).to(replay_dtype)
    del gu_q, gq, uq
    return act_q


@torch.no_grad()
def replay_causal_w2_head_hessian_only(
    moe_in_q_list: list[torch.Tensor],
    routed_indices: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    head_idx: int,
    num_heads: int,
    d_head: int,
    d_expert: int,
    w13_s8: torch.Tensor,
    eff13: torch.Tensor,
    raw_eff13: torch.Tensor,
    rc13: float,
    sign13_dev: Optional[torch.Tensor],
    w13_rot_in: int,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    replay_dtype: torch.dtype = torch.bfloat16,
    max_activation_bytes: int = 128 << 20,
    device: torch.device | str = "cpu",
    interop: Optional[FitqInterop] = None,
) -> torch.Tensor:
    """Stream causal student W2 head Hessian `H_head_w2 [I, I]` with ZERO retained `[T, I]` activations."""
    interop = interop or get_fitq_interop()
    dev = torch.device(device)
    # Budget per row: gate_up FP32 (2*I*4) + SwiGLU7 FP32 (~6*I*4) + act_q FP64 (I*8)
    bytes_per_row = max(1, (8 * d_expert * 4) + (d_expert * 8))
    row_chunk = max(1, min(4096, int(max_activation_bytes) // bytes_per_row))

    h_head_w2 = torch.zeros((d_expert, d_expert), dtype=torch.float64)
    for mi_q, (gather_c, offsets_c) in zip(moe_in_q_list, routed_indices):
        if int(offsets_c[-1].item()) == 0:
            continue
        xq_h = mi_q.view(-1, num_heads, d_head)[:, head_idx]
        counts_l = offsets_c.diff().tolist()
        off_l = offsets_c.tolist()
        for e, cnt in enumerate(counts_l):
            if cnt == 0:
                continue
            st, en = off_l[e], off_l[e + 1]
            for r0 in range(st, en, row_chunk):
                r1 = min(r0 + row_chunk, en)
                idx = gather_c[r0:r1].long()
                xq_rows = xq_h.index_select(0, idx).to(device=dev)
                act_q = _replay_student_w13_expert_rows(
                    xq_rows,
                    w13_s8_e=w13_s8[e],
                    eff13_e=eff13[e],
                    raw_eff13_e=raw_eff13[e],
                    rc13=rc13,
                    sign13_dev=sign13_dev,
                    w13_rot_in=w13_rot_in,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_limit=swiglu_limit,
                    swiglu_bias=swiglu_bias,
                    replay_dtype=replay_dtype,
                    interop=interop,
                )
                h_head_w2.add_(_syrk_f64_cpu(act_q, device=dev))
                del xq_rows, act_q
    return h_head_w2


@torch.no_grad()
def _collect_head_w13_hessians_fast_ldlq(
    xq_head_dev: list[torch.Tensor],
    routed_indices: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    num_experts: int,
    d_head: int,
    device: torch.device,
) -> torch.Tensor:
    """Fast GPU-resident `H_w13` accumulation for pure LDLQ (`gptaq_alpha == 0`) with 1 CPU copy per head."""
    h_w13_sum = torch.zeros((num_experts, d_head, d_head), dtype=torch.float32, device=device)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for xq_g, (gather_c, offsets_c) in zip(xq_head_dev, routed_indices):
            total_routed = int(offsets_c[-1].item())
            if total_routed == 0:
                continue
            g_gpu = gather_c.to(device=device, dtype=torch.long)
            off_list = offsets_c.tolist()
            for e in range(num_experts):
                st_i, en_i = off_list[e], off_list[e + 1]
                if en_i <= st_i:
                    continue
                for r0 in range(st_i, en_i, 8192):
                    r1 = min(r0 + 8192, en_i)
                    xe = xq_g.index_select(0, g_gpu[r0:r1]).float()
                    h_w13_sum[e].add_(xe.t() @ xe)
            del g_gpu
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return h_w13_sum.cpu()


@torch.no_grad()
def _collect_head_w2_hessians_fast_ldlq(
    xq_head_dev: list[torch.Tensor],
    routed_indices: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    d_expert: int,
    w13_s8: torch.Tensor,
    eff13: torch.Tensor,
    raw_eff13: torch.Tensor,
    rc13: float,
    sign13_dev: Optional[torch.Tensor],
    w13_rot_in: int,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    replay_dtype: torch.dtype = torch.bfloat16,
    max_routed_rows_chunk: int = 16384,
    device: torch.device,
    interop: FitqInterop,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU-batched causal `H_w2` collector for pure LDLQ (`gptaq_alpha == 0`).

    Quantizes head activations ONCE per sample, executes batched `grouped_int8_gemm` + `swiglu7_pair`
    across contiguous expert slices (bounded by `max_routed_rows_chunk`), and accumulates both
    per-expert `h_w2_sum [E, I, I]` (FP32 on CPU/GPU) and `h_head_w2 [I, I]` (FP64 on CPU) in a
    single pass (20-40x faster than per-expert replay on Ada/Ampere GPUs).
    """
    e_cnt = int(w13_s8.shape[0])
    # Store per-expert sums on GPU if plenty of VRAM remains (> 6 GiB headroom), else CPU RAM.
    buf_bytes = e_cnt * d_expert * d_expert * 4
    store_on_gpu = False
    if device.type == "cuda":
        free_v, _ = torch.cuda.mem_get_info(device)
        store_on_gpu = (buf_bytes + (6 << 30)) <= free_v
    h_w2_sum = torch.zeros((e_cnt, d_expert, d_expert), dtype=torch.float32, device=device if store_on_gpu else "cpu")
    h_head_w2 = torch.zeros((d_expert, d_expert), dtype=torch.float64)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for xq_g, (gather_c, offsets_c) in zip(xq_head_dev, routed_indices):
            total_routed = int(offsets_c[-1].item())
            if total_routed == 0:
                continue
            xq_cast = xq_g.to(dtype=replay_dtype)
            a13_i8, x13_scale, sum_a13 = _quantize_act_head(xq_cast, sign13_dev, w13_rot_in, interop)
            off_list = offsets_c.tolist()

            e_cur = 0
            while e_cur < e_cnt:
                # Pack as many consecutive experts as fit within `max_routed_rows_chunk`
                e_end = e_cur
                r_start = off_list[e_cur]
                while e_end < e_cnt:
                    next_rows = off_list[e_end + 1] - r_start
                    if next_rows > max_routed_rows_chunk and e_end > e_cur:
                        break
                    e_end += 1
                    if next_rows >= max_routed_rows_chunk:
                        break
                r_end = off_list[e_end]
                if r_end <= r_start:
                    e_cur = e_end
                    continue

                if (r_end - r_start) > max_routed_rows_chunk and (e_end - e_cur) == 1:
                    # Single hot expert exceeds chunk: process in row sub-chunks
                    e_only = e_cur
                    for r0 in range(r_start, r_end, max_routed_rows_chunk):
                        r1 = min(r0 + max_routed_rows_chunk, r_end)
                        g_sub = gather_c[r0:r1].to(device=device, dtype=torch.int32)
                        sub_off = torch.tensor([0, r1 - r0], device=device, dtype=torch.int32)
                        gu = grouped_int8_gemm(
                            a13_i8, x13_scale,
                            w13_s8[e_only : e_only + 1], eff13[e_only : e_only + 1],
                            g_sub, sub_off,
                            rem_centre=rc13, sum_a=sum_a13,
                            w_raw_eff_scale=raw_eff13[e_only : e_only + 1],
                            out_dtype=torch.float32,
                        )
                        gp, up = gu.chunk(2, dim=-1)
                        aq = swiglu7_pair(gp, up, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias).to(replay_dtype).float()
                        hm = aq.t() @ aq
                        h_w2_sum[e_only].add_(hm if store_on_gpu else hm.cpu())
                        del g_sub, sub_off, gu, gp, up, aq, hm
                    e_cur = e_end
                    continue

                g_slice = gather_c[r_start:r_end].to(device=device, dtype=torch.int32)
                local_off = torch.tensor([off_list[k] - r_start for k in range(e_cur, e_end + 1)], device=device, dtype=torch.int32)
                gu = grouped_int8_gemm(
                    a13_i8, x13_scale,
                    w13_s8[e_cur:e_end], eff13[e_cur:e_end],
                    g_slice, local_off,
                    rem_centre=rc13, sum_a=sum_a13,
                    w_raw_eff_scale=raw_eff13[e_cur:e_end],
                    out_dtype=torch.float32,
                )
                gp, up = gu.chunk(2, dim=-1)
                aq = swiglu7_pair(gp, up, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias).to(replay_dtype).float()
                del gu, gp, up, g_slice, local_off
                for e_i in range(e_cur, e_end):
                    lo = off_list[e_i] - r_start
                    hi = off_list[e_i + 1] - r_start
                    if hi <= lo:
                        continue
                    ae = aq[lo:hi]
                    hm = ae.t() @ ae
                    h_w2_sum[e_i].add_(hm if store_on_gpu else hm.cpu())
                    del hm
                del aq
                e_cur = e_end
            del a13_i8, x13_scale, sum_a13
        h_head_w2.copy_(h_w2_sum.sum(dim=0, dtype=torch.float64).cpu())
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return h_w2_sum, h_head_w2


@torch.no_grad()
def compute_causal_w2_expert_h_only_streamed(
    moe_in_q_list: list[torch.Tensor],
    routed_indices: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    head_idx: int,
    expert_idx: int,
    num_heads: int,
    d_head: int,
    d_expert: int,
    w13_s8_e: torch.Tensor,
    eff13_e: torch.Tensor,
    raw_eff13_e: torch.Tensor,
    rc13: float,
    sign13_dev: Optional[torch.Tensor],
    w13_rot_in: int,
    h_head_w2_norm: torch.Tensor,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    replay_dtype: torch.dtype = torch.bfloat16,
    min_tokens_shrink: float = 64.0,
    max_activation_bytes: int = 128 << 20,
    device: torch.device | str = "cpu",
    interop: Optional[FitqInterop] = None,
) -> torch.Tensor:
    """Pure-LDLQ (`gptaq_alpha == 0`) causal `H_w2` for ONE expert without BF16 teacher W13 replay."""
    interop = interop or get_fitq_interop()
    dev = torch.device(device)
    bytes_per_row = max(1, (8 * d_expert * 4) + (d_expert * 8))
    row_chunk = max(1, min(4096, int(max_activation_bytes) // bytes_per_row))
    h_sum = torch.zeros((d_expert, d_expert), dtype=torch.float64)
    n_e = 0
    for mi_q, (gather_c, offsets_c) in zip(moe_in_q_list, routed_indices):
        st = int(offsets_c[expert_idx].item())
        en = int(offsets_c[expert_idx + 1].item())
        if en <= st:
            continue
        xq_h = mi_q.view(-1, num_heads, d_head)[:, head_idx]
        for r0 in range(st, en, row_chunk):
            r1 = min(r0 + row_chunk, en)
            idx = gather_c[r0:r1].long()
            xq_rows = xq_h.index_select(0, idx).to(device=dev)
            act_q = _replay_student_w13_expert_rows(
                xq_rows,
                w13_s8_e=w13_s8_e,
                eff13_e=eff13_e,
                raw_eff13_e=raw_eff13_e,
                rc13=rc13,
                sign13_dev=sign13_dev,
                w13_rot_in=w13_rot_in,
                swiglu_alpha=swiglu_alpha,
                swiglu_limit=swiglu_limit,
                swiglu_bias=swiglu_bias,
                replay_dtype=replay_dtype,
                interop=interop,
            )
            h_sum.add_(_syrk_f64_cpu(act_q, device=dev))
            n_e += r1 - r0
            del xq_rows, act_q
    h_eff, _ = shrink_single_expert_hessian(
        h_sum, None, float(n_e), h_head_w2_norm, min_tokens=min_tokens_shrink
    )
    return h_eff


@torch.no_grad()
def compute_causal_w2_expert_hc_streamed(
    moe_in_fp_list: list[torch.Tensor],
    moe_in_q_list: list[torch.Tensor],
    routed_indices: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    head_idx: int,
    expert_idx: int,
    num_heads: int,
    d_head: int,
    d_expert: int,
    w13_fp_e: torch.Tensor,
    w13_s8_e: torch.Tensor,
    eff13_e: torch.Tensor,
    raw_eff13_e: torch.Tensor,
    rc13: float,
    sign13_dev: Optional[torch.Tensor],
    w13_rot_in: int,
    h_head_w2_norm: torch.Tensor,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    replay_dtype: torch.dtype = torch.bfloat16,
    min_tokens_shrink: float = 64.0,
    max_activation_bytes: int = 128 << 20,
    device: torch.device | str = "cpu",
    interop: Optional[FitqInterop] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream causal `(H_w2, C_w2)` for ONE expert in bounded row chunks with ZERO retained `[T, I]` buffers.

    Preserves exact `replay_dtype` (BF16/FP16/FP32) rounding at the W13->W2 boundary on BOTH teacher
    (`execute_dense_head_streamed`) and student (`execute_fitq2_head`) paths.
    """
    interop = interop or get_fitq_interop()
    dev = torch.device(device)
    bytes_per_row = max(1, (10 * d_expert * 4) + (2 * d_expert * 8))
    row_chunk = max(1, min(4096, int(max_activation_bytes) // bytes_per_row))

    h_sum = torch.zeros((d_expert, d_expert), dtype=torch.float64)
    c_sum = torch.zeros((d_expert, d_expert), dtype=torch.float64)
    n_e = 0
    w13_fp_dev = w13_fp_e.to(device=dev, dtype=replay_dtype)

    for mi_fp, mi_q, (gather_c, offsets_c) in zip(moe_in_fp_list, moe_in_q_list, routed_indices):
        st = int(offsets_c[expert_idx].item())
        en = int(offsets_c[expert_idx + 1].item())
        if en <= st:
            continue
        xf_h = mi_fp.view(-1, num_heads, d_head)[:, head_idx]
        xq_h = mi_q.view(-1, num_heads, d_head)[:, head_idx]
        for r0 in range(st, en, row_chunk):
            r1 = min(r0 + row_chunk, en)
            idx = gather_c[r0:r1].long()
            xq_rows = xq_h.index_select(0, idx).to(device=dev)
            act_q = _replay_student_w13_expert_rows(
                xq_rows,
                w13_s8_e=w13_s8_e,
                eff13_e=eff13_e,
                raw_eff13_e=raw_eff13_e,
                rc13=rc13,
                sign13_dev=sign13_dev,
                w13_rot_in=w13_rot_in,
                swiglu_alpha=swiglu_alpha,
                swiglu_limit=swiglu_limit,
                swiglu_bias=swiglu_bias,
                replay_dtype=replay_dtype,
                interop=interop,
            )
            xf_rows = xf_h.index_select(0, idx).to(device=dev, dtype=replay_dtype)
            gf, uf = torch.matmul(xf_rows, w13_fp_dev.t()).chunk(2, dim=-1)
            act_f = swiglu7_pair(gf, uf, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias).to(replay_dtype)
            act_q_d = act_q.double()
            act_f_d = act_f.double()
            h_sum.add_((act_q_d.t() @ act_q_d).cpu())
            c_sum.add_(((act_f_d - act_q_d).t() @ act_q_d).cpu())
            n_e += r1 - r0
            del xq_rows, xf_rows, gf, uf, act_q, act_f, act_q_d, act_f_d

    del w13_fp_dev
    h_eff, c_eff = shrink_single_expert_hessian(
        h_sum, c_sum, float(n_e), h_head_w2_norm, min_tokens=min_tokens_shrink
    )
    assert c_eff is not None
    return h_eff, c_eff


@torch.no_grad()
def replay_causal_w2_head_activations(
    routed_samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    w13_fp: torch.Tensor,
    w13_code: str,
    w13_unit: float,
    w13_rot_in: int,
    w13_streams: torch.Tensor,
    w13_s_row: torch.Tensor,
    w13_sign_in: Optional[torch.Tensor],
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    replay_dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    interop: Optional[FitqInterop] = None,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Small-scale inspection helper returning `(act_f_sorted, act_q_sorted, offsets)` in `replay_dtype`."""
    interop = interop or get_fitq_interop()
    dev = torch.device(device)
    _, n13, d_head = w13_fp.shape
    d_expert = n13 // 2

    w13_s8, sm13, rc13 = _decode_bank_s8_centered(
        w13_code, w13_streams.to(dev), n13, d_head, interop
    )
    raw_eff13 = w13_s_row.to(device=dev, dtype=torch.float32) * float(w13_unit)
    eff13 = raw_eff13 * float(sm13)
    sign13_dev = None if w13_sign_in is None else w13_sign_in.to(dev)

    h_head_w2 = torch.zeros((d_expert, d_expert), dtype=torch.float64)
    pairs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    try:
        for xf_c, xq_c, gather_c, offsets_c in routed_samples:
            t_total = int(offsets_c[-1].item())
            if t_total == 0:
                empty = torch.empty((0, d_expert), dtype=replay_dtype)
                pairs.append((empty, empty, offsets_c))
                continue

            act_q = torch.empty((t_total, d_expert), device=dev, dtype=replay_dtype)
            act_f = torch.empty((t_total, d_expert), device=dev, dtype=replay_dtype)
            counts_l = offsets_c.diff().tolist()
            off_l = offsets_c.tolist()
            for e, cnt in enumerate(counts_l):
                if cnt == 0:
                    continue
                st, en = off_l[e], off_l[e + 1]
                idx = gather_c[st:en].long()
                xq_rows = xq_c.index_select(0, idx).to(device=dev)
                aq_e = _replay_student_w13_expert_rows(
                    xq_rows,
                    w13_s8_e=w13_s8[e],
                    eff13_e=eff13[e],
                    raw_eff13_e=raw_eff13[e],
                    rc13=rc13,
                    sign13_dev=sign13_dev,
                    w13_rot_in=w13_rot_in,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_limit=swiglu_limit,
                    swiglu_bias=swiglu_bias,
                    replay_dtype=replay_dtype,
                    interop=interop,
                )
                act_q[st:en] = aq_e
                aq_d = aq_e.double()
                h_head_w2.add_((aq_d.t() @ aq_d).cpu())

                xf_rows = xf_c.index_select(0, idx).to(device=dev, dtype=replay_dtype)
                w13_e = w13_fp[e].to(device=dev, dtype=replay_dtype)
                gf, uf = torch.matmul(xf_rows, w13_e.t()).chunk(2, dim=-1)
                act_f[st:en] = swiglu7_pair(gf, uf, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias).to(replay_dtype)
                del xq_rows, aq_e, aq_d, xf_rows, w13_e, gf, uf

            pairs.append((act_f.detach().cpu(), act_q.detach().cpu(), offsets_c))
    finally:
        del w13_s8

    return pairs, h_head_w2


@torch.no_grad()
def compute_causal_w2_expert_hc(
    act_pairs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    expert_idx: int,
    h_head_w2_norm: torch.Tensor,
    *,
    min_tokens_shrink: float = 64.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute shrunk `(H_w2, C_w2)` for ONE expert `expert_idx` only (64 MiB peak on Flagship 482B)."""
    k = h_head_w2_norm.shape[0]
    h_sum = torch.zeros((k, k), dtype=torch.float64)
    c_sum = torch.zeros((k, k), dtype=torch.float64)
    n_e = 0
    for act_f, act_q, offsets in act_pairs:
        st = int(offsets[expert_idx].item())
        en = int(offsets[expert_idx + 1].item())
        if en <= st:
            continue
        af = act_f[st:en].double()
        aq = act_q[st:en].double()
        h_sum.add_(aq.t() @ aq)
        c_sum.add_((af - aq).t() @ aq)
        n_e += en - st
    h_eff, c_eff = shrink_single_expert_hessian(
        h_sum, c_sum, float(n_e), h_head_w2_norm, min_tokens=min_tokens_shrink
    )
    assert c_eff is not None
    return h_eff, c_eff


@torch.no_grad()
def collect_single_head_stats(
    head_idx: int,
    moe_in_fp_list: list[torch.Tensor],
    moe_in_q_list: list[torch.Tensor],
    rw_h: torch.Tensor,
    eb_h: torch.Tensor,
    *,
    num_heads: int,
    num_experts: int,
    d_head: int,
    d_expert: int,
    top_k: int,
    route_scale: float,
    score_func: str = "sigmoid",
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    w13_h: Optional[torch.Tensor] = None,
    collect_w2: bool = True,
    device: torch.device | str = "cpu",
) -> HeadRoutingStats:
    """Collect dense `(H, C)` stats for ONE head (utility for inspection & small-scale unit tests)."""
    dev = torch.device(device)
    routed, h_head, counts, head_tokens = _route_head_samples(
        head_idx,
        moe_in_fp_list,
        moe_in_q_list,
        rw_h,
        eb_h,
        num_heads=num_heads,
        num_experts=num_experts,
        d_head=d_head,
        top_k=top_k,
        route_scale=route_scale,
        score_func=score_func,
        route_norm=route_norm,
        norm_eps=norm_eps,
        device=dev,
    )
    do_w2 = bool(collect_w2 and w13_h is not None)
    st = HeadRoutingStats(
        h_w13=torch.zeros((num_experts, d_head, d_head), dtype=torch.float64),
        c_w13=torch.zeros((num_experts, d_head, d_head), dtype=torch.float64),
        h_head=h_head,
        counts=counts,
        head_tokens=head_tokens,
        h_w2=torch.zeros((num_experts, d_expert, d_expert), dtype=torch.float64) if do_w2 else None,
        c_w2=torch.zeros((num_experts, d_expert, d_expert), dtype=torch.float64) if do_w2 else None,
        h_head_w2=torch.zeros((d_expert, d_expert), dtype=torch.float64) if do_w2 else None,
    )
    for mi_fp, mi_q, (gather_c, offsets_c) in zip(moe_in_fp_list, moe_in_q_list, routed):
        xf_c = mi_fp.view(-1, num_heads, d_head)[:, head_idx].float()
        xq_c = mi_q.view(-1, num_heads, d_head)[:, head_idx].float()
        counts_l = offsets_c.diff().tolist()
        off_l = offsets_c.tolist()
        for e, cnt in enumerate(counts_l):
            if cnt == 0:
                continue
            idx = gather_c[off_l[e] : off_l[e + 1]].long()
            xq_e = xq_c.index_select(0, idx)
            xf_e = xf_c.index_select(0, idx)
            xq_ed = xq_e.double()
            xf_ed = xf_e.double()
            st.h_w13[e].add_(xq_ed.t() @ xq_ed)
            st.c_w13[e].add_((xf_ed - xq_ed).t() @ xq_ed)
            if do_w2 and w13_h is not None:
                w13_e = w13_h[e].to(dtype=torch.float32)
                gf, uf = torch.matmul(xf_e, w13_e.t()).chunk(2, dim=-1)
                gq, uq = torch.matmul(xq_e, w13_e.t()).chunk(2, dim=-1)
                af = swiglu7_pair(gf, uf, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias).double()
                aq = swiglu7_pair(gq, uq, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias).double()
                h2_blk = aq.t() @ aq
                st.h_w2[e].add_(h2_blk)
                st.c_w2[e].add_((af - aq).t() @ aq)
                st.h_head_w2.add_(h2_blk)
    return st


@torch.no_grad()
def collect_moe_head_stats(
    layer: Magi2TransformerLayer,
    samples_fp: list[Block0CalibrationSample],
    samples_q: list[Block0CalibrationSample],
    *,
    collect_w2: bool = True,
    device: torch.device | str = "cpu",
    head_loader_fn: Optional[Callable[[int], tuple[torch.Tensor, torch.Tensor]]] = None,
) -> tuple[list[HeadRoutingStats], list[torch.Tensor]]:
    """Collect per-head routed expert `H`/`C` statistics (keeps dense experts off GPU)."""
    if not layer.is_moe:
        raise ValueError(f"Layer {layer.layer_idx} is not an MoE layer")
    dev = torch.device(device)
    moe = layer.mlp.moe_mlp
    h_cnt, e_cnt, d_head, d_expert = moe.num_heads, moe.num_experts, moe.d_head, moe.d_expert
    _, y_fp_list, moe_in_fp, _ = capture_layer_inputs(
        layer, samples_fp, set(), device=dev, head_loader_fn=head_loader_fn
    )
    moe_in_q = extract_moe_inputs_for_samples(layer, samples_q, device=dev)
    rw = moe.router.weight.detach().cpu().view(h_cnt, e_cnt, d_head)
    eb = moe.router.expert_bias.detach().cpu().view(h_cnt, e_cnt)

    stats: list[HeadRoutingStats] = []
    for h in range(h_cnt):
        if head_loader_fn is not None:
            w13_h, _ = head_loader_fn(h)
        elif moe.W_gate_up is not None:
            w13_h = moe.W_gate_up[h * e_cnt : (h + 1) * e_cnt].detach().cpu()
        else:
            w13_h = None
        stats.append(
            collect_single_head_stats(
                h,
                moe_in_fp,
                moe_in_q,
                rw[h],
                eb[h],
                num_heads=h_cnt,
                num_experts=e_cnt,
                d_head=d_head,
                d_expert=d_expert,
                top_k=moe.top_k,
                route_scale=moe.route_scale,
                score_func=moe.score_func,
                route_norm=moe.route_norm,
                norm_eps=moe.norm_eps,
                swiglu_alpha=moe.swiglu_alpha,
                swiglu_limit=moe.swiglu_limit,
                swiglu_bias=moe.swiglu_bias,
                w13_h=w13_h,
                collect_w2=collect_w2,
                device=dev,
            )
        )
        del w13_h
    return stats, y_fp_list


@torch.no_grad()
def quantize_moe_layer_sequential_gptaq(
    layer: Magi2TransformerLayer,
    samples_fp: list[Block0CalibrationSample],
    samples_q: list[Block0CalibrationSample],
    *,
    code_w13: str = "fq3",
    code_w2: str = "fq3",
    rot_in_max: int = 1024,
    beam: int = 32,
    starts: int = 1,
    min_tokens_shrink: float = 64.0,
    gptaq_alpha: float = 1.0,
    damp: float = 0.01,
    gptaq_damp: float = 0.05,
    gptaq_max_rel_shift: float = 0.35,
    collect_w2: bool = False,
    device: torch.device | str = "cpu",
    encoder_device: Optional[torch.device | str] = None,
    encoder_devices: Optional[Sequence[torch.device | str] | str] = None,
    allow_cpu_encoder: bool = False,
    head_loader_fn: Optional[Callable[[int], tuple[torch.Tensor, torch.Tensor]]] = None,
    precomputed_y_fp_list: Optional[list[torch.Tensor]] = None,
    precomputed_moe_in_fp_list: Optional[list[torch.Tensor]] = None,
    precomputed_moe_in_q_list: Optional[list[torch.Tensor]] = None,
    propagate_samples: bool = True,
    quant_head_fn: Optional[Callable[..., tuple[Fitq2HeadWeights, dict[str, float]]]] = None,
    sensitivity_collector: Optional[dict[str, dict]] = None,
    sensitivity_beam: int = 16,
    interop: Optional[FitqInterop] = None,
) -> tuple[list[Fitq2HeadWeights], list[Block0CalibrationSample], list[Block0CalibrationSample], dict[str, float]]:
    """Run one MoE layer of Block-Wise Sequential GPTAQ streaming ONE head and ONE expert Hessian at a time.

    When `collect_w2=True`, quantizes `W13` first, replays student activations through the ACTUAL
    FITQ2 quantized `W13` execution path + SwiGLU7, and computes causal `(H_w2, C_w2)` one expert
    at a time (~96 MiB peak RAM on 482B Flagship instead of 32 GiB).
    When multiple CUDA GPUs are supplied via `encoder_devices`, dispatches the independent MoE
    routing heads across GPUs via a strict 1-worker-per-GPU work-stealing queue (near-linear
    speedup across 2-4 GPUs on Flagship 482B's 16 heads with deterministic head ordering).
    """
    interop = interop or get_fitq_interop()
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    worker_enc_devs: list[torch.device] = []
    if quant_head_fn is None:
        if encoder_devices is not None:
            worker_enc_devs = resolve_encoder_devices(encoder_devices, allow_cpu_encoder=allow_cpu_encoder)
        else:
            single_enc = resolve_encoder_device(
                encoder_device if encoder_device is not None else (dev if dev.type == "cuda" else None),
                allow_cpu_encoder=allow_cpu_encoder,
            )
            if single_enc is not None:
                worker_enc_devs = [single_enc]
        enc_dev: Optional[torch.device] = worker_enc_devs[0] if worker_enc_devs else None
    else:
        enc_dev = None
    _move_layer_core_to_device(layer, dev)
    comp_dtype = _infer_layer_dtype(layer)

    moe = layer.mlp.moe_mlp
    h_cnt = moe.num_heads
    e_cnt = moe.num_experts
    d_head = moe.d_head
    d_expert = moe.d_expert

    pure_ldlq = (float(gptaq_alpha) == 0.0) and (quant_head_fn is None)
    if pure_ldlq:
        y_fp_list = []
        moe_in_fp_list = []
    elif precomputed_y_fp_list is not None and precomputed_moe_in_fp_list is not None:
        y_fp_list = precomputed_y_fp_list
        moe_in_fp_list = precomputed_moe_in_fp_list
    else:
        _, y_fp_list, moe_in_fp_list, _ = capture_layer_inputs(
            layer, samples_fp, set(), device=dev, head_loader_fn=head_loader_fn
        )

    moe_in_q_list = (
        precomputed_moe_in_q_list
        if precomputed_moe_in_q_list is not None
        else extract_moe_inputs_for_samples(layer, samples_q, device=dev)
    )

    rw = moe.router.weight.detach().cpu().view(h_cnt, e_cnt, d_head)
    eb = moe.router.expert_bias.detach().cpu().view(h_cnt, e_cnt)

    io_lock = threading.Lock()
    cuda_workers = [d for d in worker_enc_devs if d.type == "cuda"]
    n_concurrent_workers = (
        min(len(cuda_workers), h_cnt) if (len(cuda_workers) > 1 and h_cnt > 1 and quant_head_fn is None) else 1
    )

    def _run_one_head(
        h: int, head_dev: torch.device, head_enc_dev: Optional[torch.device]
    ) -> tuple[
        Fitq2HeadWeights,
        float,
        float,
        int,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        t_head_0 = time.perf_counter()
        if head_dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(head_dev)
        with io_lock:
            if head_loader_fn is not None:
                w13_h, w2_h = head_loader_fn(h)
            else:
                assert moe.W_gate_up is not None and moe.W_down is not None
                row0, row1 = h * e_cnt, (h + 1) * e_cnt
                w13_h = moe.W_gate_up[row0:row1].detach().cpu()
                w2_h = moe.W_down[row0:row1].detach().cpu()
        t_io_done = time.perf_counter()

        routed, h_head_13, counts, head_tokens = _route_head_samples(
            h,
            moe_in_fp_list,
            moe_in_q_list,
            rw[h],
            eb[h],
            num_heads=h_cnt,
            num_experts=e_cnt,
            d_head=d_head,
            top_k=moe.top_k,
            route_scale=moe.route_scale,
            score_func=moe.score_func,
            route_norm=moe.route_norm,
            norm_eps=moe.norm_eps,
            device=head_dev,
        )
        t_route_done = time.perf_counter()
        dead_cnt = int((counts == 0).sum().item())
        h_head_13_norm = _normalize_head_hessian(h_head_13, float(head_tokens))

        if quant_head_fn is not None:
            # Custom test/mock hook path
            st = collect_single_head_stats(
                h,
                moe_in_fp_list,
                moe_in_q_list,
                rw[h],
                eb[h],
                num_heads=h_cnt,
                num_experts=e_cnt,
                d_head=d_head,
                d_expert=d_expert,
                top_k=moe.top_k,
                route_scale=moe.route_scale,
                score_func=moe.score_func,
                route_norm=moe.route_norm,
                norm_eps=moe.norm_eps,
                swiglu_alpha=moe.swiglu_alpha,
                swiglu_limit=moe.swiglu_limit,
                swiglu_bias=moe.swiglu_bias,
                w13_h=w13_h,
                collect_w2=collect_w2,
                device=head_dev,
            )
            h_eff_13 = shrink_sparse_expert_hessians(
                st.h_w13, st.counts, st.h_head, head_token_count=float(st.head_tokens), min_tokens=min_tokens_shrink
            )
            c_norm_13 = torch.zeros_like(st.c_w13)
            for e in range(e_cnt):
                n_e = float(st.counts[e].item())
                if n_e > 0.0:
                    c_norm_13[e] = (n_e / (n_e + float(min_tokens_shrink))) * (st.c_w13[e] / n_e)
            h_eff_2 = c_norm_2 = None
            if st.h_w2 is not None and st.c_w2 is not None and st.h_head_w2 is not None:
                h_eff_2 = shrink_sparse_expert_hessians(
                    st.h_w2, st.counts, st.h_head_w2, head_token_count=float(st.counts.sum().item()), min_tokens=min_tokens_shrink
                )
                c_norm_2 = torch.zeros_like(st.c_w2)
                for e in range(e_cnt):
                    n_e = float(st.counts[e].item())
                    if n_e > 0.0:
                        c_norm_2[e] = (n_e / (n_e + float(min_tokens_shrink))) * (st.c_w2[e] / n_e)
            hw, hm = quant_head_fn(
                w13_h,
                w2_h,
                layer_idx=layer.layer_idx,
                head_idx=h,
                code_w13=code_w13,
                code_w2=code_w2,
                rot_in_max=rot_in_max,
                beam=beam,
                starts=starts,
                h_w13=h_eff_13,
                c_w13=c_norm_13,
                h_w2=h_eff_2,
                c_w2=c_norm_2,
                gptaq_alpha=gptaq_alpha,
                damp=damp,
                gptaq_damp=gptaq_damp,
                gptaq_max_rel_shift=gptaq_max_rel_shift,
                compute_device=head_enc_dev,
                interop=interop,
            )
            del st, h_eff_13, c_norm_13, h_eff_2, c_norm_2, w13_h, w2_h, routed
            return (
                hw,
                float(hm.get("mean_sqnr_w13_db", 0.0)),
                float(hm.get("mean_sqnr_w2_db", 0.0)),
                dead_cnt,
                None,
                None,
                None,
                None,
            )

        # Pre-stage this head's compact [S, D] activations on `head_dev` only when VRAM headroom suffices.
        xq_head_dev: Optional[list[torch.Tensor]] = None
        if pure_ldlq and head_dev.type == "cuda":
            stage_bytes = sum(int(mi_q.shape[0]) * d_head * int(mi_q.element_size()) for mi_q in moe_in_q_list)
            free_v_stage, _ = torch.cuda.mem_get_info(head_dev)
            if stage_bytes + (4 << 30) <= free_v_stage:
                xq_head_dev = [mi_q.view(-1, h_cnt, d_head)[:, h].to(device=head_dev) for mi_q in moe_in_q_list]

        h_w13_fast_cpu: Optional[torch.Tensor] = None
        w13_buf_bytes = e_cnt * d_head * d_head * 4
        if pure_ldlq and xq_head_dev is not None and w13_buf_bytes <= (1 << 30):
            free_v_w13, _ = torch.cuda.mem_get_info(head_dev)
            if w13_buf_bytes + (4 << 30) <= free_v_w13:
                h_w13_fast_cpu = _collect_head_w13_hessians_fast_ldlq(
                    xq_head_dev,
                    routed,
                    num_experts=e_cnt,
                    d_head=d_head,
                    device=head_dev,
                )

        # Production causal expert-streamed path: O(K^2) RAM per expert, ZERO retained W2 activations!
        def _w13_hc_provider(e_idx: int) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
            if h_w13_fast_cpu is not None:
                return shrink_single_expert_hessian(
                    h_w13_fast_cpu[e_idx],
                    None,
                    float(counts[e_idx].item()),
                    h_head_13_norm,
                    min_tokens=min_tokens_shrink,
                )
            h_sum = torch.zeros((d_head, d_head), dtype=torch.float64)
            c_sum = None if pure_ldlq else torch.zeros((d_head, d_head), dtype=torch.float64)
            n_e = 0
            if pure_ldlq:
                for s_i, (mi_q, (gather_c, offsets_c)) in enumerate(zip(moe_in_q_list, routed)):
                    st_i = int(offsets_c[e_idx].item())
                    en_i = int(offsets_c[e_idx + 1].item())
                    if en_i <= st_i:
                        continue
                    if xq_head_dev is not None:
                        xq_h_g = xq_head_dev[s_i]
                        for r0 in range(st_i, en_i, 8192):
                            r1 = min(r0 + 8192, en_i)
                            idx_g = gather_c[r0:r1].to(device=head_dev, dtype=torch.long)
                            h_sum.add_(_syrk_f64_cpu(xq_h_g.index_select(0, idx_g), device=head_dev))
                            del idx_g
                    else:
                        xq_h = mi_q.view(-1, h_cnt, d_head)[:, h]
                        for r0 in range(st_i, en_i, 4096):
                            r1 = min(r0 + 4096, en_i)
                            idx = gather_c[r0:r1].long()
                            h_sum.add_(_syrk_f64_cpu(xq_h.index_select(0, idx), device=head_dev))
                    n_e += en_i - st_i
            else:
                assert c_sum is not None
                for mi_fp, mi_q, (gather_c, offsets_c) in zip(moe_in_fp_list, moe_in_q_list, routed):
                    st_i = int(offsets_c[e_idx].item())
                    en_i = int(offsets_c[e_idx + 1].item())
                    if en_i <= st_i:
                        continue
                    xf_h = mi_fp.view(-1, h_cnt, d_head)[:, h]
                    xq_h = mi_q.view(-1, h_cnt, d_head)[:, h]
                    for r0 in range(st_i, en_i, 4096):
                        r1 = min(r0 + 4096, en_i)
                        idx = gather_c[r0:r1].long()
                        xq_e = xq_h.index_select(0, idx).double()
                        xf_e = xf_h.index_select(0, idx).double()
                        h_sum.add_(xq_e.t() @ xq_e)
                        c_sum.add_((xf_e - xq_e).t() @ xq_e)
                        del xq_e, xf_e
                    n_e += en_i - st_i
            he, ce = shrink_single_expert_hessian(
                h_sum, c_sum, float(n_e), h_head_13_norm, min_tokens=min_tokens_shrink
            )
            return he, ce

        # Step 1: Quantize W13 first!
        t_w13_h_done = time.perf_counter()
        s13, sr13, sin13, u13, rot13, sq13 = quantize_head_projection_bank(
            w13_h,
            layer_idx=layer.layer_idx,
            head_idx=h,
            role="w13",
            code=code_w13,
            rot_in_max=rot_in_max,
            beam=beam,
            starts=starts,
            hc_provider=_w13_hc_provider,
            gptaq_alpha=gptaq_alpha,
            damp=damp,
            gptaq_damp=gptaq_damp,
            gptaq_max_rel_shift=gptaq_max_rel_shift,
            compute_device=head_enc_dev,
            allow_cpu_encoder=allow_cpu_encoder,
            interop=interop,
        )
        t_w13_q_done = time.perf_counter()
        if sensitivity_collector is None and h_w13_fast_cpu is not None:
            del h_w13_fast_cpu
            h_w13_fast_cpu = None
        if head_dev.type == "cuda":
            torch.cuda.empty_cache()
        if h == 0 and head_dev.type == "cuda":
            logging.info(
                "  [L%02d H%02d %s] W13 done: io=%.1fs route=%.1fs w13_h=%.1fs w13_q=%.1fs | alloc=%.2fG res=%.2fG peak=%.2fG",
                layer.layer_idx,
                h,
                head_dev,
                t_io_done - t_head_0,
                t_route_done - t_io_done,
                t_w13_h_done - t_route_done,
                t_w13_q_done - t_w13_h_done,
                torch.cuda.memory_allocated(head_dev) / (1 << 30),
                torch.cuda.memory_reserved(head_dev) / (1 << 30),
                torch.cuda.max_memory_allocated(head_dev) / (1 << 30),
            )

        # Step 2: If collect_w2, stream causal (H_w2, C_w2) via chunked runtime-dtype W13 replay
        # (ZERO retained [T, I] activation matrices independent of calibration token count!).
        w13_s8 = None
        eff13 = None
        raw_eff13 = None
        sign13_dev = None
        h_w2_fast_sum = None
        sens_w13_w: Optional[torch.Tensor] = None
        sens_w13_h: Optional[torch.Tensor] = None
        sens_w2_w: Optional[torch.Tensor] = None
        sens_w2_h: Optional[torch.Tensor] = None
        try:
            w2_provider: Optional[Callable[[int], tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]] = None
            w2_fast_used = False
            w2_on_gpu = False
            if collect_w2:
                w13_s8, sm13, rc13 = _decode_bank_s8_centered(
                    code_w13, s13.to(head_dev), 2 * d_expert, d_head, interop
                )
                raw_eff13 = sr13.to(device=head_dev, dtype=torch.float32) * float(u13)
                eff13 = raw_eff13 * float(sm13)
                sign13_dev = None if sin13 is None else sin13.to(head_dev)
                # Cap at 6 GiB (covers Preview 1.6 GiB & Flagship 4.0 GiB) AND verify actual GPU or shared host RAM budget!
                w2_buf_bytes = e_cnt * d_expert * d_expert * 4
                can_fast_w2 = False
                if pure_ldlq and xq_head_dev is not None and w2_buf_bytes <= (6 << 30):
                    if head_dev.type == "cuda":
                        torch.cuda.empty_cache()
                    free_v_w2, _ = torch.cuda.mem_get_info(head_dev)
                    fits_gpu = (w2_buf_bytes + (6 << 30)) <= free_v_w2
                    avail_ram = _available_host_ram_bytes()
                    fits_host = (
                        avail_ram is None
                        or avail_ram >= (n_concurrent_workers * w2_buf_bytes + (16 << 30))
                    )
                    can_fast_w2 = fits_gpu or fits_host
                if can_fast_w2:
                    w2_fast_used = True
                    assert xq_head_dev is not None
                    h_w2_fast_sum, h_head_w2 = _collect_head_w2_hessians_fast_ldlq(
                        xq_head_dev,
                        routed,
                        d_expert=d_expert,
                        w13_s8=w13_s8,
                        eff13=eff13,
                        raw_eff13=raw_eff13,
                        rc13=rc13,
                        sign13_dev=sign13_dev,
                        w13_rot_in=rot13,
                        swiglu_alpha=moe.swiglu_alpha,
                        swiglu_limit=moe.swiglu_limit,
                        swiglu_bias=moe.swiglu_bias,
                        replay_dtype=comp_dtype,
                        device=head_dev,
                        interop=interop,
                    )
                    w2_on_gpu = bool(h_w2_fast_sum.is_cuda)
                    # Free W13 decoded GPU bank and head activations immediately before batched W2 LDLQ (~1.6 GiB on Flagship).
                    del w13_s8, eff13, raw_eff13, sign13_dev
                    w13_s8 = eff13 = raw_eff13 = sign13_dev = None
                    if xq_head_dev is not None:
                        del xq_head_dev
                        xq_head_dev = None
                    if head_dev.type == "cuda":
                        torch.cuda.empty_cache()
                    h_head_w2_norm = _normalize_head_hessian(h_head_w2, float(counts.sum().item()))
                    h_head_w2_norm_gpu = (
                        h_head_w2_norm.to(device=h_w2_fast_sum.device, dtype=torch.float32)
                        if h_w2_fast_sum.is_cuda
                        else None
                    )

                    def _w2_hc_provider(e_idx: int) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
                        assert h_w2_fast_sum is not None
                        if h_head_w2_norm_gpu is not None:
                            n_e = float(counts[e_idx].item())
                            if n_e <= 0.0:
                                return h_head_w2_norm_gpu, None
                            w_e = n_e / (n_e + float(min_tokens_shrink))
                            he2 = h_w2_fast_sum[e_idx].mul(w_e / n_e).add(h_head_w2_norm_gpu, alpha=(1.0 - w_e))
                            return he2, None
                        he2, _ = shrink_single_expert_hessian(
                            h_w2_fast_sum[e_idx].detach().cpu(),
                            None,
                            float(counts[e_idx].item()),
                            h_head_w2_norm,
                            min_tokens=min_tokens_shrink,
                        )
                        return he2, None

                    w2_provider = _w2_hc_provider
                else:
                    h_head_w2 = replay_causal_w2_head_hessian_only(
                        moe_in_q_list,
                        routed,
                        head_idx=h,
                        num_heads=h_cnt,
                        d_head=d_head,
                        d_expert=d_expert,
                        w13_s8=w13_s8,
                        eff13=eff13,
                        raw_eff13=raw_eff13,
                        rc13=rc13,
                        sign13_dev=sign13_dev,
                        w13_rot_in=rot13,
                        swiglu_alpha=moe.swiglu_alpha,
                        swiglu_limit=moe.swiglu_limit,
                        swiglu_bias=moe.swiglu_bias,
                        replay_dtype=comp_dtype,
                        device=head_dev,
                        interop=interop,
                    )
                    h_head_w2_norm = _normalize_head_hessian(h_head_w2, float(counts.sum().item()))

                    def _w2_hc_provider(e_idx: int) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
                        assert w13_s8 is not None
                        if pure_ldlq:
                            he2 = compute_causal_w2_expert_h_only_streamed(
                                moe_in_q_list,
                                routed,
                                head_idx=h,
                                expert_idx=e_idx,
                                num_heads=h_cnt,
                                d_head=d_head,
                                d_expert=d_expert,
                                w13_s8_e=w13_s8[e_idx],
                                eff13_e=eff13[e_idx],
                                raw_eff13_e=raw_eff13[e_idx],
                                rc13=rc13,
                                sign13_dev=sign13_dev,
                                w13_rot_in=rot13,
                                h_head_w2_norm=h_head_w2_norm,
                                swiglu_alpha=moe.swiglu_alpha,
                                swiglu_limit=moe.swiglu_limit,
                                swiglu_bias=moe.swiglu_bias,
                                replay_dtype=comp_dtype,
                                min_tokens_shrink=min_tokens_shrink,
                                device=head_dev,
                                interop=interop,
                            )
                            return he2, None
                        return compute_causal_w2_expert_hc_streamed(
                            moe_in_fp_list,
                            moe_in_q_list,
                            routed,
                            head_idx=h,
                            expert_idx=e_idx,
                            num_heads=h_cnt,
                            d_head=d_head,
                            d_expert=d_expert,
                            w13_fp_e=w13_h[e_idx],
                            w13_s8_e=w13_s8[e_idx],
                            eff13_e=eff13[e_idx],
                            raw_eff13_e=raw_eff13[e_idx],
                            rc13=rc13,
                            sign13_dev=sign13_dev,
                            w13_rot_in=rot13,
                            h_head_w2_norm=h_head_w2_norm,
                            swiglu_alpha=moe.swiglu_alpha,
                            swiglu_limit=moe.swiglu_limit,
                            swiglu_bias=moe.swiglu_bias,
                            replay_dtype=comp_dtype,
                            min_tokens_shrink=min_tokens_shrink,
                            device=head_dev,
                            interop=interop,
                        )

                    w2_provider = _w2_hc_provider

            t_w2_h_done = time.perf_counter()
            if h == 0 and head_dev.type == "cuda":
                logging.info(
                    "  [L%02d H%02d %s] W2_H done in %.1fs (fast=%s gpu=%s) | alloc=%.2fG res=%.2fG peak=%.2fG",
                    layer.layer_idx,
                    h,
                    head_dev,
                    t_w2_h_done - t_w13_q_done,
                    w2_fast_used,
                    w2_on_gpu,
                    torch.cuda.memory_allocated(head_dev) / (1 << 30),
                    torch.cuda.memory_reserved(head_dev) / (1 << 30),
                    torch.cuda.max_memory_allocated(head_dev) / (1 << 30),
                )
            s2, sr2, sin2, u2, rot2, sq2 = quantize_head_projection_bank(
                w2_h,
                layer_idx=layer.layer_idx,
                head_idx=h,
                role="w2",
                code=code_w2,
                rot_in_max=rot_in_max,
                beam=beam,
                starts=starts,
                hc_provider=w2_provider,
                gptaq_alpha=gptaq_alpha,
                damp=damp,
                gptaq_damp=gptaq_damp,
                gptaq_max_rel_shift=gptaq_max_rel_shift,
                compute_device=head_enc_dev,
                allow_cpu_encoder=allow_cpu_encoder,
                interop=interop,
            )
            t_w2_q_done = time.perf_counter()
            if head_dev.type == "cuda" and (h == 0 or h == h_cnt - 1 or (h % 4) == 0):
                logging.info(
                    "  [L%02d H%02d/%02d %s] head done in %.1fs (io=%.1f route=%.1f w13h=%.1f w13q=%.1f w2h=%.1f[fast=%s,gpu=%s] w2q=%.1f) | peak=%.2fG",
                    layer.layer_idx,
                    h + 1,
                    h_cnt,
                    head_dev,
                    t_w2_q_done - t_head_0,
                    t_io_done - t_head_0,
                    t_route_done - t_io_done,
                    t_w13_h_done - t_route_done,
                    t_w13_q_done - t_w13_h_done,
                    t_w2_h_done - t_w13_q_done,
                    w2_fast_used,
                    w2_on_gpu,
                    t_w2_q_done - t_w2_h_done,
                    torch.cuda.max_memory_allocated(head_dev) / (1 << 30),
                )
            if sensitivity_collector is not None:
                # Pick highest-traffic expert in this head for exact H-weighted 2-point sensitivity probing.
                # `.clone()` detaches storage so the full [E, N, K] BF16 bank is freed immediately!
                top_e = int(torch.argmax(counts).item()) if int(counts.sum().item()) > 0 else 0
                h13_probe, _ = _w13_hc_provider(top_e)
                sens_w13_w = w13_h[top_e].detach().cpu().clone()
                sens_w13_h = h13_probe.detach().cpu().clone()
                sens_w2_w = w2_h[top_e].detach().cpu().clone()
                if w2_provider is not None:
                    h2_probe, _ = w2_provider(top_e)
                    sens_w2_h = None if h2_probe is None else h2_probe.detach().cpu().clone()
        finally:
            if w13_s8 is not None:
                del w13_s8
            if eff13 is not None:
                del eff13
            if raw_eff13 is not None:
                del raw_eff13
            if sign13_dev is not None:
                del sign13_dev
            if h_w2_fast_sum is not None:
                del h_w2_fast_sum
            if h_w13_fast_cpu is not None:
                del h_w13_fast_cpu
        hw = Fitq2HeadWeights(
            code_w13=code_w13,
            unit_w13=u13,
            rot_in_w13=rot13,
            w13_streams=s13,
            w13_s_row=sr13,
            w13_sign_in=sin13,
            code_w2=code_w2,
            unit_w2=u2,
            rot_in_w2=rot2,
            w2_streams=s2,
            w2_s_row=sr2,
            w2_sign_in=sin2,
        )
        del routed, w13_h, w2_h, xq_head_dev
        return hw, sq13, sq2, dead_cnt, sens_w13_w, sens_w13_h, sens_w2_w, sens_w2_h

    per_head_results: list[
        Optional[
            tuple[
                Fitq2HeadWeights,
                float,
                float,
                int,
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
            ]
        ]
    ] = [None] * h_cnt

    if len(cuda_workers) > 1 and h_cnt > 1 and quant_head_fn is None:
        # Strict 1-worker-per-GPU dynamic work-stealing queue:
        # - Pre-warms CUDA contexts, comfyui-fitq C++/NVRTC runtimes, and Triton kernels on EVERY GPU sequentially.
        # - Disables global TF32 under `_TF32_SCOPE_LOCK` before launching workers and joins ALL started threads
        #   in `finally:` BEFORE restoring TF32 (even on KeyboardInterrupt).
        active_workers = cuda_workers[:h_cnt]
        _prewarm_fitq_cuda_runtime(active_workers, interop, beam=beam)
        if collect_w2:
            for wd in active_workers:
                _warmup_triton_grouped_int8_once(
                    wd,
                    2 * d_expert,
                    d_head,
                    num_experts=e_cnt,
                    out_dtype=comp_dtype,
                    warm_fused_swiglu7=True,
                )

        q_heads: queue.Queue[int] = queue.Queue()
        for h_i in range(h_cnt):
            q_heads.put(h_i)
        abort_ev = threading.Event()
        worker_errors: list[BaseException] = []
        err_lock = threading.Lock()

        def _gpu_worker(gpu_dev: torch.device) -> None:
            try:
                with torch.cuda.device(gpu_dev):
                    while not abort_ev.is_set():
                        try:
                            h_idx = q_heads.get_nowait()
                        except queue.Empty:
                            return
                        per_head_results[h_idx] = _run_one_head(h_idx, gpu_dev, gpu_dev)
            except BaseException as exc:
                abort_ev.set()
                with err_lock:
                    worker_errors.append(exc)

        with _TF32_SCOPE_LOCK:
            prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
            prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            started_threads: list[threading.Thread] = []
            try:
                threads = [
                    threading.Thread(target=_gpu_worker, args=(wd,), name=f"magi2-moe-gpu{wd.index}", daemon=True)
                    for wd in active_workers
                ]
                for t in threads:
                    t.start()
                    started_threads.append(t)
                for t in started_threads:
                    t.join()
            except BaseException:
                abort_ev.set()
                raise
            finally:
                for t in started_threads:
                    t.join()
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if worker_errors:
            raise worker_errors[0]
    else:
        # Match multi-GPU TF32 routing/SYRK precision deterministically on single GPU too!
        if dev.type == "cuda":
            with _TF32_SCOPE_LOCK:
                prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
                prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                try:
                    for h_i in range(h_cnt):
                        per_head_results[h_i] = _run_one_head(h_i, dev, enc_dev)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
                    torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        else:
            for h_i in range(h_cnt):
                per_head_results[h_i] = _run_one_head(h_i, dev, enc_dev)

    heads_out: list[Fitq2HeadWeights] = []
    sqnr13_vals: list[float] = []
    sqnr2_vals: list[float] = []
    dead_experts_total = 0
    sens_w13_weights: list[torch.Tensor] = []
    sens_w13_hessians: list[Optional[torch.Tensor]] = []
    sens_w2_weights: list[torch.Tensor] = []
    sens_w2_hessians: list[Optional[torch.Tensor]] = []

    for h_i in range(h_cnt):
        res_h = per_head_results[h_i]
        assert res_h is not None, f"Missing head result for head {h_i}"
        hw, sq13, sq2, dead_cnt, sw13_w, sw13_h, sw2_w, sw2_h = res_h
        heads_out.append(hw)
        sqnr13_vals.append(sq13)
        sqnr2_vals.append(sq2)
        dead_experts_total += dead_cnt
        if sw13_w is not None and sw2_w is not None:
            sens_w13_weights.append(sw13_w)
            sens_w13_hessians.append(sw13_h)
            sens_w2_weights.append(sw2_w)
            sens_w2_hessians.append(sw2_h)

    if sensitivity_collector is not None and sens_w13_weights:
        from .sensitivity_bpw import moe_bank_code_key, probe_moe_bank_sensitivity

        probe_dev = enc_dev if enc_dev is not None else dev
        sensitivity_collector[moe_bank_code_key(layer.layer_idx, "w13")] = probe_moe_bank_sensitivity(
            sens_w13_weights,
            sens_w13_hessians,
            total_heads=h_cnt,
            total_experts=e_cnt,
            n_out=2 * d_expert,
            k_in=d_head,
            rot_in_max=rot_in_max,
            beam=sensitivity_beam,
            device=probe_dev,
            interop=interop,
        )
        sensitivity_collector[moe_bank_code_key(layer.layer_idx, "w2")] = probe_moe_bank_sensitivity(
            sens_w2_weights,
            sens_w2_hessians,
            total_heads=h_cnt,
            total_experts=e_cnt,
            n_out=d_head,
            k_in=d_expert,
            rot_in_max=rot_in_max,
            beam=sensitivity_beam,
            device=probe_dev,
            interop=interop,
        )
        del sens_w13_weights, sens_w13_hessians, sens_w2_weights, sens_w2_hessians

    bank = FITQMHLMoEBank(heads_out, head_buffer_slots=1, interop=interop)
    moe.attach_fitq2_bank(bank)

    next_fp: list[Block0CalibrationSample] = []
    next_q: list[Block0CalibrationSample] = []
    if propagate_samples:
        for idx_s, s_q in enumerate(samples_q):
            ctx_q = s_q.make_ctx(dev)
            y_q = layer(
                s_q.hidden.to(device=dev, dtype=comp_dtype),
                s_q.rope.to(dev),
                ctx_q,
                local_attn_spec=s_q.local_attn_spec,
            ).detach().cpu()
            next_q.append(
                Block0CalibrationSample(
                    y_q,
                    s_q.rope,
                    s_q.modality,
                    s_q.valid,
                    s_q.sigma_video,
                    s_q.sigma_audio,
                    local_attn_spec=s_q.local_attn_spec,
                )
            )
            if not pure_ldlq:
                s_fp = samples_fp[idx_s]
                y_fp = y_fp_list[idx_s]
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

    metrics = {
        "layer_idx": float(layer.layer_idx),
        "dead_experts_shrunk": float(dead_experts_total),
        "mean_sqnr_w13_db": sum(sqnr13_vals) / max(1, len(sqnr13_vals)),
        "mean_sqnr_w2_db": sum(sqnr2_vals) / max(1, len(sqnr2_vals)),
    }
    return heads_out, next_fp, next_q, metrics


@torch.no_grad()
def eval_fitq2_moe_heads_multi_gpu(
    layer: Magi2TransformerLayer,
    heads: Sequence[Fitq2HeadWeights],
    moe_in_q_list: list[torch.Tensor],
    *,
    devices: Sequence[torch.device | str],
    comp_dtype: torch.dtype,
    interop: Optional[FitqInterop] = None,
) -> list[torch.Tensor]:
    """Evaluate quantized `FITQMHLMoEBank` across all calibration samples with 1 decode per head & multi-GPU parallelism."""
    interop = interop or get_fitq_interop()
    moe = layer.mlp.moe_mlp
    h_cnt = moe.num_heads
    e_cnt = moe.num_experts
    d_head = moe.d_head
    d_expert = moe.d_expert
    rw_cpu = moe.router.weight.detach().cpu().view(h_cnt, e_cnt, d_head)
    eb_cpu = moe.router.expert_bias.detach().cpu().view(h_cnt, e_cnt)

    out_heads = [
        torch.empty((int(mi.shape[0]), h_cnt, d_head), dtype=comp_dtype)
        for mi in moe_in_q_list
    ]
    resolved_devs: list[torch.device] = []
    seen_d: set[torch.device] = set()
    for d in devices:
        td = torch.device(d)
        if td.type == "cuda" and td.index is None and torch.cuda.is_available():
            td = torch.device("cuda", torch.cuda.current_device())
        if td not in seen_d:
            seen_d.add(td)
            resolved_devs.append(td)
    if not resolved_devs:
        resolved_devs = [torch.device("cpu")]

    cuda_workers = [d for d in resolved_devs if d.type == "cuda"]

    def _run_head_eval(h_idx: int, gdev: torch.device) -> None:
        hw_dev = heads[h_idx].to(gdev)
        rw_h = rw_cpu[h_idx].to(device=gdev)
        eb_h = eb_cpu[h_idx].to(device=gdev)
        pre_w13 = _decode_bank_s8_centered(
            hw_dev.code_w13, hw_dev.w13_streams, 2 * d_expert, d_head, interop
        )
        pre_w2 = _decode_bank_s8_centered(
            hw_dev.code_w2, hw_dev.w2_streams, d_head, d_expert, interop
        )
        try:
            for s_idx, mi_cpu in enumerate(moe_in_q_list):
                xh = mi_cpu.view(-1, h_cnt, d_head)[:, h_idx].to(device=gdev, dtype=comp_dtype)
                yh = execute_fitq2_head(
                    xh,
                    hw_dev,
                    rw_h,
                    eb_h,
                    top_k=moe.top_k,
                    route_scale=moe.route_scale,
                    score_func=moe.score_func,
                    route_norm=moe.route_norm,
                    norm_eps=moe.norm_eps,
                    swiglu_alpha=moe.swiglu_alpha,
                    swiglu_limit=moe.swiglu_limit,
                    swiglu_bias=moe.swiglu_bias,
                    interop=interop,
                    predecoded_w13=pre_w13,
                    predecoded_w2=pre_w2,
                )
                out_heads[s_idx][:, h_idx].copy_(yh.to(device="cpu", dtype=comp_dtype))
                del xh, yh
        finally:
            del pre_w13, pre_w2, hw_dev, rw_h, eb_h
            if gdev.type == "cuda":
                torch.cuda.empty_cache()

    if len(cuda_workers) > 1 and h_cnt > 1:
        active = cuda_workers[:h_cnt]
        _prewarm_fitq_cuda_runtime(active, interop, beam=32)
        for wd in active:
            _warmup_triton_grouped_int8_once(
                wd,
                2 * d_expert,
                d_head,
                num_experts=e_cnt,
                out_dtype=comp_dtype,
                warm_fused_swiglu7=True,
            )
            _warmup_triton_grouped_int8_once(
                wd,
                d_head,
                d_expert,
                num_experts=e_cnt,
                out_dtype=torch.float32,
                warm_fused_swiglu7=False,
            )
        q_h: queue.Queue[int] = queue.Queue()
        for hi in range(h_cnt):
            q_h.put(hi)
        abort_ev = threading.Event()
        errs: list[BaseException] = []
        err_l = threading.Lock()

        def _worker(gd: torch.device) -> None:
            try:
                with torch.cuda.device(gd):
                    while not abort_ev.is_set():
                        try:
                            hi = q_h.get_nowait()
                        except queue.Empty:
                            return
                        _run_head_eval(hi, gd)
            except BaseException as exc:
                abort_ev.set()
                with err_l:
                    errs.append(exc)

        threads = [
            threading.Thread(target=_worker, args=(wd,), name=f"magi2-eval-gpu{wd.index}", daemon=True)
            for wd in active
        ]
        started: list[threading.Thread] = []
        try:
            for t in threads:
                t.start()
                started.append(t)
            for t in started:
                t.join()
        except BaseException:
            abort_ev.set()
            raise
        finally:
            for t in started:
                t.join()
        if errs:
            raise errs[0]
    else:
        target_dev = resolved_devs[0]
        if target_dev.type == "cuda":
            with torch.cuda.device(target_dev):
                for hi in range(h_cnt):
                    _run_head_eval(hi, target_dev)
        else:
            for hi in range(h_cnt):
                _run_head_eval(hi, target_dev)

    return [oh.reshape(-1, h_cnt * d_head) for oh in out_heads]
