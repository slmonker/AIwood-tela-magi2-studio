# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Multi-Head Latent MoE module supporting Dense BF16, Resident FITQ2, and NVMe-Streamed FITQ2."""

from __future__ import annotations

import gc
from typing import Any, Optional

import torch
from torch import nn

from ..config import Magi2Config
from ..kernels.fitq2_moe_bank import FITQMHLMoEBank
from ..kernels.triton_grouped_int8 import route_head_tokens
from ..loader.lora import MoEHeadLoRAAdapter, get_active_lora_stack
from .mhc import (
    NUM_MODALITY,
    ForwardContext,
    GroupedLinear,
    ModalityRMSNorm,
    _slice_modality_sizes,
    rms_norm,
    run_linear_chunked_offload,
    swiglu7,
    swiglu7_pair,
)


_DENSE_MLP_EAGER_CHUNK_ROWS = 4096
_OOM_RETRY_WORKSPACE_CAP_BYTES = 256 << 20
_OOM_RETRY_DEFAULT_WORKSPACE_BYTES = 128 << 20


def _compute_oom_retry_workspace(prev_workspace_bytes: Optional[int]) -> int:
    """Compute an explicit, strictly reduced conservative workspace cap on GPU OOM retry (NEVER None!)."""
    if prev_workspace_bytes is None or int(prev_workspace_bytes) <= 0:
        return _OOM_RETRY_DEFAULT_WORKSPACE_BYTES
    return max(1, min(_OOM_RETRY_WORKSPACE_CAP_BYTES, int(prev_workspace_bytes) // 2))


def _run_bank_capture_oom(
    exec_fn: Any,
    bank_obj: Any,
    active_ws: Optional[int],
    *,
    use_autotune: bool,
    head_buffer_slots_override: Optional[int] = None,
    oom_fallback: bool = False,
    oom_retry_attempt: int = 0,
) -> tuple[Optional[torch.Tensor], bool]:
    """Execute `exec_fn` in an isolated frame so OOM traceback locals are released before caller recovery."""
    try:
        out = exec_fn(
            bank_obj,
            active_ws,
            use_autotune=use_autotune,
            head_buffer_slots_override=head_buffer_slots_override,
            oom_fallback=oom_fallback,
            oom_retry_attempt=oom_retry_attempt,
        )
        return out, False
    except torch.cuda.OutOfMemoryError:
        return None, True


class Magi2DenseMLP(nn.Module):
    def __init__(self, config: Magi2Config, num_modality: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.swiglu_layout = config.swiglu_layout
        self.swiglu_alpha = config.swiglu_alpha
        self.swiglu_limit = config.swiglu_limit
        self.swiglu_bias = config.swiglu_bias
        self.pre_norm = ModalityRMSNorm(
            config.hidden_size, num_modality, weight_bias=config.rms_norm_weight_bias
        )
        self.gate_up_proj = GroupedLinear(
            config.hidden_size, 2 * config.intermediate_size, num_modality, dtype=dtype
        )
        self.down_proj = GroupedLinear(
            config.intermediate_size, config.hidden_size, num_modality, dtype=dtype
        )

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        rows = int(x.shape[0])
        if rows <= _DENSE_MLP_EAGER_CHUNK_ROWS:
            x_norm = self.pre_norm(x, ctx.sizes)
            h = swiglu7(
                self.gate_up_proj(x_norm, ctx.sizes),
                layout=self.swiglu_layout,
                alpha=self.swiglu_alpha,
                limit=self.swiglu_limit,
                bias=self.swiglu_bias,
                out_dtype=x.dtype,
            )
            return self.down_proj(h, ctx.sizes)

        # Row-chunked eager execution bounds Flagship 57k-token FP32 SwiGLU7 temporaries from ~21 GiB to ~1.5 GiB!
        out = torch.empty_like(x)
        for r0 in range(0, rows, _DENSE_MLP_EAGER_CHUNK_ROWS):
            r1 = min(r0 + _DENSE_MLP_EAGER_CHUNK_ROWS, rows)
            blk_sizes = _slice_modality_sizes(ctx.sizes, r0, r1)
            x_norm = self.pre_norm(x[r0:r1], blk_sizes)
            gu = self.gate_up_proj(x_norm, blk_sizes)
            del x_norm
            h = swiglu7(
                gu,
                layout=self.swiglu_layout,
                alpha=self.swiglu_alpha,
                limit=self.swiglu_limit,
                bias=self.swiglu_bias,
                out_dtype=x.dtype,
            )
            del gu
            out[r0:r1] = self.down_proj(h, blk_sizes)
            del h
        return out

    def forward_activation_offload(
        self,
        x_cpu: torch.Tensor,
        ctx: ForwardContext,
        exec_device: torch.device,
        *,
        chunk_rows: int = 1024,
    ) -> torch.Tensor:
        """Per-modality chunked Dense MLP on `exec_device` keeping Flagship `mm_layers` + SwiGLU7 under ~1 GiB VRAM."""
        rows = int(x_cpu.shape[0])
        out_dtype = x_cpu.dtype
        out_cpu = torch.empty((rows, x_cpu.shape[1]), device="cpu", dtype=out_dtype)
        if rows == 0:
            return out_cpu

        is_mm = isinstance(self.gate_up_proj, GroupedLinear) and self.gate_up_proj.num_modality > 1
        lora_stack = get_active_lora_stack()
        gu_lora_path = getattr(self.gate_up_proj, "_lora_path", None)
        dn_lora_path = getattr(self.down_proj, "_lora_path", None)
        with torch.inference_mode(False), torch.no_grad():
            pn_w = None
            try:
                pn_w = self.pre_norm.weight.detach().to(device=exec_device)
                if is_mm:
                    assert isinstance(self.gate_up_proj, GroupedLinear) and isinstance(self.down_proj, GroupedLinear)
                    gu_w3 = (
                        None
                        if self.gate_up_proj.modality_weights is not None
                        else self.gate_up_proj.weight.detach().view(
                            self.gate_up_proj.num_modality, self.gate_up_proj.out_features, self.gate_up_proj.in_features
                        )
                    )
                    dn_w3 = (
                        None
                        if self.down_proj.modality_weights is not None
                        else self.down_proj.weight.detach().view(
                            self.down_proj.num_modality, self.down_proj.out_features, self.down_proj.in_features
                        )
                    )
                    gu_lctx = (
                        lora_stack.stage_linear_on_device(gu_lora_path, exec_device)
                        if (lora_stack is not None and gu_lora_path)
                        else None
                    )
                    dn_lctx = (
                        lora_stack.stage_linear_on_device(dn_lora_path, exec_device)
                        if (lora_stack is not None and dn_lora_path)
                        else None
                    )
                    staged_gu = gu_lctx.__enter__() if gu_lctx is not None else None
                    staged_dn = dn_lctx.__enter__() if dn_lctx is not None else None
                    try:
                        cursor = 0
                        for m_idx, m_sz in enumerate(ctx.sizes):
                            if m_sz <= 0:
                                continue
                            gu_m = None
                            dn_m = None
                            try:
                                gu_src = self.gate_up_proj.modality_weights[m_idx] if self.gate_up_proj.modality_weights is not None else gu_w3[m_idx]
                                dn_src = self.down_proj.modality_weights[m_idx] if self.down_proj.modality_weights is not None else dn_w3[m_idx]
                                gu_m = gu_src.detach().to(device=exec_device)
                                dn_m = dn_src.detach().to(device=exec_device)
                                for off in range(0, m_sz, chunk_rows):
                                    r0 = cursor + off
                                    r1 = min(r0 + chunk_rows, cursor + m_sz)
                                    blk_sizes = _slice_modality_sizes(ctx.sizes, r0, r1)
                                    xb = x_cpu[r0:r1].to(device=exec_device)
                                    xn = rms_norm(
                                        xb,
                                        pn_w,
                                        blk_sizes if self.pre_norm.num_modality > 1 else [r1 - r0],
                                        self.pre_norm.eps,
                                        out_dtype,
                                        weight_bias=self.pre_norm.weight_bias,
                                    )
                                    gu = torch.nn.functional.linear(xn, gu_m)
                                    if lora_stack is not None and staged_gu:
                                        lora_stack.apply_linear_inplace(
                                            gu,
                                            xn,
                                            gu_lora_path,
                                            modality_idx=m_idx,
                                            num_modality=self.gate_up_proj.num_modality,
                                            staged_adapters=staged_gu,
                                        )
                                    del xb, xn
                                    h = swiglu7(
                                        gu,
                                        layout=self.swiglu_layout,
                                        alpha=self.swiglu_alpha,
                                        limit=self.swiglu_limit,
                                        bias=self.swiglu_bias,
                                        out_dtype=out_dtype,
                                    )
                                    del gu
                                    yb = torch.nn.functional.linear(h, dn_m)
                                    if lora_stack is not None and staged_dn:
                                        lora_stack.apply_linear_inplace(
                                            yb,
                                            h,
                                            dn_lora_path,
                                            modality_idx=m_idx,
                                            num_modality=self.down_proj.num_modality,
                                            staged_adapters=staged_dn,
                                        )
                                    out_cpu[r0:r1].copy_(yb.to("cpu"))
                                    del h, yb
                            finally:
                                gu_m = None
                                dn_m = None
                            cursor += m_sz
                    finally:
                        if dn_lctx is not None:
                            dn_lctx.__exit__(None, None, None)
                        if gu_lctx is not None:
                            gu_lctx.__exit__(None, None, None)
                else:
                    # Single-modality dense layer (e.g. Refiner layers 2..27, possibly Fitq2LinearModule!)
                    gu_orig = dn_orig = None
                    try:
                        for t in list(self.gate_up_proj.parameters()) + list(self.gate_up_proj.buffers()):
                            if t is not None:
                                gu_orig = t.device
                                break
                        for t in list(self.down_proj.parameters()) + list(self.down_proj.buffers()):
                            if t is not None:
                                dn_orig = t.device
                                break
                        if gu_orig is None or gu_orig != exec_device:
                            self.gate_up_proj.to(exec_device)
                        if dn_orig is None or dn_orig != exec_device:
                            self.down_proj.to(exec_device)
                        for r0 in range(0, rows, chunk_rows):
                            r1 = min(r0 + chunk_rows, rows)
                            blk_sizes = _slice_modality_sizes(ctx.sizes, r0, r1)
                            xb = x_cpu[r0:r1].to(device=exec_device)
                            xn = rms_norm(
                                xb,
                                pn_w,
                                blk_sizes if self.pre_norm.num_modality > 1 else [r1 - r0],
                                self.pre_norm.eps,
                                out_dtype,
                                weight_bias=self.pre_norm.weight_bias,
                            )
                            gu = self.gate_up_proj(xn)
                            del xb, xn
                            h = swiglu7(
                                gu,
                                layout=self.swiglu_layout,
                                alpha=self.swiglu_alpha,
                                limit=self.swiglu_limit,
                                bias=self.swiglu_bias,
                                out_dtype=out_dtype,
                            )
                            del gu
                            yb = self.down_proj(h)
                            out_cpu[r0:r1].copy_(yb.to("cpu"))
                            del h, yb
                    finally:
                        if gu_orig is not None and gu_orig != exec_device:
                            self.gate_up_proj.to(gu_orig)
                        if dn_orig is not None and dn_orig != exec_device:
                            self.down_proj.to(dn_orig)
            finally:
                pn_w = None
        return out_cpu


class MultiHeadMoE(nn.Module):
    """Routed Multi-Head Latent MoE (`H` independent routing heads × `E` experts/head).

    Routed expert weights may be supplied in three ways:
      1. Attached `self._fitq2_bank` (`FITQMHLMoEBank`) — resident FITQ 2.0 execution.
      2. Attached `self._layer_streamer` (with `acquire_layer(layer_idx)`) — NVMe-streamed FITQ 2.0.
      3. Dense `self.W_gate_up` `[H*E, 2*I, D]` & `self.W_down` `[H*E, D, I]` — exact BF16/FP32 reference.
    """

    def __init__(
        self,
        config: Magi2Config,
        layer_idx: int,
        *,
        allocate_dense_experts: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        moe = config.moe
        self.layer_idx = layer_idx
        self.num_heads = moe.num_heads
        self.num_experts = moe.num_experts
        self.top_k = moe.top_k
        self.route_scale = moe.route_scale
        self.score_func = moe.score_func
        self.route_norm = moe.route_norm
        self.norm_eps = moe.norm_eps
        self.d_head = config.moe_d_head
        self.d_expert = moe.expert_intermediate_size
        self.swiglu_alpha = config.swiglu_alpha
        self.swiglu_limit = config.swiglu_limit
        self.swiglu_bias = config.swiglu_bias

        total_e = self.num_heads * self.num_experts
        self.router = nn.Module()
        rw = torch.empty(total_e, self.d_head, dtype=torch.float32)
        if rw.device.type != "meta":
            nn.init.normal_(rw, mean=0.0, std=0.02)
        self.router.weight = nn.Parameter(rw)
        self.router.register_buffer("expert_bias", torch.zeros(total_e, dtype=torch.float32))

        if allocate_dense_experts:
            w13 = torch.empty(total_e, 2 * self.d_expert, self.d_head, dtype=dtype)
            w2 = torch.empty(total_e, self.d_head, self.d_expert, dtype=dtype)
            if w13.device.type != "meta":
                nn.init.normal_(w13, mean=0.0, std=0.02)
                nn.init.normal_(w2, mean=0.0, std=0.02)
            self.W_gate_up: Optional[nn.Parameter] = nn.Parameter(w13)
            self.W_down: Optional[nn.Parameter] = nn.Parameter(w2)
        else:
            self.register_parameter("W_gate_up", None)
            self.register_parameter("W_down", None)

        self._fitq2_bank: Optional[FITQMHLMoEBank] = None
        self._layer_streamer: Optional[Any] = None
        self._gpu_cache: Optional[Any] = None
        self._runtime_policy: Optional[Any] = None
        self._head_parallel_executor: Optional[Any] = None

    def attach_fitq2_bank(self, bank: FITQMHLMoEBank) -> None:
        """Bind a resident FITQ 2.0 3D expert bank and release any dense expert weights."""
        self._fitq2_bank = bank
        self._layer_streamer = None
        self.register_parameter("W_gate_up", None)
        self.register_parameter("W_down", None)

    def attach_streamer(self, streamer: Any) -> None:
        """Bind an NVMe/RAM layer streamer (implements `acquire_layer(layer_idx)` context manager)."""
        self._layer_streamer = streamer
        self._fitq2_bank = None
        self.register_parameter("W_gate_up", None)
        self.register_parameter("W_down", None)

    def attach_gpu_cache(self, gpu_cache: Optional[Any]) -> None:
        """Bind an optional per-model static GPU VRAM packed layer cache (High-VRAM path only)."""
        self._gpu_cache = gpu_cache

    def attach_runtime_policy(self, policy: Optional[Any]) -> None:
        """Bind the resolved `Magi2RuntimePolicy` governing workspace & autotune (None/legacy -> default)."""
        self._runtime_policy = policy

    def attach_head_parallel_executor(self, executor: Optional[Any]) -> None:
        """Bind an optional single-process multi-GPU `HeadParallelMoEExecutor` (None in single-GPU mode)."""
        self._head_parallel_executor = executor

    def _forward_dense(
        self,
        x_heads: torch.Tensor,
        head_loras: Optional[dict[int, MoEHeadLoRAAdapter]] = None,
    ) -> torch.Tensor:
        if self.W_gate_up is None or self.W_down is None:
            raise RuntimeError(
                f"Layer {self.layer_idx} MultiHeadMoE has neither dense weights, FITQ2 bank, nor streamer attached"
            )
        s_len, h_cnt, d = x_heads.shape
        e_cnt = self.num_experts
        rw = self.router.weight.view(h_cnt, e_cnt, d)
        eb = self.router.expert_bias.view(h_cnt, e_cnt)
        out = torch.zeros((s_len, h_cnt, d), device=x_heads.device, dtype=torch.float32)

        for h in range(h_cnt):
            x_h = x_heads[:, h]
            hl = head_loras.get(h) if head_loras else None
            hl_dev = hl.to(x_heads.device) if hl is not None else None
            gather_ids, probs_sorted, offsets = route_head_tokens(
                x_h,
                rw[h],
                eb[h],
                top_k=self.top_k,
                route_scale=self.route_scale,
                score_func=self.score_func,
                route_norm=self.route_norm,
                norm_eps=self.norm_eps,
            )
            if int(offsets[-1].item()) == 0:
                continue
            counts = offsets.diff().tolist()
            off_list = offsets.tolist()
            x_sorted = x_h.index_select(0, gather_ids.long())
            y_sorted = torch.empty((x_sorted.shape[0], d), device=x_heads.device, dtype=torch.float32)
            base_e = h * e_cnt
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                st, en = off_list[e], off_list[e + 1]
                rows = x_sorted[st:en]
                w13 = self.W_gate_up[base_e + e].to(device=x_heads.device, dtype=rows.dtype)
                w2 = self.W_down[base_e + e].to(device=x_heads.device, dtype=rows.dtype)
                gu = torch.matmul(rows, w13.t())
                if hl_dev is not None and hl_dev.has_w13:
                    for ba in hl_dev.w13_batched:
                        from ..loader.lora import _add_single_2d_lora
                        _add_single_2d_lora(gu, rows, ba.lora_a[e], ba.lora_b[e], ba.scale, ba.out_slice)
                    sp13 = hl_dev.w13_sparse.get(e)
                    if sp13:
                        from ..loader.lora import _add_single_2d_lora
                        for ad in sp13:
                            _add_single_2d_lora(gu, rows, ad.lora_a, ad.lora_b, ad.scale, ad.out_slice)
                g_part, u_part = gu.chunk(2, dim=-1)
                act = swiglu7_pair(
                    g_part, u_part, alpha=self.swiglu_alpha, limit=self.swiglu_limit, bias=self.swiglu_bias
                ).to(rows.dtype)
                ye = torch.matmul(act, w2.t()).float()
                if hl_dev is not None and hl_dev.has_w2:
                    for ba in hl_dev.w2_batched:
                        from ..loader.lora import _add_single_2d_lora
                        _add_single_2d_lora(ye, act, ba.lora_a[e], ba.lora_b[e], ba.scale, ba.out_slice)
                    sp2 = hl_dev.w2_sparse.get(e)
                    if sp2:
                        from ..loader.lora import _add_single_2d_lora
                        for ad in sp2:
                            _add_single_2d_lora(ye, act, ad.lora_a, ad.lora_b, ad.scale, ad.out_slice)
                y_sorted[st:en] = ye
            out[:, h].index_add_(0, gather_ids.long(), y_sorted * probs_sorted[:, None])
        return out.to(x_heads.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s_len = x.shape[0]
        x_heads = x.view(s_len, self.num_heads, self.d_head)
        lora_stack = get_active_lora_stack()
        head_loras = lora_stack.get_moe_layer(self.layer_idx) if lora_stack is not None else None
        policy = self._runtime_policy
        is_high_vram = bool(policy is not None and getattr(policy, "high_vram", False))
        ws_bytes: Optional[int] = getattr(policy, "workspace_bytes", None) if is_high_vram else None
        use_autotune = bool(getattr(policy, "gemm_autotune", False)) if is_high_vram else False
        moe_execution_mode = getattr(policy, "moe_execution_mode", "token_major") if policy is not None else "token_major"
        expert_group_size = getattr(policy, "expert_group_size", "auto") if policy is not None else "auto"
        decode_granularity = getattr(policy, "decode_granularity", "auto") if policy is not None else "auto"
        expert_double_buffer = bool(getattr(policy, "expert_double_buffer", False)) if policy is not None else False

        hp_exec = self._head_parallel_executor
        use_hp = bool(hp_exec is not None and hp_exec.is_active)

        def _exec_bank(
            bank_obj: Any,
            active_ws: Optional[int],
            *,
            use_autotune: bool = use_autotune,
            head_buffer_slots_override: Optional[int] = None,
            oom_fallback: bool = False,
            oom_retry_attempt: int = 0,
        ) -> torch.Tensor:
            if use_hp:
                return hp_exec.forward(
                    bank_obj,
                    x_heads,
                    self.router.weight,
                    self.router.expert_bias,
                    top_k=self.top_k,
                    route_scale=self.route_scale,
                    score_func=self.score_func,
                    route_norm=self.route_norm,
                    norm_eps=self.norm_eps,
                    swiglu_alpha=self.swiglu_alpha,
                    swiglu_limit=self.swiglu_limit,
                    swiglu_bias=self.swiglu_bias,
                    max_activation_bytes=active_ws,
                    head_loras=head_loras,
                    gemm_autotune=use_autotune,
                    head_buffer_slots_override=head_buffer_slots_override,
                    oom_fallback=oom_fallback,
                    oom_retry_attempt=oom_retry_attempt,
                    moe_execution_mode=moe_execution_mode,
                    expert_group_size=expert_group_size,
                    decode_granularity=decode_granularity,
                    expert_double_buffer=False if oom_fallback else expert_double_buffer,
                )
            return bank_obj.forward(
                x_heads,
                self.router.weight,
                self.router.expert_bias,
                top_k=self.top_k,
                route_scale=self.route_scale,
                score_func=self.score_func,
                route_norm=self.route_norm,
                norm_eps=self.norm_eps,
                swiglu_alpha=self.swiglu_alpha,
                swiglu_limit=self.swiglu_limit,
                swiglu_bias=self.swiglu_bias,
                max_activation_bytes=active_ws,
                head_loras=head_loras,
                gemm_autotune=use_autotune,
                head_buffer_slots_override=head_buffer_slots_override,
                moe_execution_mode=moe_execution_mode,
                expert_group_size=expert_group_size,
                decode_granularity=decode_granularity,
                expert_double_buffer=False if oom_fallback else expert_double_buffer,
            )

        gpu_cache = self._gpu_cache if is_high_vram else None

        def _release_vram_after_oom(*, shrink_to: Optional[int] = None, clear_all: bool = False) -> None:
            if gpu_cache is not None:
                if clear_all:
                    # Always clear unconditionally so any concurrent in-flight admissions are invalidated via generation!
                    gpu_cache.clear()
                elif shrink_to is not None:
                    gpu_cache.shrink(max(0, int(shrink_to)))
                if self._layer_streamer is not None and hasattr(self._layer_streamer, "set_gpu_cached_layers"):
                    self._layer_streamer.set_gpu_cached_layers(gpu_cache.cached_layer_ids)
            gc.collect()
            if use_hp:
                hp_exec.empty_all_cuda_caches()
            else:
                try:
                    torch.cuda.empty_cache()
                except RuntimeError:
                    pass

        oom_fallback_active = False
        oom_retry_attempt = 0
        oom_slots_override: Optional[int] = None

        # High-VRAM fast path: check complete-layer GPU packed cache BEFORE touching NVMe/RAM streamer!
        if gpu_cache is not None and x.device == gpu_cache.device:
            cached_bank = gpu_cache.get_layer(self.layer_idx)
            if cached_bank is not None:
                if self._layer_streamer is not None and hasattr(self._layer_streamer, "notify_gpu_cache_hit"):
                    self._layer_streamer.notify_gpu_cache_hit(self.layer_idx)
                out, hit_oom = _run_bank_capture_oom(
                    _exec_bank, cached_bank, ws_bytes, use_autotune=use_autotune
                )
                # Drop local reference to cached_bank OUTSIDE the except scope BEFORE shrinking/empty_cache!
                cached_bank = None
                if not hit_oom:
                    assert out is not None
                    return out.reshape(s_len, self.num_heads * self.d_head)

                retry_ws = _compute_oom_retry_workspace(ws_bytes)
                _release_vram_after_oom(shrink_to=max(0, gpu_cache.used_bytes // 2))
                ws_bytes = retry_ws
                use_autotune = False
                oom_fallback_active = True
                oom_retry_attempt += 1
                oom_slots_override = 1

                # Re-check if our own layer survived shrinking; if evicted, fall through to streamer/resident cleanly!
                cached_after = gpu_cache.get_layer(self.layer_idx)
                if cached_after is not None:
                    out, retry_oom = _run_bank_capture_oom(
                        _exec_bank,
                        cached_after,
                        retry_ws,
                        use_autotune=False,
                        head_buffer_slots_override=1,
                        oom_fallback=True,
                        oom_retry_attempt=oom_retry_attempt,
                    )
                    cached_after = None
                    if not retry_oom:
                        assert out is not None
                        return out.reshape(s_len, self.num_heads * self.d_head)
                    _release_vram_after_oom(clear_all=True)
                    ws_bytes = _compute_oom_retry_workspace(retry_ws)
                    oom_retry_attempt += 1

        if self._layer_streamer is not None:
            with self._layer_streamer.acquire_layer(self.layer_idx) as bank:
                run_bank: Any = bank
                if (
                    not oom_fallback_active
                    and gpu_cache is not None
                    and x.device == gpu_cache.device
                    and gpu_cache.is_planned(self.layer_idx)
                ):
                    admitted = gpu_cache.try_admit_layer(
                        self.layer_idx,
                        bank,
                        head_buffer_slots=bank.head_buffer_slots,
                        interop=bank.interop,
                    )
                    if admitted is not None:
                        run_bank = admitted
                        admitted = None
                        if hasattr(self._layer_streamer, "set_gpu_cached_layers"):
                            self._layer_streamer.set_gpu_cached_layers(gpu_cache.cached_layer_ids)
                out, hit_oom = _run_bank_capture_oom(
                    _exec_bank,
                    run_bank,
                    ws_bytes,
                    use_autotune=use_autotune,
                    head_buffer_slots_override=oom_slots_override,
                    oom_fallback=oom_fallback_active,
                    oom_retry_attempt=oom_retry_attempt,
                )
                # Drop admitted/run_bank reference OUTSIDE the except scope BEFORE clearing cache & retrying!
                run_bank = None
                if hit_oom:
                    retry_ws = _compute_oom_retry_workspace(ws_bytes)
                    oom_retry_attempt += 1
                    _release_vram_after_oom(clear_all=True)
                    out = _exec_bank(
                        bank,
                        retry_ws,
                        use_autotune=False,
                        head_buffer_slots_override=1,
                        oom_fallback=True,
                        oom_retry_attempt=oom_retry_attempt,
                    )
                assert out is not None
        elif self._fitq2_bank is not None:
            run_bank = self._fitq2_bank
            if (
                not oom_fallback_active
                and gpu_cache is not None
                and x.device == gpu_cache.device
                and gpu_cache.is_planned(self.layer_idx)
            ):
                admitted = gpu_cache.try_admit_layer(
                    self.layer_idx,
                    run_bank,
                    head_buffer_slots=run_bank.head_buffer_slots,
                    interop=run_bank.interop,
                )
                if admitted is not None:
                    run_bank = admitted
                    admitted = None
            out, hit_oom = _run_bank_capture_oom(
                _exec_bank,
                run_bank,
                ws_bytes,
                use_autotune=use_autotune,
                head_buffer_slots_override=oom_slots_override,
                oom_fallback=oom_fallback_active,
                oom_retry_attempt=oom_retry_attempt,
            )
            # Release admitted/run_bank reference OUTSIDE the except scope BEFORE cache clear & retry!
            run_bank = None
            if hit_oom:
                retry_ws = _compute_oom_retry_workspace(ws_bytes)
                oom_retry_attempt += 1
                _release_vram_after_oom(clear_all=True)
                out = _exec_bank(
                    self._fitq2_bank,
                    retry_ws,
                    use_autotune=False,
                    head_buffer_slots_override=1,
                    oom_fallback=True,
                    oom_retry_attempt=oom_retry_attempt,
                )
            assert out is not None
        else:
            out = self._forward_dense(x_heads, head_loras=head_loras)
        return out.reshape(s_len, self.num_heads * self.d_head)

    def forward_activation_offload_inplace(
        self,
        x_moe_cpu: torch.Tensor,
        exec_device: torch.device,
        *,
        max_activation_bytes: int = 256 << 20,
    ) -> torch.Tensor:
        """Execute routed MoE 1 head at a time on `exec_device`, overwriting CPU `x_moe_cpu [S, H*D]` in-place."""
        s_len = int(x_moe_cpu.shape[0])
        if s_len == 0:
            return x_moe_cpu
        x_heads_cpu = x_moe_cpu.view(s_len, self.num_heads, self.d_head)
        lora_stack = get_active_lora_stack()
        head_loras = lora_stack.get_moe_layer(self.layer_idx) if lora_stack is not None else None
        policy = self._runtime_policy
        moe_execution_mode = getattr(policy, "moe_execution_mode", "token_major") if policy is not None else "token_major"
        expert_group_size = getattr(policy, "expert_group_size", "auto") if policy is not None else "auto"
        decode_granularity = getattr(policy, "decode_granularity", "auto") if policy is not None else "auto"
        expert_double_buffer = bool(getattr(policy, "expert_double_buffer", False)) if policy is not None else False
        hp_exec = self._head_parallel_executor
        use_hp = bool(hp_exec is not None and hp_exec.is_active)
        if self._layer_streamer is not None:
            with self._layer_streamer.acquire_layer(self.layer_idx) as bank:
                if use_hp:
                    hp_exec.forward_cpu_io_inplace(
                        bank,
                        x_heads_cpu,
                        self.router.weight,
                        self.router.expert_bias,
                        top_k=self.top_k,
                        route_scale=self.route_scale,
                        score_func=self.score_func,
                        route_norm=self.route_norm,
                        norm_eps=self.norm_eps,
                        swiglu_alpha=self.swiglu_alpha,
                        swiglu_limit=self.swiglu_limit,
                        swiglu_bias=self.swiglu_bias,
                        max_activation_bytes=max_activation_bytes,
                        head_loras=head_loras,
                        moe_execution_mode=moe_execution_mode,
                        expert_group_size=expert_group_size,
                        decode_granularity=decode_granularity,
                        expert_double_buffer=expert_double_buffer,
                    )
                else:
                    bank.forward_cpu_io_inplace(
                        x_heads_cpu,
                        self.router.weight,
                        self.router.expert_bias,
                        exec_device=exec_device,
                        top_k=self.top_k,
                        route_scale=self.route_scale,
                        score_func=self.score_func,
                        route_norm=self.route_norm,
                        norm_eps=self.norm_eps,
                        swiglu_alpha=self.swiglu_alpha,
                        swiglu_limit=self.swiglu_limit,
                        swiglu_bias=self.swiglu_bias,
                        max_activation_bytes=max_activation_bytes,
                        head_loras=head_loras,
                        moe_execution_mode=moe_execution_mode,
                        expert_group_size=expert_group_size,
                        decode_granularity=decode_granularity,
                        expert_double_buffer=expert_double_buffer,
                    )
        elif self._fitq2_bank is not None:
            if use_hp:
                hp_exec.forward_cpu_io_inplace(
                    self._fitq2_bank,
                    x_heads_cpu,
                    self.router.weight,
                    self.router.expert_bias,
                    top_k=self.top_k,
                    route_scale=self.route_scale,
                    score_func=self.score_func,
                    route_norm=self.route_norm,
                    norm_eps=self.norm_eps,
                    swiglu_alpha=self.swiglu_alpha,
                    swiglu_limit=self.swiglu_limit,
                    swiglu_bias=self.swiglu_bias,
                    max_activation_bytes=max_activation_bytes,
                    head_loras=head_loras,
                    moe_execution_mode=moe_execution_mode,
                    expert_group_size=expert_group_size,
                    decode_granularity=decode_granularity,
                    expert_double_buffer=expert_double_buffer,
                )
            else:
                self._fitq2_bank.forward_cpu_io_inplace(
                    x_heads_cpu,
                    self.router.weight,
                    self.router.expert_bias,
                    exec_device=exec_device,
                    top_k=self.top_k,
                    route_scale=self.route_scale,
                    score_func=self.score_func,
                    route_norm=self.route_norm,
                    norm_eps=self.norm_eps,
                    swiglu_alpha=self.swiglu_alpha,
                    swiglu_limit=self.swiglu_limit,
                    swiglu_bias=self.swiglu_bias,
                    max_activation_bytes=max_activation_bytes,
                    head_loras=head_loras,
                    moe_execution_mode=moe_execution_mode,
                    expert_group_size=expert_group_size,
                    decode_granularity=decode_granularity,
                    expert_double_buffer=expert_double_buffer,
                )
        else:
            # Dense BF16/FP32 reference fallback: process 1 head at a time on exec_device
            if self.W_gate_up is None or self.W_down is None:
                raise RuntimeError(
                    f"Layer {self.layer_idx} MultiHeadMoE has neither dense weights, FITQ2 bank, nor streamer attached"
                )
            e_cnt = self.num_experts
            d = self.d_head
            rw = self.router.weight.detach().view(self.num_heads, e_cnt, d)
            eb = self.router.expert_bias.detach().view(self.num_heads, e_cnt)
            with torch.inference_mode(False), torch.no_grad():
                for h in range(self.num_heads):
                    xh = rwh = ebh = yh = hl_dev = None
                    try:
                        hl = head_loras.get(h) if head_loras else None
                        hl_dev = hl.to(exec_device) if hl is not None else None
                        xh = x_heads_cpu[:, h].contiguous().to(device=exec_device)
                        rwh = rw[h].to(device=exec_device)
                        ebh = eb[h].to(device=exec_device)
                        gather_ids, probs_sorted, offsets = route_head_tokens(
                            xh,
                            rwh,
                            ebh,
                            top_k=self.top_k,
                            route_scale=self.route_scale,
                            score_func=self.score_func,
                            route_norm=self.route_norm,
                            norm_eps=self.norm_eps,
                        )
                        if int(offsets[-1].item()) == 0:
                            x_heads_cpu[:, h].zero_()
                            continue
                        counts = offsets.diff().tolist()
                        off_list = offsets.tolist()
                        x_sorted = xh.index_select(0, gather_ids.long())
                        y_sorted = torch.empty((x_sorted.shape[0], d), device=exec_device, dtype=torch.float32)
                        base_e = h * e_cnt
                        for e, cnt in enumerate(counts):
                            if cnt == 0:
                                continue
                            st, en = off_list[e], off_list[e + 1]
                            rows_e = x_sorted[st:en]
                            w13 = self.W_gate_up[base_e + e].to(device=exec_device, dtype=rows_e.dtype)
                            w2 = self.W_down[base_e + e].to(device=exec_device, dtype=rows_e.dtype)
                            gu = torch.matmul(rows_e, w13.t())
                            if hl_dev is not None and hl_dev.has_w13:
                                from ..loader.lora import _add_single_2d_lora
                                for ba in hl_dev.w13_batched:
                                    _add_single_2d_lora(gu, rows_e, ba.lora_a[e], ba.lora_b[e], ba.scale, ba.out_slice)
                                sp13 = hl_dev.w13_sparse.get(e)
                                if sp13:
                                    for ad in sp13:
                                        _add_single_2d_lora(gu, rows_e, ad.lora_a, ad.lora_b, ad.scale, ad.out_slice)
                            g_part, u_part = gu.chunk(2, dim=-1)
                            act = swiglu7_pair(
                                g_part, u_part, alpha=self.swiglu_alpha, limit=self.swiglu_limit, bias=self.swiglu_bias
                            ).to(rows_e.dtype)
                            ye = torch.matmul(act, w2.t()).float()
                            if hl_dev is not None and hl_dev.has_w2:
                                from ..loader.lora import _add_single_2d_lora
                                for ba in hl_dev.w2_batched:
                                    _add_single_2d_lora(ye, act, ba.lora_a[e], ba.lora_b[e], ba.scale, ba.out_slice)
                                sp2 = hl_dev.w2_sparse.get(e)
                                if sp2:
                                    for ad in sp2:
                                        _add_single_2d_lora(ye, act, ad.lora_a, ad.lora_b, ad.scale, ad.out_slice)
                            y_sorted[st:en] = ye
                            del w13, w2, gu, g_part, u_part, act, ye
                        yh = torch.zeros((s_len, d), device=exec_device, dtype=torch.float32)
                        yh.index_add_(0, gather_ids.long(), y_sorted * probs_sorted[:, None])
                        x_heads_cpu[:, h].copy_(yh.to(device="cpu", dtype=x_heads_cpu.dtype))
                        del x_sorted, y_sorted, gather_ids, probs_sorted, offsets
                    finally:
                        yh = xh = rwh = ebh = hl_dev = None
        return x_moe_cpu


class Magi2MoELayer(nn.Module):
    """Full MoE MLP block: `split_linear -> MultiHeadMoE -> merge_linear` + shared + modality-specific experts."""

    def __init__(
        self,
        config: Magi2Config,
        layer_idx: int,
        *,
        allocate_dense_experts: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        moe = config.moe
        mid = config.moe_input_width
        self.swiglu_layout = config.swiglu_layout
        self.swiglu_alpha = config.swiglu_alpha
        self.swiglu_limit = config.swiglu_limit
        self.swiglu_bias = config.swiglu_bias

        self.pre_norm = ModalityRMSNorm(
            hidden, NUM_MODALITY, weight_bias=config.rms_norm_weight_bias
        )
        self.split_linear = GroupedLinear(hidden, mid, num_modality=1, dtype=dtype)
        self.merge_linear = GroupedLinear(mid, hidden, num_modality=1, dtype=dtype)
        self.moe_mlp = MultiHeadMoE(
            config, layer_idx, allocate_dense_experts=allocate_dense_experts, dtype=dtype
        )

        shared = moe.shared_expert_intermediate_size
        specific = moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared, num_modality=1, dtype=dtype)
        self.shared_down_proj = GroupedLinear(shared, hidden, num_modality=1, dtype=dtype)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, num_modality=NUM_MODALITY, dtype=dtype)
        self.modality_down_proj = GroupedLinear(specific, hidden, num_modality=NUM_MODALITY, dtype=dtype)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x_norm = self.pre_norm(x, ctx.sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x_norm)))
        shared_act = swiglu7(
            self.shared_gate_up_proj(x_norm),
            layout=self.swiglu_layout,
            alpha=self.swiglu_alpha,
            limit=self.swiglu_limit,
            bias=self.swiglu_bias,
            out_dtype=x.dtype,
        )
        shared = self.shared_down_proj(shared_act)
        spec_act = swiglu7(
            self.modality_gate_up_proj(x_norm, ctx.sizes),
            layout=self.swiglu_layout,
            alpha=self.swiglu_alpha,
            limit=self.swiglu_limit,
            bias=self.swiglu_bias,
            out_dtype=x.dtype,
        )
        specific = self.modality_down_proj(spec_act, ctx.sizes)
        return routed + (shared + specific)

    def forward_activation_offload(
        self,
        x_cpu: torch.Tensor,
        ctx: ForwardContext,
        exec_device: torch.device,
        *,
        shared_chunk_rows: int = 2048,
        moe_workspace_bytes: int = 256 << 20,
    ) -> torch.Tensor:
        """Ultra-low-VRAM MoE block preserving exact `routed + (shared + specific)` with single CPU `x_moe_cpu` buffer."""
        rows = int(x_cpu.shape[0])
        out_dtype = x_cpu.dtype
        out_dim = int(x_cpu.shape[1])
        mid_dim = self.moe_mlp.num_heads * self.moe_mlp.d_head
        mlp_out_cpu = torch.empty((rows, out_dim), device="cpu", dtype=out_dtype)
        if rows == 0:
            return mlp_out_cpu
        x_moe_cpu = torch.empty((rows, mid_dim), device="cpu", dtype=out_dtype)

        with torch.inference_mode(False), torch.no_grad():
            # Stage 1: Single streaming pass over x_cpu computes pre_norm -> (shared + specific) -> mlp_out_cpu
            # AND split_linear -> x_moe_cpu (eliminates 672 MiB x_norm_cpu allocation!).
            pn_w = None
            mods_to_restore: list[tuple[nn.Module, torch.device]] = []
            try:
                pn_w = self.pre_norm.weight.detach().to(device=exec_device)
                for sub in (
                    self.split_linear,
                    self.shared_gate_up_proj,
                    self.shared_down_proj,
                    self.modality_gate_up_proj,
                    self.modality_down_proj,
                ):
                    orig_d = None
                    for t in list(sub.parameters()) + list(sub.buffers()):
                        if t is not None:
                            orig_d = t.device
                            break
                    if orig_d is not None and orig_d != exec_device:
                        mods_to_restore.append((sub, orig_d))
                        sub.to(exec_device)

                for r0 in range(0, rows, shared_chunk_rows):
                    r1 = min(r0 + shared_chunk_rows, rows)
                    blk_sizes = _slice_modality_sizes(ctx.sizes, r0, r1)
                    xb = x_cpu[r0:r1].to(device=exec_device)
                    xn = rms_norm(
                        xb,
                        pn_w,
                        blk_sizes,
                        self.pre_norm.eps,
                        out_dtype,
                        weight_bias=self.pre_norm.weight_bias,
                    )
                    del xb
                    sp_out = self.split_linear(xn)
                    x_moe_cpu[r0:r1].copy_(sp_out.to("cpu"))
                    del sp_out

                    sh_act = swiglu7(
                        self.shared_gate_up_proj(xn),
                        layout=self.swiglu_layout,
                        alpha=self.swiglu_alpha,
                        limit=self.swiglu_limit,
                        bias=self.swiglu_bias,
                        out_dtype=out_dtype,
                    )
                    sh_out = self.shared_down_proj(sh_act)
                    del sh_act

                    md_act = swiglu7(
                        self.modality_gate_up_proj(xn, blk_sizes),
                        layout=self.swiglu_layout,
                        alpha=self.swiglu_alpha,
                        limit=self.swiglu_limit,
                        bias=self.swiglu_bias,
                        out_dtype=out_dtype,
                    )
                    md_out = self.modality_down_proj(md_act, blk_sizes)
                    del md_act, xn
                    mlp_out_cpu[r0:r1].copy_((sh_out + md_out).to("cpu"))
                    del sh_out, md_out
            finally:
                pn_w = None
                for sub, orig_d in mods_to_restore:
                    sub.to(orig_d)
                mods_to_restore.clear()

            # Stage 2: Routed Multi-Head MoE (1 head at a time on GPU, overwriting x_moe_cpu in-place,
            # releasing MoE bank immediately on exit!).
            self.moe_mlp.forward_activation_offload_inplace(
                x_moe_cpu, exec_device, max_activation_bytes=moe_workspace_bytes
            )

            # Stage 3: Chunked merge_linear + exact parenthesized `routed + (shared + specific)`
            mg_orig = None
            try:
                for t in list(self.merge_linear.parameters()) + list(self.merge_linear.buffers()):
                    if t is not None:
                        mg_orig = t.device
                        break
                if mg_orig is None or mg_orig != exec_device:
                    self.merge_linear.to(exec_device)
                for r0 in range(0, rows, shared_chunk_rows):
                    r1 = min(r0 + shared_chunk_rows, rows)
                    xb = x_moe_cpu[r0:r1].to(device=exec_device)
                    routed_b = self.merge_linear(xb).to("cpu")
                    mlp_out_cpu[r0:r1].add_(routed_b)
                    del xb, routed_b
            finally:
                if mg_orig is not None and mg_orig != exec_device:
                    self.merge_linear.to(mg_orig)
            del x_moe_cpu
        return mlp_out_cpu
