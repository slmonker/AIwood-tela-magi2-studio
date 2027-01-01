# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Core primitives: Modality context, RMSNorm, GroupedLinear, SwiGLU7, and 4-stream mHC."""

from __future__ import annotations

import math
import threading
from typing import Callable, Optional

import torch
from torch import nn
import torch.nn.functional as F

from ..config import Magi2MHCConfig, SwigluLayout
from ..kernels.triton_mhc import (
    can_use_triton_mhc,
    triton_flagship_mhc_post,
    triton_flagship_mhc_pre,
)
from ..loader.lora import get_active_lora_stack


def _alloc_pinned_uint8(nbytes: int) -> torch.Tensor:
    return torch.empty((int(nbytes),), dtype=torch.uint8, pin_memory=True)


class PinnedBufferLease:
    """Exclusive handle to a pinned uint8 staging buffer checked out from `LeasedPinnedBufferPool`.

    Guarantees two overlapping executions never share the same pinned buffer. Calling
    `release(safe_to_reuse=True)` returns the backing buffer to the pool ONLY after the
    associated CUDA DMA events and CPU consumption have completed; `safe_to_reuse=False`
    drops the buffer so potentially in-flight DMA can never alias a subsequent caller.
    """

    __slots__ = ("_pool", "_key", "_backing", "tensor", "_released")

    def __init__(
        self,
        pool: "LeasedPinnedBufferPool",
        key: tuple[object, ...],
        backing: torch.Tensor,
        tensor: torch.Tensor,
    ) -> None:
        self._pool = pool
        self._key = key
        self._backing: Optional[torch.Tensor] = backing
        self.tensor: torch.Tensor = tensor
        self._released: bool = False

    @property
    def released(self) -> bool:
        return self._released

    def release(self, *, safe_to_reuse: bool = True) -> None:
        if self._released:
            return
        self._released = True
        backing = self._backing
        self._backing = None
        if safe_to_reuse and backing is not None:
            self._pool._checkin(self._key, backing)


class LeasedPinnedBufferPool:
    """Thread-safe exclusive checkout/return pool for pinned CPU staging buffers.

    Keyed by `(device_tag, slot_name, dtype)` (or arbitrary hashable key). Checked-out buffers
    are removed from the freelist until explicitly returned, eliminating cross-call aliasing
    during concurrent overlapping inference while preserving zero-realloc reuse in serialized runs.
    """

    def __init__(
        self,
        *,
        max_idle_per_key: int = 8,
        alloc_fn: Optional[Callable[[int], torch.Tensor]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._free: dict[tuple[object, ...], list[torch.Tensor]] = {}
        self._max_idle_per_key = max(1, int(max_idle_per_key))
        self._alloc_fn: Callable[[int], torch.Tensor] = alloc_fn or _alloc_pinned_uint8

    def checkout(
        self,
        key: tuple[object, ...],
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> Optional[PinnedBufferLease]:
        nbytes = int(dtype.itemsize)
        for d in shape:
            nbytes *= int(d)
        if nbytes <= 0:
            return None

        backing: Optional[torch.Tensor] = None
        with self._lock:
            freelist = self._free.get(key)
            if freelist:
                best_idx = -1
                best_sz = -1
                for i, buf in enumerate(freelist):
                    sz = int(buf.numel())
                    if sz >= nbytes and (best_idx < 0 or sz < best_sz):
                        best_idx = i
                        best_sz = sz
                if best_idx >= 0:
                    backing = freelist.pop(best_idx)
                elif len(freelist) >= self._max_idle_per_key:
                    # Drop one undersized idle buffer so capacity doesn't accumulate stale small blocks.
                    freelist.pop(0)

        if backing is None:
            try:
                backing = self._alloc_fn(nbytes)
            except RuntimeError:
                return None

        view = backing[:nbytes].view(dtype).view(shape)
        return PinnedBufferLease(self, key, backing, view)

    def _checkin(self, key: tuple[object, ...], backing: torch.Tensor) -> None:
        with self._lock:
            freelist = self._free.setdefault(key, [])
            if len(freelist) < self._max_idle_per_key:
                freelist.append(backing)

    def idle_count(self, key: Optional[tuple[object, ...]] = None) -> int:
        with self._lock:
            if key is not None:
                return len(self._free.get(key, ()))
            return sum(len(v) for v in self._free.values())

    def clear(self) -> None:
        with self._lock:
            self._free.clear()


_MHC_PIN_POOL = LeasedPinnedBufferPool(max_idle_per_key=8)

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3


class ForwardContext:
    """Modality-sorted permutation & slice lengths for a unified (video, audio, text) sequence."""

    def __init__(self, modality: torch.Tensor, valid: int) -> None:
        self.perm = torch.argsort(modality, stable=True)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = torch.bincount(modality.to(torch.long), minlength=NUM_MODALITY).tolist()
        self.valid = int(valid)


def rms_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    sizes: list[int],
    eps: float = 1e-6,
    out_dtype: Optional[torch.dtype] = None,
    weight_bias: float = 0.0,
) -> torch.Tensor:
    """FP32 RMSNorm supporting unscaled (`weight=None`), shared (`[dim]`), or per-modality (`[E*dim]`).

    `weight_bias=1.0` matches Preview/Refiner zero-centered `MultiModalityRMSNorm` (`weight + 1.0`),
    while `weight_bias=0.0` matches Flagship `RMSNorm` (`weight`).
    """
    target_dtype = out_dtype or x.dtype
    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is None:
        return t.to(target_dtype)
    w = weight.float().view(-1, x.shape[-1])
    if weight_bias != 0.0:
        w = w + float(weight_bias)
    if w.shape[0] > 1:
        if sum(sizes) != x.shape[0]:
            raise ValueError(f"Modality sizes {sizes} sum to {sum(sizes)} != rows {x.shape[0]}")
        rep = torch.tensor(sizes, device=x.device, dtype=torch.long)
        w = w.repeat_interleave(rep, dim=0, output_size=x.shape[0])
        w = w.view(x.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])
    return (t * w).to(target_dtype)


class ModalityRMSNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        num_modality: int = 1,
        out_dtype: Optional[torch.dtype] = None,
        eps: float = 1e-6,
        weight_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_modality = num_modality
        self.out_dtype = out_dtype
        self.eps = eps
        self.weight_bias = float(weight_bias)
        init_fn = torch.zeros if self.weight_bias != 0.0 else torch.ones
        self.weight = nn.Parameter(init_fn(num_modality * dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        return rms_norm(
            x, self.weight, sizes, self.eps, self.out_dtype or x.dtype, weight_bias=self.weight_bias
        )


class GroupedLinear(nn.Module):
    """Bias-free linear with optional per-modality weights `[num_modality * out, in]`.

    When `num_modality == 1`, `self.weight` can be either a dense `nn.Parameter` or a
    `comfy_kitchen` / `comfyui-fitq` `QuantizedTensor` (`FITQLayout`) dispatched transparently
    through `F.linear(x, self.weight)`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_modality: int = 1,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self._orig_shape = (num_modality * out_features, in_features)
        w = torch.empty(num_modality * out_features, in_features, dtype=dtype)
        if w.device.type != "meta":
            nn.init.normal_(w, mean=0.0, std=0.02)
        self.weight = nn.Parameter(w)
        self.modality_weights: nn.ParameterList | None = None
        self._lora_path: Optional[str] = None

    def set_quantized_weight(self, qweight: torch.Tensor) -> None:
        """Attach a `FITQLayout` `QuantizedTensor` (or dense tensor) cleanly."""
        self.weight = nn.Parameter(qweight, requires_grad=False)

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        return self.forward_with_weights(x, sizes, weight=self.weight, modality_weights=self.modality_weights)

    def forward_with_weights(
        self,
        x: torch.Tensor,
        sizes: Optional[list[int]] = None,
        *,
        weight: Optional[torch.Tensor] = None,
        modality_weights: Optional[list[torch.Tensor] | nn.ParameterList] = None,
    ) -> torch.Tensor:
        """Thread-safe functional forward using caller-supplied local device weights (never mutates module params)."""
        stack = get_active_lora_stack()
        w_use = self.weight if weight is None else weight
        mw_use = self.modality_weights if modality_weights is None else modality_weights
        if self.num_modality == 1:
            out = F.linear(x, w_use)
            if stack is not None and self._lora_path:
                stack.apply_linear_inplace(out, x, self._lora_path)
            return out
        if sizes is None:
            raise ValueError("GroupedLinear with num_modality > 1 requires modality slice sizes")
        if mw_use is not None:
            chunks = [
                F.linear(rows, mw_use[i])
                for i, rows in enumerate(x.split(sizes))
                if rows.shape[0]
            ]
            out = torch.cat(chunks, dim=0) if chunks else x.new_empty(0, self.out_features)
        else:
            w_view = w_use.view(self.num_modality, self.out_features, self.in_features)
            chunks = [
                F.linear(rows, w_view[i])
                for i, rows in enumerate(x.split(sizes))
                if rows.shape[0]
            ]
            out = torch.cat(chunks, dim=0) if chunks else x.new_empty(0, self.out_features)
        if stack is not None and self._lora_path:
            stack.apply_linear_inplace(out, x, self._lora_path, sizes=sizes, num_modality=self.num_modality)
        return out


def run_linear_chunked_offload(
    module: nn.Module,
    x_cpu: torch.Tensor,
    sizes: Optional[list[int]],
    exec_device: torch.device,
    *,
    chunk_rows: int = 2048,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute a CPU-resident `GroupedLinear`, `nn.Linear`, or `Fitq2LinearModule` on `exec_device` in bounded chunks.

    For multimodal `GroupedLinear` (`num_modality > 1`), stages ONLY ONE modality slice `weight[m]`
    onto `exec_device` at a time so Flagship 3-modality `mm_layers` stay under ~0.6 GiB weight VRAM.
    Uses initialized-to-None transactional cleanup and `torch.inference_mode(False)`.
    """
    rows = int(x_cpu.shape[0])
    if isinstance(module, GroupedLinear):
        out_features = module.out_features
        num_mod = module.num_modality
    elif isinstance(module, nn.Linear):
        out_features = module.out_features
        num_mod = 1
    elif hasattr(module, "weight_scale") and module.weight_scale is not None:
        out_features = int(module.weight_scale.shape[0])
        num_mod = 1
    else:
        raise TypeError(f"Unsupported linear module for chunked offload: {type(module).__name__}")

    res = out if out is not None else torch.empty((rows, out_features), device="cpu", dtype=x_cpu.dtype)
    if rows == 0:
        return res

    lora_stack = get_active_lora_stack()
    lora_path = getattr(module, "_lora_path", None)
    with torch.inference_mode(False), torch.no_grad():
        if num_mod == 1:
            if isinstance(module, (GroupedLinear, nn.Linear)) and not (
                hasattr(module.weight, "_qdata") and hasattr(module.weight, "_params")
            ):
                w_dev = None
                b_dev = None
                try:
                    w_dev = module.weight.detach().to(device=exec_device)
                    bias = getattr(module, "bias", None)
                    b_dev = None if bias is None else bias.detach().to(device=exec_device)
                    if lora_stack is not None and lora_path:
                        with lora_stack.stage_linear_on_device(lora_path, exec_device) as staged_lora:
                            for r0 in range(0, rows, chunk_rows):
                                r1 = min(r0 + chunk_rows, rows)
                                xb = x_cpu[r0:r1].to(device=exec_device)
                                yb = F.linear(xb, w_dev, b_dev)
                                if staged_lora:
                                    lora_stack.apply_linear_inplace(yb, xb, lora_path, staged_adapters=staged_lora)
                                res[r0:r1].copy_(yb.to(device="cpu", dtype=res.dtype))
                                del xb, yb
                    else:
                        for r0 in range(0, rows, chunk_rows):
                            r1 = min(r0 + chunk_rows, rows)
                            xb = x_cpu[r0:r1].to(device=exec_device)
                            yb = F.linear(xb, w_dev, b_dev)
                            res[r0:r1].copy_(yb.to(device="cpu", dtype=res.dtype))
                            del xb, yb
                finally:
                    w_dev = None
                    b_dev = None
                return res

            # Fitq2LinearModule or FITQLayout QuantizedTensor
            orig_dev = None
            try:
                for t in list(module.parameters()) + list(module.buffers()):
                    if t is not None:
                        orig_dev = t.device
                        break
                if orig_dev is None or orig_dev != exec_device:
                    module.to(exec_device)
                for r0 in range(0, rows, chunk_rows):
                    r1 = min(r0 + chunk_rows, rows)
                    xb = x_cpu[r0:r1].to(device=exec_device)
                    yb = module(xb)
                    res[r0:r1].copy_(yb.to(device="cpu", dtype=res.dtype))
                    del xb, yb
            finally:
                if orig_dev is not None and orig_dev != exec_device:
                    module.to(orig_dev)
            return res

        # Multimodal GroupedLinear (num_modality > 1): stage ONE modality slice at a time!
        assert isinstance(module, GroupedLinear)
        if sizes is None:
            raise ValueError("GroupedLinear with num_modality > 1 requires modality slice sizes")
        weight_3d = None if module.modality_weights is not None else module.weight.detach().view(
            module.num_modality, module.out_features, module.in_features
        )
        has_lora = lora_stack is not None and bool(lora_path) and bool(lora_stack.get_linear(lora_path))
        cursor = 0
        for m_idx, m_sz in enumerate(sizes):
            if m_sz <= 0:
                continue
            w_m = None
            try:
                w_src = module.modality_weights[m_idx] if module.modality_weights is not None else weight_3d[m_idx]
                w_m = w_src.detach().to(device=exec_device)
                if has_lora:
                    assert lora_stack is not None
                    with lora_stack.stage_linear_on_device(lora_path, exec_device) as staged_lora:
                        for off in range(0, m_sz, chunk_rows):
                            r0 = cursor + off
                            r1 = min(r0 + chunk_rows, cursor + m_sz)
                            xb = x_cpu[r0:r1].to(device=exec_device)
                            yb = F.linear(xb, w_m)
                            if staged_lora:
                                lora_stack.apply_linear_inplace(
                                    yb,
                                    xb,
                                    lora_path,
                                    modality_idx=m_idx,
                                    num_modality=module.num_modality,
                                    staged_adapters=staged_lora,
                                )
                            res[r0:r1].copy_(yb.to(device="cpu", dtype=res.dtype))
                            del xb, yb
                else:
                    for off in range(0, m_sz, chunk_rows):
                        r0 = cursor + off
                        r1 = min(r0 + chunk_rows, cursor + m_sz)
                        xb = x_cpu[r0:r1].to(device=exec_device)
                        yb = F.linear(xb, w_m)
                        res[r0:r1].copy_(yb.to(device="cpu", dtype=res.dtype))
                        del xb, yb
            finally:
                w_m = None
            cursor += m_sz
    return res


def swiglu7_pair(
    gate: torch.Tensor,
    linear: torch.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
    bias: float = 1.0,
) -> torch.Tensor:
    """Clamped SwiGLU (SwiGLU7) in FP32: `clamp_hi(g) * sigmoid(alpha * g) * (clamp(u, -L, L) + bias)`."""
    g = gate.float().clamp(max=limit)
    u = linear.float().clamp(min=-limit, max=limit)
    return g * torch.sigmoid(alpha * g) * (u + bias)


def swiglu7(
    x: torch.Tensor,
    *,
    layout: SwigluLayout = "chunked",
    alpha: float = 1.702,
    limit: float = 7.0,
    bias: float = 1.0,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Apply SwiGLU7 on either chunked (`[gate | linear]`, Flagship) or interleaved (`[::2], [1::2]`, Preview)."""
    if layout == "interleaved":
        gate, linear = x[..., ::2], x[..., 1::2]
    elif layout == "chunked":
        gate, linear = x.chunk(2, dim=-1)
    else:
        raise ValueError(f"Unsupported swiglu7 layout: {layout!r}")
    y = swiglu7_pair(gate, linear, alpha=alpha, limit=limit, bias=bias)
    return y if out_dtype is None else y.to(out_dtype)


def sinkhorn_knopp_from_logits(
    logits: torch.Tensor,
    *,
    num_iters: int = 20,
    eps: float = 1e-12,
    use_row_softmax_init: bool = False,
) -> torch.Tensor:
    """Project `[T, n, n]` logits onto doubly stochastic matrices via Sinkhorn-Knopp in FP32.

    - `use_row_softmax_init=True` matches Flagship `HyperConnection` (`softmax(dim=-1) + eps`).
    - `use_row_softmax_init=False` matches Preview `MHCHandler` (`exp(h - amax(dim=(-2,-1)))`).
    """
    h = logits.float()
    if use_row_softmax_init:
        m = torch.softmax(h, dim=-1) + eps
    else:
        m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
    for _ in range(num_iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    return m


_MHC_TOKEN_CHUNK = 4096


def _slice_modality_sizes(sizes: list[int], start: int, stop: int) -> list[int]:
    """Return per-modality token counts overlapping `[start, stop)` inside a modality-sorted sequence."""
    out: list[int] = []
    cur = 0
    for sz in sizes:
        lo = max(start, cur)
        hi = min(stop, cur + sz)
        out.append(max(0, hi - lo))
        cur += sz
    return out


class FlagshipHyperConnection(nn.Module):
    """Flagship MAGI-2 mHC wrapper (strict FP32, fused `proj` + `bias`, token-chunked for low VRAM)."""

    def __init__(
        self,
        num_stream: int,
        hidden_size: int,
        num_modality: int,
        *,
        sinkhorn_iters: int = 20,
        sinkhorn_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.n = num_stream
        self.c = hidden_size
        self.sinkhorn_iters = sinkhorn_iters
        self.sinkhorn_eps = sinkhorn_eps
        out_dim = 2 * num_stream + num_stream * num_stream
        self.proj = GroupedLinear(num_stream * hidden_size, out_dim, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.zeros(out_dim, dtype=torch.float32))

    def pre(
        self,
        s: torch.Tensor,
        ctx: ForwardContext,
        *,
        chunk_rows: Optional[int] = None,
        exec_device: Optional[torch.device] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        run_dev = s.device if exec_device is None else torch.device(exec_device)
        move = run_dev != s.device
        lora_stack = get_active_lora_stack()
        has_proj_lora = bool(
            lora_stack is not None
            and getattr(self.proj, "_lora_path", None)
            and lora_stack.get_linear(self.proj._lora_path)
        )
        if not move and not has_proj_lora and can_use_triton_mhc(s):
            proj_w = self.proj.weight
            proj_mw = list(self.proj.modality_weights) if self.proj.modality_weights is not None else None
            w_on_dev = (
                all(p.device == s.device for p in proj_mw)
                if proj_mw is not None
                else (proj_w is not None and proj_w.device == s.device)
            )
            if w_on_dev and self.bias.device == s.device:
                return triton_flagship_mhc_pre(
                    s,
                    proj_w,
                    proj_mw,
                    self.bias,
                    ctx.sizes,
                    self.proj.num_modality,
                    sinkhorn_iters=self.sinkhorn_iters,
                    sinkhorn_eps=self.sinkhorn_eps,
                )

        t, n, c = s.shape[0], self.n, s.shape[2]
        h_post = torch.empty((t, n), dtype=s.dtype, device=s.device)
        h_res = torch.empty((t, n, n), dtype=s.dtype, device=s.device)
        mixed = torch.empty((t, c), dtype=s.dtype, device=s.device)
        step = _MHC_TOKEN_CHUNK if chunk_rows is None else max(1, int(chunk_rows))

        # Use thread-local read-only weight copies on `run_dev` instead of mutating `self.proj.to(run_dev)`
        # in-place, making concurrent overlapping calls 100% race-free!
        proj_w: Optional[torch.Tensor] = None
        proj_mw: Optional[list[torch.Tensor]] = None
        bias_f: Optional[torch.Tensor] = None
        try:
            if move:
                if self.proj.modality_weights is not None:
                    proj_mw = [p.detach().to(device=run_dev) for p in self.proj.modality_weights]
                    proj_dt = proj_mw[0].dtype
                else:
                    proj_w = self.proj.weight.detach().to(device=run_dev)
                    proj_dt = proj_w.dtype
                bias_f = self.bias.detach().to(device=run_dev, dtype=torch.float32)
            else:
                proj_w = self.proj.weight
                proj_mw = list(self.proj.modality_weights) if self.proj.modality_weights is not None else None
                proj_dt = proj_mw[0].dtype if proj_mw is not None else proj_w.dtype
                bias_f = self.bias.float()

            use_pin = move and run_dev.type == "cuda" and t > 0
            s_lease: Optional[PinnedBufferLease] = None
            mix_lease: Optional[PinnedBufferLease] = None
            s_ev: Optional[torch.cuda.Event] = None
            mix_ev: Optional[torch.cuda.Event] = None
            s_dirty = False
            mix_dirty = False
            body_failed = False
            if use_pin:
                max_rows = min(step, t)
                dev_idx = run_dev.index if run_dev.index is not None else torch.cuda.current_device()
                dev_tag = f"cuda:{dev_idx}"
                s_lease = _MHC_PIN_POOL.checkout((dev_tag, "mhc_s", s.dtype), (max_rows, n, c), s.dtype)
                mix_lease = _MHC_PIN_POOL.checkout((dev_tag, "mhc_mix", s.dtype), (max_rows, c), s.dtype)
            try:
                for t0 in range(0, t, step):
                    t1 = min(t0 + step, t)
                    cur_n = t1 - t0
                    if s_lease is not None:
                        if s_ev is not None:
                            s_ev.synchronize()
                            s_ev = None
                            s_dirty = False
                        s_pin = s_lease.tensor[:cur_n]
                        s_pin.copy_(s[t0:t1])
                        s_dirty = True
                        s_blk = s_pin.to(device=run_dev, non_blocking=True)
                        _ev_s = torch.cuda.Event()
                        _ev_s.record(torch.cuda.current_stream(run_dev))
                        s_ev = _ev_s
                    elif move:
                        s_blk = s[t0:t1].to(device=run_dev)
                    else:
                        s_blk = s[t0:t1]
                    blk_sizes = _slice_modality_sizes(ctx.sizes, t0, t1) if self.proj.num_modality > 1 else [cur_n]
                    x = rms_norm(s_blk.flatten(1), None, [], 1e-6, torch.float32)
                    h = (
                        self.proj.forward_with_weights(
                            x.to(proj_dt), blk_sizes, weight=proj_w, modality_weights=proj_mw
                        ).float()
                        + bias_f
                    )
                    del x
                    pre, post, res = h.split([n, n, n * n], dim=-1)
                    m = sinkhorn_knopp_from_logits(
                        res.view(cur_n, n, n),
                        num_iters=self.sinkhorn_iters,
                        eps=self.sinkhorn_eps,
                        use_row_softmax_init=True,
                    )
                    h_post_b = (2.0 * torch.sigmoid(post)).to(s.dtype)
                    h_res_b = m.to(s.dtype)
                    mixed_b = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(s.dtype).float(), s_blk.float()).to(s.dtype)
                    if move:
                        if mix_lease is not None:
                            mix_pin = mix_lease.tensor[:cur_n]
                            mix_dirty = True
                            mix_pin.copy_(mixed_b, non_blocking=True)
                            _ev_mix = torch.cuda.Event()
                            _ev_mix.record(torch.cuda.current_stream(run_dev))
                            mix_ev = _ev_mix
                            h_post[t0:t1].copy_(h_post_b.to(device=s.device))
                            h_res[t0:t1].copy_(h_res_b.to(device=s.device))
                            mix_ev.synchronize()
                            mix_ev = None
                            mix_dirty = False
                            mixed[t0:t1].copy_(mix_pin)
                        else:
                            h_post[t0:t1].copy_(h_post_b.to(device=s.device))
                            h_res[t0:t1].copy_(h_res_b.to(device=s.device))
                            mixed[t0:t1].copy_(mixed_b.to(device=s.device))
                    else:
                        h_post[t0:t1] = h_post_b
                        h_res[t0:t1] = h_res_b
                        mixed[t0:t1] = mixed_b
                    del s_blk, h, pre, post, res, m, h_post_b, h_res_b, mixed_b
            except BaseException:
                body_failed = True
                raise
            finally:
                cleanup_sync_exc: Optional[BaseException] = None
                s_safe = not s_dirty
                if s_ev is not None:
                    try:
                        s_ev.synchronize()
                        s_safe = True
                    except Exception as exc:
                        s_safe = False
                        if cleanup_sync_exc is None:
                            cleanup_sync_exc = exc
                elif s_dirty:
                    try:
                        torch.cuda.current_stream(run_dev).synchronize()
                        s_safe = True
                    except Exception as exc:
                        s_safe = False
                        if cleanup_sync_exc is None:
                            cleanup_sync_exc = exc
                mix_safe = not mix_dirty
                if mix_ev is not None:
                    try:
                        mix_ev.synchronize()
                        mix_safe = True
                    except Exception as exc:
                        mix_safe = False
                        if cleanup_sync_exc is None:
                            cleanup_sync_exc = exc
                elif mix_dirty:
                    try:
                        torch.cuda.current_stream(run_dev).synchronize()
                        mix_safe = True
                    except Exception as exc:
                        mix_safe = False
                        if cleanup_sync_exc is None:
                            cleanup_sync_exc = exc
                if s_lease is not None:
                    s_lease.release(safe_to_reuse=s_safe)
                if mix_lease is not None:
                    mix_lease.release(safe_to_reuse=mix_safe)
                if cleanup_sync_exc is not None and not body_failed:
                    raise cleanup_sync_exc
        finally:
            bias_f = None
            proj_w = None
            proj_mw = None
        return h_post, h_res, mixed

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        if (
            can_use_triton_mhc(s, out, h_post, h_res)
            and out.dtype == torch.bfloat16
            and h_post.dtype == torch.bfloat16
            and h_res.dtype == torch.bfloat16
        ):
            return triton_flagship_mhc_post(s, out, h_post, h_res, inplace=False)
        t = s.shape[0]
        if t <= _MHC_TOKEN_CHUNK:
            spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
            return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)
        res_out = torch.empty_like(s)
        for t0 in range(0, t, _MHC_TOKEN_CHUNK):
            t1 = min(t0 + _MHC_TOKEN_CHUNK, t)
            spread = torch.einsum("tn,tc->tnc", h_post[t0:t1].float(), out[t0:t1].float())
            res_out[t0:t1] = (torch.einsum("tij,tjc->tic", h_res[t0:t1].float(), s[t0:t1].float()) + spread).to(s.dtype)
        return res_out

    @staticmethod
    def post_inplace_chunked(
        s: torch.Tensor,
        out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
        *,
        chunk_rows: int = 2048,
        exec_device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Overwrite `s [T, n, c]` in-place in bounded chunks (optionally accelerated chunk-by-chunk on `exec_device`)."""
        t, n, c = int(s.shape[0]), int(s.shape[1]), int(s.shape[2])
        run_dev = s.device if exec_device is None else torch.device(exec_device)
        move = run_dev != s.device
        if (
            not move
            and can_use_triton_mhc(s, out, h_post, h_res)
            and out.dtype == torch.bfloat16
            and h_post.dtype == torch.bfloat16
            and h_res.dtype == torch.bfloat16
        ):
            return triton_flagship_mhc_post(s, out, h_post, h_res, inplace=True)
        use_pin = move and run_dev.type == "cuda" and t > 0
        s_lease: Optional[PinnedBufferLease] = None
        out_lease: Optional[PinnedBufferLease] = None
        s_ev: Optional[torch.cuda.Event] = None
        out_ev: Optional[torch.cuda.Event] = None
        s_dirty = False
        out_dirty = False
        body_failed = False
        if use_pin:
            max_rows = min(chunk_rows, t)
            dev_idx = run_dev.index if run_dev.index is not None else torch.cuda.current_device()
            dev_tag = f"cuda:{dev_idx}"
            s_lease = _MHC_PIN_POOL.checkout((dev_tag, "mhc_s", s.dtype), (max_rows, n, c), s.dtype)
            out_lease = _MHC_PIN_POOL.checkout((dev_tag, "mhc_out", out.dtype), (max_rows, c), out.dtype)
        try:
            for t0 in range(0, t, chunk_rows):
                t1 = min(t0 + chunk_rows, t)
                cur_n = t1 - t0
                if move:
                    if s_lease is not None:
                        if s_ev is not None:
                            s_ev.synchronize()
                            s_ev = None
                            s_dirty = False
                        s_pin = s_lease.tensor[:cur_n]
                        s_pin.copy_(s[t0:t1])
                        s_dirty = True
                        s_b = s_pin.to(device=run_dev, non_blocking=True)
                        _ev_ps = torch.cuda.Event()
                        _ev_ps.record(torch.cuda.current_stream(run_dev))
                        s_ev = _ev_ps
                    else:
                        s_b = s[t0:t1].to(device=run_dev)
                    hr_b = h_res[t0:t1].to(device=run_dev)
                    res_f = torch.einsum("tij,tjc->tic", hr_b.float(), s_b.float())
                    del s_b, hr_b
                    hp_b = h_post[t0:t1].to(device=run_dev)
                    if out_lease is not None:
                        if out_ev is not None:
                            out_ev.synchronize()
                            out_ev = None
                            out_dirty = False
                        out_pin = out_lease.tensor[:cur_n]
                        out_pin.copy_(out[t0:t1])
                        out_dirty = True
                        out_b = out_pin.to(device=run_dev, non_blocking=True)
                        _ev_po = torch.cuda.Event()
                        _ev_po.record(torch.cuda.current_stream(run_dev))
                        out_ev = _ev_po
                    else:
                        out_b = out[t0:t1].to(device=run_dev)
                    res_f.add_(torch.einsum("tn,tc->tnc", hp_b.float(), out_b.float()))
                    del hp_b, out_b
                    updated = res_f.to(s.dtype)
                    del res_f
                    if s_lease is not None:
                        s_pin = s_lease.tensor[:cur_n]
                        # Blocking D2H on the same stream completes after s_b H2D and finishes before CPU copy.
                        s_pin.copy_(updated, non_blocking=False)
                        s_ev = None
                        s_dirty = False
                        s[t0:t1].copy_(s_pin)
                    else:
                        s[t0:t1].copy_(updated.to(device=s.device))
                    del updated
                else:
                    spread = torch.einsum("tn,tc->tnc", h_post[t0:t1].float(), out[t0:t1].float())
                    updated = (torch.einsum("tij,tjc->tic", h_res[t0:t1].float(), s[t0:t1].float()) + spread).to(s.dtype)
                    s[t0:t1].copy_(updated)
                    del spread, updated
        except BaseException:
            body_failed = True
            raise
        finally:
            cleanup_sync_exc: Optional[BaseException] = None
            s_safe = not s_dirty
            if s_ev is not None:
                try:
                    s_ev.synchronize()
                    s_safe = True
                except Exception as exc:
                    s_safe = False
                    if cleanup_sync_exc is None:
                        cleanup_sync_exc = exc
            elif s_dirty:
                try:
                    torch.cuda.current_stream(run_dev).synchronize()
                    s_safe = True
                except Exception as exc:
                    s_safe = False
                    if cleanup_sync_exc is None:
                        cleanup_sync_exc = exc
            out_safe = not out_dirty
            if out_ev is not None:
                try:
                    out_ev.synchronize()
                    out_safe = True
                except Exception as exc:
                    out_safe = False
                    if cleanup_sync_exc is None:
                        cleanup_sync_exc = exc
            elif out_dirty:
                try:
                    torch.cuda.current_stream(run_dev).synchronize()
                    out_safe = True
                except Exception as exc:
                    out_safe = False
                    if cleanup_sync_exc is None:
                        cleanup_sync_exc = exc
            if s_lease is not None:
                s_lease.release(safe_to_reuse=s_safe)
            if out_lease is not None:
                out_lease.release(safe_to_reuse=out_safe)
            if cleanup_sync_exc is not None and not body_failed:
                raise cleanup_sync_exc
        return s


def preview_mhc_pre_branch(
    s: torch.Tensor,
    ctx: ForwardContext,
    *,
    mhc_norm: ModalityRMSNorm,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    num_stream: int,
    matmul_scale: float,
    sinkhorn_iters: int = 20,
    sinkhorn_eps: float = 1e-12,
    chunk_rows: Optional[int] = None,
    exec_device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stateless Preview mHC pre-branch computation matching SandAI `MHCHandler` (token-chunked for low VRAM)."""
    t, n, c = s.shape[0], num_stream, s.shape[2]
    h_post = torch.empty((t, n), dtype=s.dtype, device=s.device)
    h_res = torch.empty((t, n, n), dtype=s.dtype, device=s.device)
    mixed = torch.empty((t, c), dtype=s.dtype, device=s.device)
    run_dev = s.device if exec_device is None else torch.device(exec_device)
    move = run_dev != s.device
    phi_f = phi_fused.detach().to(device=run_dev, dtype=torch.float32) if move else phi_fused.float()
    a_pre_f = (alpha_pre.detach().to(device=run_dev, dtype=torch.float32) if move else alpha_pre.float()) * matmul_scale
    b_pre_f = (bias_pre.detach().to(device=run_dev, dtype=torch.float32) if move else bias_pre.float()).unsqueeze(0)
    a_post_f = (alpha_post.detach().to(device=run_dev, dtype=torch.float32) if move else alpha_post.float()) * matmul_scale
    b_post_f = (bias_post.detach().to(device=run_dev, dtype=torch.float32) if move else bias_post.float()).unsqueeze(0)
    a_res_f = (alpha_res.detach().to(device=run_dev, dtype=torch.float32) if move else alpha_res.float()) * matmul_scale
    b_res_f = (bias_res.detach().to(device=run_dev, dtype=torch.float32) if move else bias_res.float()).unsqueeze(0)
    norm_w = mhc_norm.weight.detach().to(device=run_dev) if move else mhc_norm.weight
    step = _MHC_TOKEN_CHUNK if chunk_rows is None else max(1, int(chunk_rows))
    try:
        for t0 in range(0, t, step):
            t1 = min(t0 + step, t)
            s_blk = s[t0:t1].to(device=run_dev) if move else s[t0:t1]
            blk_sizes = _slice_modality_sizes(ctx.sizes, t0, t1) if mhc_norm.num_modality > 1 else [t1 - t0]
            normed = rms_norm(
                s_blk.reshape(t1 - t0, -1),
                norm_w,
                blk_sizes,
                mhc_norm.eps,
                torch.float32,
                weight_bias=mhc_norm.weight_bias,
            )
            h_fused = torch.matmul(normed, phi_f)
            del normed
            h_pre_, h_post_, h_res_ = h_fused.split([n, n, n * n], dim=-1)

            h_pre = torch.sigmoid(a_pre_f * h_pre_ + b_pre_f)
            mixed_b = torch.einsum("tn,tnc->tc", h_pre.to(s.dtype).float(), s_blk.float()).to(s.dtype)
            h_post_b = (2.0 * torch.sigmoid(a_post_f * h_post_ + b_post_f)).to(s.dtype)
            h_res_logits = a_res_f * h_res_.view(t1 - t0, n, n) + b_res_f
            h_res_b = sinkhorn_knopp_from_logits(
                h_res_logits,
                num_iters=sinkhorn_iters,
                eps=sinkhorn_eps,
                use_row_softmax_init=False,
            ).to(s.dtype)
            if move:
                mixed[t0:t1].copy_(mixed_b.to(device=s.device))
                h_post[t0:t1].copy_(h_post_b.to(device=s.device))
                h_res[t0:t1].copy_(h_res_b.to(device=s.device))
            else:
                mixed[t0:t1] = mixed_b
                h_post[t0:t1] = h_post_b
                h_res[t0:t1] = h_res_b
            del s_blk, h_fused, h_pre_, h_post_, h_res_, h_pre, h_res_logits, mixed_b, h_post_b, h_res_b
    finally:
        phi_f = a_pre_f = b_pre_f = a_post_f = b_post_f = a_res_f = b_res_f = norm_w = None
    return h_post, h_res, mixed


def preview_mhc_post(
    s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor
) -> torch.Tensor:
    return FlagshipHyperConnection.post(s, out, h_post, h_res)


def preview_mhc_post_inplace_chunked(
    s: torch.Tensor,
    out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    *,
    chunk_rows: int = 2048,
    exec_device: Optional[torch.device] = None,
) -> torch.Tensor:
    return FlagshipHyperConnection.post_inplace_chunked(
        s, out, h_post, h_res, chunk_rows=chunk_rows, exec_device=exec_device
    )


class PreviewLayerMHC(nn.Module):
    """Standalone Preview MAGI-2-preview mHC module (matches official `mhc_*` math)."""

    def __init__(
        self,
        mhc_cfg: Magi2MHCConfig,
        hidden_size: int,
        num_modality: int,
        *,
        weight_bias: float = 1.0,
    ) -> None:
        super().__init__()
        n = mhc_cfg.num_stream
        c = hidden_size
        self.n = n
        self.c = c
        self.sinkhorn_iters = mhc_cfg.sinkhorn_iters
        self.sinkhorn_eps = mhc_cfg.sinkhorn_eps
        self.matmul_scale = 1.0 / math.sqrt(float(n * c))
        dtype = torch.float32
        alpha = float(mhc_cfg.alpha_init)

        self.mhc_alpha_pre_attn = nn.Parameter(torch.full((1,), alpha, dtype=dtype))
        self.mhc_alpha_post_attn = nn.Parameter(torch.full((1,), alpha, dtype=dtype))
        self.mhc_alpha_res_attn = nn.Parameter(torch.full((1,), alpha, dtype=dtype))
        self.mhc_alpha_pre_mlp = nn.Parameter(torch.full((1,), alpha, dtype=dtype))
        self.mhc_alpha_post_mlp = nn.Parameter(torch.full((1,), alpha, dtype=dtype))
        self.mhc_alpha_res_mlp = nn.Parameter(torch.full((1,), alpha, dtype=dtype))

        self.mhc_bias_pre_attn = nn.Parameter(torch.zeros(n, dtype=dtype))
        self.mhc_bias_post_attn = nn.Parameter(torch.zeros(n, dtype=dtype))
        self.mhc_bias_pre_mlp = nn.Parameter(torch.zeros(n, dtype=dtype))
        self.mhc_bias_post_mlp = nn.Parameter(torch.zeros(n, dtype=dtype))
        self.mhc_bias_res_attn = nn.Parameter(torch.zeros(n, n, dtype=dtype))
        self.mhc_bias_res_mlp = nn.Parameter(torch.zeros(n, n, dtype=dtype))

        fused_dim = 2 * n + n * n
        self.mhc_phi_fused_attn = nn.Parameter(torch.zeros(n * c, fused_dim, dtype=dtype))
        self.mhc_phi_fused_mlp = nn.Parameter(torch.zeros(n * c, fused_dim, dtype=dtype))
        self.mhc_norm = ModalityRMSNorm(
            n * c, num_modality=num_modality, out_dtype=dtype, weight_bias=weight_bias
        )

    def pre_attn(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
            num_stream=self.n,
            matmul_scale=self.matmul_scale,
            sinkhorn_iters=self.sinkhorn_iters,
            sinkhorn_eps=self.sinkhorn_eps,
        )

    def pre_mlp(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
            num_stream=self.n,
            matmul_scale=self.matmul_scale,
            sinkhorn_iters=self.sinkhorn_iters,
            sinkhorn_eps=self.sinkhorn_eps,
        )

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        return preview_mhc_post(s, out, h_post, h_res)
