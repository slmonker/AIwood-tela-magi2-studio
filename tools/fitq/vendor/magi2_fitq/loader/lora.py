# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Zero-dequantization runtime LoRA bypass for MAGI-2 FITQ 2.0 (Core + MoE, all 4 execution modes)."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import contextvars
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import re
from typing import Any, Iterator, Mapping, Optional

from safetensors import safe_open
import torch
import torch.nn.functional as F

from ..config import Magi2Config

_LORA_CHUNK_ROWS = 4096

_STRIP_PREFIXES = (
    "base_model.model.",
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
    "dit.",
    "magi2.",
)

_KOHYA_PREFIXES = (
    "lora_unet_",
    "lora_transformer_",
    "lora_dit_",
    "lora_magi2_",
)

_UNSUPPORTED_ADAPTER_SUFFIXES = (
    ".dora_scale",
    ".hada_w1_a",
    ".hada_w1_b",
    ".hada_w2_a",
    ".hada_w2_b",
    ".lokr_w1",
    ".lokr_w2",
    ".diff",
    ".diff_b",
    ".weight_diff",
)

_LORA_A_RE = re.compile(r"^(.+?)\.(?:lora_A(?:\.[^.]+)?\.weight|lora_A|lora_down\.weight|lora_down)$")
_LORA_B_RE = re.compile(r"^(.+?)\.(?:lora_B(?:\.[^.]+)?\.weight|lora_B|lora_up\.weight|lora_up)$")
_LORA_ALPHA_RE = re.compile(r"^(.+?)\.(?:alpha|lora_alpha)$")

_MODALITY_SUFFIX_RE = re.compile(r"^(.+?)\.(?:modality_weights|modalities)\.(\d+)$")
_LAYER_PREFIX_RE = re.compile(r"^(?:block\.)?layers\.(\d+)\.(.+)$")
_KOHYA_LAYER_RE = re.compile(r"^(?:block_)?layers_(\d+)_(.+)$")

_MOE_HEAD_BATCHED_RE = re.compile(r"^mlp\.heads\.(\d+)\.(w13|w2|w_gate|w_up|W_gate_up|W_down|W_gate|W_up)$")
_MOE_HEAD_EXPERT_RE = re.compile(
    r"^mlp\.heads\.(\d+)\.experts\.(\d+)\.(w13|w2|w_gate|w_up|W_gate_up|W_down|W_gate|W_up|gate_up_proj|down_proj|gate_proj|up_proj)$"
)
_MOE_FLAT_EXPERT_RE = re.compile(
    r"^mlp\.moe_mlp\.experts\.(\d+)\.(w13|w2|w_gate|w_up|W_gate_up|W_down|W_gate|W_up|gate_up_proj|down_proj|gate_proj|up_proj)$"
)

_KOHYA_LAYER_LOCAL_MAP = {
    "attention_linear_qkv": "attention.linear_qkv",
    "attention_linear_proj": "attention.linear_proj",
    "attention_linear_g": "attention.linear_g",
    "attention_q_proj": "attention.q_proj",
    "attention_k_proj": "attention.k_proj",
    "attention_v_proj": "attention.v_proj",
    "attention_to_q": "attention.q_proj",
    "attention_to_k": "attention.k_proj",
    "attention_to_v": "attention.v_proj",
    "attention_o_proj": "attention.linear_proj",
    "attention_out_proj": "attention.linear_proj",
    "attention_to_out_0": "attention.linear_proj",
    "attention_to_out": "attention.linear_proj",
    "mlp_gate_up_proj": "mlp.gate_up_proj",
    "mlp_up_gate_proj": "mlp.gate_up_proj",
    "mlp_gate_proj": "mlp.gate_proj",
    "mlp_up_proj": "mlp.up_proj",
    "mlp_down_proj": "mlp.down_proj",
    "mlp_split_linear": "mlp.split_linear",
    "mlp_merge_linear": "mlp.merge_linear",
    "mlp_shared_gate_up_proj": "mlp.shared_gate_up_proj",
    "mlp_shared_expert_fc1": "mlp.shared_gate_up_proj",
    "mlp_shared_gate_proj": "mlp.shared_gate_proj",
    "mlp_shared_up_proj": "mlp.shared_up_proj",
    "mlp_shared_down_proj": "mlp.shared_down_proj",
    "mlp_shared_expert_fc2": "mlp.shared_down_proj",
    "mlp_modality_gate_up_proj": "mlp.modality_gate_up_proj",
    "mlp_modality_specific_shared_expert_fc1": "mlp.modality_gate_up_proj",
    "mlp_modality_down_proj": "mlp.modality_down_proj",
    "mlp_modality_specific_shared_expert_fc2": "mlp.modality_down_proj",
    "mhc_attn_proj": "mhc_attn.proj",
    "mhc_mlp_proj": "mhc_mlp.proj",
}

_KOHYA_NON_LAYER_MAP = {
    "pre_adapter_video_embedder": "pre_adapter.video_embedder",
    "pre_adapter_audio_embedder": "pre_adapter.audio_embedder",
    "pre_adapter_text_embedder": "pre_adapter.text_embedder",
    "post_adapter_final_linear_video": "post_adapter.final_linear_video",
    "post_adapter_final_linear_audio": "post_adapter.final_linear_audio",
}


@dataclass(frozen=True)
class LoRALinearAdapter:
    """Single low-rank linear bypass `delta = scale * ((x @ lora_a.T) @ lora_b.T)`."""

    lora_a: torch.Tensor  # [r, in_features] on CPU
    lora_b: torch.Tensor  # [out_features or num_modality * out_features, r] on CPU
    scale: float
    out_slice: Optional[tuple[int, int, int]] = None  # (start, stop, step) within single-modality out dim
    modality_idx: Optional[int] = None  # None = single-modality or stacked all-modality; int = specific modality
    stacked_modalities: int = 1  # >1 when lora_b stacks [num_modality * slice_out, r]

    def to(self, device: torch.device) -> "LoRALinearAdapter":
        if self.lora_a.device == device and self.lora_b.device == device:
            return self
        return LoRALinearAdapter(
            lora_a=self.lora_a.to(device=device),
            lora_b=self.lora_b.to(device=device),
            scale=self.scale,
            out_slice=self.out_slice,
            modality_idx=self.modality_idx,
            stacked_modalities=self.stacked_modalities,
        )

    @property
    def nbytes(self) -> int:
        return int(self.lora_a.numel() * self.lora_a.element_size() + self.lora_b.numel() * self.lora_b.element_size())


@dataclass(frozen=True)
class BatchedExpertLoRA:
    """Batched 3D low-rank bypass for all `E` experts of a single MoE routing head."""

    lora_a: torch.Tensor  # [E, r, in_features]
    lora_b: torch.Tensor  # [E, slice_out, r]
    scale: float
    out_slice: Optional[tuple[int, int, int]] = None

    def to(self, device: torch.device) -> "BatchedExpertLoRA":
        if self.lora_a.device == device and self.lora_b.device == device:
            return self
        return BatchedExpertLoRA(
            lora_a=self.lora_a.to(device=device),
            lora_b=self.lora_b.to(device=device),
            scale=self.scale,
            out_slice=self.out_slice,
        )

    @property
    def nbytes(self) -> int:
        return int(self.lora_a.numel() * self.lora_a.element_size() + self.lora_b.numel() * self.lora_b.element_size())


@dataclass(frozen=True)
class MoEHeadLoRAAdapter:
    """Combined routed MoE LoRA adapters for one `(layer_idx, head_idx)`."""

    w13_batched: tuple[BatchedExpertLoRA, ...] = ()
    w2_batched: tuple[BatchedExpertLoRA, ...] = ()
    w13_sparse: Mapping[int, tuple[LoRALinearAdapter, ...]] = field(default_factory=dict)
    w2_sparse: Mapping[int, tuple[LoRALinearAdapter, ...]] = field(default_factory=dict)

    @property
    def has_w13(self) -> bool:
        return bool(self.w13_batched or self.w13_sparse)

    @property
    def has_w2(self) -> bool:
        return bool(self.w2_batched or self.w2_sparse)

    def to(self, device: torch.device) -> "MoEHeadLoRAAdapter":
        return MoEHeadLoRAAdapter(
            w13_batched=tuple(a.to(device) for a in self.w13_batched),
            w2_batched=tuple(a.to(device) for a in self.w2_batched),
            w13_sparse={e: tuple(a.to(device) for a in ads) for e, ads in self.w13_sparse.items()},
            w2_sparse={e: tuple(a.to(device) for a in ads) for e, ads in self.w2_sparse.items()},
        )

    def merge(self, other: "MoEHeadLoRAAdapter") -> "MoEHeadLoRAAdapter":
        w13_sp: dict[int, list[LoRALinearAdapter]] = defaultdict(list)
        for src in (self.w13_sparse, other.w13_sparse):
            for e, ads in src.items():
                w13_sp[e].extend(ads)
        w2_sp: dict[int, list[LoRALinearAdapter]] = defaultdict(list)
        for src in (self.w2_sparse, other.w2_sparse):
            for e, ads in src.items():
                w2_sp[e].extend(ads)
        return MoEHeadLoRAAdapter(
            w13_batched=self.w13_batched + other.w13_batched,
            w2_batched=self.w2_batched + other.w2_batched,
            w13_sparse={e: tuple(v) for e, v in w13_sp.items()},
            w2_sparse={e: tuple(v) for e, v in w2_sp.items()},
        )

    @property
    def nbytes(self) -> int:
        total = sum(a.nbytes for a in self.w13_batched) + sum(a.nbytes for a in self.w2_batched)
        for ads in self.w13_sparse.values():
            total += sum(a.nbytes for a in ads)
        for ads in self.w2_sparse.values():
            total += sum(a.nbytes for a in ads)
        return total

    def extra_routed_row_bytes(self, *, d_head: int, d_expert: int) -> int:
        """Estimate per-routed-row temporary workspace bytes required by active W13/W2 LoRA adapters."""
        max_rank_w13 = 0
        for ba in self.w13_batched:
            max_rank_w13 = max(max_rank_w13, int(ba.lora_a.shape[1]))
        for ads in self.w13_sparse.values():
            for ad in ads:
                max_rank_w13 = max(max_rank_w13, int(ad.lora_a.shape[0]))
        max_rank_w2 = 0
        for ba in self.w2_batched:
            max_rank_w2 = max(max_rank_w2, int(ba.lora_a.shape[1]))
        for ads in self.w2_sparse.values():
            for ad in ads:
                max_rank_w2 = max(max_rank_w2, int(ad.lora_a.shape[0]))
        w13_extra = (int(d_head) + 2 * max_rank_w13) * 4 if self.has_w13 else 0
        w2_extra = (int(d_expert) + 2 * max_rank_w2) * 4 if self.has_w2 else 0
        return w13_extra + w2_extra

    def apply_w13_inplace(
        self,
        gate_up: torch.Tensor,
        x_h: torch.Tensor,
        gather_ids: torch.Tensor,
        offsets_list: list[int],
        *,
        expert_offset: int = 0,
    ) -> None:
        """Add routed `w13` LoRA deltas in-place to `gate_up [routed_total, 2*I]`."""
        if not self.has_w13:
            return
        num_local_experts = len(offsets_list) - 1
        if num_local_experts <= 0:
            return
        exp_off = int(expert_offset)
        if exp_off < 0:
            raise ValueError(f"expert_offset must be >= 0, got {exp_off}")
        active_experts = (
            range(num_local_experts)
            if self.w13_batched
            else sorted(
                e - exp_off
                for e in self.w13_sparse.keys()
                if exp_off <= e < exp_off + num_local_experts
            )
        )
        for local_e in active_experts:
            st, en = offsets_list[local_e], offsets_list[local_e + 1]
            if en <= st:
                continue
            global_e = exp_off + local_e
            rows_x = x_h.index_select(0, gather_ids[st:en].long())
            out_e = gate_up[st:en]
            for ba in self.w13_batched:
                _add_single_2d_lora(
                    out_e, rows_x, ba.lora_a[global_e], ba.lora_b[global_e], ba.scale, ba.out_slice
                )
            sp = self.w13_sparse.get(global_e)
            if sp:
                for ad in sp:
                    _add_single_2d_lora(out_e, rows_x, ad.lora_a, ad.lora_b, ad.scale, ad.out_slice)

    def apply_w2_inplace(
        self,
        y_sorted: torch.Tensor,
        hidden: torch.Tensor,
        offsets_list: list[int],
        *,
        expert_offset: int = 0,
    ) -> None:
        """Add routed `w2` LoRA deltas in-place to `y_sorted [routed_total, D]`."""
        if not self.has_w2:
            return
        num_local_experts = len(offsets_list) - 1
        if num_local_experts <= 0:
            return
        exp_off = int(expert_offset)
        if exp_off < 0:
            raise ValueError(f"expert_offset must be >= 0, got {exp_off}")
        active_experts = (
            range(num_local_experts)
            if self.w2_batched
            else sorted(
                e - exp_off
                for e in self.w2_sparse.keys()
                if exp_off <= e < exp_off + num_local_experts
            )
        )
        for local_e in active_experts:
            st, en = offsets_list[local_e], offsets_list[local_e + 1]
            if en <= st:
                continue
            global_e = exp_off + local_e
            rows_h = hidden[st:en]
            out_e = y_sorted[st:en]
            for ba in self.w2_batched:
                _add_single_2d_lora(
                    out_e, rows_h, ba.lora_a[global_e], ba.lora_b[global_e], ba.scale, ba.out_slice
                )
            sp = self.w2_sparse.get(global_e)
            if sp:
                for ad in sp:
                    _add_single_2d_lora(out_e, rows_h, ad.lora_a, ad.lora_b, ad.scale, ad.out_slice)


def _add_single_2d_lora(
    out: torch.Tensor,
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float,
    out_slice: Optional[tuple[int, int, int]] = None,
) -> None:
    """In-place `out[..., sl] += scale * ((x @ A^T) @ B^T)` with zero full `[N, M]` temporary allocation."""
    if scale == 0.0 or x.shape[0] == 0:
        return
    dev = x.device
    out_dt = out.dtype
    in_dt = x.dtype
    a_dev = lora_a if lora_a.device == dev else lora_a.to(device=dev)
    b_dev = lora_b if lora_b.device == dev else lora_b.to(device=dev)
    a_cast = a_dev if a_dev.dtype == in_dt else a_dev.to(dtype=in_dt)
    b_cast = b_dev if b_dev.dtype == out_dt else b_dev.to(dtype=out_dt)

    rows = int(x.shape[0])
    use_addmm = (
        out_slice is None
        and out.ndim == 2
        and x.ndim == 2
        and out.stride(-1) == 1
        and out_dt in (torch.float32, torch.float16, torch.bfloat16)
    )
    if use_addmm:
        b_t = b_cast.t()
        for r0 in range(0, rows, _LORA_CHUNK_ROWS):
            r1 = min(r0 + _LORA_CHUNK_ROWS, rows)
            h = F.linear(x[r0:r1], a_cast)
            if h.dtype != out_dt:
                h = h.to(dtype=out_dt)
            out[r0:r1].addmm_(h, b_t, beta=1.0, alpha=float(scale))
        return

    sl = slice(*out_slice) if out_slice is not None else slice(None)
    for r0 in range(0, rows, _LORA_CHUNK_ROWS):
        r1 = min(r0 + _LORA_CHUNK_ROWS, rows)
        h = F.linear(x[r0:r1], a_cast)
        h = (h.float() * float(scale)).to(dtype=out_dt)
        delta = F.linear(h, b_cast)
        if out.ndim == 2:
            out[r0:r1, sl].add_(delta)
        else:
            out[r0:r1][..., sl].add_(delta)


@dataclass(frozen=True)
class LoRASourceInfo:
    """Metadata describing one LoRA file in a `Magi2LoRAStack`."""

    path: str
    strength_model: float
    strength_moe: float
    matched_linear_adapters: int
    matched_moe_heads: int
    skipped_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class Magi2LoRAStack:
    """Immutable stack of runtime LoRA adapters indexed by canonical module path and `(layer, head)`."""

    linear_adapters: Mapping[str, tuple[LoRALinearAdapter, ...]] = field(default_factory=dict)
    moe_adapters: Mapping[tuple[int, int], MoEHeadLoRAAdapter] = field(default_factory=dict)
    sources: tuple[LoRASourceInfo, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.linear_adapters and not self.moe_adapters

    @property
    def total_nbytes(self) -> int:
        lin_b = sum(sum(a.nbytes for a in ads) for ads in self.linear_adapters.values())
        moe_b = sum(ha.nbytes for ha in self.moe_adapters.values())
        return lin_b + moe_b

    def get_linear(self, module_path: Optional[str]) -> Optional[tuple[LoRALinearAdapter, ...]]:
        if not module_path:
            return None
        return self.linear_adapters.get(module_path)

    def get_moe_layer(self, layer_idx: int) -> Optional[dict[int, MoEHeadLoRAAdapter]]:
        li = int(layer_idx)
        out = {h: ha for (l_i, h), ha in self.moe_adapters.items() if l_i == li}
        return out or None

    @contextmanager
    def stage_linear_on_device(
        self, module_path: Optional[str], device: torch.device
    ) -> Iterator[Optional[tuple[LoRALinearAdapter, ...]]]:
        """Stage ONLY one module's tiny LoRA tensors on `device` for a chunk loop and release on exit."""
        adapters = self.get_linear(module_path)
        if not adapters:
            yield None
            return
        staged: Optional[tuple[LoRALinearAdapter, ...]] = None
        try:
            staged = tuple(a.to(device) for a in adapters)
            yield staged
        finally:
            staged = None

    def apply_linear_inplace(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        module_path: Optional[str],
        *,
        sizes: Optional[list[int]] = None,
        modality_idx: Optional[int] = None,
        num_modality: int = 1,
        staged_adapters: Optional[tuple[LoRALinearAdapter, ...]] = None,
    ) -> torch.Tensor:
        """Apply all matching low-rank deltas in-place to `out` (supports single- and multi-modality linears)."""
        adapters = staged_adapters if staged_adapters is not None else self.get_linear(module_path)
        if not adapters or out.shape[0] == 0:
            return out

        for ad in adapters:
            if ad.scale == 0.0:
                continue
            if num_modality <= 1:
                _add_single_2d_lora(out, x, ad.lora_a, ad.lora_b, ad.scale, ad.out_slice)
                continue

            if modality_idx is not None:
                if ad.modality_idx is not None:
                    if ad.modality_idx != modality_idx:
                        continue
                    _add_single_2d_lora(out, x, ad.lora_a, ad.lora_b, ad.scale, ad.out_slice)
                else:
                    if ad.stacked_modalities != num_modality:
                        raise ValueError(
                            f"LoRA for {module_path!r} stacked_modalities={ad.stacked_modalities} != {num_modality}"
                        )
                    per_mod_out = ad.lora_b.shape[0] // num_modality
                    b_m = ad.lora_b[modality_idx * per_mod_out : (modality_idx + 1) * per_mod_out]
                    _add_single_2d_lora(out, x, ad.lora_a, b_m, ad.scale, ad.out_slice)
                continue

            # Full-sequence multimodal forward: split by modality `sizes`.
            if sizes is None:
                raise ValueError(f"Multimodal LoRA application for {module_path!r} requires modality sizes")
            cursor = 0
            for m_idx, m_sz in enumerate(sizes):
                if m_sz <= 0:
                    continue
                r0, r1 = cursor, cursor + m_sz
                cursor = r1
                if ad.modality_idx is not None:
                    if ad.modality_idx != m_idx:
                        continue
                    _add_single_2d_lora(out[r0:r1], x[r0:r1], ad.lora_a, ad.lora_b, ad.scale, ad.out_slice)
                else:
                    if ad.stacked_modalities != num_modality:
                        raise ValueError(
                            f"LoRA for {module_path!r} stacked_modalities={ad.stacked_modalities} != {num_modality}"
                        )
                    per_mod_out = ad.lora_b.shape[0] // num_modality
                    b_m = ad.lora_b[m_idx * per_mod_out : (m_idx + 1) * per_mod_out]
                    _add_single_2d_lora(out[r0:r1], x[r0:r1], ad.lora_a, b_m, ad.scale, ad.out_slice)
        return out

    def merge(self, other: Optional["Magi2LoRAStack"]) -> "Magi2LoRAStack":
        """Return a new immutable `Magi2LoRAStack` combining `self` and `other` without mutating either."""
        if other is None or other.is_empty:
            return self
        if self.is_empty:
            return other
        lin: dict[str, list[LoRALinearAdapter]] = defaultdict(list)
        for src in (self.linear_adapters, other.linear_adapters):
            for k, ads in src.items():
                lin[k].extend(ads)
        moe: dict[tuple[int, int], MoEHeadLoRAAdapter] = dict(self.moe_adapters)
        for key, ha in other.moe_adapters.items():
            moe[key] = moe[key].merge(ha) if key in moe else ha
        return Magi2LoRAStack(
            linear_adapters={k: tuple(v) for k, v in lin.items()},
            moe_adapters=moe,
            sources=self.sources + other.sources,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "num_sources": len(self.sources),
            "sources": [
                {
                    "path": s.path,
                    "strength_model": s.strength_model,
                    "strength_moe": s.strength_moe,
                    "matched_linear_adapters": s.matched_linear_adapters,
                    "matched_moe_heads": s.matched_moe_heads,
                    "skipped_keys_count": len(s.skipped_keys),
                }
                for s in self.sources
            ],
            "linear_targets": len(self.linear_adapters),
            "moe_head_targets": len(self.moe_adapters),
            "total_mb": round(self.total_nbytes / (1024.0 * 1024.0), 3),
        }


_ACTIVE_LORA_STACK: contextvars.ContextVar[Optional[Magi2LoRAStack]] = contextvars.ContextVar(
    "magi2_fitq_active_lora_stack", default=None
)


def get_active_lora_stack() -> Optional[Magi2LoRAStack]:
    """Return the active `Magi2LoRAStack` for the current execution context, or None (fast path)."""
    return _ACTIVE_LORA_STACK.get()


@contextmanager
def activate_lora_stack(stack: Optional[Magi2LoRAStack]) -> Iterator[None]:
    """Activate `stack` for the duration of the `with` block (restoring any outer stack on exit)."""
    if stack is None or stack.is_empty:
        yield
        return
    token = _ACTIVE_LORA_STACK.set(stack)
    try:
        yield
    finally:
        _ACTIVE_LORA_STACK.reset(token)


class _LoRAMagi2TransformerProxy:
    """Non-destructive callable proxy activating a `Magi2LoRAStack` around a shared `Magi2Transformer`."""

    def __init__(self, base_model: Any, lora_stack: Magi2LoRAStack) -> None:
        object.__setattr__(self, "_base_model", base_model)
        object.__setattr__(self, "_lora_stack", lora_stack)

    @property
    def base_model(self) -> Any:
        return object.__getattribute__(self, "_base_model")

    @property
    def lora_stack(self) -> Magi2LoRAStack:
        return object.__getattribute__(self, "_lora_stack")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        with activate_lora_stack(self._lora_stack):
            return self._base_model(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        with activate_lora_stack(self._lora_stack):
            return self._base_model.forward(*args, **kwargs)

    def prepare_block0_inputs(self, *args: Any, **kwargs: Any) -> Any:
        with activate_lora_stack(self._lora_stack):
            return self._base_model.prepare_block0_inputs(*args, **kwargs)

    def eval(self) -> "_LoRAMagi2TransformerProxy":
        self._base_model.eval()
        return self

    def train(self, mode: bool = True) -> "_LoRAMagi2TransformerProxy":
        self._base_model.train(mode)
        return self

    def to(self, *args: Any, **kwargs: Any) -> "_LoRAMagi2TransformerProxy":
        self._base_model.to(*args, **kwargs)
        return self

    def float(self) -> "_LoRAMagi2TransformerProxy":
        self._base_model.float()
        return self

    def half(self) -> "_LoRAMagi2TransformerProxy":
        self._base_model.half()
        return self

    def bfloat16(self) -> "_LoRAMagi2TransformerProxy":
        self._base_model.bfloat16()
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_base_model"), name)


def _strip_known_prefixes(key: str) -> str:
    k = key
    changed = True
    while changed:
        changed = False
        for pref in _STRIP_PREFIXES:
            if k.startswith(pref):
                k = k[len(pref) :]
                changed = True
        for kpref in _KOHYA_PREFIXES:
            if k.startswith(kpref):
                k = k[len(kpref) :]
                changed = True
    return k


def _normalize_module_base(raw_base: str) -> str:
    """Normalize PEFT/Diffusers/Kohya module prefix into canonical dotted MAGI-2 path."""
    s = _strip_known_prefixes(raw_base)
    if "." not in s:
        if s in _KOHYA_NON_LAYER_MAP:
            return _KOHYA_NON_LAYER_MAP[s]
        km = _KOHYA_LAYER_RE.match(s)
        if km:
            l_idx, rest = km.group(1), km.group(2)
            mapped = _KOHYA_LAYER_LOCAL_MAP.get(rest)
            if mapped is not None:
                return f"block.layers.{l_idx}.{mapped}"
    return s


@dataclass(frozen=True)
class _LinearTargetSpec:
    canonical_path: str
    out_features: int  # single-modality slice output features
    in_features: int
    num_modality: int
    out_slice: Optional[tuple[int, int, int]] = None


def _build_linear_target_specs(config: Magi2Config) -> dict[str, _LinearTargetSpec]:
    """Build complete lookup table of canonical + alias linear module paths -> expected shapes."""
    specs: dict[str, _LinearTargetSpec] = {
        "pre_adapter.video_embedder": _LinearTargetSpec("pre_adapter.video_embedder", config.adapter_width, config.video_in_channels, 1),
        "pre_adapter.audio_embedder": _LinearTargetSpec("pre_adapter.audio_embedder", config.adapter_width, config.audio_in_channels, 1),
        "pre_adapter.text_embedder": _LinearTargetSpec("pre_adapter.text_embedder", config.adapter_width, config.text_in_channels, 1),
        "post_adapter.final_linear_video": _LinearTargetSpec("post_adapter.final_linear_video", config.video_in_channels, config.adapter_width, 1),
        "post_adapter.final_linear_audio": _LinearTargetSpec("post_adapter.final_linear_audio", config.audio_in_channels, config.adapter_width, 1),
    }

    h = config.hidden_size
    q_sz = config.num_heads_q * config.head_dim
    kv_sz = config.num_heads_kv * config.head_dim
    qkv_sz = q_sz + 2 * kv_sz
    moe_layers = set(config.moe.moe_layers) if config.moe.enabled else set()

    def _swiglu_slices(inter: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        if config.swiglu_layout == "interleaved":
            return (0, 2 * inter, 2), (1, 2 * inter, 2)
        return (0, inter, 1), (inter, 2 * inter, 1)

    for l_idx in range(config.num_layers):
        p = f"block.layers.{l_idx}"
        nm = 3 if l_idx in config.mm_layers else 1

        # Attention linears + split Q/K/V and output aliases
        qkv_p = f"{p}.attention.linear_qkv"
        proj_p = f"{p}.attention.linear_proj"
        g_p = f"{p}.attention.linear_g"
        specs[qkv_p] = _LinearTargetSpec(qkv_p, qkv_sz, h, nm)
        for q_alias in ("attention.q_proj", "attention.to_q"):
            specs[f"{p}.{q_alias}"] = _LinearTargetSpec(qkv_p, q_sz, h, nm, (0, q_sz, 1))
        for k_alias in ("attention.k_proj", "attention.to_k"):
            specs[f"{p}.{k_alias}"] = _LinearTargetSpec(qkv_p, kv_sz, h, nm, (q_sz, q_sz + kv_sz, 1))
        for v_alias in ("attention.v_proj", "attention.to_v"):
            specs[f"{p}.{v_alias}"] = _LinearTargetSpec(qkv_p, kv_sz, h, nm, (q_sz + kv_sz, qkv_sz, 1))
        for o_alias in ("attention.linear_proj", "attention.o_proj", "attention.out_proj", "attention.to_out.0", "attention.to_out"):
            specs[f"{p}.{o_alias}"] = _LinearTargetSpec(proj_p, h, q_sz, nm)
        specs[g_p] = _LinearTargetSpec(g_p, config.num_heads_q, h, nm)

        # Flagship mHC projections
        if config.mhc.enabled and config.mhc.style == "flagship":
            n_st = config.mhc.num_stream
            mhc_out = 2 * n_st + n_st * n_st
            mhc_in = n_st * h
            specs[f"{p}.mhc_attn.proj"] = _LinearTargetSpec(f"{p}.mhc_attn.proj", mhc_out, mhc_in, nm)
            specs[f"{p}.mhc_mlp.proj"] = _LinearTargetSpec(f"{p}.mhc_mlp.proj", mhc_out, mhc_in, nm)

        # MLP linears (MoE core linears or Dense MLP)
        if l_idx in moe_layers:
            mid = config.moe_input_width
            sh = config.moe.shared_expert_intermediate_size
            sp = config.moe.modality_specific_expert_intermediate_size
            sh_g_sl, sh_u_sl = _swiglu_slices(sh)
            sp_g_sl, sp_u_sl = _swiglu_slices(sp)

            specs[f"{p}.mlp.split_linear"] = _LinearTargetSpec(f"{p}.mlp.split_linear", mid, h, 1)
            specs[f"{p}.mlp.merge_linear"] = _LinearTargetSpec(f"{p}.mlp.merge_linear", h, mid, 1)
            for alias in ("mlp.shared_gate_up_proj", "mlp.shared_expert_fc1"):
                specs[f"{p}.{alias}"] = _LinearTargetSpec(f"{p}.mlp.shared_gate_up_proj", 2 * sh, h, 1)
            specs[f"{p}.mlp.shared_gate_proj"] = _LinearTargetSpec(f"{p}.mlp.shared_gate_up_proj", sh, h, 1, sh_g_sl)
            specs[f"{p}.mlp.shared_up_proj"] = _LinearTargetSpec(f"{p}.mlp.shared_gate_up_proj", sh, h, 1, sh_u_sl)
            for alias in ("mlp.shared_down_proj", "mlp.shared_expert_fc2"):
                specs[f"{p}.{alias}"] = _LinearTargetSpec(f"{p}.mlp.shared_down_proj", h, sh, 1)
            for alias in ("mlp.modality_gate_up_proj", "mlp.modality_specific_shared_expert_fc1"):
                specs[f"{p}.{alias}"] = _LinearTargetSpec(f"{p}.mlp.modality_gate_up_proj", 2 * sp, h, 3)
            specs[f"{p}.mlp.modality_gate_proj"] = _LinearTargetSpec(f"{p}.mlp.modality_gate_up_proj", sp, h, 3, sp_g_sl)
            specs[f"{p}.mlp.modality_up_proj"] = _LinearTargetSpec(f"{p}.mlp.modality_gate_up_proj", sp, h, 3, sp_u_sl)
            for alias in ("mlp.modality_down_proj", "mlp.modality_specific_shared_expert_fc2"):
                specs[f"{p}.{alias}"] = _LinearTargetSpec(f"{p}.mlp.modality_down_proj", h, sp, 3)
        else:
            inter = config.intermediate_size
            g_sl, u_sl = _swiglu_slices(inter)
            for alias in ("mlp.gate_up_proj", "mlp.up_gate_proj"):
                specs[f"{p}.{alias}"] = _LinearTargetSpec(f"{p}.mlp.gate_up_proj", 2 * inter, h, nm)
            specs[f"{p}.mlp.gate_proj"] = _LinearTargetSpec(f"{p}.mlp.gate_up_proj", inter, h, nm, g_sl)
            specs[f"{p}.mlp.up_proj"] = _LinearTargetSpec(f"{p}.mlp.gate_up_proj", inter, h, nm, u_sl)
            specs[f"{p}.mlp.down_proj"] = _LinearTargetSpec(f"{p}.mlp.down_proj", h, inter, nm)

    return specs


def _resolve_default_alpha(rank: int, metadata: Mapping[str, str]) -> float:
    for mk in ("lora_alpha", "ss_network_alpha"):
        raw = metadata.get(mk)
        if raw is not None and str(raw).strip():
            try:
                val = float(raw)
                if math.isfinite(val):
                    return val
            except ValueError:
                pass
    return float(rank)


def _resolve_alpha(
    alpha_tensor: Optional[torch.Tensor],
    rank: int,
    metadata: Mapping[str, str],
    *,
    name: str = "",
) -> float:
    if alpha_tensor is not None:
        flat = alpha_tensor.detach().float().reshape(-1)
        if int(flat.numel()) != 1:
            label = f" for {name!r}" if name else ""
            raise ValueError(
                f"LoRA alpha tensor{label} must be a scalar (1 element), got shape {tuple(alpha_tensor.shape)}"
            )
        val = float(flat[0].item())
        if not math.isfinite(val):
            raise ValueError(f"Non-finite LoRA alpha tensor value: {val}")
        return val
    return _resolve_default_alpha(rank, metadata)


def _resolve_modality_alphas(
    alpha_tensor: Optional[torch.Tensor],
    rank: int,
    metadata: Mapping[str, str],
    *,
    num_modality: int,
    name: str = "",
) -> tuple[float, ...]:
    """Resolve scalar or per-modality 1D vector alpha of length `num_modality`."""
    if alpha_tensor is None:
        default_val = _resolve_default_alpha(rank, metadata)
        return tuple(default_val for _ in range(num_modality))
    t = alpha_tensor.detach().float()
    if int(t.numel()) == 1:
        val = float(t.reshape(-1)[0].item())
        if not math.isfinite(val):
            raise ValueError(f"Non-finite LoRA alpha tensor value: {val}")
        return tuple(val for _ in range(num_modality))
    if t.ndim == 1 and int(t.shape[0]) == int(num_modality):
        vals = [float(v.item()) for v in t]
        for v in vals:
            if not math.isfinite(v):
                raise ValueError(f"Non-finite LoRA alpha tensor value: {v}")
        return tuple(vals)
    label = f" for {name!r}" if name else ""
    raise ValueError(
        f"LoRA alpha tensor{label} shape {tuple(alpha_tensor.shape)} must be scalar or 1D of length {num_modality}"
    )


def _canonical_moe_tag(tag: str, d_expert: int) -> tuple[str, Optional[tuple[int, int, int]]]:
    """Map MoE linear tag -> `(kind: 'w13'|'w2', out_slice)`."""
    if tag in ("w13", "W_gate_up", "gate_up_proj"):
        return "w13", None
    if tag in ("w2", "W_down", "down_proj"):
        return "w2", None
    if tag in ("w_gate", "W_gate", "gate_proj"):
        return "w13", (0, d_expert, 1)
    if tag in ("w_up", "W_up", "up_proj"):
        return "w13", (d_expert, 2 * d_expert, 1)
    raise ValueError(f"Unknown MoE expert tag: {tag!r}")


def _validate_2d_lora_pair(
    name: str,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    expected_in: int,
    expected_out: int,
) -> int:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"LoRA {name!r} expected 2D tensors, got A={tuple(a.shape)}, B={tuple(b.shape)}")
    rank_a, in_a = int(a.shape[0]), int(a.shape[1])
    out_b, rank_b = int(b.shape[0]), int(b.shape[1])
    if rank_a <= 0 or rank_a != rank_b:
        raise ValueError(f"LoRA {name!r} rank mismatch: A={tuple(a.shape)} vs B={tuple(b.shape)}")
    if in_a != expected_in or out_b != expected_out:
        raise ValueError(
            f"LoRA {name!r} shape mismatch: got (out={out_b}, in={in_a}), expected (out={expected_out}, in={expected_in})"
        )
    return rank_a


def _validate_3d_lora_pair(
    name: str,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    expected_batch: int,
    expected_in: int,
    expected_out: int,
) -> int:
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError(f"MoE 3D LoRA {name!r} expected 3D tensors, got A={tuple(a.shape)}, B={tuple(b.shape)}")
    ba, rank_a, in_a = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
    bb, out_b, rank_b = int(b.shape[0]), int(b.shape[1]), int(b.shape[2])
    if ba != expected_batch or bb != expected_batch:
        raise ValueError(
            f"MoE 3D LoRA {name!r} expert count mismatch: A={ba}, B={bb}, expected {expected_batch}"
        )
    if rank_a <= 0 or rank_a != rank_b:
        raise ValueError(f"MoE 3D LoRA {name!r} rank mismatch: A={tuple(a.shape)} vs B={tuple(b.shape)}")
    if in_a != expected_in or out_b != expected_out:
        raise ValueError(
            f"MoE 3D LoRA {name!r} shape mismatch: got (out={out_b}, in={in_a}), expected (out={expected_out}, in={expected_in})"
        )
    return rank_a


def load_magi2_lora_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    config: Magi2Config,
    *,
    strength_model: float = 1.0,
    strength_moe: float = 1.0,
    metadata: Optional[Mapping[str, str]] = None,
    source_path: str = "<memory>",
    strict_keys: bool = False,
) -> Magi2LoRAStack:
    """Parse an in-memory PEFT/Kohya/ComfyUI LoRA state_dict against `config` into an immutable `Magi2LoRAStack`."""
    sm = float(strength_model)
    smoe = float(strength_moe)
    if not math.isfinite(sm) or not math.isfinite(smoe):
        raise ValueError(f"LoRA strengths must be finite floats, got strength_model={sm}, strength_moe={smoe}")
    meta = metadata or {}

    grouped: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    unrecognized: list[str] = []

    for raw_k, tensor in state_dict.items():
        for bad_suf in _UNSUPPORTED_ADAPTER_SUFFIXES:
            if raw_k.endswith(bad_suf):
                raise ValueError(
                    f"Unsupported adapter key {raw_k!r} ({bad_suf}); MAGI-2 FITQ2 runtime LoRA supports "
                    "standard low-rank LoRA (lora_A/lora_B or lora_down/lora_up) without DoRA/LoHa/LoKr/full-diff."
                )
        ma = _LORA_A_RE.match(raw_k)
        if ma:
            base = ma.group(1)
            if "A" in grouped[base]:
                raise ValueError(f"Duplicate LoRA A tensor for base key {base!r} (key {raw_k!r})")
            grouped[base]["A"] = tensor.detach().cpu().contiguous()
            continue
        mb = _LORA_B_RE.match(raw_k)
        if mb:
            base = mb.group(1)
            if "B" in grouped[base]:
                raise ValueError(f"Duplicate LoRA B tensor for base key {base!r} (key {raw_k!r})")
            grouped[base]["B"] = tensor.detach().cpu().contiguous()
            continue
        malp = _LORA_ALPHA_RE.match(raw_k)
        if malp:
            base = malp.group(1)
            grouped[base]["alpha"] = tensor.detach().cpu()
            continue
        unrecognized.append(raw_k)

    linear_specs = _build_linear_target_specs(config)
    moe_layers = set(config.moe.moe_layers) if config.moe.enabled else set()
    h_cnt = config.moe.num_heads
    e_cnt = config.moe.num_experts
    d_head = config.moe_d_head
    d_exp = config.moe.expert_intermediate_size

    linear_map: dict[str, list[LoRALinearAdapter]] = defaultdict(list)
    moe_w13_batched: dict[tuple[int, int], list[BatchedExpertLoRA]] = defaultdict(list)
    moe_w2_batched: dict[tuple[int, int], list[BatchedExpertLoRA]] = defaultdict(list)
    moe_w13_sparse: dict[tuple[int, int], dict[int, list[LoRALinearAdapter]]] = defaultdict(lambda: defaultdict(list))
    moe_w2_sparse: dict[tuple[int, int], dict[int, list[LoRALinearAdapter]]] = defaultdict(lambda: defaultdict(list))
    matched_linear = 0
    matched_moe_entries = 0

    for raw_base, entry in grouped.items():
        if "A" not in entry or "B" not in entry:
            raise ValueError(f"Incomplete LoRA pair for {raw_base!r}: found keys {sorted(entry.keys())}")
        a_t = entry["A"]
        b_t = entry["B"]
        alpha_t = entry.get("alpha")

        norm_base = _normalize_module_base(raw_base)
        # Canonicalize bare `layers.{L}.*` -> `block.layers.{L}.*`
        lm = _LAYER_PREFIX_RE.match(norm_base)
        if lm:
            norm_base = f"block.layers.{lm.group(1)}.{lm.group(2)}"

        # 1. Check optional per-modality suffix (`.modality_weights.{m}` or `.modalities.{m}`)
        mod_idx: Optional[int] = None
        lookup_base = norm_base
        mm = _MODALITY_SUFFIX_RE.match(norm_base)
        if mm:
            lookup_base = mm.group(1)
            mod_idx = int(mm.group(2))

        # 2. Match core / adapter / dense / MoE-wrapper linear targets
        spec = linear_specs.get(lookup_base)
        if spec is not None:
            if mod_idx is None and spec.num_modality > 1 and a_t.ndim == 3 and b_t.ndim == 3:
                # Community 3D batched per-modality LoRA format (e.g. LatentFlow DMD2:
                # `[num_modality, rank, in_features]` and `[num_modality, out_features, rank]`).
                rank = _validate_3d_lora_pair(
                    raw_base,
                    a_t,
                    b_t,
                    expected_batch=spec.num_modality,
                    expected_in=spec.in_features,
                    expected_out=spec.out_features,
                )
                alphas = _resolve_modality_alphas(
                    alpha_t, rank, meta, num_modality=spec.num_modality, name=raw_base
                )
                for m_i in range(spec.num_modality):
                    eff_scale = sm * (alphas[m_i] / float(rank))
                    if eff_scale != 0.0:
                        linear_map[spec.canonical_path].append(
                            LoRALinearAdapter(
                                lora_a=a_t[m_i].contiguous(),
                                lora_b=b_t[m_i].contiguous(),
                                scale=eff_scale,
                                out_slice=spec.out_slice,
                                modality_idx=m_i,
                                stacked_modalities=1,
                            )
                        )
                matched_linear += 1
                continue

            if mod_idx is not None:
                if spec.num_modality <= 1 or mod_idx < 0 or mod_idx >= spec.num_modality:
                    raise ValueError(
                        f"Invalid modality index {mod_idx} for {raw_base!r} (target num_modality={spec.num_modality})"
                    )
                rank = _validate_2d_lora_pair(
                    raw_base, a_t, b_t, expected_in=spec.in_features, expected_out=spec.out_features
                )
                stacked_mods = 1
            elif spec.num_modality > 1:
                rank = _validate_2d_lora_pair(
                    raw_base,
                    a_t,
                    b_t,
                    expected_in=spec.in_features,
                    expected_out=spec.num_modality * spec.out_features,
                )
                stacked_mods = spec.num_modality
            else:
                rank = _validate_2d_lora_pair(
                    raw_base, a_t, b_t, expected_in=spec.in_features, expected_out=spec.out_features
                )
                stacked_mods = 1

            if stacked_mods > 1 and alpha_t is not None and int(alpha_t.numel()) != 1:
                alphas = _resolve_modality_alphas(
                    alpha_t, rank, meta, num_modality=stacked_mods, name=raw_base
                )
                per_mod_out = b_t.shape[0] // stacked_mods
                for m_i in range(stacked_mods):
                    eff_scale = sm * (alphas[m_i] / float(rank))
                    if eff_scale != 0.0:
                        linear_map[spec.canonical_path].append(
                            LoRALinearAdapter(
                                lora_a=a_t,
                                lora_b=b_t[m_i * per_mod_out : (m_i + 1) * per_mod_out].contiguous(),
                                scale=eff_scale,
                                out_slice=spec.out_slice,
                                modality_idx=m_i,
                                stacked_modalities=1,
                            )
                        )
            else:
                alpha_val = _resolve_alpha(alpha_t, rank, meta, name=raw_base)
                eff_scale = sm * (alpha_val / float(rank))
                if eff_scale != 0.0:
                    linear_map[spec.canonical_path].append(
                        LoRALinearAdapter(
                            lora_a=a_t,
                            lora_b=b_t,
                            scale=eff_scale,
                            out_slice=spec.out_slice,
                            modality_idx=mod_idx,
                            stacked_modalities=stacked_mods,
                        )
                    )
            matched_linear += 1
            continue

        # 3. Match routed MoE expert targets (`block.layers.{L}.mlp...`)
        lm_full = _LAYER_PREFIX_RE.match(norm_base)
        if lm_full and mod_idx is None:
            l_idx = int(lm_full.group(1))
            local = lm_full.group(2)
            if l_idx in moe_layers:
                # 3a. Batched all-head 3D (`mlp.moe_mlp.W_gate_up` / `W_down` / `W_gate` / `W_up` / `w13` / `w2`)
                if local.startswith("mlp.moe_mlp.") and local[len("mlp.moe_mlp.") :] in (
                    "W_gate_up",
                    "W_down",
                    "W_gate",
                    "W_up",
                    "w13",
                    "w2",
                    "w_gate",
                    "w_up",
                ):
                    tag = local[len("mlp.moe_mlp.") :]
                    kind, out_sl = _canonical_moe_tag(tag, d_exp)
                    exp_in = d_head if kind == "w13" else d_exp
                    exp_out = (d_exp if out_sl is not None else 2 * d_exp) if kind == "w13" else d_head
                    rank = _validate_3d_lora_pair(
                        raw_base, a_t, b_t, expected_batch=h_cnt * e_cnt, expected_in=exp_in, expected_out=exp_out
                    )
                    alpha_val = _resolve_alpha(alpha_t, rank, meta, name=raw_base)
                    eff_scale = smoe * (alpha_val / float(rank))
                    if eff_scale != 0.0:
                        for h_i in range(h_cnt):
                            r0, r1 = h_i * e_cnt, (h_i + 1) * e_cnt
                            ba = BatchedExpertLoRA(
                                lora_a=a_t[r0:r1].contiguous(),
                                lora_b=b_t[r0:r1].contiguous(),
                                scale=eff_scale,
                                out_slice=out_sl,
                            )
                            if kind == "w13":
                                moe_w13_batched[(l_idx, h_i)].append(ba)
                            else:
                                moe_w2_batched[(l_idx, h_i)].append(ba)
                    matched_moe_entries += 1
                    continue

                # 3b. Per-head batched 3D (`mlp.heads.{h}.w13` / `w2` / `w_gate` / `w_up`)
                mh = _MOE_HEAD_BATCHED_RE.match(local)
                if mh:
                    h_i = int(mh.group(1))
                    if h_i < 0 or h_i >= h_cnt:
                        raise ValueError(f"MoE head index {h_i} out of range [0, {h_cnt}) in {raw_base!r}")
                    kind, out_sl = _canonical_moe_tag(mh.group(2), d_exp)
                    exp_in = d_head if kind == "w13" else d_exp
                    exp_out = (d_exp if out_sl is not None else 2 * d_exp) if kind == "w13" else d_head
                    rank = _validate_3d_lora_pair(
                        raw_base, a_t, b_t, expected_batch=e_cnt, expected_in=exp_in, expected_out=exp_out
                    )
                    alpha_val = _resolve_alpha(alpha_t, rank, meta, name=raw_base)
                    eff_scale = smoe * (alpha_val / float(rank))
                    if eff_scale != 0.0:
                        ba = BatchedExpertLoRA(lora_a=a_t, lora_b=b_t, scale=eff_scale, out_slice=out_sl)
                        if kind == "w13":
                            moe_w13_batched[(l_idx, h_i)].append(ba)
                        else:
                            moe_w2_batched[(l_idx, h_i)].append(ba)
                    matched_moe_entries += 1
                    continue

                # 3c. Per-head per-expert 2D (`mlp.heads.{h}.experts.{e}.w13` / `w2`)
                mhe = _MOE_HEAD_EXPERT_RE.match(local)
                if mhe:
                    h_i = int(mhe.group(1))
                    e_i = int(mhe.group(2))
                    if h_i < 0 or h_i >= h_cnt or e_i < 0 or e_i >= e_cnt:
                        raise ValueError(
                            f"MoE (head={h_i}, expert={e_i}) out of range ({h_cnt}, {e_cnt}) in {raw_base!r}"
                        )
                    kind, out_sl = _canonical_moe_tag(mhe.group(3), d_exp)
                    exp_in = d_head if kind == "w13" else d_exp
                    exp_out = (d_exp if out_sl is not None else 2 * d_exp) if kind == "w13" else d_head
                    rank = _validate_2d_lora_pair(raw_base, a_t, b_t, expected_in=exp_in, expected_out=exp_out)
                    alpha_val = _resolve_alpha(alpha_t, rank, meta, name=raw_base)
                    eff_scale = smoe * (alpha_val / float(rank))
                    if eff_scale != 0.0:
                        ad = LoRALinearAdapter(lora_a=a_t, lora_b=b_t, scale=eff_scale, out_slice=out_sl)
                        if kind == "w13":
                            moe_w13_sparse[(l_idx, h_i)][e_i].append(ad)
                        else:
                            moe_w2_sparse[(l_idx, h_i)][e_i].append(ad)
                    matched_moe_entries += 1
                    continue

                # 3d. Flat per-expert 2D (`mlp.moe_mlp.experts.{flat_e}.w13` / `w2`)
                mfe = _MOE_FLAT_EXPERT_RE.match(local)
                if mfe:
                    flat_e = int(mfe.group(1))
                    if flat_e < 0 or flat_e >= h_cnt * e_cnt:
                        raise ValueError(f"MoE flat expert {flat_e} out of range [0, {h_cnt * e_cnt}) in {raw_base!r}")
                    h_i, e_i = divmod(flat_e, e_cnt)
                    kind, out_sl = _canonical_moe_tag(mfe.group(2), d_exp)
                    exp_in = d_head if kind == "w13" else d_exp
                    exp_out = (d_exp if out_sl is not None else 2 * d_exp) if kind == "w13" else d_head
                    rank = _validate_2d_lora_pair(raw_base, a_t, b_t, expected_in=exp_in, expected_out=exp_out)
                    alpha_val = _resolve_alpha(alpha_t, rank, meta, name=raw_base)
                    eff_scale = smoe * (alpha_val / float(rank))
                    if eff_scale != 0.0:
                        ad = LoRALinearAdapter(lora_a=a_t, lora_b=b_t, scale=eff_scale, out_slice=out_sl)
                        if kind == "w13":
                            moe_w13_sparse[(l_idx, h_i)][e_i].append(ad)
                        else:
                            moe_w2_sparse[(l_idx, h_i)][e_i].append(ad)
                    matched_moe_entries += 1
                    continue

        unrecognized.append(raw_base)

    moe_keys = (
        set(moe_w13_batched.keys())
        | set(moe_w2_batched.keys())
        | set(moe_w13_sparse.keys())
        | set(moe_w2_sparse.keys())
    )
    moe_map: dict[tuple[int, int], MoEHeadLoRAAdapter] = {}
    for lh in sorted(moe_keys):
        moe_map[lh] = MoEHeadLoRAAdapter(
            w13_batched=tuple(moe_w13_batched.get(lh, ())),
            w2_batched=tuple(moe_w2_batched.get(lh, ())),
            w13_sparse={e: tuple(v) for e, v in moe_w13_sparse.get(lh, {}).items()},
            w2_sparse={e: tuple(v) for e, v in moe_w2_sparse.get(lh, {}).items()},
        )

    if unrecognized:
        if strict_keys:
            raise ValueError(
                f"Unrecognized MAGI-2 LoRA keys in {source_path!r} ({len(unrecognized)} total): "
                f"{unrecognized[:8]}"
            )
        logging.warning(
            "MAGI2FITQLoRALoader skipped %d unrecognized LoRA key(s) in %s: %s",
            len(unrecognized),
            source_path,
            unrecognized[:6],
        )

    if matched_linear == 0 and matched_moe_entries == 0 and (grouped or unrecognized):
        msg = (
            f"MAGI2FITQLoRALoader matched 0 modules for variant={config.variant!r} from {source_path!r} "
            f"(skipped {len(unrecognized)} key(s))"
        )
        if strict_keys:
            raise ValueError(msg)
        logging.warning("%s", msg)

    src_info = LoRASourceInfo(
        path=str(source_path),
        strength_model=sm,
        strength_moe=smoe,
        matched_linear_adapters=matched_linear,
        matched_moe_heads=len(moe_map),
        skipped_keys=tuple(unrecognized),
    )
    return Magi2LoRAStack(
        linear_adapters={k: tuple(v) for k, v in linear_map.items()},
        moe_adapters=moe_map,
        sources=(src_info,),
    )


def load_magi2_lora_file(
    lora_path: str | Path,
    config: Magi2Config,
    *,
    strength_model: float = 1.0,
    strength_moe: float = 1.0,
    strict_keys: bool = False,
) -> Magi2LoRAStack:
    """Load a `.safetensors` LoRA checkpoint from disk into an immutable `Magi2LoRAStack`."""
    p = Path(lora_path)
    if not p.is_file():
        raise FileNotFoundError(f"LoRA checkpoint file not found: {p}")
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device="cpu") as fh:
        meta = fh.metadata() or {}
        for k in fh.keys():
            tensors[k] = fh.get_tensor(k)
    return load_magi2_lora_state_dict(
        tensors,
        config,
        strength_model=strength_model,
        strength_moe=strength_moe,
        metadata=meta,
        source_path=str(p),
        strict_keys=strict_keys,
    )


def apply_lora_to_handle(
    handle: Any,
    lora_path: str | Path,
    *,
    strength_model: float = 1.0,
    strength_moe: float = 1.0,
    strict_keys: bool = False,
) -> Any:
    """Return a non-destructive `Magi2ModelHandle` with `lora_path` stacked on top of `handle`."""
    sm = float(strength_model)
    smoe = float(strength_moe)
    if not math.isfinite(sm) or not math.isfinite(smoe):
        raise ValueError(f"LoRA strengths must be finite floats, got strength_model={sm}, strength_moe={smoe}")
    if sm == 0.0 and smoe == 0.0:
        return handle
    stack = load_magi2_lora_file(
        lora_path,
        handle.config,
        strength_model=sm,
        strength_moe=smoe,
        strict_keys=strict_keys,
    )
    return handle.with_lora_stack(stack)
