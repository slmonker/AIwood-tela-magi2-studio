# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Bidirectional checkpoint key & tensor-layout mapping for MAGI-2-preview, Refiner, and Flagship."""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Mapping

from safetensors import safe_open
import torch

from ..config import Magi2Config, VariantName

_LAYER_RE = re.compile(r"^block\.layers\.(\d+)\.(.+)$")

FLAGSHIP_NON_LAYER_KEYS = frozenset({
    "post_adapter.final_linear_audio.weight",
    "post_adapter.final_linear_video.weight",
    "pre_adapter.audio_embedder.bias",
    "pre_adapter.audio_embedder.weight",
    "pre_adapter.text_embedder.bias",
    "pre_adapter.text_embedder.weight",
    "pre_adapter.video_embedder.bias",
    "pre_adapter.video_embedder.weight",
})

PREVIEW_NON_LAYER_KEYS = FLAGSHIP_NON_LAYER_KEYS | frozenset({
    "post_adapter.final_norm_audio.weight",
    "post_adapter.final_norm_video.weight",
    "pre_adapter.rope.bands",
})

REFINER_NON_LAYER_KEYS = PREVIEW_NON_LAYER_KEYS

# Exact per-layer key sets confirmed from official Hugging Face model.safetensors.index.json files.
FLAGSHIP_DENSE_KEYS = frozenset({
    "attention.k_norm.weight",
    "attention.linear_g.weight",
    "attention.linear_proj.weight",
    "attention.linear_qkv.weight",
    "attention.pre_norm.weight",
    "attention.q_norm.weight",
    "attention.sinks",
    "mhc_attn.bias",
    "mhc_attn.proj.weight",
    "mhc_mlp.bias",
    "mhc_mlp.proj.weight",
    "mlp.down_proj.weight",
    "mlp.gate_up_proj.weight",
    "mlp.pre_norm.weight",
})

FLAGSHIP_MOE_KEYS = frozenset({
    "attention.k_norm.weight",
    "attention.linear_g.weight",
    "attention.linear_proj.weight",
    "attention.linear_qkv.weight",
    "attention.pre_norm.weight",
    "attention.q_norm.weight",
    "attention.sinks",
    "mhc_attn.bias",
    "mhc_attn.proj.weight",
    "mhc_mlp.bias",
    "mhc_mlp.proj.weight",
    "mlp.merge_linear.weight",
    "mlp.modality_down_proj.weight",
    "mlp.modality_gate_up_proj.weight",
    "mlp.moe_mlp.W_down",
    "mlp.moe_mlp.W_gate_up",
    "mlp.moe_mlp.router.expert_bias",
    "mlp.moe_mlp.router.weight",
    "mlp.pre_norm.weight",
    "mlp.shared_down_proj.weight",
    "mlp.shared_gate_up_proj.weight",
    "mlp.split_linear.weight",
})

PREVIEW_DENSE_KEYS = frozenset({
    "attention.k_norm.weight",
    "attention.linear_g.weight",
    "attention.linear_proj.weight",
    "attention.linear_qkv.weight",
    "attention.pre_norm.weight",
    "attention.q_norm.weight",
    "attention.sinks",
    "mhc_alpha_post_attn",
    "mhc_alpha_post_mlp",
    "mhc_alpha_pre_attn",
    "mhc_alpha_pre_mlp",
    "mhc_alpha_res_attn",
    "mhc_alpha_res_mlp",
    "mhc_bias_post_attn",
    "mhc_bias_post_mlp",
    "mhc_bias_pre_attn",
    "mhc_bias_pre_mlp",
    "mhc_bias_res_attn",
    "mhc_bias_res_mlp",
    "mhc_norm.weight",
    "mhc_phi_fused_attn",
    "mhc_phi_fused_mlp",
    "mlp.down_proj.weight",
    "mlp.pre_norm.weight",
    "mlp.up_gate_proj.weight",
})

PREVIEW_MOE_KEYS = frozenset({
    "attention.k_norm.weight",
    "attention.linear_g.weight",
    "attention.linear_proj.weight",
    "attention.linear_qkv.weight",
    "attention.pre_norm.weight",
    "attention.q_norm.weight",
    "attention.sinks",
    "mhc_alpha_post_attn",
    "mhc_alpha_post_mlp",
    "mhc_alpha_pre_attn",
    "mhc_alpha_pre_mlp",
    "mhc_alpha_res_attn",
    "mhc_alpha_res_mlp",
    "mhc_bias_post_attn",
    "mhc_bias_post_mlp",
    "mhc_bias_pre_attn",
    "mhc_bias_pre_mlp",
    "mhc_bias_res_attn",
    "mhc_bias_res_mlp",
    "mhc_norm.weight",
    "mhc_phi_fused_attn",
    "mhc_phi_fused_mlp",
    "mlp.merge_linear.weight",
    "mlp.modality_specific_shared_expert_fc1.weight",
    "mlp.modality_specific_shared_expert_fc2.weight",
    "mlp.moe_mlp.W_down",
    "mlp.moe_mlp.W_gate",
    "mlp.moe_mlp.W_up",
    "mlp.moe_mlp.gate",
    "mlp.moe_mlp.router.expert_bias",
    "mlp.moe_mlp.router.expert_bias_ema",
    "mlp.pre_norm.weight",
    "mlp.shared_expert_fc1.weight",
    "mlp.shared_expert_fc2.weight",
    "mlp.split_linear.weight",
})

REFINER_LAYER_KEYS = frozenset({
    "attention.k_norm.weight",
    "attention.linear_g.weight",
    "attention.linear_proj.weight",
    "attention.linear_qkv.weight",
    "attention.pre_norm.weight",
    "attention.q_norm.weight",
    "mlp.down_proj.weight",
    "mlp.pre_norm.weight",
    "mlp.up_gate_proj.weight",
})


def parse_layer_key(key: str) -> tuple[int | None, str]:
    """Return `(layer_idx, local_suffix)` for `block.layers.{L}.*`, or `(None, key)`."""
    m = _LAYER_RE.match(key)
    if not m:
        return None, key
    return int(m.group(1)), m.group(2)


def is_protected_non_quant_key(key: str) -> bool:
    """Return True if a key MUST remain BF16/FP32 (mHC, routers, norms, sinks, adapters, linear_g)."""
    _, local = parse_layer_key(key)
    if key.startswith(("pre_adapter.", "post_adapter.")):
        return True
    if local.startswith(("mhc_", "mhc.")):
        return True
    if local.endswith((".pre_norm.weight", ".q_norm.weight", ".k_norm.weight", ".sinks")):
        return True
    if local in ("attn_post_norm.weight", "mlp_post_norm.weight"):
        return True
    if local in (
        "attention.linear_g.weight",
        "mlp.moe_mlp.router.weight",
        "mlp.moe_mlp.router.expert_bias",
        "mlp.moe_mlp.router.expert_bias_ema",
        "mlp.moe_mlp.gate",
    ):
        return True
    return False


def is_routed_expert_key(key: str) -> bool:
    _, local = parse_layer_key(key)
    return local in (
        "mlp.moe_mlp.W_gate_up",
        "mlp.moe_mlp.W_gate",
        "mlp.moe_mlp.W_up",
        "mlp.moe_mlp.W_down",
    )


_CORE_RENAME_MAP = {
    "mlp.up_gate_proj.weight": "mlp.gate_up_proj.weight",
    "mlp.shared_expert_fc1.weight": "mlp.shared_gate_up_proj.weight",
    "mlp.shared_expert_fc2.weight": "mlp.shared_down_proj.weight",
    "mlp.modality_specific_shared_expert_fc1.weight": "mlp.modality_gate_up_proj.weight",
    "mlp.modality_specific_shared_expert_fc2.weight": "mlp.modality_down_proj.weight",
    "mlp.moe_mlp.gate": "mlp.moe_mlp.router.weight",
}


def _ema_bias_layers(keys: Mapping[str, object]) -> set[int | None]:
    return {
        parse_layer_key(k)[0]
        for k in keys
        if parse_layer_key(k)[1] == "mlp.moe_mlp.router.expert_bias_ema"
    }


def _resolve_canonical_core_key(
    full_key: str,
    bias_src: str,
    ema_layers: set[int | None],
) -> tuple[str | None, str]:
    """Return `(canonical_full_key_or_None_if_skipped, canonical_local_suffix)` for a non-expert key."""
    layer_idx, local = parse_layer_key(full_key)
    prefix = f"block.layers.{layer_idx}." if layer_idx is not None else ""
    if local == "mlp.moe_mlp.router.expert_bias_ema":
        if bias_src != "main":
            return prefix + "mlp.moe_mlp.router.expert_bias", "mlp.moe_mlp.router.expert_bias"
        return None, local
    if local == "mlp.moe_mlp.router.expert_bias":
        if layer_idx in ema_layers and bias_src != "main":
            return None, local
        return prefix + local, local
    canon_local = _CORE_RENAME_MAP.get(local, local)
    return prefix + canon_local, canon_local


def canonicalize_core_shapes(
    raw_shapes: Mapping[str, tuple[int, ...]],
    variant: VariantName,
    *,
    router_bias_source: str | None = None,
) -> dict[str, tuple[int, ...]]:
    """Canonicalize raw HF core tensor shapes (excluding routed experts) per layer without loading weight data."""
    bias_src = (router_bias_source or os.environ.get("MAGI2_ROUTER_BIAS_SOURCE") or "ema").strip().lower()
    ema_layers = _ema_bias_layers(raw_shapes)
    out: dict[str, tuple[int, ...]] = {}
    for full_key, shape in raw_shapes.items():
        if is_routed_expert_key(full_key):
            continue
        canon_key, canon_local = _resolve_canonical_core_key(full_key, bias_src, ema_layers)
        if canon_key is None:
            continue
        if canon_key in out:
            raise ValueError(
                f"Ambiguous source checkpoint keys mapping to canonical key {canon_key!r} (duplicate alias {full_key!r})"
            )
        shp = tuple(int(d) for d in shape)
        if canon_local == "attention.sinks" and len(shp) == 2 and shp[0] == 1:
            shp = (shp[1],)
        out[canon_key] = shp
    return out


def canonicalize_core_layer_state_dict(
    raw_layer_sd: Mapping[str, torch.Tensor],
    variant: VariantName,
    *,
    router_bias_source: str | None = None,
) -> dict[str, torch.Tensor]:
    """Normalize raw HF core tensors (excluding routed expert weights) into canonical names using per-layer EMA rules.

    Canonical names follow Flagship's clean module naming (`gate_up_proj`, `shared_gate_up_proj`,
    `shared_down_proj`, `modality_gate_up_proj`, `modality_down_proj`, `router.weight`,
    `router.expert_bias`) while preserving variant-specific mHC parameters verbatim.

    Router bias parity (`SandAI-org/MAGI-2-preview/inference/model/checkpointing.py:_apply_router_bias_ema`):
    Preview inference loads EMA-smoothed model weights and copies `expert_bias_ema -> expert_bias`
    by default per layer so routing biases match the EMA weights. Set `MAGI2_ROUTER_BIAS_SOURCE=main`
    (or `router_bias_source="main"`) to retain raw `expert_bias` instead.
    """
    bias_src = (router_bias_source or os.environ.get("MAGI2_ROUTER_BIAS_SOURCE") or "ema").strip().lower()
    ema_layers = _ema_bias_layers(raw_layer_sd)
    out: dict[str, torch.Tensor] = {}

    for full_key, tensor in raw_layer_sd.items():
        if is_routed_expert_key(full_key):
            continue
        canon_key, canon_local = _resolve_canonical_core_key(full_key, bias_src, ema_layers)
        if canon_key is None:
            continue
        if canon_key in out:
            raise ValueError(
                f"Ambiguous source checkpoint keys mapping to canonical key {canon_key!r} (duplicate alias {full_key!r})"
            )
        val = tensor
        if canon_local == "mlp.moe_mlp.router.expert_bias":
            val = val.float().clone()
        elif canon_local == "attention.sinks" and val.ndim == 2 and val.shape[0] == 1:
            val = val.squeeze(0).float()
        elif canon_local == "mlp.moe_mlp.router.weight":
            val = val.float()
        out[canon_key] = val
    return out


def extract_canonical_head_experts(
    raw_layer_sd: Mapping[str, torch.Tensor],
    layer_idx: int,
    head_idx: int,
    config: Magi2Config,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return canonical `(W_gate_up [E, 2*I, D], W_down [E, D, I])` for one routing head.

    Handles both:
      - Flagship: `W_gate_up` `[H*E, 2*I, D]` and `W_down` `[H*E, D, I]`
      - Preview:  `W_gate` `[H*E, D, I]`, `W_up` `[H*E, D, I]`, and `W_down` `[H*E, I, D]`
    Notice Preview weights are stored transposed (`[D, I]` and `[I, D]`), so we transpose
    each expert matrix into canonical row-major linear layout (`[out_features, in_features]`)
    and concatenate `[gate; up]` along the output dimension (`2*I`).
    """
    prefix = f"block.layers.{layer_idx}.mlp.moe_mlp."
    e_cnt = config.moe.num_experts
    i_dim = config.moe.expert_intermediate_size
    d_dim = config.moe_d_head
    row0 = head_idx * e_cnt
    row1 = row0 + e_cnt

    if (prefix + "W_gate_up") in raw_layer_sd:
        w13 = raw_layer_sd[prefix + "W_gate_up"][row0:row1].contiguous()
        w2 = raw_layer_sd[prefix + "W_down"][row0:row1].contiguous()
    elif (prefix + "W_gate") in raw_layer_sd and (prefix + "W_up") in raw_layer_sd:
        wg = raw_layer_sd[prefix + "W_gate"][row0:row1]  # [E, D, I]
        wu = raw_layer_sd[prefix + "W_up"][row0:row1]    # [E, D, I]
        w13 = torch.cat([wg.transpose(-1, -2), wu.transpose(-1, -2)], dim=1).contiguous()  # [E, 2*I, D]
        del wg, wu
        wd = raw_layer_sd[prefix + "W_down"][row0:row1]  # [E, I, D]
        w2 = wd.transpose(-1, -2).contiguous()  # [E, D, I]
        del wd
    else:
        raise KeyError(f"Missing routed expert tensors under {prefix!r}")

    if tuple(w13.shape) != (e_cnt, 2 * i_dim, d_dim):
        raise ValueError(
            f"Layer {layer_idx} head {head_idx} W_gate_up shape {tuple(w13.shape)} != {(e_cnt, 2 * i_dim, d_dim)}"
        )
    if tuple(w2.shape) != (e_cnt, d_dim, i_dim):
        raise ValueError(
            f"Layer {layer_idx} head {head_idx} W_down shape {tuple(w2.shape)} != {(e_cnt, d_dim, i_dim)}"
        )
    return w13, w2


def extract_canonical_head_experts_from_weight_map(
    weight_map: Mapping[str, Path],
    layer_idx: int,
    head_idx: int,
    config: Magi2Config,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream-slice ONLY one routing head's `(W_gate_up, W_down)` directly from safetensors shards.

    Avoids loading all `H` heads of an MoE layer into RAM at once (~1.6 GB peak instead of ~25.8 GB
    on Flagship 482B).
    """
    prefix = f"block.layers.{layer_idx}.mlp.moe_mlp."
    e_cnt = config.moe.num_experts
    i_dim = config.moe.expert_intermediate_size
    d_dim = config.moe_d_head
    row0 = head_idx * e_cnt
    row1 = row0 + e_cnt

    def _read_slice(key: str) -> torch.Tensor:
        with safe_open(str(weight_map[key]), framework="pt", device="cpu") as fh:
            return fh.get_slice(key)[row0:row1]

    if (prefix + "W_gate_up") in weight_map:
        w13 = _read_slice(prefix + "W_gate_up").contiguous()
        w2 = _read_slice(prefix + "W_down").contiguous()
    elif (prefix + "W_gate") in weight_map and (prefix + "W_up") in weight_map:
        wg = _read_slice(prefix + "W_gate")  # [E, D, I]
        wu = _read_slice(prefix + "W_up")    # [E, D, I]
        w13 = torch.cat([wg.transpose(-1, -2), wu.transpose(-1, -2)], dim=1).contiguous()
        del wg, wu
        wd = _read_slice(prefix + "W_down")  # [E, I, D]
        w2 = wd.transpose(-1, -2).contiguous()
        del wd
    else:
        raise KeyError(f"Missing routed expert tensors under {prefix!r}")

    if tuple(w13.shape) != (e_cnt, 2 * i_dim, d_dim):
        raise ValueError(
            f"Layer {layer_idx} head {head_idx} W_gate_up shape {tuple(w13.shape)} != {(e_cnt, 2 * i_dim, d_dim)}"
        )
    if tuple(w2.shape) != (e_cnt, d_dim, i_dim):
        raise ValueError(
            f"Layer {layer_idx} head {head_idx} W_down shape {tuple(w2.shape)} != {(e_cnt, d_dim, i_dim)}"
        )
    return w13, w2
