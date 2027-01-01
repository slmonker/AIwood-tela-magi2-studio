# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Verified config definitions for MAGI-2-preview (114B + Refiner) and MAGI-2 (482B)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Literal, Optional

VariantName = Literal["preview", "refiner", "flagship"]
MHCStyle = Literal["none", "preview", "flagship"]
SwigluLayout = Literal["interleaved", "chunked"]
AudioVAEType = Literal["stable_audio_open", "ear_vae"]
RefinerAttnMode = Literal["frame_window", "block_grid", "block_scan"]


def require_strict_int(
    val: Any,
    label: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    """Require an exact non-bool integer (rejects floats like 2.9 and bools that `int()` silently coerces)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Expected exact integer for {label}, got {val!r} ({type(val).__name__})")
    if min_val is not None and val < min_val:
        raise ValueError(f"{label} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{label} must be <= {max_val}, got {val}")
    return val


def _require_strict_int_seq(
    raw_seq: Any,
    label: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
    unique: bool = False,
) -> tuple[int, ...]:
    if not isinstance(raw_seq, (list, tuple, range)):
        raise ValueError(f"Expected list/tuple of integers for {label}, got {type(raw_seq).__name__}")
    out = tuple(
        require_strict_int(x, f"{label}[{i}]", min_val=min_val, max_val=max_val)
        for i, x in enumerate(raw_seq)
    )
    if unique and len(set(out)) != len(out):
        raise ValueError(f"{label} must not contain duplicate layer indices, got {out!r}")
    return out


@dataclass(frozen=True)
class Magi2RefinerWindowConfig:
    """Spatial-temporal local attention parameters matching SandAI `Magi2RefinerDataProxy`."""

    mode: RefinerAttnMode = "frame_window"
    block_t_size: int = 8
    block_h_size: int = 4
    block_w_size: int = 4
    block_t_radius: int = 2
    block_h_radius: int = 2
    block_w_radius: int = 2
    win_size: int = 384

    def __post_init__(self) -> None:
        if self.mode not in ("frame_window", "block_grid", "block_scan"):
            raise ValueError(f"Unsupported Refiner window mode: {self.mode!r}")
        for name, val in (
            ("block_t_size", self.block_t_size),
            ("block_h_size", self.block_h_size),
            ("block_w_size", self.block_w_size),
            ("win_size", self.win_size),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                raise ValueError(f"Magi2RefinerWindowConfig.{name} must be a positive int, got {val!r}")
        for name, val in (
            ("block_t_radius", self.block_t_radius),
            ("block_h_radius", self.block_h_radius),
            ("block_w_radius", self.block_w_radius),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"Magi2RefinerWindowConfig.{name} must be a non-negative int, got {val!r}")


@dataclass(frozen=True)
class Magi2MHCConfig:
    enabled: bool = True
    style: MHCStyle = "flagship"
    num_stream: int = 4
    alpha_init: float = 0.01
    sinkhorn_iters: int = 20
    sinkhorn_eps: float = 1e-12


@dataclass(frozen=True)
class Magi2MoEConfig:
    enabled: bool = True
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    num_heads: int = 16
    moe_layers: tuple[int, ...] = tuple(range(2, 38))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    split_merge_intermediate_size: int | None = 8192
    score_func: Literal["sigmoid", "softmax"] = "sigmoid"
    route_norm: bool = True
    norm_eps: float = 1e-12


@dataclass(frozen=True)
class Magi2SamplingConfig:
    vae_stride: tuple[int, int, int] = (4, 16, 16)
    z_dim: int = 48
    num_inference_steps: int = 16
    video_shift: float = 7.0
    audio_shift: float = 3.0
    time_channel_dim: int = 64
    audio_latent_fps: float = 44100.0 / 1024.0
    time_pos_fps: float = 5.0
    default_fps: float = 25.0
    cfg_free: bool = True
    video_guidance_scale: float = 1.0
    audio_guidance_scale: float = 1.0
    use_ref_for_uncond: bool = False


@dataclass(frozen=True)
class Magi2Config:
    variant: VariantName
    num_layers: int
    hidden_size: int
    head_dim: int
    num_heads_q: int
    num_heads_kv: int
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    intermediate_size: int = 16384
    mm_layers: tuple[int, ...] = ()
    use_multimodal_rope: bool = True
    use_attn_sinks: bool = True
    swiglu_layout: SwigluLayout = "chunked"
    swiglu_alpha: float = 1.702
    swiglu_limit: float = 7.0
    swiglu_bias: float = 1.0
    rms_norm_weight_bias: float = 0.0
    has_post_final_norm: bool = False
    audio_vae_type: AudioVAEType = "ear_vae"
    local_attn_layers: tuple[int, ...] = ()
    post_norm_layers: tuple[int, ...] = ()
    frame_receptive_field: int = 11
    refiner_attn_mode: RefinerAttnMode = "frame_window"
    refiner_window: Magi2RefinerWindowConfig = field(default_factory=Magi2RefinerWindowConfig)
    mhc: Magi2MHCConfig = field(default_factory=Magi2MHCConfig)
    moe: Magi2MoEConfig = field(default_factory=Magi2MoEConfig)
    sampling: Magi2SamplingConfig = field(default_factory=Magi2SamplingConfig)

    def __post_init__(self) -> None:
        require_strict_int(self.num_layers, "Magi2Config.num_layers", min_val=1)
        require_strict_int(self.frame_receptive_field, "Magi2Config.frame_receptive_field", min_val=0)
        for field_name, seq in (
            ("local_attn_layers", self.local_attn_layers),
            ("mm_layers", self.mm_layers),
            ("post_norm_layers", self.post_norm_layers),
        ):
            _require_strict_int_seq(
                seq, f"Magi2Config.{field_name}", min_val=0, max_val=self.num_layers - 1, unique=True
            )
        if self.moe.enabled:
            _require_strict_int_seq(
                self.moe.moe_layers,
                "Magi2Config.moe.moe_layers",
                min_val=0,
                max_val=self.num_layers - 1,
                unique=True,
            )
        else:
            _require_strict_int_seq(self.moe.moe_layers, "Magi2Config.moe.moe_layers", min_val=0, unique=True)

    @property
    def moe_input_width(self) -> int:
        if not self.moe.enabled:
            return self.hidden_size
        return self.moe.split_merge_intermediate_size or self.hidden_size

    @property
    def moe_d_head(self) -> int:
        if not self.moe.enabled:
            return 0
        if self.moe_input_width % self.moe.num_heads != 0:
            raise ValueError(
                f"MoE input width {self.moe_input_width} not divisible by num_heads={self.moe.num_heads}"
            )
        return self.moe_input_width // self.moe.num_heads

    @property
    def adapter_width(self) -> int:
        streams = self.mhc.num_stream if self.mhc.enabled else 1
        return self.hidden_size * streams

    @property
    def dense_layers(self) -> tuple[int, ...]:
        if not self.moe.enabled:
            return tuple(range(self.num_layers))
        moe_set = set(self.moe.moe_layers)
        return tuple(i for i in range(self.num_layers) if i not in moe_set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "head_dim": self.head_dim,
            "num_heads_q": self.num_heads_q,
            "num_heads_kv": self.num_heads_kv,
            "video_in_channels": self.video_in_channels,
            "audio_in_channels": self.audio_in_channels,
            "text_in_channels": self.text_in_channels,
            "intermediate_size": self.intermediate_size,
            "mm_layers": list(self.mm_layers),
            "use_multimodal_rope": self.use_multimodal_rope,
            "use_attn_sinks": self.use_attn_sinks,
            "swiglu_layout": self.swiglu_layout,
            "swiglu_alpha": self.swiglu_alpha,
            "swiglu_limit": self.swiglu_limit,
            "swiglu_bias": self.swiglu_bias,
            "rms_norm_weight_bias": self.rms_norm_weight_bias,
            "has_post_final_norm": self.has_post_final_norm,
            "audio_vae_type": self.audio_vae_type,
            "local_attn_layers": list(self.local_attn_layers),
            "post_norm_layers": list(self.post_norm_layers),
            "frame_receptive_field": self.frame_receptive_field,
            "refiner_attn_mode": self.refiner_attn_mode,
            "refiner_window": {
                "mode": self.refiner_window.mode,
                "block_t_size": self.refiner_window.block_t_size,
                "block_h_size": self.refiner_window.block_h_size,
                "block_w_size": self.refiner_window.block_w_size,
                "block_t_radius": self.refiner_window.block_t_radius,
                "block_h_radius": self.refiner_window.block_h_radius,
                "block_w_radius": self.refiner_window.block_w_radius,
                "win_size": self.refiner_window.win_size,
            },
            "mhc": {
                "enabled": self.mhc.enabled,
                "style": self.mhc.style,
                "num_stream": self.mhc.num_stream,
                "alpha_init": self.mhc.alpha_init,
                "sinkhorn_iters": self.mhc.sinkhorn_iters,
                "sinkhorn_eps": self.mhc.sinkhorn_eps,
            },
            "moe": {
                "enabled": self.moe.enabled,
                "num_experts": self.moe.num_experts,
                "top_k": self.moe.top_k,
                "route_scale": self.moe.route_scale,
                "num_heads": self.moe.num_heads,
                "moe_layers": list(self.moe.moe_layers),
                "expert_intermediate_size": self.moe.expert_intermediate_size,
                "shared_expert_intermediate_size": self.moe.shared_expert_intermediate_size,
                "modality_specific_expert_intermediate_size": self.moe.modality_specific_expert_intermediate_size,
                "split_merge_intermediate_size": self.moe.split_merge_intermediate_size,
                "score_func": self.moe.score_func,
                "route_norm": self.moe.route_norm,
                "norm_eps": self.moe.norm_eps,
            },
            "sampling": {
                "vae_stride": list(self.sampling.vae_stride),
                "z_dim": self.sampling.z_dim,
                "num_inference_steps": self.sampling.num_inference_steps,
                "video_shift": self.sampling.video_shift,
                "audio_shift": self.sampling.audio_shift,
                "time_channel_dim": self.sampling.time_channel_dim,
                "audio_latent_fps": self.sampling.audio_latent_fps,
                "time_pos_fps": self.sampling.time_pos_fps,
                "default_fps": self.sampling.default_fps,
                "cfg_free": self.sampling.cfg_free,
                "video_guidance_scale": self.sampling.video_guidance_scale,
                "audio_guidance_scale": self.sampling.audio_guidance_scale,
                "use_ref_for_uncond": self.sampling.use_ref_for_uncond,
            },
        }


def magi2_preview_config() -> Magi2Config:
    """Verified schema for `sand-ai/MAGI-2-preview` Base (114B / A6B)."""
    return Magi2Config(
        variant="preview",
        num_layers=40,
        hidden_size=3072,
        head_dim=128,
        num_heads_q=24,
        num_heads_kv=24,
        video_in_channels=48,
        audio_in_channels=64,
        text_in_channels=5120,
        intermediate_size=8192,  # int(3072 * 4 * 2/3) // 128 * 128
        mm_layers=(0, 1, 38, 39),
        use_multimodal_rope=False,
        use_attn_sinks=True,
        swiglu_layout="interleaved",
        rms_norm_weight_bias=1.0,
        has_post_final_norm=True,
        audio_vae_type="stable_audio_open",
        mhc=Magi2MHCConfig(
            enabled=True,
            style="preview",
            num_stream=4,
            alpha_init=0.01,
            sinkhorn_iters=20,
            sinkhorn_eps=1e-12,
        ),
        moe=Magi2MoEConfig(
            enabled=True,
            num_experts=256,
            top_k=6,
            route_scale=4.9,
            num_heads=12,
            moe_layers=tuple(range(2, 38)),
            expert_intermediate_size=1280,
            shared_expert_intermediate_size=1280,
            modality_specific_expert_intermediate_size=1280,
            split_merge_intermediate_size=None,  # 3072 / 12 = d_head 256
        ),
        sampling=Magi2SamplingConfig(
            vae_stride=(8, 16, 16),
            z_dim=48,
            num_inference_steps=100,
            video_shift=7.0,
            audio_shift=7.0,
            time_channel_dim=64,
            audio_latent_fps=25.0,
            time_pos_fps=3.125,
            default_fps=12.5,
            cfg_free=False,
            video_guidance_scale=5.0,
            audio_guidance_scale=7.0,
            use_ref_for_uncond=True,
        ),
    )


def magi2_refiner_config() -> Magi2Config:
    """Verified schema for `sand-ai/MAGI-2-preview` Refiner (Dense 30L)."""
    return Magi2Config(
        variant="refiner",
        num_layers=30,
        hidden_size=4096,
        head_dim=128,
        num_heads_q=32,
        num_heads_kv=8,
        video_in_channels=48,
        audio_in_channels=64,
        text_in_channels=5120,
        intermediate_size=10920,  # int(4096 * 4 * 2/3) // 4 * 4 (SandAI magi2_refiner)
        mm_layers=(0, 1, 28, 29),
        use_multimodal_rope=False,
        use_attn_sinks=False,
        swiglu_layout="interleaved",
        rms_norm_weight_bias=1.0,
        has_post_final_norm=True,
        audio_vae_type="stable_audio_open",
        local_attn_layers=tuple(range(30)),
        post_norm_layers=(),
        frame_receptive_field=11,
        refiner_attn_mode="block_grid",
        refiner_window=Magi2RefinerWindowConfig(
            mode="block_grid",
            block_t_size=8,
            block_h_size=4,
            block_w_size=4,
            block_t_radius=2,
            block_h_radius=2,
            block_w_radius=2,
            win_size=384,
        ),
        mhc=Magi2MHCConfig(enabled=False, style="none", num_stream=1),
        moe=Magi2MoEConfig(enabled=False, moe_layers=()),
        sampling=Magi2SamplingConfig(
            vae_stride=(4, 16, 16),
            z_dim=48,
            num_inference_steps=5,
            video_shift=5.0,
            audio_shift=5.0,
            time_channel_dim=0,
            audio_latent_fps=25.0,
            time_pos_fps=3.125,
            default_fps=25.0,
            cfg_free=False,
            video_guidance_scale=2.0,
            audio_guidance_scale=5.0,
            use_ref_for_uncond=True,
        ),
    )


def magi2_flagship_config() -> Magi2Config:
    """Verified schema for `sand-ai/MAGI-2` Flagship (482B / A27B)."""
    return Magi2Config(
        variant="flagship",
        num_layers=40,
        hidden_size=6144,
        head_dim=128,
        num_heads_q=64,
        num_heads_kv=8,
        video_in_channels=48,
        audio_in_channels=64,
        text_in_channels=5120,
        intermediate_size=16384,
        mm_layers=(0, 1, 38, 39),
        use_multimodal_rope=True,
        use_attn_sinks=True,
        swiglu_layout="chunked",
        rms_norm_weight_bias=0.0,
        has_post_final_norm=False,
        audio_vae_type="ear_vae",
        mhc=Magi2MHCConfig(
            enabled=True,
            style="flagship",
            num_stream=4,
            sinkhorn_iters=20,
            sinkhorn_eps=1e-12,
        ),
        moe=Magi2MoEConfig(
            enabled=True,
            num_experts=256,
            top_k=8,
            route_scale=5.16,
            num_heads=16,
            moe_layers=tuple(range(2, 38)),
            expert_intermediate_size=2048,
            shared_expert_intermediate_size=2048,
            modality_specific_expert_intermediate_size=2048,
            split_merge_intermediate_size=8192,  # 8192 / 16 = d_head 512
        ),
        sampling=Magi2SamplingConfig(
            vae_stride=(4, 16, 16),
            z_dim=48,
            num_inference_steps=16,
            video_shift=7.0,
            audio_shift=3.0,
            time_channel_dim=64,
            audio_latent_fps=44100.0 / 1024.0,
            time_pos_fps=5.0,
            default_fps=25.0,
            cfg_free=True,
            video_guidance_scale=1.0,
            audio_guidance_scale=1.0,
        ),
    )


def detect_variant_from_keys(keys: set[str] | list[str]) -> VariantName:
    """Detect MAGI-2 variant strictly from checkpoint tensor names."""
    key_set = set(keys)
    if any(k.endswith(".moe_mlp.W_gate_up") or ".mhc_attn.proj.weight" in k for k in key_set):
        return "flagship"
    if any(k.endswith(".moe_mlp.W_gate") or ".mhc_phi_fused_attn" in k for k in key_set):
        return "preview"
    if any(k.endswith(".mlp.up_gate_proj.weight") for k in key_set) and not any(
        ".moe_mlp." in k for k in key_set
    ):
        return "refiner"
    raise ValueError("Unable to identify MAGI-2 variant from checkpoint tensor keys")


def _parse_refiner_window_config(
    attn_cfg: dict[str, Any] | None,
    *,
    default_mode: RefinerAttnMode = "frame_window",
) -> tuple[RefinerAttnMode, Magi2RefinerWindowConfig, Optional[int], tuple[int, ...], bool]:
    """Parse SandAI `attn_config` (`configs/magi2_refiner.json`) matching `Magi2RefinerDataProxy` defaults/precedence.

    Returns `(mode, window_cfg, nested_frame_rf_or_None, full_attn_layers, is_explicit_dense)`.
    """
    if attn_cfg is None or attn_cfg == {}:
        return default_mode, Magi2RefinerWindowConfig(mode=default_mode), None, (), False
    if not isinstance(attn_cfg, dict):
        raise ValueError(f"Refiner attn_config must be a mapping, got {type(attn_cfg).__name__}")
    raw_mode_val = attn_cfg.get("mode", "")
    if not isinstance(raw_mode_val, str):
        raise ValueError(f"Refiner attn_config.mode must be a string, got {raw_mode_val!r}")
    mode_raw = raw_mode_val.lower()
    raw_win = attn_cfg.get("window")
    if raw_win is not None and not isinstance(raw_win, dict):
        raise ValueError(f"Refiner attn_config.window must be a mapping, got {type(raw_win).__name__}")
    win_cfg = raw_win if isinstance(raw_win, dict) else {}
    merged = {**attn_cfg, **win_cfg}
    full_layers = _require_strict_int_seq(merged.get("full_attn_layers", ()), "attn_config.full_attn_layers", min_val=0)
    raw_nested_rf = merged.get("frame_receptive_field")
    nested_rf: Optional[int] = None
    if raw_nested_rf is not None:
        rf_int = require_strict_int(raw_nested_rf, "attn_config.frame_receptive_field", min_val=-1)
        if rf_int >= 0:
            nested_rf = rf_int

    is_explicit_dense = False
    if mode_raw in ("window", "local"):
        level = str(merged.get("level", "block")).lower()
        if level == "frame":
            parsed_mode: RefinerAttnMode = "frame_window"
        elif level == "block":
            bmode = str(merged.get("block_mode", merged.get("window_block_mode", "scan"))).lower()
            if bmode == "grid":
                parsed_mode = "block_grid"
            elif bmode == "scan":
                parsed_mode = "block_scan"
            else:
                raise ValueError(f"Unsupported Refiner block window mode: {bmode!r}")
        else:
            raise ValueError(f"Unsupported Refiner window attention level: {level!r}")
    elif mode_raw == "":
        parsed_mode = default_mode
    elif mode_raw == "dense":
        parsed_mode = default_mode
        is_explicit_dense = True
    else:
        raise ValueError(f"Unsupported Refiner attention mode: {mode_raw!r}")

    # Match SandAI `gh_refiner_data_proxy.py:678-705` fallback defaults when fields are omitted from attn_config.
    bt = require_strict_int(merged.get("block_t_size", 1), "attn_config.block_t_size", min_val=1)
    bs = require_strict_int(merged.get("block_size", 1), "attn_config.block_size", min_val=1)
    bh = require_strict_int(merged.get("block_h_size", bs), "attn_config.block_h_size", min_val=1)
    bw = require_strict_int(merged.get("block_w_size", bs), "attn_config.block_w_size", min_val=1)
    rt = require_strict_int(merged.get("block_t_radius", 1), "attn_config.block_t_radius", min_val=0)
    rh = require_strict_int(merged.get("block_h_radius", 1), "attn_config.block_h_radius", min_val=0)
    rw = require_strict_int(merged.get("block_w_radius", 1), "attn_config.block_w_radius", min_val=0)
    ws = require_strict_int(merged.get("win_size", 1), "attn_config.win_size", min_val=1)
    win_obj = Magi2RefinerWindowConfig(
        mode=parsed_mode,
        block_t_size=bt,
        block_h_size=bh,
        block_w_size=bw,
        block_t_radius=rt,
        block_h_radius=rh,
        block_w_radius=rw,
        win_size=ws,
    )
    return parsed_mode, win_obj, nested_rf, full_layers, is_explicit_dense


def _default_mm_layers(n_layers: int, base: Magi2Config) -> tuple[int, ...]:
    if n_layers == base.num_layers:
        return base.mm_layers
    return tuple(sorted({0, n_layers - 1}))


def config_from_dict(raw: dict[str, Any]) -> Magi2Config:
    """Build a `Magi2Config` from an official HF/GitHub config.json or a serialized manifest dict."""
    if "variant" in raw and "mhc" in raw and "moe" in raw:
        variant_val = raw["variant"]
        base_v = (
            magi2_preview_config()
            if variant_val == "preview"
            else magi2_refiner_config()
            if variant_val == "refiner"
            else magi2_flagship_config()
        )
        mhc = raw["mhc"]
        moe = raw["moe"]
        samp = raw.get("sampling", {})
        n_layers = require_strict_int(raw["num_layers"], "num_layers", min_val=1)
        default_local = tuple(range(n_layers)) if variant_val == "refiner" else ()
        raw_rmode = raw.get("refiner_attn_mode", base_v.refiner_attn_mode)
        if raw_rmode == "block_window":
            raw_rmode = "block_grid"
        rw_raw = raw.get("refiner_window", {})
        if isinstance(rw_raw, dict) and rw_raw:
            rmode_rw = rw_raw.get("mode", raw_rmode)
            if rmode_rw == "block_window":
                rmode_rw = "block_grid"
            ref_win = Magi2RefinerWindowConfig(
                mode=rmode_rw,
                block_t_size=require_strict_int(
                    rw_raw.get("block_t_size", base_v.refiner_window.block_t_size),
                    "refiner_window.block_t_size",
                    min_val=1,
                ),
                block_h_size=require_strict_int(
                    rw_raw.get("block_h_size", base_v.refiner_window.block_h_size),
                    "refiner_window.block_h_size",
                    min_val=1,
                ),
                block_w_size=require_strict_int(
                    rw_raw.get("block_w_size", base_v.refiner_window.block_w_size),
                    "refiner_window.block_w_size",
                    min_val=1,
                ),
                block_t_radius=require_strict_int(
                    rw_raw.get("block_t_radius", base_v.refiner_window.block_t_radius),
                    "refiner_window.block_t_radius",
                    min_val=0,
                ),
                block_h_radius=require_strict_int(
                    rw_raw.get("block_h_radius", base_v.refiner_window.block_h_radius),
                    "refiner_window.block_h_radius",
                    min_val=0,
                ),
                block_w_radius=require_strict_int(
                    rw_raw.get("block_w_radius", base_v.refiner_window.block_w_radius),
                    "refiner_window.block_w_radius",
                    min_val=0,
                ),
                win_size=require_strict_int(
                    rw_raw.get("win_size", base_v.refiner_window.win_size),
                    "refiner_window.win_size",
                    min_val=1,
                ),
            )
            raw_rmode = ref_win.mode
        elif rw_raw is not None and not isinstance(rw_raw, dict):
            raise ValueError(f"refiner_window must be a mapping, got {type(rw_raw).__name__}")
        else:
            ref_win = Magi2RefinerWindowConfig(mode=raw_rmode)
        sm_raw = moe.get("split_merge_intermediate_size", base_v.moe.split_merge_intermediate_size)
        sm_val = (
            None
            if sm_raw is None
            else require_strict_int(sm_raw, "moe.split_merge_intermediate_size", min_val=1)
        )
        vae_stride = _require_strict_int_seq(
            samp.get("vae_stride", base_v.sampling.vae_stride), "sampling.vae_stride", min_val=1
        )
        if len(vae_stride) != 3:
            raise ValueError(f"sampling.vae_stride must have length 3, got {vae_stride!r}")
        return Magi2Config(
            variant=variant_val,
            num_layers=n_layers,
            hidden_size=require_strict_int(raw["hidden_size"], "hidden_size", min_val=1),
            head_dim=require_strict_int(raw["head_dim"], "head_dim", min_val=1),
            num_heads_q=require_strict_int(raw["num_heads_q"], "num_heads_q", min_val=1),
            num_heads_kv=require_strict_int(raw["num_heads_kv"], "num_heads_kv", min_val=1),
            video_in_channels=require_strict_int(
                raw.get("video_in_channels", base_v.video_in_channels), "video_in_channels", min_val=1
            ),
            audio_in_channels=require_strict_int(
                raw.get("audio_in_channels", base_v.audio_in_channels), "audio_in_channels", min_val=1
            ),
            text_in_channels=require_strict_int(
                raw.get("text_in_channels", base_v.text_in_channels), "text_in_channels", min_val=1
            ),
            intermediate_size=require_strict_int(raw["intermediate_size"], "intermediate_size", min_val=1),
            mm_layers=_require_strict_int_seq(
                raw.get("mm_layers", _default_mm_layers(n_layers, base_v)),
                "mm_layers",
                min_val=0,
                max_val=n_layers - 1,
            ),
            use_multimodal_rope=bool(raw.get("use_multimodal_rope", base_v.use_multimodal_rope)),
            use_attn_sinks=bool(raw.get("use_attn_sinks", base_v.use_attn_sinks)),
            swiglu_layout=raw.get("swiglu_layout", base_v.swiglu_layout),
            swiglu_alpha=float(raw.get("swiglu_alpha", base_v.swiglu_alpha)),
            swiglu_limit=float(raw.get("swiglu_limit", base_v.swiglu_limit)),
            swiglu_bias=float(raw.get("swiglu_bias", base_v.swiglu_bias)),
            rms_norm_weight_bias=float(raw.get("rms_norm_weight_bias", base_v.rms_norm_weight_bias)),
            has_post_final_norm=bool(raw.get("has_post_final_norm", base_v.has_post_final_norm)),
            audio_vae_type=raw.get("audio_vae_type", base_v.audio_vae_type),
            local_attn_layers=_require_strict_int_seq(
                raw.get("local_attn_layers", default_local),
                "local_attn_layers",
                min_val=0,
                max_val=n_layers - 1,
            ),
            post_norm_layers=_require_strict_int_seq(
                raw.get("post_norm_layers", base_v.post_norm_layers),
                "post_norm_layers",
                min_val=0,
                max_val=n_layers - 1,
            ),
            frame_receptive_field=require_strict_int(
                raw.get("frame_receptive_field", base_v.frame_receptive_field),
                "frame_receptive_field",
                min_val=0,
            ),
            refiner_attn_mode=raw_rmode,
            refiner_window=ref_win,
            mhc=Magi2MHCConfig(
                enabled=bool(mhc.get("enabled", base_v.mhc.enabled)),
                style=mhc.get("style", base_v.mhc.style),
                num_stream=require_strict_int(
                    mhc.get("num_stream", base_v.mhc.num_stream), "mhc.num_stream", min_val=1
                ),
                alpha_init=float(mhc.get("alpha_init", base_v.mhc.alpha_init)),
                sinkhorn_iters=require_strict_int(
                    mhc.get("sinkhorn_iters", base_v.mhc.sinkhorn_iters), "mhc.sinkhorn_iters", min_val=1
                ),
                sinkhorn_eps=float(mhc.get("sinkhorn_eps", base_v.mhc.sinkhorn_eps)),
            ),
            moe=Magi2MoEConfig(
                enabled=bool(moe.get("enabled", base_v.moe.enabled)),
                num_experts=require_strict_int(
                    moe.get("num_experts", base_v.moe.num_experts), "moe.num_experts", min_val=1
                ),
                top_k=require_strict_int(moe.get("top_k", base_v.moe.top_k), "moe.top_k", min_val=1),
                route_scale=float(moe.get("route_scale", base_v.moe.route_scale)),
                num_heads=require_strict_int(
                    moe.get("num_heads", base_v.moe.num_heads), "moe.num_heads", min_val=1
                ),
                moe_layers=_require_strict_int_seq(
                    moe.get("moe_layers", base_v.moe.moe_layers if n_layers == base_v.num_layers else ()),
                    "moe.moe_layers",
                    min_val=0,
                    max_val=n_layers - 1,
                ),
                expert_intermediate_size=require_strict_int(
                    moe.get("expert_intermediate_size", base_v.moe.expert_intermediate_size),
                    "moe.expert_intermediate_size",
                    min_val=1,
                ),
                shared_expert_intermediate_size=require_strict_int(
                    moe.get("shared_expert_intermediate_size", base_v.moe.shared_expert_intermediate_size),
                    "moe.shared_expert_intermediate_size",
                    min_val=0,
                ),
                modality_specific_expert_intermediate_size=require_strict_int(
                    moe.get(
                        "modality_specific_expert_intermediate_size",
                        base_v.moe.modality_specific_expert_intermediate_size,
                    ),
                    "moe.modality_specific_expert_intermediate_size",
                    min_val=0,
                ),
                split_merge_intermediate_size=sm_val,
                score_func=moe.get("score_func", base_v.moe.score_func),
                route_norm=bool(moe.get("route_norm", base_v.moe.route_norm)),
                norm_eps=float(moe.get("norm_eps", base_v.moe.norm_eps)),
            ),
            sampling=Magi2SamplingConfig(
                vae_stride=(vae_stride[0], vae_stride[1], vae_stride[2]),
                z_dim=require_strict_int(samp.get("z_dim", base_v.sampling.z_dim), "sampling.z_dim", min_val=1),
                num_inference_steps=require_strict_int(
                    samp.get("num_inference_steps", base_v.sampling.num_inference_steps),
                    "sampling.num_inference_steps",
                    min_val=1,
                ),
                video_shift=float(samp.get("video_shift", base_v.sampling.video_shift)),
                audio_shift=float(samp.get("audio_shift", base_v.sampling.audio_shift)),
                time_channel_dim=require_strict_int(
                    samp.get("time_channel_dim", base_v.sampling.time_channel_dim),
                    "sampling.time_channel_dim",
                    min_val=0,
                ),
                audio_latent_fps=float(samp.get("audio_latent_fps", base_v.sampling.audio_latent_fps)),
                time_pos_fps=float(samp.get("time_pos_fps", base_v.sampling.time_pos_fps)),
                default_fps=float(samp.get("default_fps", base_v.sampling.default_fps)),
                cfg_free=bool(samp.get("cfg_free", base_v.sampling.cfg_free)),
                video_guidance_scale=float(samp.get("video_guidance_scale", base_v.sampling.video_guidance_scale)),
                audio_guidance_scale=float(samp.get("audio_guidance_scale", base_v.sampling.audio_guidance_scale)),
                use_ref_for_uncond=bool(samp.get("use_ref_for_uncond", base_v.sampling.use_ref_for_uncond)),
            ),
        )

    # Official SandAI JSON layouts:
    if "magi2_refiner_arch_config" in raw:
        arch = raw["magi2_refiner_arch_config"]
        base = magi2_refiner_config()
        n_layers = require_strict_int(arch.get("num_layers", base.num_layers), "num_layers", min_val=1)
        hidden = require_strict_int(arch.get("hidden_size", base.hidden_size), "hidden_size", min_val=1)
        head_dim = require_strict_int(arch.get("head_dim", base.head_dim), "head_dim", min_val=1)
        num_q = hidden // head_dim
        num_kv = require_strict_int(arch.get("num_query_groups", base.num_heads_kv), "num_query_groups", min_val=1)
        inter = require_strict_int(
            arch.get("intermediate_size", int(hidden * 4 * 2 / 3) // 4 * 4), "intermediate_size", min_val=1
        )
        dp_ref = raw.get("evaluation_config", {}).get("magi2_refiner_data_proxy_config", {})
        attn_cfg = dp_ref.get("attn_config")
        parsed_mode, ref_win, nested_rf, full_layers, is_explicit_dense = _parse_refiner_window_config(
            attn_cfg, default_mode="frame_window"
        )
        if full_layers:
            _require_strict_int_seq(full_layers, "attn_config.full_attn_layers", min_val=0, max_val=n_layers - 1)
        if is_explicit_dense:
            raw_local: tuple[int, ...] = ()
        else:
            raw_local = _require_strict_int_seq(
                arch.get("local_attn_layers", tuple(range(n_layers))),
                "local_attn_layers",
                min_val=0,
                max_val=n_layers - 1,
            )
            if full_layers:
                full_set = set(full_layers)
                raw_local = tuple(x for x in raw_local if x not in full_set)
        used_rf = (
            nested_rf
            if nested_rf is not None
            else require_strict_int(
                dp_ref.get("frame_receptive_field", base.frame_receptive_field),
                "frame_receptive_field",
                min_val=0,
            )
        )
        return Magi2Config(
            variant="refiner",
            num_layers=n_layers,
            hidden_size=hidden,
            head_dim=head_dim,
            num_heads_q=num_q,
            num_heads_kv=num_kv,
            video_in_channels=require_strict_int(
                arch.get("video_in_channels", base.video_in_channels), "video_in_channels", min_val=1
            ),
            audio_in_channels=require_strict_int(
                arch.get("audio_in_channels", base.audio_in_channels), "audio_in_channels", min_val=1
            ),
            text_in_channels=require_strict_int(
                arch.get("text_in_channels", base.text_in_channels), "text_in_channels", min_val=1
            ),
            intermediate_size=inter,
            mm_layers=_require_strict_int_seq(
                arch.get("mm_layers", _default_mm_layers(n_layers, base)),
                "mm_layers",
                min_val=0,
                max_val=n_layers - 1,
            ),
            use_multimodal_rope=False,
            use_attn_sinks=False,
            swiglu_layout="interleaved",
            rms_norm_weight_bias=1.0,
            has_post_final_norm=True,
            audio_vae_type="stable_audio_open",
            local_attn_layers=raw_local,
            post_norm_layers=_require_strict_int_seq(
                arch.get("post_norm_layers", ()),
                "post_norm_layers",
                min_val=0,
                max_val=n_layers - 1,
            ),
            frame_receptive_field=used_rf,
            refiner_attn_mode=parsed_mode,
            refiner_window=ref_win,
            mhc=Magi2MHCConfig(enabled=False, style="none", num_stream=1),
            moe=Magi2MoEConfig(enabled=False, moe_layers=()),
            sampling=base.sampling,
        )

    arch = raw.get("arch_config", raw)
    hidden = require_strict_int(arch.get("hidden_size", 6144), "hidden_size", min_val=1)
    if "num_query_groups" in arch and "num_heads_q" not in arch:
        # SandAI preview or standalone refiner config layout
        moe_raw = arch.get("moe_config")
        mhc_raw = arch.get("mhc_config")
        is_refiner = (
            ("local_attn_layers" in arch or "post_norm_layers" in arch)
            or (moe_raw is None and mhc_raw is None)
        )
        if is_refiner:
            base = magi2_refiner_config()
            head_dim = require_strict_int(arch.get("head_dim", base.head_dim), "head_dim", min_val=1)
            num_q = hidden // head_dim
            num_kv = require_strict_int(arch.get("num_query_groups", base.num_heads_kv), "num_query_groups", min_val=1)
            inter = require_strict_int(
                arch.get("intermediate_size", int(hidden * 4 * 2 / 3) // 4 * 4), "intermediate_size", min_val=1
            )
            n_layers = require_strict_int(arch.get("num_layers", base.num_layers), "num_layers", min_val=1)
            attn_cfg = arch.get("attn_config") if "attn_config" in arch else raw.get("attn_config")
            parsed_mode, ref_win, nested_rf, full_layers, is_explicit_dense = _parse_refiner_window_config(
                attn_cfg, default_mode="frame_window"
            )
            if full_layers:
                _require_strict_int_seq(full_layers, "attn_config.full_attn_layers", min_val=0, max_val=n_layers - 1)
            if is_explicit_dense:
                raw_local = ()
            else:
                raw_local = _require_strict_int_seq(
                    arch.get("local_attn_layers", tuple(range(n_layers))),
                    "local_attn_layers",
                    min_val=0,
                    max_val=n_layers - 1,
                )
                if full_layers:
                    full_set = set(full_layers)
                    raw_local = tuple(x for x in raw_local if x not in full_set)
            used_rf = (
                nested_rf
                if nested_rf is not None
                else require_strict_int(
                    arch.get("frame_receptive_field", base.frame_receptive_field),
                    "frame_receptive_field",
                    min_val=0,
                )
            )
            return Magi2Config(
                variant="refiner",
                num_layers=n_layers,
                hidden_size=hidden,
                head_dim=head_dim,
                num_heads_q=num_q,
                num_heads_kv=num_kv,
                video_in_channels=require_strict_int(
                    arch.get("video_in_channels", base.video_in_channels), "video_in_channels", min_val=1
                ),
                audio_in_channels=require_strict_int(
                    arch.get("audio_in_channels", base.audio_in_channels), "audio_in_channels", min_val=1
                ),
                text_in_channels=require_strict_int(
                    arch.get("text_in_channels", base.text_in_channels), "text_in_channels", min_val=1
                ),
                intermediate_size=inter,
                mm_layers=_require_strict_int_seq(
                    arch.get("mm_layers", _default_mm_layers(n_layers, base)),
                    "mm_layers",
                    min_val=0,
                    max_val=n_layers - 1,
                ),
                use_multimodal_rope=False,
                use_attn_sinks=False,
                swiglu_layout="interleaved",
                rms_norm_weight_bias=1.0,
                has_post_final_norm=True,
                audio_vae_type="stable_audio_open",
                local_attn_layers=raw_local,
                post_norm_layers=_require_strict_int_seq(
                    arch.get("post_norm_layers", ()),
                    "post_norm_layers",
                    min_val=0,
                    max_val=n_layers - 1,
                ),
                frame_receptive_field=used_rf,
                refiner_attn_mode=parsed_mode,
                refiner_window=ref_win,
                mhc=Magi2MHCConfig(enabled=False, style="none", num_stream=1),
                moe=Magi2MoEConfig(enabled=False, moe_layers=()),
                sampling=base.sampling,
            )

        base = magi2_preview_config()
        moe_raw = moe_raw or {}
        mhc_raw = mhc_raw or {}
        n_layers = require_strict_int(arch.get("num_layers", base.num_layers), "num_layers", min_val=1)
        head_dim = require_strict_int(arch.get("head_dim", base.head_dim), "head_dim", min_val=1)
        num_q = hidden // head_dim
        num_kv = require_strict_int(arch.get("num_query_groups", num_q), "num_query_groups", min_val=1)
        factor = require_strict_int(arch.get("intermediate_factor", 4), "intermediate_factor", min_val=1)
        inter = require_strict_int(
            arch.get("intermediate_size", int(hidden * factor * 2 / 3) // 128 * 128), "intermediate_size", min_val=1
        )
        raw_sinks = arch.get("attn_sinks", True)
        use_sinks = bool(raw_sinks.get("enable", True)) if isinstance(raw_sinks, dict) else bool(raw_sinks)
        mhc_enabled = bool(mhc_raw.get("enable", True))
        moe_layers = _require_strict_int_seq(
            moe_raw.get("moe_layers", base.moe.moe_layers if n_layers == base.num_layers else ()),
            "moe_config.moe_layers",
            min_val=0,
            max_val=n_layers - 1,
        )
        sm_raw = moe_raw.get("split_merge_intermediate_size")
        sm_val = (
            None
            if sm_raw is None
            else require_strict_int(sm_raw, "moe_config.split_merge_intermediate_size", min_val=1)
        )
        return Magi2Config(
            variant="preview",
            num_layers=n_layers,
            hidden_size=hidden,
            head_dim=head_dim,
            num_heads_q=num_q,
            num_heads_kv=num_kv,
            video_in_channels=require_strict_int(
                arch.get("video_in_channels", base.video_in_channels), "video_in_channels", min_val=1
            ),
            audio_in_channels=require_strict_int(
                arch.get("audio_in_channels", base.audio_in_channels), "audio_in_channels", min_val=1
            ),
            text_in_channels=require_strict_int(
                arch.get("text_in_channels", base.text_in_channels), "text_in_channels", min_val=1
            ),
            intermediate_size=inter,
            mm_layers=_require_strict_int_seq(
                arch.get("mm_layers", _default_mm_layers(n_layers, base)),
                "mm_layers",
                min_val=0,
                max_val=n_layers - 1,
            ),
            use_multimodal_rope=bool(arch.get("use_multimodal_rope", False)),
            use_attn_sinks=use_sinks,
            swiglu_layout="interleaved",
            rms_norm_weight_bias=1.0,
            has_post_final_norm=True,
            audio_vae_type="stable_audio_open",
            mhc=Magi2MHCConfig(
                enabled=mhc_enabled,
                style="preview" if mhc_enabled else "none",
                num_stream=require_strict_int(mhc_raw.get("num_stream", 4), "mhc_config.num_stream", min_val=1)
                if mhc_enabled
                else 1,
                alpha_init=float(mhc_raw.get("alpha_init", 0.01)),
            ),
            moe=Magi2MoEConfig(
                enabled=bool(moe_layers),
                num_experts=require_strict_int(
                    moe_raw.get("num_experts", base.moe.num_experts), "moe_config.num_experts", min_val=1
                ),
                top_k=require_strict_int(moe_raw.get("top_k", base.moe.top_k), "moe_config.top_k", min_val=1),
                route_scale=float(moe_raw.get("route_scale", base.moe.route_scale)),
                num_heads=require_strict_int(
                    moe_raw.get("num_heads", base.moe.num_heads), "moe_config.num_heads", min_val=1
                ),
                moe_layers=moe_layers,
                expert_intermediate_size=require_strict_int(
                    moe_raw.get("expert_intermediate_size", base.moe.expert_intermediate_size),
                    "moe_config.expert_intermediate_size",
                    min_val=1,
                ),
                shared_expert_intermediate_size=require_strict_int(
                    moe_raw.get("shared_expert_intermediate_size", base.moe.shared_expert_intermediate_size),
                    "moe_config.shared_expert_intermediate_size",
                    min_val=0,
                ),
                modality_specific_expert_intermediate_size=require_strict_int(
                    moe_raw.get(
                        "modality_specific_expert_intermediate_size",
                        base.moe.modality_specific_expert_intermediate_size,
                    ),
                    "moe_config.modality_specific_expert_intermediate_size",
                    min_val=0,
                ),
                split_merge_intermediate_size=sm_val,
                score_func=moe_raw.get("score_func", "sigmoid"),
                route_norm=bool(moe_raw.get("route_norm", True)),
            ),
            sampling=base.sampling,
        )

    # Official flagship config.json layout
    base = magi2_flagship_config()
    moe_raw = arch.get("moe_config", {})
    mhc_raw = arch.get("mhc_config", {})
    n_layers = require_strict_int(arch.get("num_layers", base.num_layers), "num_layers", min_val=1)
    raw_sinks = arch.get("attn_sinks", True)
    use_sinks = bool(raw_sinks.get("enable", True)) if isinstance(raw_sinks, dict) else bool(raw_sinks)
    mhc_enabled = bool(mhc_raw.get("enable", True))
    moe_layers = _require_strict_int_seq(
        moe_raw.get("moe_layers", base.moe.moe_layers if n_layers == base.num_layers else ()),
        "moe_config.moe_layers",
        min_val=0,
        max_val=n_layers - 1,
    )
    sm_raw = moe_raw.get("split_merge_intermediate_size", base.moe.split_merge_intermediate_size)
    sm_val = (
        None
        if sm_raw is None
        else require_strict_int(sm_raw, "moe_config.split_merge_intermediate_size", min_val=1)
    )
    return Magi2Config(
        variant="flagship",
        num_layers=n_layers,
        hidden_size=hidden,
        head_dim=require_strict_int(arch.get("head_dim", base.head_dim), "head_dim", min_val=1),
        num_heads_q=require_strict_int(arch.get("num_heads_q", base.num_heads_q), "num_heads_q", min_val=1),
        num_heads_kv=require_strict_int(arch.get("num_heads_kv", base.num_heads_kv), "num_heads_kv", min_val=1),
        video_in_channels=require_strict_int(
            arch.get("video_in_channels", base.video_in_channels), "video_in_channels", min_val=1
        ),
        audio_in_channels=require_strict_int(
            arch.get("audio_in_channels", base.audio_in_channels), "audio_in_channels", min_val=1
        ),
        text_in_channels=require_strict_int(
            arch.get("text_in_channels", base.text_in_channels), "text_in_channels", min_val=1
        ),
        intermediate_size=require_strict_int(
            arch.get("intermediate_size", base.intermediate_size), "intermediate_size", min_val=1
        ),
        mm_layers=_require_strict_int_seq(
            arch.get("mm_layers", _default_mm_layers(n_layers, base)),
            "mm_layers",
            min_val=0,
            max_val=n_layers - 1,
        ),
        use_multimodal_rope=bool(arch.get("use_multimodal_rope", True)),
        use_attn_sinks=use_sinks,
        swiglu_layout="chunked",
        rms_norm_weight_bias=0.0,
        has_post_final_norm=False,
        audio_vae_type="ear_vae",
        mhc=Magi2MHCConfig(
            enabled=mhc_enabled,
            style="flagship" if mhc_enabled else "none",
            num_stream=require_strict_int(mhc_raw.get("num_stream", 4), "mhc_config.num_stream", min_val=1)
            if mhc_enabled
            else 1,
        ),
        moe=Magi2MoEConfig(
            enabled=bool(moe_layers),
            num_experts=require_strict_int(
                moe_raw.get("num_experts", base.moe.num_experts), "moe_config.num_experts", min_val=1
            ),
            top_k=require_strict_int(moe_raw.get("top_k", base.moe.top_k), "moe_config.top_k", min_val=1),
            route_scale=float(moe_raw.get("route_scale", base.moe.route_scale)),
            num_heads=require_strict_int(
                moe_raw.get("num_heads", base.moe.num_heads), "moe_config.num_heads", min_val=1
            ),
            moe_layers=moe_layers,
            expert_intermediate_size=require_strict_int(
                moe_raw.get("expert_intermediate_size", base.moe.expert_intermediate_size),
                "moe_config.expert_intermediate_size",
                min_val=1,
            ),
            shared_expert_intermediate_size=require_strict_int(
                moe_raw.get("shared_expert_intermediate_size", base.moe.shared_expert_intermediate_size),
                "moe_config.shared_expert_intermediate_size",
                min_val=0,
            ),
            modality_specific_expert_intermediate_size=require_strict_int(
                moe_raw.get(
                    "modality_specific_expert_intermediate_size",
                    base.moe.modality_specific_expert_intermediate_size,
                ),
                "moe_config.modality_specific_expert_intermediate_size",
                min_val=0,
            ),
            split_merge_intermediate_size=sm_val,
            score_func=moe_raw.get("score_func", "sigmoid"),
            route_norm=bool(moe_raw.get("route_norm", True)),
        ),
        sampling=base.sampling,
    )


def load_config_from_dir(checkpoint_dir: str | Path) -> Magi2Config:
    """Auto-detect and load `Magi2Config` from a FITQ2 manifest, unified `.safetensors`, config.json, or HF shard index."""
    d = Path(checkpoint_dir)
    if d.is_file() and d.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(d), framework="pt", device="cpu") as fh:
            meta = fh.metadata() or {}
        if "model_config" not in meta:
            raise ValueError(f"Single safetensors file {d} is missing __metadata__['model_config']")
        return config_from_dict(json.loads(meta["model_config"]))
    manifest_p = d / "magi2_fitq_manifest.json"
    if manifest_p.is_file():
        doc = json.loads(manifest_p.read_text(encoding="utf-8"))
        if "model_config" in doc:
            return config_from_dict(doc["model_config"])
    cfg_p = d / "config.json"
    if cfg_p.is_file():
        return config_from_dict(json.loads(cfg_p.read_text(encoding="utf-8")))
    idx_p = d / "model.safetensors.index.json"
    if idx_p.is_file():
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        variant = detect_variant_from_keys(set(wmap.keys()))
        if variant == "preview":
            return magi2_preview_config()
        if variant == "refiner":
            return magi2_refiner_config()
        return magi2_flagship_config()
    raise FileNotFoundError(
        f"No magi2_fitq_manifest.json, config.json, or model.safetensors.index.json found in {d}"
    )
