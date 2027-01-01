# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
# Audio VAE definitions adapted from SandAI-org/MAGI-2 (EAR_VAE, Apache-2.0) and
# SandAI-org/MAGI-2-preview (Stable Audio Open Oobleck, Apache-2.0 / MIT).
"""Self-contained PyTorch Audio VAEs (Stable Audio Open for Preview & EAR-VAE for Flagship).

Uses PyTorch `scaled_dot_product_attention` (zero `flash_attn` build dependency) and remains
strictly FP32/BF16 (never FITQ quantized).
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Literal, Optional

from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


def _wn_conv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def _wn_conv_transpose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class SnakeBeta(nn.Module):
    def __init__(self, channels: int, alpha_logscale: bool = True) -> None:
        super().__init__()
        self.alpha_logscale = alpha_logscale
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        beta = self.beta.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha, beta = torch.exp(alpha), torch.exp(beta)
        return x + (1.0 / (beta + 1e-9)) * torch.pow(torch.sin(x * alpha), 2)


class _OobleckResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int, *, use_snake: bool = True, share_snake: bool = False) -> None:
        super().__init__()
        padding = (dilation * (7 - 1)) // 2
        if use_snake:
            act1: nn.Module = SnakeBeta(channels)
            act2: nn.Module = act1 if share_snake else SnakeBeta(channels)
        else:
            act1, act2 = nn.ELU(), nn.ELU()
        self.layers = nn.Sequential(
            act1,
            _wn_conv1d(channels, channels, kernel_size=7, dilation=dilation, padding=padding),
            act2,
            _wn_conv1d(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class _OobleckEncoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, *, use_snake: bool = True, share_snake: bool = False):
        super().__init__()
        act: nn.Module = SnakeBeta(in_ch) if use_snake else nn.ELU()
        self.layers = nn.Sequential(
            _OobleckResidualUnit(in_ch, 1, use_snake=use_snake, share_snake=share_snake),
            _OobleckResidualUnit(in_ch, 3, use_snake=use_snake, share_snake=share_snake),
            _OobleckResidualUnit(in_ch, 9, use_snake=use_snake, share_snake=share_snake),
            act,
            _wn_conv1d(in_ch, out_ch, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _OobleckDecoderBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int,
        *,
        use_snake: bool = True,
        share_snake: bool = False,
        use_nearest_upsample: bool = False,
    ):
        super().__init__()
        act: nn.Module = SnakeBeta(in_ch) if use_snake else nn.ELU()
        if use_nearest_upsample:
            up: nn.Module = nn.Sequential(
                nn.Upsample(scale_factor=stride, mode="nearest"),
                _wn_conv1d(in_ch, out_ch, kernel_size=2 * stride, stride=1, bias=False, padding="same"),
            )
        else:
            up = _wn_conv_transpose1d(
                in_ch, out_ch, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)
            )
        self.layers = nn.Sequential(
            act,
            up,
            _OobleckResidualUnit(out_ch, 1, use_snake=use_snake, share_snake=share_snake),
            _OobleckResidualUnit(out_ch, 3, use_snake=use_snake, share_snake=share_snake),
            _OobleckResidualUnit(out_ch, 9, use_snake=use_snake, share_snake=share_snake),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class OobleckEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        channels: int = 128,
        latent_dim: int = 128,
        c_mults: tuple[int, ...] | list[int] = (1, 2, 4, 8, 16),
        strides: tuple[int, ...] | list[int] = (2, 4, 4, 4, 8),
        *,
        use_snake: bool = True,
        share_snake: bool = False,
    ) -> None:
        super().__init__()
        widths = [channels * m for m in [1, *c_mults]]
        layers: list[nn.Module] = [_wn_conv1d(in_channels, widths[0], kernel_size=7, padding=3)]
        for i, stride in enumerate(strides):
            layers.append(_OobleckEncoderBlock(widths[i], widths[i + 1], stride, use_snake=use_snake, share_snake=share_snake))
        layers.append(SnakeBeta(widths[-1]) if use_snake else nn.ELU())
        layers.append(_wn_conv1d(widths[-1], latent_dim, kernel_size=3, padding=1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class OobleckDecoder(nn.Module):
    def __init__(
        self,
        out_channels: int = 2,
        channels: int = 128,
        latent_dim: int = 64,
        c_mults: tuple[int, ...] | list[int] = (1, 2, 4, 8, 16),
        strides: tuple[int, ...] | list[int] = (2, 4, 4, 4, 8),
        *,
        use_snake: bool = True,
        share_snake: bool = False,
        use_nearest_upsample: bool = False,
        final_tanh: bool = False,
    ) -> None:
        super().__init__()
        widths = [channels * m for m in [1, *c_mults]]
        layers: list[nn.Module] = [_wn_conv1d(latent_dim, widths[-1], kernel_size=7, padding=3)]
        for i in range(len(strides), 0, -1):
            layers.append(
                _OobleckDecoderBlock(
                    widths[i],
                    widths[i - 1],
                    strides[i - 1],
                    use_snake=use_snake,
                    share_snake=share_snake,
                    use_nearest_upsample=use_nearest_upsample,
                )
            )
        layers.append(SnakeBeta(widths[0]) if use_snake else nn.ELU())
        layers.append(_wn_conv1d(widths[0], out_channels, kernel_size=7, padding=3, bias=False))
        if final_tanh:
            layers.append(nn.Tanh())
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


# --- EAR-VAE Latent Transformer (SDPA, zero flash_attn dependency) ---


class _EARRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward_from_seq_len(self, seq_len: int) -> torch.Tensor:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        return torch.cat((freqs, freqs), dim=-1)


def _ear_rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Half-split rotation matching SandAI EAR-VAE `rearrange(x, '... (j d) -> ... j d', j=2)`."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _ear_apply_rope(t: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    rot_dim, seq_len = freqs.shape[-1], t.shape[-2]
    f = freqs[-seq_len:].float()
    tf = t.float()
    t_rot, t_pass = tf[..., :rot_dim], tf[..., rot_dim:]
    t_rot = t_rot * f.cos() + _ear_rotate_half(t_rot) * f.sin()
    return torch.cat((t_rot, t_pass), dim=-1).to(t.dtype)


class _EARLayerNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.register_buffer("beta", torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:], weight=self.gamma, bias=self.beta)


class _EARGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int) -> None:
        super().__init__()
        self.act = nn.SiLU()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, gate = self.proj(x).chunk(2, dim=-1)
        return a * self.act(gate)


class _EARFeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        inner = int(dim * mult)
        self.ff = nn.Sequential(_EARGLU(dim, inner), nn.Identity(), nn.Linear(inner, dim), nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class _EARAttention(nn.Module):
    def __init__(self, dim: int, dim_heads: int) -> None:
        super().__init__()
        self.num_heads = dim // dim_heads
        self.dim_heads = dim_heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = q.view(b, n, self.num_heads, self.dim_heads).transpose(1, 2)
        k = k.view(b, n, self.num_heads, self.dim_heads).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.dim_heads).transpose(1, 2)
        q = _ear_apply_rope(q, rotary_pos_emb)
        k = _ear_apply_rope(k, rotary_pos_emb)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class _EARTransformerBlock(nn.Module):
    def __init__(self, dim: int, dim_heads: int) -> None:
        super().__init__()
        self.pre_norm = _EARLayerNorm(dim)
        self.self_attn = _EARAttention(dim, dim_heads)
        self.ff_norm = _EARLayerNorm(dim)
        self.ff = _EARFeedForward(dim)

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.pre_norm(x), rope)
        return x + self.ff(self.ff_norm(x))


class _EARContinuousTransformer(nn.Module):
    def __init__(self, dim: int, depth: int, dim_heads: int) -> None:
        super().__init__()
        self.rotary_pos_emb = _EARRotaryEmbedding(max(dim_heads // 2, 32))
        self.layers = nn.ModuleList([_EARTransformerBlock(dim, dim_heads) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rope = self.rotary_pos_emb.forward_from_seq_len(x.shape[1])
        for layer in self.layers:
            x = layer(x, rope)
        return x


class EARVAEModel(nn.Module):
    """44.1 kHz stereo EAR-VAE used by Flagship MAGI-2 (stride 1024 -> 43.066 Hz, 64 latent channels)."""

    sample_rate = 44100
    downsampling_ratio = 1024

    def __init__(self, channels: int = 128, latent_dim: int = 64) -> None:
        super().__init__()
        c_mults = (1, 2, 4, 8, 16)
        strides = (2, 4, 4, 4, 8)
        self.encoder = OobleckEncoder(2, channels, 2 * latent_dim, c_mults, strides, use_snake=True, share_snake=True)
        self.transformers = _EARContinuousTransformer(latent_dim, depth=2, dim_heads=32)
        self.decoder = OobleckDecoder(2, channels, latent_dim, c_mults, strides, use_snake=True, share_snake=True)

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        mean, _ = self.encoder(audio).chunk(2, dim=1)
        return mean

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = self.transformers(z.permute(0, 2, 1)).permute(0, 2, 1)
        return self.decoder(z)


class StableAudioOpenVAE(nn.Module):
    """Stable Audio Open Oobleck VAE used by MAGI-2-preview (25 Hz / 44.1 kHz, 64 latent channels)."""

    def __init__(
        self,
        *,
        sample_rate: int = 44100,
        downsampling_ratio: Optional[int] = None,
        latent_dim: int = 64,
        io_channels: int = 2,
        channels: int = 128,
        c_mults: list[int] | tuple[int, ...] = (1, 2, 4, 8, 16),
        strides: list[int] | tuple[int, ...] = (2, 4, 4, 8, 8),
        use_snake: bool = True,
        use_nearest_upsample: bool = False,
        final_tanh: bool = False,
        soft_clip: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError(f"StableAudioOpenVAE requires positive integer sample_rate, got {sample_rate!r}")
        if not strides or any(isinstance(s, bool) or not isinstance(s, int) or s <= 0 for s in strides):
            raise ValueError(f"StableAudioOpenVAE requires positive integer strides, got {strides!r}")
        stride_prod = int(math.prod(int(s) for s in strides))
        if downsampling_ratio is None:
            downsampling_ratio = stride_prod
        else:
            if isinstance(downsampling_ratio, bool) or not isinstance(downsampling_ratio, int) or downsampling_ratio <= 0:
                raise ValueError(
                    f"StableAudioOpenVAE requires positive integer downsampling_ratio, got {downsampling_ratio!r}"
                )
            if downsampling_ratio != stride_prod:
                raise ValueError(
                    f"StableAudioOpenVAE downsampling_ratio={downsampling_ratio} != product(strides)={stride_prod} for strides={tuple(strides)}"
                )
        self.sample_rate = sample_rate
        self.downsampling_ratio = downsampling_ratio
        self.latent_dim = latent_dim
        self.soft_clip = soft_clip
        self.encoder = OobleckEncoder(
            io_channels, channels, 2 * latent_dim, c_mults, strides, use_snake=use_snake, share_snake=False
        )
        self.decoder = OobleckDecoder(
            io_channels,
            channels,
            latent_dim,
            c_mults,
            strides,
            use_snake=use_snake,
            share_snake=False,
            use_nearest_upsample=use_nearest_upsample,
            final_tanh=final_tanh,
        )

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        mean, _ = self.encoder(audio).chunk(2, dim=1)
        return mean

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        out = self.decoder(latents)
        return torch.tanh(out) if self.soft_clip else out


def _resample_poly_or_linear(wav: torch.Tensor, up: int, down: int) -> torch.Tensor:
    """Resample `[B, C, S]` waveform by exact rational ratio `up / down` (sinc polyphase if scipy available)."""
    if up == down:
        return wav
    dev = wav.device
    dt = wav.dtype
    try:
        from scipy.signal import resample_poly
        import numpy as np

        arr = wav.detach().float().cpu().numpy()
        out_np = resample_poly(arr, up=up, down=down, axis=-1).astype(np.float32)
        return torch.from_numpy(out_np).to(device=dev, dtype=dt)
    except Exception:
        new_len = max(1, int(round(wav.shape[-1] * float(up) / float(down))))
        return F.interpolate(wav.float(), size=new_len, mode="linear", align_corners=False).to(dtype=dt)


class Magi2AudioVAE:
    """Unified ComfyUI Audio VAE handle supporting both Preview (`stable_audio_open`) and Flagship (`ear_vae`)."""

    def __init__(
        self,
        vae_type: Literal["ear_vae", "stable_audio_open"],
        model: nn.Module,
        *,
        sample_rate: int = 44100,
        downsampling_ratio: int = 1024,
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
        preview_25hz_resample: bool = False,
    ) -> None:
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError(f"Magi2AudioVAE requires positive integer sample_rate, got {sample_rate!r}")
        if isinstance(downsampling_ratio, bool) or not isinstance(downsampling_ratio, int) or downsampling_ratio <= 0:
            raise ValueError(
                f"Magi2AudioVAE requires positive integer downsampling_ratio, got {downsampling_ratio!r}"
            )
        self.vae_type = vae_type
        self.model = model.eval().requires_grad_(False)
        self.sample_rate = sample_rate
        self.downsampling_ratio = downsampling_ratio
        self.preview_25hz_resample = bool(preview_25hz_resample) and (vae_type == "stable_audio_open")
        if mean is not None or std is not None:
            if mean is None or std is None:
                raise ValueError("Both mean and std must be provided together for Audio VAE normalization")
            mf = mean.float().reshape(-1)
            sf = std.float().reshape(-1)
            if mf.numel() != sf.numel() or mf.numel() == 0:
                raise ValueError(f"Mismatched Audio VAE stats shapes: mean={tuple(mean.shape)}, std={tuple(std.shape)}")
            if not (torch.isfinite(mf).all() and torch.isfinite(sf).all()):
                raise ValueError("Audio VAE mean/std stats must be finite")
            if bool((sf <= 0.0).any()):
                raise ValueError("Audio VAE std stats must be strictly positive")
            self.mean: Optional[torch.Tensor] = mf.view(1, -1, 1)
            self.std: Optional[torch.Tensor] = sf.view(1, -1, 1)
        else:
            self.mean = None
            self.std = None

    @property
    def latent_fps(self) -> float:
        if self.preview_25hz_resample:
            # Official SandAI MAGI-2-preview uses 441/512 sinc resample on Stable Audio Open (2048 hop @ 51.2 kHz = 25.0 Hz).
            return (float(self.sample_rate) * 512.0 / 441.0) / float(self.downsampling_ratio)
        return float(self.sample_rate) / float(self.downsampling_ratio)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        vae_type: Literal["auto", "ear_vae", "stable_audio_open"] = "auto",
        stats_path: str | Path | None = None,
        device: torch.device | str = "cpu",
        allow_unsafe_pickle: bool = False,
        preview_25hz_resample: bool = True,
    ) -> "Magi2AudioVAE":
        p = Path(path)
        if vae_type == "auto":
            if (p / "pretrained_weight" / "ear_vae_44k.pyt").is_file() or p.name.endswith(".pyt"):
                vae_type = "ear_vae"
            else:
                vae_type = "stable_audio_open"

        dev = torch.device(device)
        mean = std = None
        if stats_path is not None:
            sp = Path(stats_path)
            if not sp.is_file():
                raise FileNotFoundError(f"Audio VAE stats file not found: {sp}")
            st = load_file(str(sp))
            if "mean" not in st or "std" not in st:
                raise ValueError(f"Audio VAE stats file {sp} must contain 'mean' and 'std' tensors")
            mean = st["mean"].to(dev)
            std = st["std"].to(dev)
        elif vae_type == "ear_vae":
            raise ValueError(
                "EAR-VAE requires per-channel `stats_path` (`audio_latent_stats.safetensors` with 64-ch mean/std); "
                "refusing silent unnormalized load."
            )

        def _safe_torch_load(file_path: Path) -> Any:
            try:
                return torch.load(str(file_path), map_location="cpu", weights_only=True)
            except Exception as exc:
                if not allow_unsafe_pickle:
                    raise RuntimeError(
                        f"Refusing unsafe pickle load of {file_path} (weights_only=True failed: {exc}). "
                        "Convert checkpoint to .safetensors or pass allow_unsafe_pickle=True for trusted files."
                    ) from exc
                logging.warning("Loading %s with weights_only=False (allow_unsafe_pickle=True)", file_path)
                return torch.load(str(file_path), map_location="cpu", weights_only=False)

        if vae_type == "ear_vae":
            assert mean is not None and std is not None
            if mean.numel() != 64 or std.numel() != 64:
                raise ValueError(f"EAR-VAE requires 64-channel mean/std stats, got mean={mean.numel()}, std={std.numel()}")
            weights_file = p / "pretrained_weight" / "ear_vae_44k.pyt" if p.is_dir() else p
            model = EARVAEModel()
            sd = load_file(str(weights_file)) if weights_file.suffix == ".safetensors" else _safe_torch_load(weights_file)
            if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
                sd = sd["state_dict"]
            model.load_state_dict(sd, strict=True)
            return cls(
                "ear_vae",
                model.to(dev),
                sample_rate=44100,
                downsampling_ratio=EARVAEModel.downsampling_ratio,
                mean=mean,
                std=std,
            )

        cfg_path = p / "model_config.json" if p.is_dir() else p.parent / "model_config.json"
        cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        model_sec = cfg.get("model", {})
        # Official `sand-ai/MAGI-2-preview/stable-audio-open-1.0/model_config.json` nests the
        # autoencoder under `model.pretransform.config` (full diffusion_cond checkpoint).
        ae = (
            model_sec["pretransform"]["config"]
            if isinstance(model_sec.get("pretransform"), dict)
            and isinstance(model_sec["pretransform"].get("config"), dict)
            else model_sec
        )
        enc_cfg = ae.get("encoder", {}).get("config", {})
        dec_cfg = ae.get("decoder", {}).get("config", {})
        enc_strides = enc_cfg.get("strides", [2, 4, 4, 8, 8])
        if not enc_strides or any(isinstance(s, bool) or not isinstance(s, int) or s <= 0 for s in enc_strides):
            raise ValueError(f"StableAudioOpenVAE config requires positive integer strides, got {enc_strides!r}")
        default_ds = int(math.prod(enc_strides))
        raw_sr = cfg.get("sample_rate", 44100)
        raw_ds = ae.get("downsampling_ratio", default_ds)
        if isinstance(raw_sr, bool) or not isinstance(raw_sr, int) or raw_sr <= 0:
            raise ValueError(f"StableAudioOpenVAE config requires positive integer sample_rate, got {raw_sr!r}")
        if isinstance(raw_ds, bool) or not isinstance(raw_ds, int) or raw_ds <= 0:
            raise ValueError(f"StableAudioOpenVAE config requires positive integer downsampling_ratio, got {raw_ds!r}")
        model = StableAudioOpenVAE(
            sample_rate=raw_sr,
            downsampling_ratio=raw_ds,
            latent_dim=int(ae.get("latent_dim", 64)),
            io_channels=int(ae.get("io_channels", 2)),
            channels=int(enc_cfg.get("channels", 128)),
            c_mults=enc_cfg.get("c_mults", [1, 2, 4, 8, 16]),
            strides=enc_strides,
            use_snake=bool(enc_cfg.get("use_snake", True)),
            use_nearest_upsample=bool(dec_cfg.get("use_nearest_upsample", False)),
            final_tanh=bool(dec_cfg.get("final_tanh", False)),
            soft_clip=bool(dec_cfg.get("soft_clip", False)),
        )
        weight_file = p
        if p.is_dir():
            for cand in ("model.safetensors", "autoencoder.safetensors", "model.ckpt", "autoencoder.ckpt"):
                if (p / cand).is_file():
                    weight_file = p / cand
                    break
        if weight_file.suffix == ".safetensors":
            # Stream only `pretransform.model.*` when loading full Stable Audio Open checkpoints
            # (avoids loading ~4 GB of unused diffusion transformer weights into host RAM).
            with safe_open(str(weight_file), framework="pt", device="cpu") as fh:
                all_keys = list(fh.keys())
                if any(k.startswith("pretransform.model.") for k in all_keys):
                    sd = {
                        k[len("pretransform.model.") :]: fh.get_tensor(k)
                        for k in all_keys
                        if k.startswith("pretransform.model.")
                    }
                else:
                    sd = {k: fh.get_tensor(k) for k in all_keys}
        else:
            raw = _safe_torch_load(weight_file)
            sd_raw = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
            if any(k.startswith("pretransform.model.") for k in sd_raw):
                sd = {
                    k[len("pretransform.model.") :]: v
                    for k, v in sd_raw.items()
                    if k.startswith("pretransform.model.")
                }
            else:
                sd = sd_raw
        incompatible = model.load_state_dict(sd, strict=False)
        if incompatible.missing_keys:
            raise ValueError(
                f"StableAudioOpenVAE checkpoint {weight_file} is missing required keys: "
                f"{incompatible.missing_keys[:8]} (total {len(incompatible.missing_keys)})"
            )
        if incompatible.unexpected_keys:
            logging.warning(
                "StableAudioOpenVAE ignored %d unexpected checkpoint keys (e.g. %s)",
                len(incompatible.unexpected_keys),
                incompatible.unexpected_keys[:5],
            )
        return cls(
            "stable_audio_open",
            model.to(dev),
            sample_rate=model.sample_rate,
            downsampling_ratio=model.downsampling_ratio,
            mean=mean,
            std=std,
            preview_25hz_resample=preview_25hz_resample,
        )

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """`[2, S]` or `[B, 2, S]` waveform -> `[A, 64]` or `[B, A, 64]` latents."""
        squeeze = waveform.ndim == 2
        wav = waveform.unsqueeze(0) if squeeze else waveform
        if self.preview_25hz_resample:
            wav = _resample_poly_or_linear(wav, up=512, down=441)
        dev = next(self.model.parameters()).device
        z = self.model.encode(wav.float().to(dev))
        if self.mean is not None and self.std is not None:
            z = (z - self.mean.to(dev)) / self.std.to(dev)
        out = z.transpose(1, 2)
        return out[0] if squeeze else out

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """`[A, 64]` or `[B, A, 64]` latents -> `[2, S]` or `[B, 2, S]` waveform."""
        squeeze = latents.ndim == 2
        z = latents.unsqueeze(0) if squeeze else latents
        dev = next(self.model.parameters()).device
        z = z.float().to(dev).transpose(1, 2)
        if self.mean is not None and self.std is not None:
            z = z * self.std.to(dev) + self.mean.to(dev)
        wav = self.model.decode(z)
        if self.preview_25hz_resample:
            wav = _resample_poly_or_linear(wav, up=441, down=512)
        return wav[0] if squeeze else wav
