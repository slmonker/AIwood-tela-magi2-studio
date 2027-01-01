# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Fourier RoPE (3-axis Preview/Refiner & 4-axis Multimodal Flagship) and unified sequence clock."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


def freq_bands(num_bands: int, device: torch.device | None = None) -> torch.Tensor:
    exponent = torch.arange(0, num_bands, dtype=torch.int64, device=device).to(torch.float32) / num_bands
    return 1.0 / (10000.0 ** exponent)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    position = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=position.device) / half)
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def get_coords(
    shape: tuple[int, int, int],
    ref_shape: tuple[int, int, int],
    time_positions: Optional[torch.Tensor] = None,
    device: torch.device | None = None,
    offset_thw: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """Build `[T*H*W, 9]` coordinates `(t, h, w, T, H, W, ref_T, ref_H, ref_W)`."""
    t_len, h_len, w_len = shape
    off_t, off_h, off_w = offset_thw
    t_vec = (
        torch.arange(t_len, device=device, dtype=torch.float32) + float(off_t)
        if time_positions is None
        else time_positions.to(device=device, dtype=torch.float32) + float(off_t)
    )
    grid = torch.meshgrid(
        t_vec,
        torch.arange(h_len, device=device, dtype=torch.float32) + float(off_h),
        torch.arange(w_len, device=device, dtype=torch.float32) + float(off_w),
        indexing="ij",
    )
    flat = torch.stack(grid, dim=-1).reshape(-1, 3)
    meta = torch.tensor([t_len, h_len, w_len, *ref_shape], device=device, dtype=torch.float32)
    return torch.cat([flat, meta.expand(flat.shape[0], -1)], dim=-1)


def to_4axis(coords: torch.Tensor, text_pos: torch.Tensor, *, zero_thw: bool = False) -> torch.Tensor:
    """Prepend the text-order axis to 9-dim coordinates to produce 10-dim multimodal coords."""
    thw = torch.zeros_like(coords[:, :3]) if zero_thw else coords[:, :3]
    return torch.cat([text_pos[:, None].float(), thw, coords[:, 3:]], dim=-1)


_ROPE_TOKEN_CHUNK = 8192


def apply_rope(x: torch.Tensor, rope: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Rotate leading `rope.shape[-1]` channels of `x [S, H, D]` using `[sin | cos]` features (chunked for low VRAM)."""
    target_dtype = out_dtype or x.dtype
    half = rope.shape[-1] // 2
    rows = int(x.shape[0])
    if rows <= _ROPE_TOKEN_CHUNK:
        sin, cos = rope.float()[:, None].tensor_split(2, dim=-1)
        xf = x.float()
        x1, x2, rest = xf[..., :half], xf[..., half : 2 * half], xf[..., 2 * half :]
        rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], dim=-1)
        return rotated.to(target_dtype)
    out = torch.empty(x.shape, device=x.device, dtype=target_dtype)
    for r0 in range(0, rows, _ROPE_TOKEN_CHUNK):
        r1 = min(r0 + _ROPE_TOKEN_CHUNK, rows)
        sin, cos = rope[r0:r1].float()[:, None].tensor_split(2, dim=-1)
        xf = x[r0:r1].float()
        x1, x2, rest = xf[..., :half], xf[..., half : 2 * half], xf[..., 2 * half :]
        out[r0:r1] = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], dim=-1).to(target_dtype)
        del sin, cos, xf, x1, x2, rest
    return out


class FourierRope(nn.Module):
    """3-axis (Preview/Refiner) or 4-axis multimodal (Flagship) Fourier RoPE generator.

    All three SandAI MAGI-2 variants pass `rope_dim = hidden_size // num_heads_q` and allocate
    `rope_dim // 8` frequency bands per axis:
      - Preview (`3072 // 24 = 128`, 3-axis): `16` bands × 3 axes × 2 = `96` rotated channels (`bands` persistent).
      - Refiner (`4096 // 32 = 128`, 3-axis): `16` bands × 3 axes × 2 = `96` rotated channels (`bands` persistent).
      - Flagship (`6144 // 64 = 96`, 4-axis): `12` bands × 4 axes × 2 = `96` rotated channels (`bands` non-persistent),
        leaving trailing channels `96..127` of `head_dim=128` unrotated in `apply_rope`.
    """

    def __init__(self, rope_dim: int, multimodal: bool = True) -> None:
        super().__init__()
        self.rope_dim = rope_dim
        self.multimodal = multimodal
        num_bands = rope_dim // 8
        self.register_buffer("bands", freq_bands(num_bands), persistent=not multimodal)

    def reset_buffers(self) -> None:
        num_bands = self.rope_dim // 8
        self.bands = freq_bands(num_bands, device=self.bands.device)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        first = 1 if self.multimodal else 0
        thw = coords[:, first : first + 3].float()
        sizes = coords[:, first + 3 : first + 6].float()
        refs = coords[:, first + 6 : first + 9].float()
        denom = torch.where(sizes == 1.0, torch.ones_like(sizes), sizes - 1.0)
        scales = (refs - 1.0) / denom
        scales = torch.where((refs == 1.0) & (sizes == 1.0), torch.ones_like(scales), scales)
        centers = (sizes - 1.0) / 2.0
        centers[:, 0] = 0.0
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = torch.cat([coords[:, :1].float(), pos], dim=-1)
        proj = pos.unsqueeze(-1) * self.bands.float()
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class SequenceClock:
    """Shared time-axis coordinate calculator for video latents and audio tokens."""

    def __init__(self, audio_latent_fps: float, time_pos_fps: float, stride: int, device: torch.device) -> None:
        self.audio_latent_fps = float(audio_latent_fps)
        self.time_pos_fps = float(time_pos_fps)
        self.stride = int(stride)
        self.device = device

    def video_seconds(self, latent_t: int, fps: float) -> float:
        if latent_t <= 0:
            return 0.0
        return (1.0 + (latent_t - 1) * self.stride) / float(fps)

    def audio_seconds(self, n: int) -> float:
        return n / self.audio_latent_fps if n > 0 else 0.0

    def video_positions(self, latent_t: int, fps: float, seconds: Optional[float] = None) -> torch.Tensor:
        span = self.video_seconds(latent_t, fps) if seconds is None else seconds
        zero = torch.zeros(1, device=self.device, dtype=torch.float32)
        if latent_t == 1:
            return zero
        chunk = (span - 1.0 / float(fps)) / (latent_t - 1)
        idx = torch.arange(latent_t - 1, device=self.device, dtype=torch.float32)
        return torch.cat([zero, 1.0 / float(fps) + chunk * (idx + 0.5)]) * self.time_pos_fps

    def audio_positions(self, n: int, start: float = 0.0, seconds: Optional[float] = None) -> torch.Tensor:
        idx = torch.arange(n, device=self.device, dtype=torch.float32)
        step = (1.0 / self.audio_latent_fps) if seconds is None else (seconds / n)
        return start + (idx + 0.5) * step * self.time_pos_fps
