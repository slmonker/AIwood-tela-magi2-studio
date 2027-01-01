# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Flow-Matching z_t = (1 - sigma) * z_0 + sigma * eps calibration builder (zero full-model BF16 pass)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ..config import Magi2Config
from ..model.attention import LocalAttnSpec
from ..model.dit import Magi2Transformer, build_local_attn_spec_for_config
from ..model.mhc import ForwardContext
from ..model.sampling import Magi2References, Magi2Sequence, sample_stream_noise, shift_schedule

DEFAULT_CALIB_SIGMAS = (0.05, 0.20, 0.40, 0.60, 0.80, 0.95)


@dataclass
class Block0CalibrationSample:
    """Captured input state entering `block.layers[0]` for one Flow-Matching calibration point."""

    hidden: torch.Tensor    # [S, width] (sorted by modality)
    rope: torch.Tensor      # [S, rope_dim]
    modality: torch.Tensor  # [S] long (unsorted)
    valid: int
    sigma_video: float
    sigma_audio: float
    local_attn_spec: Optional[LocalAttnSpec] = None

    def make_ctx(self, device: torch.device | str) -> ForwardContext:
        return ForwardContext(self.modality.to(device), self.valid)


@torch.no_grad()
def build_flow_matching_block0_samples(
    model: Magi2Transformer,
    video_z0_list: list[torch.Tensor],
    audio_z0_list: list[torch.Tensor],
    text_feat_list: list[torch.Tensor],
    *,
    fps: float | None = None,
    audio_latent_fps: float | None = None,
    sigmas: tuple[float, ...] = DEFAULT_CALIB_SIGMAS,
    seed: int = 1000,
    device: torch.device | str = "cpu",
) -> list[Block0CalibrationSample]:
    """Generate on-manifold Flow-Matching `blocks.0` input trajectories from clean VAE latents `z_0`.

    Because MAGI-2 is a Flow-Matching DiT with linear interpolation `z_t = (1 - t) * z_0 + t * eps`,
    encoding high-motion audio-visual reference clips through `Wan2.2 VAE` + `EAR_VAE`/`StableAudio`
    and passing only through `PreAdapter` produces realistic `blocks.0` inputs across the entire
    noise schedule WITHOUT ever running a full 114B / 482B BF16 inference pass.
    """
    cfg: Magi2Config = model.config
    dev = torch.device(device)
    used_fps = float(cfg.sampling.default_fps if fps is None else fps)
    n_clips = len(video_z0_list)
    if not (n_clips == len(audio_z0_list) == len(text_feat_list) and n_clips > 0):
        raise ValueError("video_z0_list, audio_z0_list, and text_feat_list must be non-empty with equal length")

    model.pre_adapter.to(dev)
    samples: list[Block0CalibrationSample] = []

    for clip_idx, (v0, a0, txt) in enumerate(zip(video_z0_list, audio_z0_list, text_feat_list)):
        v0 = v0.to(device=dev, dtype=torch.float32)  # [C_v, T, H, W]
        a0 = a0.to(device=dev, dtype=torch.float32)  # [A, C_a]
        txt = txt.to(device=dev, dtype=torch.float32)  # [L, C_t]
        grid = (int(v0.shape[1]), int(v0.shape[2]), int(v0.shape[3]))
        seq = Magi2Sequence(
            cfg,
            grid=grid,
            fps=used_fps,
            audio_len=int(a0.shape[0]),
            text=txt,
            refs=Magi2References(),
            audio_latent_fps=audio_latent_fps,
            device=dev,
        )
        local_spec = build_local_attn_spec_for_config(cfg, seq.coords, seq.modality, seq.valid)
        for s_idx, raw_sigma in enumerate(sigmas):
            t_raw = torch.tensor([float(raw_sigma)], dtype=torch.float32)
            sv = float(shift_schedule(t_raw, cfg.sampling.video_shift).item())
            sa = float(shift_schedule(t_raw, cfg.sampling.audio_shift).item())
            eps_v = sample_stream_noise(tuple(v0.shape), seed=seed + clip_idx * 31 + s_idx, stream="calib_v", device=dev)
            eps_a = sample_stream_noise(tuple(a0.shape), seed=seed + clip_idx * 31 + s_idx, stream="calib_a", device=dev)
            vt = (1.0 - sv) * v0 + sv * eps_v
            at = (1.0 - sa) * a0 + sa * eps_a
            video_t_vec = torch.full((grid[0],), sv, device=dev, dtype=torch.float32)

            x_step, time_feat = seq.build_step_inputs(vt, video_t_vec, at, sa)
            hidden, rope, _ = model.prepare_block0_inputs(
                x_step, seq.text, seq.coords, seq.modality, time_feat, seq.valid
            )
            samples.append(
                Block0CalibrationSample(
                    hidden=hidden.detach().cpu(),
                    rope=rope.detach().cpu(),
                    modality=seq.modality.detach().cpu(),
                    valid=seq.valid,
                    sigma_video=sv,
                    sigma_audio=sa,
                    local_attn_spec=local_spec,
                )
            )
    return samples
