# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 The Lightricks team and The HuggingFace Team.
# Copyright 2025 The Wan Team and The HuggingFace Team.
# Modifications Copyright (c) 2025-2026 SandAI.
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Video VAE handle combining ComfyUI's native Wan2.2 VAE (encode/decode) and self-contained MAGI-2-TurboVAED.

Strictly kept in BF16/FP16/FP32 (never FITQ quantized). The built-in pure-PyTorch `TurboVAED` decoder
requires zero `diffusers` or `einops` dependencies, loads `sand-ai/MAGI-2-TurboVAED` checkpoints
(`config.json` + `model.safetensors`) with `strict=True`, and streams overlapping temporal chunks
directly to CPU when decoding on CUDA so VRAM stays bounded on 4 GB GPUs.
"""

from __future__ import annotations

import inspect
import json
import logging
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F

__all__ = ["TurboVAED", "load_turbo_vaed", "Magi2VideoVAE"]

_ACT2CLS = {
    "swish": nn.SiLU,
    "silu": nn.SiLU,
    "mish": nn.Mish,
    "gelu": nn.GELU,
    "relu": nn.ReLU,
}

_WAN22_LATENT_MEAN = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)

_WAN22_LATENT_STD = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)


def _get_activation(act_fn: str) -> nn.Module:
    key = act_fn.lower()
    if key in _ACT2CLS:
        return _ACT2CLS[key]()
    raise ValueError(f"Unsupported TurboVAED activation {act_fn!r}; expected one of {list(_ACT2CLS.keys())}")


def _turbo_unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Convert `[B, C * p * p, T, H, W]` -> `[B, C, T, H * p, W * p]`."""
    if patch_size == 1:
        return x
    if x.dim() != 5:
        raise ValueError(f"Invalid TurboVAED unpatchify input shape: {tuple(x.shape)}")
    batch_size, c_patches, frames, height, width = x.shape
    channels = c_patches // (patch_size * patch_size)
    x = x.view(batch_size, channels, patch_size, patch_size, frames, height, width)
    x = x.permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    return x.view(batch_size, channels, frames, height * patch_size, width * patch_size)


class _TurboRMSNorm(nn.Module):
    """Channel-wise (dim=1) RMSNorm matching SandAI `TurboVAED`."""

    def __init__(self, dim: Union[int, Tuple[int, ...]], eps: float, elementwise_affine: bool = True, bias: bool = False):
        super().__init__()
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if isinstance(dim, int):
            dim = (dim,)
        self.dim = torch.Size(dim)
        self.weight: Optional[nn.Parameter] = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            if self.weight.dtype in (torch.float16, torch.bfloat16):
                hidden_states = hidden_states.to(self.weight.dtype)
            hidden_states = hidden_states * self.weight
        else:
            hidden_states = hidden_states.to(input_dtype)
        return hidden_states


class _TurboVAEDConv2dSplitUpsampler(nn.Module):
    def __init__(
        self,
        in_channels: int,
        kernel_size: Union[int, Tuple[int, int]] = 3,
        stride: Union[int, Tuple[int, int]] = 1,
        upscale_factor: int = 1,
        padding_mode: str = "zeros",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.upscale_factor = upscale_factor
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        padding = (self.kernel_size[0] // 2, self.kernel_size[1] // 2)
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=self.kernel_size,
            stride=1,
            padding=padding,
            padding_mode=padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv(hidden_states)
        return F.pixel_shuffle(hidden_states, self.stride[0])


class _TurboVAEDCausalConv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int, int]] = 3,
        stride: Union[int, Tuple[int, int, int]] = 1,
        dilation: Union[int, Tuple[int, int, int]] = 1,
        groups: int = 1,
        padding_mode: str = "zeros",
        is_causal: bool = False,
    ) -> None:
        super().__init__()
        if is_causal:
            raise ValueError("TurboVAED only supports non-causal symmetric-padded Conv3d (`is_causal=False`)")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.is_causal = is_causal
        self.kernel_size = (
            kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size, kernel_size)
        )
        dilation_t = dilation if isinstance(dilation, tuple) else (dilation, 1, 1)
        stride_t = stride if isinstance(stride, tuple) else (stride, stride, stride)
        padding = (0, self.kernel_size[1] // 2, self.kernel_size[2] // 2)
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            self.kernel_size,
            stride=stride_t,
            dilation=dilation_t,
            groups=groups,
            padding=padding,
            padding_mode=padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        time_kernel_size = self.kernel_size[0]
        if time_kernel_size > 1:
            pad_count = (time_kernel_size - 1) // 2
            pad_left = hidden_states[:, :, :1, :, :].repeat((1, 1, pad_count, 1, 1))
            pad_right = hidden_states[:, :, -1:, :, :].repeat((1, 1, pad_count, 1, 1))
            hidden_states = torch.cat([pad_left, hidden_states, pad_right], dim=2)
        return self.conv(hidden_states)


class _TurboVAEDCausalDepthwiseSeparableConv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int, int]] = 3,
        stride: Union[int, Tuple[int, int, int]] = 1,
        dilation: Union[int, Tuple[int, int, int]] = 1,
        padding_mode: str = "zeros",
        is_causal: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.is_causal = is_causal
        self.kernel_size = (
            kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size, kernel_size)
        )
        stride_t = stride if isinstance(stride, tuple) else (stride, stride, stride)
        dilation_t = dilation if isinstance(dilation, tuple) else (dilation, 1, 1)
        self.padding = (0, self.kernel_size[1] // 2, self.kernel_size[2] // 2)
        self.depthwise_conv = nn.Conv3d(
            in_channels,
            in_channels,
            self.kernel_size,
            stride=stride_t,
            dilation=dilation_t,
            groups=in_channels,
            padding=self.padding,
            padding_mode=padding_mode,
        )
        self.pointwise_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        time_kernel_size = self.kernel_size[0]
        if time_kernel_size > 1:
            pad_count = (time_kernel_size - 1) // 2
            pad_left = hidden_states[:, :, :1, :, :].repeat((1, 1, pad_count, 1, 1))
            pad_right = hidden_states[:, :, -1:, :, :].repeat((1, 1, pad_count, 1, 1))
            hidden_states = torch.cat([pad_left, hidden_states, pad_right], dim=2)
        hidden_states = self.depthwise_conv(hidden_states)
        return self.pointwise_conv(hidden_states)


class _TurboVAEDResNetBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        eps: float = 1e-6,
        elementwise_affine: bool = False,
        non_linearity: str = "swish",
        is_causal: bool = True,
        is_upsampler_modified: bool = False,
        is_dw_conv: bool = False,
        dw_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        self.nonlinearity = _get_activation(non_linearity)
        conv_op = _TurboVAEDCausalDepthwiseSeparableConv3d if is_dw_conv else _TurboVAEDCausalConv3d
        self.kernel_size = dw_kernel_size if is_dw_conv else 3
        self.is_upsampler_modified = bool(is_upsampler_modified)
        self.replace_nonlinearity = _get_activation("relu")

        self.norm1 = _TurboRMSNorm(in_channels, eps=1e-8, elementwise_affine=elementwise_affine)
        self.conv1 = conv_op(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=self.kernel_size,
            is_causal=is_causal,
        )
        self.norm2 = _TurboRMSNorm(out_channels, eps=1e-8, elementwise_affine=elementwise_affine)
        self.conv2 = conv_op(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=self.kernel_size,
            is_causal=is_causal,
        )
        self.norm3: Optional[_TurboRMSNorm] = None
        self.conv_shortcut: Optional[nn.Module] = None
        if in_channels != out_channels:
            self.norm3 = _TurboRMSNorm(in_channels, eps=eps, elementwise_affine=elementwise_affine)
            self.conv_shortcut = conv_op(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=1,
                is_causal=is_causal,
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden_states = self.norm1(inputs)
        if self.is_upsampler_modified:
            hidden_states = self.replace_nonlinearity(hidden_states)
        else:
            hidden_states = self.nonlinearity(hidden_states)
        hidden_states = self.conv1(hidden_states)
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.nonlinearity(hidden_states)
        hidden_states = self.conv2(hidden_states)
        if self.norm3 is not None:
            inputs = self.norm3(inputs)
        if self.conv_shortcut is not None:
            inputs = self.conv_shortcut(inputs)
        return hidden_states + inputs


class _WanUpsample(nn.Upsample):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type_as(x)


class _WanResample(nn.Module):
    def __init__(self, dim: int, mode: str, upsample_out_dim: Optional[int] = None) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode
        if upsample_out_dim is None:
            upsample_out_dim = dim // 2
        if mode == "upsample2d":
            self.resample: nn.Module = nn.Sequential(
                _WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, upsample_out_dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                _WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, upsample_out_dim, 3, padding=1),
            )
            self.time_conv = _TurboVAEDCausalConv3d(dim, dim * 2, (3, 1, 1))
        else:
            self.resample = nn.Identity()

    def forward(self, x: torch.Tensor, is_first_chunk: bool = True) -> torch.Tensor:
        b, c, t, h, w = x.shape
        if self.mode == "upsample3d":
            x = self.time_conv(x)
            # Pure-PyTorch equivalent of `rearrange(x, "b (n_split c) t h w -> b c (t n_split) h w", n_split=2)`
            x = x.reshape(b, 2, c, t, h, w).permute(0, 2, 3, 1, 4, 5).reshape(b, c, t * 2, h, w)
            if is_first_chunk:
                x = x[:, :, 1:]

        b_cur, c_cur, t_cur, h_cur, w_cur = x.shape
        # Pure-PyTorch equivalent of `rearrange(x, "b c t h w -> (b t) c h w")`
        x = x.permute(0, 2, 1, 3, 4).reshape(b_cur * t_cur, c_cur, h_cur, w_cur)
        x = self.resample(x)
        # Pure-PyTorch equivalent of `rearrange(x, "(b t) c h w -> b c t h w", b=b)`
        x = x.reshape(b_cur, t_cur, x.shape[1], x.shape[2], x.shape[3]).permute(0, 2, 1, 3, 4).contiguous()
        return x


class _TurboVAEDMidBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "swish",
        is_causal: bool = True,
        is_dw_conv: bool = False,
        dw_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                _TurboVAEDResNetBlock3d(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    eps=resnet_eps,
                    non_linearity=resnet_act_fn,
                    is_causal=is_causal,
                    is_dw_conv=is_dw_conv,
                    dw_kernel_size=dw_kernel_size,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)
        return hidden_states


class _TurboVAEDUpBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "swish",
        spatio_temporal_scale: bool = True,
        is_causal: bool = True,
        is_dw_conv: bool = False,
        dw_kernel_size: int = 3,
        spatio_only: bool = False,
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        self.conv_in: Optional[_TurboVAEDResNetBlock3d] = None
        if in_channels != out_channels:
            self.conv_in = _TurboVAEDResNetBlock3d(
                in_channels=in_channels,
                out_channels=out_channels,
                eps=resnet_eps,
                non_linearity=resnet_act_fn,
                is_causal=is_causal,
                is_dw_conv=is_dw_conv,
                dw_kernel_size=dw_kernel_size,
            )
        self.upsamplers: Optional[nn.ModuleList] = None
        if spatio_temporal_scale:
            self.upsamplers = nn.ModuleList(
                [
                    _WanResample(
                        dim=out_channels,
                        mode="upsample2d" if spatio_only else "upsample3d",
                        upsample_out_dim=out_channels,
                    )
                ]
            )
        self.resnets = nn.ModuleList(
            [
                _TurboVAEDResNetBlock3d(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    eps=resnet_eps,
                    non_linearity=resnet_act_fn,
                    is_causal=is_causal,
                    is_dw_conv=is_dw_conv,
                    dw_kernel_size=dw_kernel_size,
                    is_upsampler_modified=spatio_temporal_scale,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor, is_first_chunk: bool) -> torch.Tensor:
        if self.conv_in is not None:
            hidden_states = self.conv_in(hidden_states)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                hidden_states = upsampler(hidden_states, is_first_chunk=is_first_chunk)
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)
        return hidden_states


class _TurboVAEDDecoder3d(nn.Module):
    def __init__(
        self,
        in_channels: int = 128,
        out_channels: int = 3,
        block_out_channels: Sequence[int] = (128, 256, 512, 512),
        spatio_temporal_scaling: Sequence[bool] = (True, True, True, False),
        layers_per_block: Sequence[int] = (4, 3, 3, 3, 4),
        patch_size: int = 4,
        patch_size_t: int = 1,
        resnet_norm_eps: float = 1e-6,
        is_causal: bool = False,
        decoder_is_dw_conv: Sequence[bool] = (False, False, False, False, False),
        decoder_dw_kernel_size: int = 3,
        spatio_only: Sequence[bool] = (False, False, False, False),
        upsampling: bool = False,
        use_unpatchify: bool = False,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.patch_size_t = int(patch_size_t)
        self.out_channels = int(out_channels)
        self.upsampling = bool(upsampling)
        self.use_unpatchify = bool(use_unpatchify)

        rev_channels = tuple(reversed(block_out_channels))
        rev_st_scale = tuple(reversed(spatio_temporal_scaling))
        rev_layers = tuple(reversed(layers_per_block))
        rev_dw = tuple(reversed(decoder_is_dw_conv))
        rev_spatio_only = tuple(reversed(spatio_only))
        output_channel = int(rev_channels[0])

        self.conv_in = _TurboVAEDCausalConv3d(
            in_channels=in_channels,
            out_channels=output_channel,
            kernel_size=3,
            stride=1,
            is_causal=is_causal,
        )
        self.mid_block = _TurboVAEDMidBlock3d(
            in_channels=output_channel,
            num_layers=int(rev_layers[0]),
            resnet_eps=resnet_norm_eps,
            is_causal=is_causal,
            is_dw_conv=bool(rev_dw[0]),
            dw_kernel_size=decoder_dw_kernel_size,
        )

        self.up_blocks = nn.ModuleList([])
        for i, next_ch in enumerate(rev_channels):
            input_channel = output_channel
            output_channel = int(next_ch)
            self.up_blocks.append(
                _TurboVAEDUpBlock3d(
                    in_channels=input_channel,
                    out_channels=output_channel,
                    num_layers=int(rev_layers[i + 1]),
                    resnet_eps=resnet_norm_eps,
                    spatio_temporal_scale=bool(rev_st_scale[i]),
                    is_causal=is_causal,
                    is_dw_conv=bool(rev_dw[i + 1]),
                    dw_kernel_size=decoder_dw_kernel_size,
                    spatio_only=bool(rev_spatio_only[i]),
                )
            )

        if self.patch_size != 2:
            raise ValueError(f"TurboVAED expects patch_size=2, got {self.patch_size}")
        if not self.use_unpatchify:
            self.norm_up_1 = _TurboRMSNorm(output_channel, eps=1e-8, elementwise_affine=False)
            self.upsampler2d_1 = _TurboVAEDConv2dSplitUpsampler(
                in_channels=output_channel, kernel_size=3, stride=(2, 2)
            )
            output_channel = output_channel // 4

        self.conv_act = nn.SiLU()
        conv_out_channels = (
            self.out_channels * self.patch_size * self.patch_size
            if (self.use_unpatchify and self.patch_size >= 2)
            else self.out_channels
        )
        self.conv_out = _TurboVAEDCausalConv3d(
            in_channels=output_channel,
            out_channels=conv_out_channels,
            kernel_size=3,
            stride=1,
            is_causal=is_causal,
        )

    def forward(self, hidden_states: torch.Tensor, is_first_chunk: bool) -> torch.Tensor:
        hidden_states = self.conv_in(hidden_states)
        hidden_states = self.mid_block(hidden_states)
        for up_block in self.up_blocks:
            hidden_states = up_block(hidden_states, is_first_chunk=is_first_chunk)

        if not self.use_unpatchify:
            hidden_states = self.norm_up_1(hidden_states)
            hidden_states = self.conv_act(hidden_states)
            frames = [self.upsampler2d_1(hidden_states[:, :, t, :, :]) for t in range(hidden_states.shape[2])]
            hidden_states = torch.stack(frames, dim=2)

        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(1, keepdim=True)
        hidden_states = (hidden_states * torch.rsqrt(variance + 1e-8)).to(input_dtype)
        hidden_states = self.conv_act(hidden_states)
        hidden_states = self.conv_out(hidden_states)
        if self.use_unpatchify:
            hidden_states = _turbo_unpatchify(hidden_states, self.patch_size)
        return hidden_states


class TurboVAED(nn.Module):
    """Self-contained pure-PyTorch SandAI `MAGI-2-TurboVAED` video decoder with bounded-VRAM temporal chunking."""

    def __init__(
        self,
        out_channels: int = 3,
        latent_channels: int = 48,
        decoder_block_out_channels: Sequence[int] = (64, 128, 256, 512),
        decoder_layers_per_block: Sequence[int] = (2, 2, 2, 3, 3),
        decoder_spatio_temporal_scaling: Sequence[bool] = (False, True, True, True),
        patch_size: int = 2,
        patch_size_t: int = 1,
        resnet_norm_eps: float = 1e-6,
        decoder_causal: bool = False,
        decoder_is_dw_conv: Sequence[bool] = (False, False, False, False, False),
        decoder_dw_kernel_size: int = 5,
        decoder_spatio_only: Sequence[bool] = (False, True, False, False),
        first_chunk_size: int = 7,
        step_size: int = 7,
        spatial_compression_ratio: int = 16,
        temporal_compression_ratio: int = 4,
        use_unpatchify: bool = True,
    ) -> None:
        super().__init__()
        self.decoder = _TurboVAEDDecoder3d(
            in_channels=int(latent_channels),
            out_channels=int(out_channels),
            block_out_channels=tuple(int(c) for c in decoder_block_out_channels),
            spatio_temporal_scaling=tuple(bool(x) for x in decoder_spatio_temporal_scaling),
            layers_per_block=tuple(int(x) for x in decoder_layers_per_block),
            patch_size=int(patch_size),
            patch_size_t=int(patch_size_t),
            resnet_norm_eps=float(resnet_norm_eps),
            is_causal=bool(decoder_causal),
            decoder_is_dw_conv=tuple(bool(x) for x in decoder_is_dw_conv),
            decoder_dw_kernel_size=int(decoder_dw_kernel_size),
            spatio_only=tuple(bool(x) for x in decoder_spatio_only),
            use_unpatchify=bool(use_unpatchify),
        )
        self.first_chunk_size = int(first_chunk_size)
        self.step_size = int(step_size)
        self.spatial_compression_ratio = int(spatial_compression_ratio)
        self.temporal_compression_ratio = int(temporal_compression_ratio)
        self.z_dim = int(latent_channels)
        self.mean = torch.tensor(_WAN22_LATENT_MEAN, dtype=torch.float32)
        self.std = torch.tensor(_WAN22_LATENT_STD, dtype=torch.float32)
        self.scale = [self.mean, 1.0 / self.std]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TurboVAED":
        sig = inspect.signature(cls.__init__)
        valid_keys = {name for name in sig.parameters if name != "self"}
        kwargs = {k: v for k, v in config.items() if k in valid_keys}
        return cls(**kwargs)

    @torch.no_grad()
    def _sliding_window_decode(
        self,
        z: torch.Tensor,
        *,
        offload_chunks_to_cpu: bool = False,
    ) -> torch.Tensor:
        if z.ndim != 5:
            raise ValueError(f"TurboVAED expects 5D latent [B, C, T, H, W], got {tuple(z.shape)}")
        if int(z.shape[1]) != self.z_dim:
            raise ValueError(f"TurboVAED expects {self.z_dim} latent channels, got {int(z.shape[1])}")

        param = next(self.decoder.parameters())
        dec_dev = param.device
        dec_dtype = param.dtype

        # Un-normalize Wan2.2 latent stats in FP32 on input device (keeps full latent off VRAM when CPU-resident).
        mean_v = self.mean.to(device=z.device, dtype=torch.float32).view(1, self.z_dim, 1, 1, 1)
        inv_std_v = self.scale[1].to(device=z.device, dtype=torch.float32).view(1, self.z_dim, 1, 1, 1)
        z_unnorm = (z.float() / inv_std_v + mean_v).to(dtype=dec_dtype)

        first_chunk_size = self.first_chunk_size
        step = self.step_size
        num_overlap_pixel_frames = 1 * self.temporal_compression_ratio
        num_frames = int(z_unnorm.shape[2])
        if num_frames <= 0:
            raise ValueError(f"TurboVAED requires at least 1 latent frame, got shape={tuple(z.shape)}")

        num_padding_frames = 0
        if num_frames < first_chunk_size:
            num_padding_frames = first_chunk_size - num_frames
        elif (num_frames - first_chunk_size) % step != 0:
            num_padding_frames = step - (num_frames - first_chunk_size) % step

        if num_padding_frames > 0:
            z_unnorm = torch.cat(
                [z_unnorm, z_unnorm[:, :, -1:].repeat(1, 1, num_padding_frames, 1, 1)],
                dim=2,
            )
            num_frames += num_padding_frames

        def _run_chunk(z_slice: torch.Tensor, *, is_first_chunk: bool, trim_left: int, trim_right: int) -> torch.Tensor:
            z_dev = z_slice.to(device=dec_dev, dtype=dec_dtype, non_blocking=False)
            out_c = self.decoder(z_dev, is_first_chunk=is_first_chunk)
            del z_dev
            end_idx = out_c.shape[2] - trim_right if trim_right > 0 else out_c.shape[2]
            trimmed = out_c[:, :, trim_left:end_idx]
            if offload_chunks_to_cpu and trimmed.device.type != "cpu":
                out_cpu = trimmed.detach().cpu()
                del trimmed, out_c
                if dec_dev.type == "cuda":
                    torch.cuda.empty_cache()
                return out_cpu
            return trimmed

        out_chunks: list[torch.Tensor] = []
        if num_frames == first_chunk_size:
            out_chunks.append(_run_chunk(z_unnorm, is_first_chunk=True, trim_left=0, trim_right=0))
        else:
            out_chunks.append(
                _run_chunk(
                    z_unnorm[:, :, 0 : first_chunk_size + 1, :, :],
                    is_first_chunk=True,
                    trim_left=0,
                    trim_right=num_overlap_pixel_frames,
                )
            )
            for i in range(first_chunk_size, num_frames, step):
                is_last_chunk = (i + step) == num_frames
                left = i - 1
                right = i + step if is_last_chunk else i + step + 1
                out_chunks.append(
                    _run_chunk(
                        z_unnorm[:, :, left:right, :, :],
                        is_first_chunk=False,
                        trim_left=num_overlap_pixel_frames,
                        trim_right=0 if is_last_chunk else num_overlap_pixel_frames,
                    )
                )

        out = torch.cat(out_chunks, dim=2)
        del out_chunks
        if num_padding_frames > 0:
            out = out[:, :, : -num_padding_frames * self.temporal_compression_ratio]
        return out

    @torch.no_grad()
    def decode(self, z: torch.Tensor, *, offload_chunks_to_cpu: bool = False) -> torch.Tensor:
        return self._sliding_window_decode(z, offload_chunks_to_cpu=offload_chunks_to_cpu)


def load_turbo_vaed(
    model_dir_or_file: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[TurboVAED, dict[str, Any]]:
    """Load `sand-ai/MAGI-2-TurboVAED` (`config.json` + `model.safetensors`) strictly in pure PyTorch."""
    p = Path(model_dir_or_file)
    if p.is_dir():
        cfg_path = p / "config.json"
        weights_path = p / "model.safetensors"
    else:
        weights_path = p
        cfg_path = p.parent / "config.json"

    if not cfg_path.is_file():
        raise FileNotFoundError(f"TurboVAED config.json not found at {cfg_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"TurboVAED weights not found at {weights_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model = TurboVAED.from_config(cfg)
    sd = load_file(str(weights_path), device="cpu")
    model.load_state_dict(sd, strict=True)
    dev = torch.device(device)
    model = model.to(device=dev, dtype=dtype)
    model.eval()
    model.requires_grad_(False)
    logging.info(
        "Loaded built-in TurboVAED decoder from %s on %s (%s, first_chunk=%d, step=%d)",
        weights_path,
        dev,
        dtype,
        model.first_chunk_size,
        model.step_size,
    )
    return model, cfg


class Magi2VideoVAE:
    """Unified video VAE handle for MAGI-2 & MAGI-2-preview.

    - Encoding (I2V first frame / R2V reference images & videos): delegates to ComfyUI's built-in
      `Wan2.2` VAE (48 latent channels, 16x spatial, 4x temporal).
    - Decoding: uses the built-in pure-PyTorch `MAGI-2-TurboVAED` decoder when `turbo_vaed_dir`
      is provided, or falls back cleanly to ComfyUI's built-in `Wan2.2` VAE decoder.
    """

    def __init__(
        self,
        *,
        wan_vae: Optional[Any] = None,
        turbo_decoder: Optional[nn.Module] = None,
        turbo_config: Optional[dict[str, Any]] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.wan_vae = wan_vae
        self.turbo_decoder = turbo_decoder
        self.turbo_config = turbo_config or {}
        self.dtype = dtype

    @classmethod
    def from_paths(
        cls,
        *,
        wan_vae: Optional[Any] = None,
        turbo_vaed_dir: str | Path | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Magi2VideoVAE":
        turbo_decoder: Optional[nn.Module] = None
        turbo_cfg: dict[str, Any] = {}
        if turbo_vaed_dir is not None:
            turbo_decoder, turbo_cfg = load_turbo_vaed(
                turbo_vaed_dir,
                device=device,
                dtype=dtype,
            )
        return cls(
            wan_vae=wan_vae,
            turbo_decoder=turbo_decoder,
            turbo_config=turbo_cfg,
            dtype=dtype,
        )

    @torch.no_grad()
    def encode_images(self, images_bhwc: torch.Tensor) -> torch.Tensor:
        """Encode ComfyUI `IMAGE` `[T, H, W, 3]` (0..1) -> `[48, T_lat, H/16, W/16]` latent."""
        if self.wan_vae is None:
            raise RuntimeError("Wan2.2 VAE must be connected to encode I2V/R2V reference frames")
        lat = self.wan_vae.encode(images_bhwc)
        if lat.ndim == 5:
            return lat[0]
        if lat.ndim == 4:
            return lat.unsqueeze(2)[0]
        return lat

    @torch.no_grad()
    def _decode_turbo_single_tile(self, z_tile: torch.Tensor, chunk_sz: int) -> torch.Tensor:
        assert self.turbo_decoder is not None
        dev = next(self.turbo_decoder.parameters()).device
        if isinstance(self.turbo_decoder, TurboVAED):
            vid = self.turbo_decoder.decode(
                z_tile,
                offload_chunks_to_cpu=(dev.type == "cuda"),
            )[0]  # [3, T, H, W] in [-1, 1]
        else:
            vid = self.turbo_decoder.decode(z_tile.to(device=dev, dtype=self.dtype))[0]
        chunks = []
        for s in range(0, vid.shape[1], chunk_sz):
            c = vid[:, s : s + chunk_sz].float().mul(0.5).add(0.5).clamp(0.0, 1.0)
            chunks.append(c.permute(1, 2, 3, 0).cpu())
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def _decode_turbo_spatial_tiled(
        self,
        z: torch.Tensor,
        chunk_sz: int,
        *,
        tile_h: int = 24,
        tile_w: int = 36,
        overlap: int = 4,
    ) -> torch.Tensor:
        """Seamless overlapping spatial-tiled TurboVAED decode for 4-8 GB GPUs at >=896x512 / 720p."""
        _, _, _, h_lat, w_lat = z.shape
        th_lat = max(8, min(int(tile_h), h_lat))
        tw_lat = max(8, min(int(tile_w), w_lat))
        ov = max(0, min(int(overlap), th_lat // 2, tw_lat // 2))
        stride_h = max(1, th_lat - ov)
        stride_w = max(1, tw_lat - ov)
        y_starts = list(range(0, max(1, h_lat - th_lat + 1), stride_h))
        if y_starts[-1] + th_lat < h_lat:
            y_starts.append(h_lat - th_lat)
        x_starts = list(range(0, max(1, w_lat - tw_lat + 1), stride_w))
        if x_starts[-1] + tw_lat < w_lat:
            x_starts.append(w_lat - tw_lat)

        out_acc: Optional[torch.Tensor] = None
        weight_acc: Optional[torch.Tensor] = None
        scale_h = scale_w = 16
        for y0 in y_starts:
            y1 = min(h_lat, y0 + th_lat)
            for x0 in x_starts:
                x1 = min(w_lat, x0 + tw_lat)
                tile_imgs = self._decode_turbo_single_tile(
                    z[:, :, :, y0:y1, x0:x1].contiguous(), chunk_sz
                )
                t_px, th_px, tw_px, c_px = tile_imgs.shape
                if out_acc is None:
                    scale_h = max(1, th_px // max(1, y1 - y0))
                    scale_w = max(1, tw_px // max(1, x1 - x0))
                    out_acc = torch.zeros((t_px, h_lat * scale_h, w_lat * scale_w, c_px), dtype=torch.float32)
                    weight_acc = torch.zeros((1, h_lat * scale_h, w_lat * scale_w, 1), dtype=torch.float32)
                assert weight_acc is not None
                wy = torch.ones((th_px,), dtype=torch.float32)
                wx = torch.ones((tw_px,), dtype=torch.float32)
                ov_h = ov * scale_h
                ov_w = ov * scale_w
                if y0 > 0 and ov_h > 0:
                    wy[:ov_h] *= torch.linspace(0.0, 1.0, ov_h + 2)[1:-1]
                if y1 < h_lat and ov_h > 0:
                    wy[-ov_h:] *= torch.linspace(1.0, 0.0, ov_h + 2)[1:-1]
                if x0 > 0 and ov_w > 0:
                    wx[:ov_w] *= torch.linspace(0.0, 1.0, ov_w + 2)[1:-1]
                if x1 < w_lat and ov_w > 0:
                    wx[-ov_w:] *= torch.linspace(1.0, 0.0, ov_w + 2)[1:-1]
                w2d = (wy[:, None] * wx[None, :])[None, :, :, None]
                py0, py1 = y0 * scale_h, y0 * scale_h + th_px
                px0, px1 = x0 * scale_w, x0 * scale_w + tw_px
                out_acc[:, py0:py1, px0:px1, :] += tile_imgs.float() * w2d
                weight_acc[:, py0:py1, px0:px1, :] += w2d
                del tile_imgs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        assert out_acc is not None and weight_acc is not None
        return (out_acc / weight_acc.clamp_min(1e-6)).clamp(0.0, 1.0)

    @torch.no_grad()
    def decode_video(
        self,
        latent: torch.Tensor,
        *,
        convert_chunk_frames: int = 16,
        tile_frames: Optional[int] = None,
        spatial_tile_latent: Optional[tuple[int, int]] = None,
        spatial_tile_overlap: int = 4,
    ) -> torch.Tensor:
        """Decode `[48, T_lat, H_lat, W_lat]` (or `[1, 48, ...]`) -> ComfyUI `IMAGE` `[T, H, W, 3]` in `[0, 1]`."""
        chunk_sz = max(1, int(convert_chunk_frames if tile_frames is None else tile_frames))
        z = latent.unsqueeze(0) if latent.ndim == 4 else latent
        if self.turbo_decoder is not None:
            if spatial_tile_latent is not None:
                th_lat, tw_lat = int(spatial_tile_latent[0]), int(spatial_tile_latent[1])
                if z.shape[-2] > th_lat or z.shape[-1] > tw_lat:
                    return self._decode_turbo_spatial_tiled(
                        z, chunk_sz, tile_h=th_lat, tile_w=tw_lat, overlap=spatial_tile_overlap
                    )
            else:
                # Proactively use seamless spatial tiling on <= 6 GiB GPUs for > 512x320 frames
                # to avoid CUDA allocator OOM-retry warning storms while preserving exact output.
                try:
                    p_dev = next(self.turbo_decoder.parameters()).device
                    if p_dev.type == "cuda" and (int(z.shape[-2]) * int(z.shape[-1])) > (20 * 32):
                        _, total_vram = torch.cuda.mem_get_info(p_dev)
                        if int(total_vram) <= (6 << 30) and (z.shape[-2] > 16 or z.shape[-1] > 24):
                            return self._decode_turbo_spatial_tiled(
                                z, chunk_sz, tile_h=16, tile_w=24, overlap=spatial_tile_overlap
                            )
                except (StopIteration, RuntimeError):
                    pass
            try:
                return self._decode_turbo_single_tile(z, chunk_sz)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                # Automatic seamless spatial-tiled recovery for 4-8 GB GPUs decoding >=896x512 / 720p!
                for th_lat, tw_lat in ((24, 36), (16, 24)):
                    if z.shape[-2] <= th_lat and z.shape[-1] <= tw_lat:
                        continue
                    try:
                        return self._decode_turbo_spatial_tiled(
                            z, chunk_sz, tile_h=th_lat, tile_w=tw_lat, overlap=spatial_tile_overlap
                        )
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                raise
        if self.wan_vae is not None:
            out = self.wan_vae.decode(z)
            if out.ndim == 5:
                out = out[0]
            return out.float().clamp(0.0, 1.0).cpu()
        raise RuntimeError("Neither TurboVAED nor ComfyUI Wan2.2 VAE is attached for video decoding")
