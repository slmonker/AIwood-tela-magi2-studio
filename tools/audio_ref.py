# SPDX-License-Identifier: Apache-2.0
# TELA Studio, 2026. Standalone CPU encoder and bounded audio front end.
# Architecture reference: EAR_VAE, Eps-Acoustic-Revolution-Lab/EAR_VAE
# and SandAI's MAGI-2 implementation as shipped by Magi2ConvRot.
# Copyright (c) 2020 Phil Wang
# Copyright (c) 2023 Stability AI
# Copyright (c) 2023-present, Descript
# Copyright (c) 2024 NVIDIA CORPORATION.
# Copyright (c) The εar-VAE Authors (Eps-Acoustic-Revolution-Lab).
# Modifications Copyright (c) 2026 SandAI. All Rights Reserved.
# See ../licenses/Apache-2.0.txt. This implementation reads only encoder
# parameters by byte offset, uses functional convolutions with a fixed halo,
# and never imports the upstream Python package or loads its decoder.
"""Encode a local audio reference into MAGI-2 normalized float32 [frames, 64]."""

import argparse
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys

# Even on systems with CUDA-enabled PyTorch, encoding stays on the host.
os.environ.update(CUDA_VISIBLE_DEVICES="-1", CUDA_CACHE_DISABLE="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2")

RATE = 44100
HOP = 1024
MAX_SAMPLES = 30 * RATE
DOWNSAMPLE = (2, 4, 4, 4, 8)


def waveform(source, ffmpeg, own_track=False):
    import numpy as np
    if not source.is_file():
        raise ValueError("未找到本地参考音频文件。")
    align = ["-af", "aresample=async=1:first_pts=0"] if own_track else []
    # Bound the output pipe even for a long input. Decode slightly past 30 s
    # so a real overflow can be distinguished from exactly 30 s.
    args = [str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error",
            "-threads", "1", "-filter_threads", "1", "-protocol_whitelist", "file,pipe",
            "-i", str(source.resolve(strict=True)), "-map", "0:a:0", "-vn", "-sn", "-dn",
            *align, "-t", "30.1", "-ac", "2", "-ar", str(RATE), "-c:a", "pcm_f32le",
            "-f", "f32le", "pipe:1"]
    decoded = subprocess.run(args, check=False, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120)
    raw = decoded.stdout
    if decoded.returncode or not raw or len(raw) % 8:
        raise ValueError("FFmpeg 无法读取第一条音轨，请检查音频文件。")
    frames = len(raw) // 8
    if frames > MAX_SAMPLES:
        raise ValueError("参考音频超过 30 秒，请先截取需要的部分。")
    if frames < HOP:
        raise ValueError("参考音频太短，至少需要 1024 个采样点。")
    wave = np.frombuffer(raw, dtype="<f4").reshape(-1, 2).T.copy()
    if not np.isfinite(wave).all():
        raise ValueError("参考音频包含无效采样值。")
    rms = math.sqrt(float(np.mean(np.square(wave, dtype=np.float64))))
    if rms > 10 ** (-31 / 20):
        wave *= 10 ** (-31 / 20) / rms
    return wave


def read_stats(stats):
    import torch
    from safetensors import safe_open
    with safe_open(str(stats), framework="pt", device="cpu") as tensors:
        for key in ("mean", "std"):
            view = tensors.get_slice(key)
            if view.get_shape() != [64] or view.get_dtype() != "F32":
                raise ValueError("音频统计文件中的 mean 和 std 必须各为 64 个浮点数。")
        mean, std = (tensors.get_tensor(k) for k in ("mean", "std"))
    if not (torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
        raise ValueError("音频统计文件含无效数值或非正标准差。")
    return mean, std


def encoder(ear):
    """Build only the fixed EAR convolution sequence. No pickle objects are loaded."""
    import numpy as np
    import torch
    from torch.nn import functional as F
    helper = Path(__file__).resolve().with_name("map_vae.py")
    spec = importlib.util.spec_from_file_location("_tela_map_vae", helper)
    indexer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(indexer)
    index = indexer.scan(ear, "ear")
    # Private mapping, opened read-only. All operations on the mapped tensors
    # below are non-mutating. No archive, decoder or second model is materialized.
    backing = np.memmap(ear, dtype=np.uint8, mode="c")
    if indexer.source_metadata(ear, "ear") != index["__metadata__"]:
        raise ValueError("音频 VAE 在读取时发生了变化。")

    def read(name, shape):
        key = "encoder.layers." + name
        item = index.get(key)
        if not item or item["dtype"] != "F32" or tuple(item["shape"]) != shape:
            raise ValueError("需要带完整编码器的 44.1 kHz EAR VAE，张量不匹配 " + key)
        start, end = item["data_offsets"]
        if not (0 <= start < end <= backing.size and start % 4 == 0
                and end - start == math.prod(shape) * 4):
            raise ValueError("音频 VAE 参数位置无效。")
        return torch.from_numpy(backing[start:end].view("<f4").reshape(shape))

    def conv(prefix, inp, out, width, stride=1, dilation=1):
        # The release stores g per output filter and v in [out, in, taps].
        g = read(prefix + ".weight_g", (out, 1, 1))
        v = read(prefix + ".weight_v", (out, inp, width))
        w = v * (g / torch.linalg.vector_norm(v, dim=(1, 2), keepdim=True))
        bias = read(prefix + ".bias", (out,))
        padding = stride // 2 if stride > 1 else dilation * (width // 2)
        return lambda x: F.conv1d(x, w, bias, stride=stride, padding=padding, dilation=dilation)

    def snake(prefix, channels):
        a = read(prefix + ".alpha", (channels,)).exp().view(1, -1, 1)
        b = (read(prefix + ".beta", (channels,)).exp() + 1e-9).reciprocal().view(1, -1, 1)
        return lambda x: (x * a).sin_().square_().mul_(b).add_(x)

    def residual(prefix, channels, dilation):
        first = snake(prefix + ".0", channels)
        spread = conv(prefix + ".1", channels, channels, 7, dilation=dilation)
        second = snake(prefix + ".2", channels)
        project = conv(prefix + ".3", channels, channels, 1)
        return lambda x: project(second(spread(first(x)))).add_(x)

    layers = [conv("0", 2, 128, 7)]
    channels = 128
    for i, (stride, width) in enumerate(zip(DOWNSAMPLE, (128, 256, 512, 1024, 2048)), 1):
        prefix = str(i) + ".layers."
        for j, dilation in enumerate((1, 3, 9)):
            layers.append(residual(prefix + str(j) + ".layers", channels, dilation))
        layers.append(snake(prefix + "3", channels))
        layers.append(conv(prefix + "4", channels, width, 2 * stride, stride=stride))
        channels = width
    layers.extend([snake("6", channels), conv("7", channels, 128, 3)])

    def posterior_mean(x):
        for layer in layers:
            x = layer(x)
        return x[0, :64].T
    return posterior_mean


def windowed(samples, run, chunk=64):
    """Output t depends on samples 1024*t-8293 through 1024*t+9316 inclusive."""
    import torch
    count = samples.shape[-1] // HOP
    # The receptive field extends <10 hops on either side. The first/last
    # windows use the real boundaries, retaining any partial final hop.
    result = torch.empty(count, 64, dtype=torch.float32)
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        left = max(start - 10, 0)
        right = min((end + 10) * HOP, samples.shape[-1])
        z = run(samples[..., left * HOP:right])
        result[start:end].copy_(z[start - left:end - left])
    return result


def encode(args):
    if os.path.lexists(args.output):
        raise ValueError("参考音频输出文件已存在，未覆盖。")
    wave = waveform(args.input, args.ffmpeg, args.own_track)
    import torch
    from safetensors.torch import save
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        mean, std = read_stats(args.stats)
        run = encoder(args.ear)
        audio = windowed(torch.from_numpy(wave).unsqueeze(0), run)
        audio.sub_(mean).div_(std)
        if not torch.isfinite(audio).all() or not 1 <= len(audio) <= 1293:
            raise ValueError("参考音频特征无效，请检查 EAR VAE 和音频统计文件。")
        data = save({"audio": audio.contiguous()})
    with args.output.open("xb") as output:
        output.write(data)
    print("[magi2.audio_ref] frames=%d channels=64 rate=44100 device=cpu" % len(audio), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "ear", "stats", "ffmpeg", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--own-track", action="store_true")
    args = parser.parse_args()
    try:
        encode(args)
    except ImportError:
        raise SystemExit("音频参考需要已安装 torch、numpy 和 safetensors 的 Python 环境。")
    except subprocess.TimeoutExpired:
        raise SystemExit("FFmpeg 解码参考音频超时。")
    except Exception as exc:
        raise SystemExit("参考音频编码失败 " + str(exc))


if __name__ == "__main__":
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()

