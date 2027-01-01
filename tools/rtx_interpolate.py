"""Standalone 2x RTX VFG worker for Studio's constant-rate MP4 outputs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from fractions import Fraction
import json
from pathlib import Path
import subprocess as sp
import sys
import time
from typing import NamedTuple

NO_CONSOLE = getattr(sp, "CREATE_NO_WINDOW", 0)


class Video(NamedTuple):
    width: int
    height: int
    fps: Fraction
    frames: int
    audio: tuple[str, ...]


def probe(ffprobe, source):
    cmd = [ffprobe, "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
           "-show_entries", "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames",
           "-of", "json", "-i", source]
    try:
        result = sp.run(cmd, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.DEVNULL,
                        check=True, timeout=30, creationflags=NO_CONSOLE)
        streams = json.loads(result.stdout)["streams"]
        v = next(s for s in streams if s["codec_type"] == "video")
        info = Video(int(v["width"]), int(v["height"]), Fraction(v["avg_frame_rate"]),
                     int(v["nb_frames"]), tuple(s["codec_name"] for s in streams if s["codec_type"] == "audio"))
        if min(info.width, info.height, info.frames, info.fps) <= 0 or info.width % 2 or info.height % 2:
            raise ValueError()
        return info
    except (OSError, sp.SubprocessError, StopIteration, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise RuntimeError("无法读取 MP4 的帧率或画面尺寸，请确认 FFprobe 可用、视频已保存完整。") from exc


class ShotDetector:
    """Guard VFG before submitting pairs. Features are computed at thumbnail scale."""

    def __init__(self, np, first):
        self.np = np
        height, width = first.shape[:2]
        self.step_y = max(1, height // 96)
        self.step_x = max(1, width // 160)
        self.last = self.signature(first)
        self.motion = None

    def signature(self, frame):
        np = self.np
        # Use four samples per tile so single-pixel textures are less sensitive to motion.
        y, x = self.step_y, self.step_x
        h, w = (frame.shape[0] // y) * y, (frame.shape[1] // x) * x
        sample = frame[:h:y, :w:x].astype(np.float32)
        if x > 1 or y > 1:
            sample += frame[y//2:h:y, :w:x]
            sample += frame[:h:y, x//2:w:x]
            sample += frame[y//2:h:y, x//2:w:x]
            sample *= 0.25
        bins = sample.astype(np.int32) >> 5
        indexes = (bins[..., 0] << 6) + (bins[..., 1] << 3) + bins[..., 2]
        hist = np.bincount(indexes.ravel(), minlength=512) / indexes.size
        return sample, hist

    def is_cut(self, frame):
        np = self.np
        before, old_hist = self.last
        now, hist = self.last = self.signature(frame)
        # Histogram distance alone misses reverse angles with similar palettes.
        # Combine it with spatial change and a sudden increase over local motion.
        delta = np.abs(before - now)
        distance = float(delta.mean())
        changed = float((delta.max(axis=2) >= 20).mean())
        palette = float(np.abs(old_hist - hist).sum()) * 0.5
        jump = self.motion is not None and distance > 3 * self.motion + 10
        cut = (distance >= 44 or
               (changed >= 0.48 and distance >= 18 and palette >= 0.36) or
               (changed >= 0.60 and distance >= 24 and jump) or
               (distance >= 13 and palette >= 0.70 and changed >= 0.30))
        if not cut and distance >= 12 and (self.motion is None or distance >= 2.5 * self.motion + 7):
            # Dim scenes may have similar palettes and a small absolute delta.
            # Check whether their spatial contrast still lines up after centering.
            a = before - before.mean(axis=(0, 1))
            b = now - now.mean(axis=(0, 1))
            energy = float(np.sqrt((a*a).mean() * (b*b).mean()))
            if energy > 16 and float((a*b).mean()) < 0.15 * energy:
                cut = True
        if cut:
            self.motion = None
        else:
            self.motion = distance if self.motion is None else self.motion * 0.7 + distance * 0.3
        return cut


@contextmanager
def gpu_session(info):
    try:
        import nvvfx
        import torch
    except (OSError, ImportError, RuntimeError) as exc:
        raise RuntimeError("无法加载 RTX 补帧组件，需要同一 Python 环境中的 nvidia-vfx 0.2 或更新版本和 CUDA 版 PyTorch。") from exc
    if not hasattr(nvvfx, "VideoFrameGeneration"):
        raise RuntimeError("当前 nvidia-vfx 缺少补帧功能，请使用 0.2 或更新版本。")
    if not torch.cuda.is_available():
        raise RuntimeError("RTX 补帧未检测到可用的 NVIDIA 显卡，请检查驱动和 CUDA 版 PyTorch。")
    # Studio limits CUDA_VISIBLE_DEVICES to the selected GPU.
    with torch.inference_mode(), torch.cuda.device(0), nvvfx.VideoFrameGeneration(
        mode=nvvfx.VideoFrameGeneration.Mode.HIGH, device=0,
        automatic_shot_change_detection_enabled=True, image_encoding=nvvfx.ImageEncoding.RGB8
    ) as effect:
        effect.input_width, effect.input_height = info.width, info.height
        effect.frame_multiplier = 2
        effect.load()

        def upload(frame):
            return (torch.from_numpy(frame.copy()).to(device="cuda:0", dtype=torch.float32)
                    .permute(2, 0, 1).contiguous().div_(255.0))

        cached = tensor = None

        def midpoint(first, second):
            nonlocal cached, tensor
            # A skipped pair invalidates the cached frame without uploading the cut.
            left = tensor if first is cached else upload(first)
            cached, tensor = second, upload(second)
            result = effect.run(left, tensor, frame_index=1, shot_change=False)
            rgb = torch.from_dlpack(result.image)
            return (rgb.permute(1, 2, 0).mul(255.0).round_().clamp_(0, 255)
                    .to(dtype=torch.uint8).contiguous().cpu().numpy())

        yield midpoint


@contextmanager
def pipe(cmd, *, writing):
    try:
        proc = sp.Popen(cmd, stdin=sp.PIPE if writing else sp.DEVNULL,
                        stdout=sp.DEVNULL if writing else sp.PIPE,
                        stderr=sp.DEVNULL, creationflags=NO_CONSOLE)
    except OSError as exc:
        raise RuntimeError("无法启动 FFmpeg，请检查工具目录。") from exc
    stream = proc.stdin if writing else proc.stdout
    try:
        yield stream
        stream.close()
        if proc.wait(timeout=120):
            if writing:
                raise RuntimeError("FFmpeg 编码失败，请检查输出磁盘空间和 libx264。")
            raise RuntimeError("FFmpeg 解码失败，请检查源视频是否完整。")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        try:
            stream.close()
        except OSError:
            pass


def process(source, target, ffmpeg, ffprobe):
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("RTX 补帧的 Python 环境缺少 NumPy。") from exc
    source, target = Path(source).absolute(), Path(target).absolute()
    if target.exists() or target.is_symlink():
        raise RuntimeError("补帧输出文件已存在，未覆盖。")
    info = probe(ffprobe, source)
    if info.frames < 2:
        raise RuntimeError("补帧至少需要两帧画面。")
    rate = 2 * info.fps
    common = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-filter_threads", "2"]
    local = ["-protocol_whitelist", "file", "-f", "mov", "-i", source]
    decode = [*common, "-threads", "2", "-noautorotate", *local, "-map", "0:v:0",
              "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    encode = [*common, "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
              "-video_size", f"{info.width}x{info.height}", "-framerate", str(rate),
              "-i", "pipe:0", *local, "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy",
              "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
              "-colorspace", "bt709", "-color_range", "tv", "-color_primaries", "bt709",
              "-color_trc", "bt709", "-c:v", "libx264", "-threads", "4", "-preset", "veryfast",
              "-crf", "16", "-movflags", "+faststart", "-f", "mp4", target]
    cuts = 0

    def report(count):
        print(f"[rtx] frame={count} total={info.frames} cuts={cuts} fps={float(rate):.8g}", flush=True)
        return time.monotonic()

    def read(stream):
        size = info.width * info.height * 3
        frame = stream.read(size)
        if len(frame) != size:
            raise RuntimeError("视频解码提前结束，未能读取全部原始帧。")
        return np.frombuffer(frame, dtype=np.uint8).reshape(info.height, info.width, 3)

    last_report = report(0)
    with gpu_session(info) as midpoint, pipe(decode, writing=False) as src, pipe(encode, writing=True) as dst:
        previous = read(src)
        shots = ShotDetector(np, previous)
        for index in range(1, info.frames):
            current = read(src)
            cut = shots.is_cut(current)
            cuts += int(cut)
            # Each input frame owns two output timestamps. Across a cut, hold
            # the old shot until the next timestamp; never interpolate the pair.
            dst.write(previous)
            dst.write(previous if cut else midpoint(previous, current))
            previous = current
            if index == 1 or cut or time.monotonic() - last_report >= 0.35:
                last_report = report(index)
        if src.read(1):
            raise RuntimeError("视频帧数与文件信息不一致，已停止补帧。")
        dst.write(previous)
        dst.write(previous)
    if probe(ffprobe, target) != info._replace(fps=rate, frames=info.frames * 2):
        raise RuntimeError("补帧文件的帧数、帧率或音轨校验失败，原片已保留。")
    report(info.frames)


def main():
    for stream in (sys.stderr, sys.stdout):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--ffprobe", type=Path, required=True)
    args = parser.parse_args()
    try:
        process(args.input, args.output, args.ffmpeg, args.ffprobe)
    except BrokenPipeError:
        problem = "FFmpeg 编码中断，请检查磁盘空间和 libx264。"
    except sp.TimeoutExpired:
        problem = "FFmpeg 保存超时，原片已保留。"
    except Exception as exc:
        detail = str(exc).strip().splitlines()
        problem = "RTX 补帧失败，请检查 NVIDIA 驱动和可用显存。"
        if isinstance(exc, RuntimeError) and detail and any("\u4e00" <= c <= "\u9fff" for c in detail[0]):
            problem = detail[0][:240]
        elif detail:
            problem += " " + detail[0][:240]
    else:
        return 0
    print("[rtx-error] " + problem, file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
