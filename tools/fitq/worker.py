"""Isolated MAGI-2 FITQ2 T2V worker. The native Qwen process exits before this starts."""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import wave

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
TOOLS = HERE.parent
CACHE = TOOLS.parent / "cache" / "fitq"
GIB = 1 << 30
MANIFEST = "magi2_fitq_manifest.json"
ULTRA_SINGLE_BYTES = 99_167_968_404
sys.path[:0] = [str(VENDOR), str(TOOLS), str(HERE)]


def status(message):
    print("[fitq] " + message, flush=True)


# FITQ expects descriptor-pinned reads, including parallel reads of the same
# shard. Use a separate stripe lock per live fd and restore its file position.
# The worker is an isolated process. Never reopen shards by pathname here.
_read_locks = tuple(threading.Lock() for _ in range(128))


def locked_pread(fd, count, offset):
    if count < 0 or offset < 0:
        raise ValueError("无效的分片读取位置。")
    with _read_locks[fd % len(_read_locks)]:
        # os.open(..., O_RDONLY) on the Windows CRT may default to text
        # translation, which changes CRLF and treats an arbitrary 0x1a as EOF.
        if os.name == "nt":
            import msvcrt
            previous_mode = msvcrt.setmode(fd, os.O_BINARY)
        try:
            previous = os.lseek(fd, 0, os.SEEK_CUR)
            try:
                os.lseek(fd, offset, os.SEEK_SET)
                return os.read(fd, count)
            finally:
                os.lseek(fd, previous, os.SEEK_SET)
        finally:
            if os.name == "nt":
                msvcrt.setmode(fd, previous_mode)


def windows_memory():
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("total", ctypes.c_uint64), ("free", ctypes.c_uint64),
                    ("remaining", ctypes.c_uint64 * 5)]

    info = Memory()
    info.length = ctypes.sizeof(info)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
        raise ctypes.WinError()
    return info.total, info.free


def runtime():
    # The vendor detects pread at import time. Keep the original POSIX path.
    if os.name == "nt" and not hasattr(os, "pread"):
        os.pread = locked_pread
    if not all((VENDOR / pkg / "__init__.py").is_file() for pkg in ("magi2_fitq", "fitq_comfy")):
        raise RuntimeError("缺少 FITQ 引擎组件。")
    from magi2_fitq import get_fitq_interop, runtime_policy
    from magi2_fitq.loader import model_loader, nvme_streamer

    interop = get_fitq_interop()
    # Standalone FITQLinear handles the packed core. Do not install host hooks.
    interop.ensure_comfy_bridge_installed = lambda: False
    if os.name == "nt":
        runtime_policy.total_host_ram_bytes = lambda: windows_memory()[0]
        runtime_policy.available_host_ram_bytes = lambda: windows_memory()[1]
        model_loader._available_host_ram_bytes = runtime_policy.available_host_ram_bytes
        nvme_streamer._available_host_ram_bytes = runtime_policy.available_host_ram_bytes
    return interop


def budget(value):
    if value == "auto":
        return None
    if not value.isascii() or not value.isdecimal() or not 1 <= int(value) <= 65536:
        raise argparse.ArgumentTypeError("预算应为 auto 或正整数 GiB。")
    return int(value)


def arguments(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("mode", choices=["check", "render"])
    for k in ("model", "turbo", "lora", "ear", "stats", "text", "ffmpeg", "output"):
        cli.add_argument("--" + k, type=Path, required=k in ("model", "turbo"))
    cli.add_argument("--vram", type=budget, default="auto")
    cli.add_argument("--ram", type=budget, default="auto")
    cli.add_argument("--lora-strength", type=float, default=1.0)
    cli.add_argument("--sampler", choices=["euler", "unipc"], default="euler")
    cli.add_argument("--fps", type=float, choices=[12.5, 25.0], default=12.5)
    for k in ("steps", "seconds", "seed", "width", "height"):
        cli.add_argument("--" + k, type=int)
    args = cli.parse_args(argv)
    if bool(args.ear) != bool(args.stats):
        cli.error("生成音频需要同时指定 EAR VAE 和音频统计文件。")
    if not 0.01 <= args.lora_strength <= 2 or (args.lora is None and args.lora_strength != 1):
        cli.error("LoRA 强度必须在 0.01 至 2 之间，并指定 LoRA 文件。")
    if args.mode == "render":
        if not all((args.text, args.ffmpeg, args.output)):
            cli.error("缺少文本特征、FFmpeg 或输出路径。")
        for key, lower, upper in (("width", 16, 4096), ("height", 16, 4096), ("seconds", 1, 30),
                                  ("seed", 0, 4294967295), ("steps", 1, 64)):
            value = getattr(args, key)
            if value is None or not lower <= value <= upper:
                cli.error(f"{key} 需要在 {lower} 至 {upper} 之间。")
        if args.width % 16 or args.height % 16:
            cli.error("宽和高必须是 16 的倍数。")
        if args.output.suffix.lower() != ".mp4" or args.output.exists():
            cli.error("输出路径必须是未占用的 MP4 文件。")
    return args


def single_layout(path):
    """Inspect offsets without mmap or loading a 99 GB checkpoint into RAM."""
    from magi2_fitq import get_fitq_interop
    from magi2_fitq.config import config_from_dict
    from magi2_fitq.loader.format import FORMAT_VERSION, UNIFIED_SINGLE_FILE_LAYOUT
    from magi2_fitq.loader.model_loader import _inspect_unified_moe_banks
    from magi2_fitq.loader.nvme_streamer import _PinnedSafeTensorsReader

    with path.open("rb", buffering=0) as source:
        reader = _PinnedSafeTensorsReader(source.fileno())
        meta = reader.metadata
        if (meta.get("format") != FORMAT_VERSION or meta.get("layout") != UNIFIED_SINGLE_FILE_LAYOUT
                or meta.get("variant") != "flagship" or json.loads(meta.get("quant_summary", "{}")).get("preset") != "ultra"):
            raise ValueError("需要 FITQ 1.35 bpw Flagship Ultra 单文件。")
        cfg = config_from_dict(json.loads(meta["model_config"]))
        core, layer, _ = _inspect_unified_moe_banks(
            reader, cfg, is_pinned_reader=True, verify_contracts=False,
            compute_digests=False, interop=get_fitq_interop())
        if not core or not layer:
            raise ValueError("FITQ 单文件缺少主干或专家数据。")
        reader.verify_unchanged()
        # The planner needs the largest MoE layer, not the whole file.
        return {"core_shard": {"bytes": core}, "moe_shards": [{"bytes": layer}],
                "total_bytes": reader.file_size}, cfg


def require_flagship(cfg):
    if (cfg.variant != "flagship" or cfg.num_layers != 40 or cfg.text_in_channels != 5120
            or cfg.video_in_channels != 48 or cfg.audio_in_channels != 64
            or tuple(cfg.moe.moe_layers) != tuple(range(2, 38)) or tuple(cfg.sampling.vae_stride) != (4, 16, 16)
            or not cfg.sampling.cfg_free or cfg.audio_vae_type != "ear_vae"):
        raise ValueError("此入口支持 MAGI-2 Flagship FITQ2，含 36 个专家层。")


def checkpoint(path):
    from magi2_fitq.config import config_from_dict
    from magi2_fitq.loader.format import verify_manifest

    if path.is_file() and path.suffix.lower() == ".safetensors" and (
            path.name != "core.safetensors" or path.stat().st_size == ULTRA_SINGLE_BYTES):
        if path.is_symlink() or path.stat().st_size != ULTRA_SINGLE_BYTES:
            raise ValueError("FITQ 1.35 bpw 单文件应为 99,167,968,404 字节，且不能是符号链接。")
        doc, cfg = single_layout(path)
        if doc["total_bytes"] != ULTRA_SINGLE_BYTES:
            raise ValueError("FITQ 单文件大小已变化。")
        require_flagship(cfg)
        return path, doc, cfg
    root = path if path.is_dir() else path.parent
    if not path.is_dir() and path.name not in (MANIFEST, "core.safetensors", "config.json"):
        raise ValueError("请选择含 FITQ 分片清单的模型文件夹。")
    manifest = root / MANIFEST
    if not manifest.is_file() or manifest.stat().st_size > 16 << 20:
        raise ValueError("未找到有效的 " + MANIFEST)
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    cfg = config_from_dict(doc["model_config"])
    require_flagship(cfg)
    if doc.get("quant_summary", {}).get("preset") != "ultra":
        raise ValueError("本入口仅支持 FITQ 1.35 bpw Ultra。")
    report = verify_manifest(root, verify_hashes=False, manifest_doc=doc)
    if not report["ok"]:
        raise ValueError("FITQ 分片缺失或大小不符：" + " / ".join(report["errors"][:3]))
    return root, doc, cfg


def read_text(path):
    import torch
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as source:
        view = source.get_slice("text")
        shape = view.get_shape()
        if (len(shape) != 2 or shape[1] != 5120 or not 1 <= shape[0] <= 65536
                or view.get_dtype() not in ("F32", "BF16")):
            raise ValueError("需要 Qwen 文本特征 [tokens, 5120]，格式 BF16 或 FP32。")
        text = source.get_tensor("text")
    if not torch.isfinite(text).all():
        raise ValueError("文本特征中有无效数值。")
    return text


def read_lora(args, cfg):
    if not args.lora:
        return None
    from magi2_fitq.loader.lora import load_magi2_lora_file

    stack = load_magi2_lora_file(args.lora, cfg, strength_model=args.lora_strength,
                                 strength_moe=args.lora_strength, strict_keys=False)
    if stack.is_empty:
        raise ValueError("LoRA 未匹配到任何 MAGI-2 层。")
    summary = stack.summary()
    skipped = sum(s["skipped_keys_count"] for s in summary["sources"])
    status(f"LoRA 强度 {args.lora_strength:g} · 线性层 {summary['linear_targets']} · "
           f"专家头 {summary['moe_head_targets']} · 未识别键 {skipped}")
    return stack


def ear_decoder(ear, stats):
    """Load only the EAR decoder, reading .pyt tensor slices without unpickling."""
    import numpy as np
    import torch
    from safetensors import safe_open
    from magi2_fitq.model.audio_vae import EARVAEModel, Magi2AudioVAE

    with safe_open(str(stats), framework="pt", device="cpu") as data:
        mean, std = (data.get_tensor(k) for k in ("mean", "std"))
    if mean.numel() != 64 or std.numel() != 64:
        raise ValueError("音频统计参数应有 64 个通道。")
    with torch.device("meta"):
        model = EARVAEModel()
        del model.encoder
    expected = model.state_dict()
    if ear.suffix.lower() == ".safetensors":
        with safe_open(str(ear), framework="pt", device="cpu") as data:
            state = {name: data.get_tensor(name) for name in expected}
    else:
        import map_vae
        index = map_vae.scan(ear, "ear")
        backing = np.memmap(ear, mode="c", dtype=np.uint8)
        if map_vae.source_metadata(ear, "ear") != index["__metadata__"]:
            raise ValueError("音频 VAE 在读取时发生了变化。")
        state = {}
        for name, param in expected.items():
            entry = index[name]
            lo, hi = entry["data_offsets"]
            if (entry["dtype"] != "F32" or tuple(entry["shape"]) != tuple(param.shape)
                    or lo % 4 or not 0 <= lo < hi <= backing.size or hi - lo != 4 * param.numel()):
                raise ValueError("EAR VAE 参数不匹配 " + name)
            state[name] = torch.from_numpy(backing[lo:hi].view("<f4").reshape(param.shape))
    model.load_state_dict(state, strict=True, assign=True)
    return Magi2AudioVAE("ear_vae", model, mean=mean, std=std)


def plan(args, doc, act_bytes, vram_free, vram_total, ram_free, ram_total):
    # Cache limits are residual budgets, not the entire user's GiB setting.
    # Keep room for the display, decoding, stream buffers and current sequence.
    reserve = max(1.0, min(4.0, vram_total / GIB * 0.1))
    avail_v = min(max(0, vram_free / GIB - reserve), args.vram or math.inf)
    reserve_ram = max(3.0, min(12.0, ram_total / GIB / 8))
    avail_h = min(max(0, ram_free / GIB - reserve_ram), args.ram or math.inf)
    core = doc["core_shard"]["bytes"] / GIB
    layer = max(e["bytes"] for e in doc["moe_shards"]) / GIB
    cpu_act = avail_v < act_bytes / GIB + 4.5
    slots = 1 if avail_v < 5 else 2
    host_work = 2 * layer + 2 + (act_bytes / GIB if cpu_act else 0)
    # Activation offload consumes RAM too. Stream the core before denying
    # a long clip that would fit without a fully resident core.
    stream_core = avail_h < core + host_work + 3
    host_work += 2 * core / 40 if stream_core else core
    if avail_h < host_work:
        raise ValueError(f"FITQ 流式采样估算还需约 {host_work:.1f} GiB 可用内存，请缩短时长或释放内存。")
    if avail_v < 2:
        raise ValueError("FITQ 当前可用显存不足，建议关闭其他显卡任务。")
    workspace = max(0.25, min(4.0, avail_v / 8))
    return dict(load_mode="auto", core_offload="layer", activation_offload="cpu" if cpu_act else "none",
                core_streaming="nvme_streaming" if stream_core else "resident",
                gpu_cache_gb=0.0 if cpu_act else max(0, avail_v - act_bytes / GIB - workspace - 4.5),
                ram_cache_gb=max(0, avail_h - host_work), ram_reserve_gb=reserve_ram,
                head_buffer_slots=slots, moe_workspace_gb=workspace, io_threads=1 if os.name == "nt" else None)


def sample(args, handle, text):
    import torch
    from magi2_fitq.model import sampling

    cfg = handle.config
    dev = handle.model.sampling_device
    t, a = sampling.latent_lengths(args.seconds, args.fps, cfg)
    grid = (t, args.height // 16, args.width // 16)
    seq = sampling.Magi2Sequence(cfg, grid=grid, fps=args.fps, audio_len=a, text=text, device=dev)
    video = sampling.sample_stream_noise((48, *grid), seed=args.seed, stream="base_video", device=dev)
    audio = sampling.sample_stream_noise((a, 64), seed=args.seed, stream="base_audio", device=dev)
    denoise = sampling.denoise_unipc if args.sampler == "unipc" else sampling.denoise_euler
    status("开始采样")
    last = time.monotonic()

    def step(done, total):
        nonlocal last
        if torch.device(dev).type == "cuda":
            torch.cuda.synchronize(dev)
        now = time.monotonic()
        status(f"step={done}/{total} ms={round((now-last)*1000)}")
        last = now

    v, s = denoise(handle.model, seq, video=video, audio=audio, steps=args.steps,
                   video_shift=cfg.sampling.video_shift, audio_shift=cfg.sampling.audio_shift,
                   video_cfg_scale=1.0, audio_cfg_scale=1.0, video_cfg_trick_frames=0,
                   step_callback=step)
    if v.shape != video.shape or s.shape != audio.shape or not (torch.isfinite(v).all() and torch.isfinite(s).all()):
        raise RuntimeError("FITQ 采样输出无效。")
    return v.detach().cpu(), s.detach().cpu()


def prepare_windows_kernels(interop):
    """Run only in a requested render, never during CPU checks or model discovery."""
    import torch
    from magi2_fitq.kernels import triton_grouped_int8 as grouped, triton_mhc as mhc

    device = torch.device("cuda:0")
    if not interop.cuda_rt.is_v2_inference_runtime_available(device):
        status("未能启用 FITQ CUDA 解码内核，将使用较慢的 CPU 权重解码。请检查 NVRTC 和显卡驱动。")
    # On Windows a successful import of Triton does not mean its JIT can
    # build kernels. Check a tiny integer product before loading the weights.
    if grouped._HAS_TRITON:
        try:
            x = torch.ones((16, 64), dtype=torch.int8, device=device)
            weights = torch.ones((1, 64, 64), dtype=torch.int8, device=device)
            out = grouped.grouped_int8_gemm(
                x, torch.ones(16, device=device), weights, torch.ones((1, 64), device=device),
                None, torch.tensor([0, 16], device=device, dtype=torch.int32), t_total=16)
            if not bool((out == 64).all()):
                raise RuntimeError("INT8 GEMM")
        except Exception as exc:
            grouped._HAS_TRITON = False
            mhc._HAS_TRITON = False
            status(f"Triton 编译或执行失败（{type(exc).__name__}），改用 PyTorch 专家运算。")
    else:
        status("未安装可用的 Triton，使用 PyTorch 专家运算。")


def generate(args, root, doc, cfg, text, lora, interop):
    import torch
    from magi2_fitq import runtime_policy as policy
    from magi2_fitq.loader.model_loader import load_magi2_fitq2_checkpoint, estimate_activation_vram_bytes
    from magi2_fitq.model.sampling import latent_lengths

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("FITQ 需要支持 BF16 的 CUDA 显卡。")
    if os.name == "nt":
        prepare_windows_kernels(interop)
    total_h, free_h = policy.total_host_ram_bytes(), policy.available_host_ram_bytes()
    free_v, total_v = torch.cuda.mem_get_info()
    t, a = latent_lengths(args.seconds, args.fps, cfg)
    tokens = t * (args.height // 16) * (args.width // 16) + a + text.shape[0]
    act_bytes = estimate_activation_vram_bytes(cfg, tokens)
    options = plan(args, doc, act_bytes, free_v, total_v, free_h, total_h)
    if args.vram:
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram * GIB / total_v))
    status(f"{tokens} 个令牌 · {args.sampler} · {args.steps} 步 · 加载分片")
    base = load_magi2_fitq2_checkpoint(root, device="cuda:0", dtype=torch.bfloat16, interop=interop, **options)
    try:
        handle = base.with_lora_stack(lora) if lora else base
        run = handle.runtime_policy
        status(f"主干 {base.core_streaming} · 专家 {base.load_mode} · 激活 {base.activation_offload} · "
               f"缓存预算 显存 {run.gpu_cache_bytes/GIB:.1f} GiB / 内存 {run.ram_cache_bytes/GIB:.1f} GiB")
        return sample(args, handle, text)
    finally:
        base.close()


def frame_count(args):
    return math.floor(args.seconds * args.fps + 0.5)


def write_audio(path, decoder, latent, count, fps, device="cuda"):
    import torch

    samples = round(count * 44100 / fps)
    decoder.model.to(device)
    signal = decoder.decode(latent).float().cpu()
    if signal.ndim != 2 or signal.shape[0] != 2 or signal.shape[1] < samples or not torch.isfinite(signal).all():
        raise RuntimeError("解码音频不完整。")
    pcm = (signal[:, :samples].T.clamp(-1, 1) * 32767).round().short().contiguous().numpy()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(memoryview(pcm))


def pipe_video(args, blocks, sound):
    """Stream RGB to FFmpeg, cropping alignment padding and adding the 25 fps tail only if needed."""
    import torch

    target = frame_count(args)
    command = [str(args.ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{args.width}x{args.height}",
               "-framerate", str(args.fps), "-i", "pipe:0"]
    if sound:
        command += ["-i", str(sound), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
    command += ["-map_metadata", "-1", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(args.output)]
    sent = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        try:
            for block in blocks:
                if block.ndim != 4 or block.shape[0] != 3 or tuple(block.shape[2:]) != (args.height, args.width) or not torch.isfinite(block).all():
                    raise RuntimeError("Turbo 解码画面无效。")
                for frame in block.unbind(1):
                    rgb = frame.mul(127.5).add_(127.5).round_().clamp_(0, 255).byte().permute(1, 2, 0).contiguous().numpy()
                    proc.stdin.write(memoryview(rgb))
                    sent += 1
                    if sent == target:
                        break
                status(f"解码 {sent} / {target} 帧")
                if sent == target:
                    break
            if args.fps == 25 and sent == target - 1 and sent:
                proc.stdin.write(memoryview(rgb))
                sent += 1
            if sent != target:
                raise RuntimeError("解码帧数不足。")
            proc.stdin.close()
            if proc.wait(timeout=180):
                raise RuntimeError("FFmpeg 输出失败。")
        finally:
            if proc.poll() is None:
                proc.kill()
    status(f"完成 {args.width} × {args.height} · {args.fps:g} fps · {sent} 帧")


def decode(args, video, audio, ear, dec):
    import torch
    from safetensors.torch import load_file

    with tempfile.TemporaryDirectory(dir=CACHE, prefix="mux-") as folder:
        sound = None
        if ear:
            sound = Path(folder) / "audio.wav"
            status("解码立体声音频")
            write_audio(sound, ear, audio, frame_count(args), args.fps)
            # Do not materialize a second host copy after decoding.
            ear.model = None
            torch.cuda.empty_cache()
        status("分块解码 Turbo VAE")
        config = json.loads((dec.HERE / "turbo_config.json").read_text(encoding="utf-8"))
        vae = dec.turbo_vaed.TurboVAED(**config)
        vae.load_state_dict(load_file(str(args.turbo)))
        vae.eval().requires_grad_(False).to("cuda", torch.bfloat16)
        dec.status = status
        pipe_video(args, dec.windows(vae, video), sound)


def main():
    args = arguments()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    if args.mode == "check":
        os.environ.update(CUDA_VISIBLE_DEVICES="-1", CUDA_CACHE_DISABLE="1")
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        os.environ.update(FITQ_CACHE_DIR=str(CACHE), TORCH_HOME=str(CACHE / "torch"),
                          XDG_CACHE_HOME=str(CACHE), TRITON_HOME=str(CACHE / "triton"),
                          MAGI2_AUTOTUNE_CACHE=str(CACHE / "triton_autotune_v1.json"),
                          TORCH_EXTENSIONS_DIR=str(CACHE / "torch_extensions"),
                          TORCHINDUCTOR_CACHE_DIR=str(CACHE / "inductor"), TRITON_CACHE_DIR=str(CACHE / "triton"),
                          CUDA_CACHE_PATH=str(CACHE / "cuda"), TMP=str(CACHE), TEMP=str(CACHE), TMPDIR=str(CACHE))
    warnings.filterwarnings("ignore", message="The pynvml package is deprecated.*")
    warnings.filterwarnings("ignore", message=".*weight_norm.*deprecated.*")
    interop = runtime()
    import torch
    from safetensors import safe_open
    from refine import worker as dec

    if not torch.version.cuda:
        raise ValueError("当前 Python 只有 CPU 版 PyTorch，请选择 CUDA 版 PyTorch。")
    root, doc, cfg = checkpoint(args.model)
    with safe_open(str(args.turbo), framework="pt", device="cpu") as turbo:
        if not any(k.startswith("decoder.") for k in turbo.keys()):
            raise ValueError("请指定 Turbo VAE 解码器。")
    ear = ear_decoder(args.ear, args.stats) if args.ear else None
    text = read_text(args.text) if args.text else None
    lora = read_lora(args, cfg)
    layout = "单文件" if root.is_file() else "1 个主干 + 36 个专家分片"
    status(f"FITQ2 · {layout} · {doc['total_bytes']/GIB:.1f} GiB · PyTorch {torch.__version__}")
    if args.mode == "check":
        return
    if not args.ffmpeg.is_file():
        raise FileNotFoundError("未找到 FFmpeg。")
    from fitq_stripes import dual_reads
    with torch.no_grad():
        with dual_reads(root):
            video, audio = generate(args, root, doc, cfg, text, lora, interop)
        del text, lora
        gc.collect()
        torch.cuda.empty_cache()
        decode(args, video, audio, ear, dec)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status(f"{type(exc).__name__}: {exc}")
        raise SystemExit(1)
