"""Run the optional MAGI-2 stage after the native renderer has released its GPU."""
import argparse
import gc
import os
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import warnings

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore", message="The pynvml package is deprecated.*")
try:
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from refine import LayerCost, auto_tile, auto_workset, refined_rows, reserve_bytes
    from refine import refiner, refiner_quant, turbo_vaed
except ImportError as exc:
    print("请在运行环境中选择带 CUDA 版 PyTorch、safetensors、einops 和 numpy 的 Python。", flush=True)
    raise SystemExit(str(exc))


def status(message):
    print("[refiner] " + message, flush=True)


def check(args):
    if not torch.version.cuda:
        raise ValueError("当前 Python 只有 CPU 版 PyTorch，请更换为 CUDA 版。")
    if args.mode != "check":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("精修需要可用的 CUDA 显卡和带 BF16 支持的 PyTorch。")
        major, minor = torch.cuda.get_device_capability()
        status(f"{torch.cuda.get_device_name()} · SM {major}.{minor} · PyTorch CUDA {torch.version.cuda}")
    with safe_open(args.model, "pt") as model, safe_open(args.lora, "pt") as adapter:
        meta = model.metadata() or {}
        packed = meta.get("magi2_refiner")
        if packed and packed != refiner_quant.FORMAT:
            raise ValueError("不支持的精修模型量化格式。")
        if model.get_slice("pre_adapter.text_embedder.weight").get_shape() != [4096, 5120]:
            raise ValueError("Refiner 文本特征维度不匹配。")
        if model.get_slice("post_adapter.final_linear_video.weight").get_shape() != [48, 4096]:
            raise ValueError("Refiner 视频特征维度不匹配。")
        widths = json.loads(meta.get("original_widths", "{}"))
        if len(adapter.keys()) != 300:
            raise ValueError("请选择 Refiner 专用的一步 LoRA。")
        largest_layer = largest_projection = widest = 0
        for i in range(refiner.LAYERS):
            layer_elements = 0
            for part in ("attention.linear_g", "attention.linear_qkv", "attention.linear_proj",
                         "mlp.up_gate_proj", "mlp.down_proj"):
                key = f"block.layers.{i}.{part}"
                name = key + ".weight"
                base = model.get_slice(name)
                rows, cols = base.get_shape()
                a = adapter.get_slice(key + ".lora_A.student_low").get_shape()
                b = adapter.get_slice(key + ".lora_B.student_low").get_shape()
                if packed:
                    scale = model.get_slice(name + refiner_quant.SCALE)
                    if base.get_dtype() != "I8" or scale.get_shape() != [rows, cols // 64]:
                        raise ValueError("INT8 权重或缩放表无效。")
                    cols = widths[name]
                layer_elements += rows * cols
                largest_projection = max(largest_projection, rows * cols)
                widest = max(widest, cols)
                if a[:-2] != b[:-2] or a[-1] != cols or math.prod(b[:-1]) != rows or a[-2] != b[-1]:
                    raise ValueError("一步 LoRA 的张量形状与精修模型不符。")
            largest_layer = max(largest_layer, layer_elements)
    with safe_open(args.turbo, "pt") as vae:
        if not any(k.startswith("decoder.") for k in vae.keys()):
            raise ValueError("找不到 Turbo VAE 解码器。")
    status(f"{'INT8 ConvRot' if packed else 'BF16'} · 30 层 · 一步 LoRA 150 组 · PyTorch {torch.__version__}")
    return LayerCost(bool(packed), largest_layer, largest_projection, widest)


def tiles(dim, edge):
    if dim <= edge:
        return [0]
    offsets = list(range(0, dim - edge + 1, edge - edge // 8))
    if offsets[-1] != dim - edge:
        offsets.append(dim - edge)
    return offsets


def decode_block(vae, z, first, start, end, edge):
    h, w = z.shape[-2:]
    if max(h, w) <= edge:
        return vae.decoder(z, is_first_chunk=first)[0, :, start:end].float().cpu()
    # Feather neighboring spatial tiles. Only one temporal window resides in RAM.
    image = None
    norm = torch.zeros(h * 16, w * 16)
    for y in tiles(h, edge):
        for x in tiles(w, edge):
            patch = vae.decoder(z[..., y:y+edge, x:x+edge], is_first_chunk=first)
            patch = patch[0, :, start:end].float().cpu()
            if image is None:
                image = torch.zeros(*patch.shape[:2], h * 16, w * 16)
            ph, pw = patch.shape[-2:]
            wy, wx = torch.ones(ph), torch.ones(pw)
            fade = torch.linspace(0, 1, (edge // 8) * 16)
            if y:
                wy[:len(fade)] = fade
            if y + edge < h:
                wy[-len(fade):] = fade.flip(0)
            if x:
                wx[:len(fade)] = fade
            if x + edge < w:
                wx[-len(fade):] = fade.flip(0)
            area = (slice(y*16, y*16+ph), slice(x*16, x*16+pw))
            blend = wy[:, None] * wx[None, :]
            image[..., area[0], area[1]].addcmul_(patch, blend)
            norm[area].add_(blend)
    return image.div_(norm.clamp_min_(1e-6))


def auto_reserve():
    return reserve_bytes(os.getenv("TELA_REFINER_RESERVE_MIB", ""))


def usable_vram():
    """Only automatic mode requests a display reserve."""
    return max(0, torch.cuda.mem_get_info()[0] - auto_reserve())


def windows(vae, latent, tile=64):
    # Same one-latent context on both sides and temporal padding as TurboVAED.
    z = latent[None].to("cuda", torch.bfloat16)
    mean, inv = (v.to(z.device).view(1, 48, 1, 1, 1) for v in vae.scale)
    z = (z / inv + mean).to(z.dtype)
    t = z.shape[2]
    first, step = vae.first_chunk_size, vae.step_size
    padded = first + max(0, math.ceil((t - first) / step)) * step
    if padded > t:
        z = torch.cat([z, z[:, :, -1:].expand(-1, -1, padded-t, -1, -1)], dim=2)
    if auto_reserve():
        edge = auto_tile(usable_vram(), min(padded, max(first + 1, step + 2)), *z.shape[-2:])
        status(f"自动解码分块 · 上限 {edge * 16} 像素")
    else:
        edge = min(tile, 64 if usable_vram() > 20 * 1024**3 else 40)
    for i in [0, *range(first, padded, step)]:
        last = min(padded, i + (step if i else first))
        context = z[:, :, max(0, i-1):last+1]
        start = 4 if i else 0
        count = (min(last, t) - i) * 4 - (0 if i else 3)
        while True:
            try:
                block = decode_block(vae, context, i==0, start, start+count, edge)
                break
            except torch.cuda.OutOfMemoryError:
                if edge <= 16:
                    raise
                edge = max(16, edge // 2)
                status(f"显存紧张，改用 {edge * 16} 像素分块解码")
            torch.cuda.empty_cache()
        if block.shape[1] != count:
            raise RuntimeError("解码帧数不一致。")
        yield block
        del block


def encode(args, video, vae, width, height, tile=64):
    frames = (video.shape[1]-1) * 4 + 2
    command = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-video_size", f"{width}x{height}", "-framerate", "25", "-i", "pipe:0"]
    if args.audio:
        command += ["-i", args.source, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
    command += ["-map_metadata", "-1", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", args.output]
    sent = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        try:
            for block in windows(vae, video, tile):
                for frame in block.unbind(1):
                    rgb = frame.mul(127.5).add_(127.5).round_().clamp_(0, 255).byte().permute(1,2,0).contiguous().numpy()
                    proc.stdin.write(memoryview(rgb))
                    sent += 1
                status(f"解码 {sent} / {frames} 帧")
                del frame, block
            if sent != frames-1:
                raise RuntimeError("时长检查失败，已保留基础视频。")
            proc.stdin.write(memoryview(rgb))  # MAGI-2 adds one tail frame at 25 fps.
            proc.stdin.close()
            if proc.wait(timeout=180):
                raise RuntimeError("FFmpeg 输出失败。")
        finally:
            if proc.poll() is None:
                proc.kill()
    status(f"完成 {width} × {height} · 25 fps · {frames} 帧")


def budget_hint():
    value = os.getenv("TELA_REFINER_VRAM_GIB", "")
    return int(value) if value.isascii() and value.isdecimal() and len(value) <= 4 else 0


def refine_stage(args, width, height, video, text, model_cost):
    rows = refined_rows(video.shape[1], height, width, len(text))
    reserve = auto_reserve()
    free = usable_vram()
    hint = budget_hint()
    weights = work = None
    samples = {"video_lat": video, "fps": 12.5}
    for attempt in range(3 if reserve else 2):
        if reserve:
            work = auto_workset(free, rows, model_cost, ceiling=work, retry=attempt)
        else:
            work = refiner.workset(free, rows, hint, bool(attempt))
        try:
            if weights is None:
                tic = time.perf_counter()
                weights = refiner.load(args.model, args.lora, "cuda", work=work)
                status(f"模型已加载 · {time.perf_counter()-tic:.1f} 秒")
                if reserve:
                    # Loading pins host layers and may leave unused merge buffers.
                    # Keep the loaded weights and remeasure before creating the latent.
                    torch.cuda.empty_cache()
                    free = usable_vram()
                    work = auto_workset(free, rows, model_cost, ceiling=work)
            if reserve:
                status(f"自动精修 · 可用 {free >> 20} MiB · 已扣预留 {reserve >> 20} MiB · {rows} 行")
            status(f"精修分块 · 投影 {work.feature_rows} 行 · 前馈 {work.feed_rows} 行 · 注意力 {work.attention_keys} 键")
            result = refiner.refine(samples, [text], weights, width, height, args.seed, "cuda",
                                    tick=lambda i:status(f"精修 {i+1} / 30 层"), noise=args.noise, work=work)
            return result["video_lat"], work.tile
        except torch.cuda.OutOfMemoryError:
            if work.compact:
                raise
            status("显存紧张，将保留原片并用较小分块重新精修。")
        # Release the exception traceback before freeing cached scratch buffers.
        gc.collect()
        torch.cuda.empty_cache()
        if reserve:
            free = usable_vram()


@torch.inference_mode()
def render(args, model_cost):
    data = load_file(args.input)
    video, text = data["video"], data["text"]
    if (video.ndim != 4 or video.shape[0] != 48 or video.dtype != torch.float32 or
            text.ndim != 2 or text.shape[1] != 5120 or not len(text) or text.dtype != torch.bfloat16):
        raise ValueError("当前 TELA 引擎返回的采样格式不兼容。")
    if not torch.isfinite(video).all() or not torch.isfinite(text).all():
        raise ValueError("采样数据包含无效数值。")
    w, h = video.shape[3]*16, video.shape[2]*16
    width, height = refiner.trained_size(w,h) if args.scale=="trained" else (w*2,h*2)
    if (width, height) != (args.width, args.height):
        raise ValueError("目标分辨率与采样结果不符。")
    status(f"加载精修模型 · {w} × {h} → {width} × {height}")
    torch.cuda.reset_peak_memory_stats()
    tic = time.perf_counter()
    z, tile = refine_stage(args, width, height, video, text, model_cost)
    del data, video, text
    torch.cuda.empty_cache()
    if not torch.isfinite(z).all():
        raise RuntimeError("精修输出含无效数值。")
    status(f"精修完成 · 含加载 {time.perf_counter()-tic:.1f} 秒 · 峰值显存 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
    status("加载 Turbo VAE")
    config = json.loads((HERE / "turbo_config.json").read_text("utf8"))
    vae = turbo_vaed.TurboVAED(**config)
    vae.load_state_dict(load_file(args.turbo))
    vae.eval().requires_grad_(False).to("cuda",torch.bfloat16)
    encode(args,z,vae,width,height,tile)
    status(f"含解码总耗时 {time.perf_counter()-tic:.1f} 秒 · 峰值显存 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["check","probe","render"])
    for name in ["model","lora","turbo","input","output","source","ffmpeg"]:
        cli.add_argument("--"+name,required=name in ("model","lora","turbo"))
    cli.add_argument("--audio",action="store_true")
    cli.add_argument("--scale",choices=["trained","2x"],default="trained")
    for name in ("seed","noise","width","height"):
        cli.add_argument("--"+name,type=int)
    args = cli.parse_args()
    torch.set_num_threads(4)
    try:
        model_cost = check(args)
        if args.mode == "render":
            render(args, model_cost)
    except torch.cuda.OutOfMemoryError:
        raise SystemExit("精修显存不足。请缩短原片、降低分辨率或释放显存后重试。原片及采样数据已保留。")
    except RuntimeError as exc:
        if any(key in str(exc).lower() for key in ("no kernel image", "invalid device function",
                                                   "not compatible with the current pytorch")):
            raise SystemExit("当前 Python 的 PyTorch CUDA 构建不支持所选显卡，请切换到兼容的 Python 环境。")
        raise
