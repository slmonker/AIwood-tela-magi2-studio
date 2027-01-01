# TELA Studio modification: file discovery is handled by the Studio model directory.
"""The MAGI-2 Preview refiner: takes a finished latent, larger and with twice the frames, and redraws its detail.

A dense transformer (30 layers, width 4096) whose video tokens only look at the blocks around them, so its cost grows
with the length of the clip and not with its square. Nothing is approximated here:

- tokens are kept in blocks of 8 x 4 x 4; a block reads the 5 x 5 x 5 blocks around it, and all the text
- four query heads share one key head, so they are run as extra rows of that head and the keys are never repeated
- queries are made a few blocks at a time, so only one layer's keys and values are held whole
- once those are made, a row only needs itself, so every result is added to ``x`` in place and never held twice
"""
from __future__ import annotations

from . import Workset

import torch
import torch.nn.functional as F

WIDTH, HEADS, KEY_HEADS, DIM = 4096, 32, 8, 128
LAYERS, MIXED = 30, (0, 1, 28, 29)          # these layers have weights of their own for video, sound and text
BLOCK, RADIUS = (8, 4, 4), (2, 2, 2)
VIDEO, TEXT = 0, 2


def workset(free_bytes, rows, hint_gib=0, retry=False):
    """Bound temporary tensors independently of the GPU generation or model precision."""
    gib = 1 << 30
    if retry:
        return Workset(1024, 512, 1 << 14, 256, 16, True)
    # Account for the activation and one complete layer's keys and values.
    # The Studio weight budget is a size hint, never a hard allocation limit.
    headroom = free_bytes - rows * (WIDTH * 4 + KEY_HEADS * DIM * 4)
    if headroom < 7 * gib or 0 < hint_gib <= 4:
        return Workset(4096, 1024, 1 << 15, 512, 24)
    if headroom < 15 * gib or 0 < hint_gib <= 10:
        return Workset(16384, 4096, 1 << 17, 1024, 40)
    return Workset()


def start_noise(level: int = 220) -> tuple[float, float]:
    """How much of the enlarged latent is kept, and how much noise is added (zero-SNR DDPM schedule)."""
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
    keep = torch.cumprod(1 - betas, 0).sqrt()
    keep = (keep - keep[-1]) * keep[0] / (keep[0] - keep[-1])
    return float(keep[level]), float((1 - keep[level] ** 2) ** 0.5)


def enlarge(latent, height: int, width: int, generator=None, level: int = 220):
    """[1, 48, T, H, W] to [1, 48, 2T - 1, height, width], with the noise the refiner starts from."""
    big = F.interpolate(latent.float(), size=(latent.shape[2] * 2 - 1, height, width), mode="trilinear",
                        align_corners=True)
    keep, noise = start_noise(level)
    return big * keep + torch.randn(big.shape, generator=generator, device=big.device, dtype=big.dtype) * noise


def trained_size(width: int, height: int) -> tuple[int, int]:
    """Keep the new aspect ratios exact and retain the legacy training sizes for existing presets."""
    # Same shared 16 px grid and half-up rounding as ui/refiner.mjs.
    for x, y in ((3, 4), (4, 3), (7, 3)):
        units, remainder = divmod(width, 16 * x)
        if units > 0 and remainder == 0 and height == 16 * y * units:
            size = 16 * ((17 * units + 4) // 8)
            return x * size, y * size

    def side(n, longer):
        for up, down, multiple in ((15, 7, 112), (17, 8, 128)) if longer else ((17, 8, 128), (15, 7, 112)):
            if n % multiple == 0:
                return n * up // down
        return round(n * 17 / 8 / 16) * 16
    return side(width, width > height), side(height, height > width)


class Blocks:
    """The order of the video tokens, and which blocks each block reads."""

    def __init__(self, t: int, h: int, w: int, device="cpu"):
        grid = [-(-n // b) for n, b in zip((t, h, w), BLOCK)]
        at = torch.arange(t * h * w).view(t, h, w)
        parts = [at[a * 8:a * 8 + 8, b * 4:b * 4 + 4, c * 4:c * 4 + 4].reshape(-1)
                 for a in range(grid[0]) for b in range(grid[1]) for c in range(grid[2])]
        self.order = torch.cat(parts).to(device)
        self.back = torch.empty_like(self.order)
        self.back[self.order] = torch.arange(len(self.order), device=device)
        sizes = [len(p) for p in parts]
        starts = [0]
        for n in sizes:
            starts.append(starts[-1] + n)
        groups = {}
        for i, size in enumerate(sizes):
            a, b, c = i // (grid[1] * grid[2]), i // grid[2] % grid[1], i % grid[2]
            near = [x * grid[1] * grid[2] + y * grid[2] + z
                    for x in range(max(0, a - RADIUS[0]), min(grid[0], a + RADIUS[0] + 1))
                    for y in range(max(0, b - RADIUS[1]), min(grid[1], b + RADIUS[1] + 1))
                    for z in range(max(0, c - RADIUS[2]), min(grid[2], c + RADIUS[2] + 1))]
            groups.setdefault((size, sum(sizes[j] for j in near)), []).append((starts[i], near))
        # blocks with the same number of rows and keys can run together
        self.groups = []
        for (rows, keys), members in groups.items():
            q = torch.tensor([s for s, _ in members])[:, None] + torch.arange(rows)
            k = torch.stack([torch.cat([torch.arange(starts[j], starts[j + 1]) for j in near]) for _, near in members])
            self.groups.append((q.to(device), k.int().to(device)))


def positions(t: int, h: int, w: int, blocks: Blocks, text: int, device="cpu"):
    """cos and sin for every token, [tokens, 48]. Rows and columns count from the middle; text has no position."""
    bands = 1.0 / 10000.0 ** (torch.arange(16, dtype=torch.float32, device=device) / 16)
    axes = [torch.arange(t, device=device).float(), torch.arange(h, device=device) - (h - 1) / 2,
            torch.arange(w, device=device) - (w - 1) / 2]
    at = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)[blocks.order]
    at = torch.cat([at, at.new_zeros(text, 3)])
    angle = (at[:, :, None] * bands).flatten(1)
    return angle.cos(), angle.sin()


def _turn(x, cos, sin):
    """x [tokens, heads, 128]: the first 96 numbers turn, the last 32 stay."""
    a, b, rest = x[..., :48].float(), x[..., 48:96].float(), x[..., 96:]
    cos, sin = cos[:, None], sin[:, None]
    return torch.cat([(a * cos - b * sin).to(x.dtype), (a * sin + b * cos).to(x.dtype), rest], -1)


class Layer:
    """One layer's weights, by the names of the official file."""

    def __init__(self, weights: dict, index: int):
        self.w, self.kinds = weights, 3 if index in MIXED else 1

    def norm(self, name, x, kind):
        w = self.w[name + ".weight"].float()
        if self.kinds > 1:
            w = w.view(3, -1)[kind]
        y = x.float()
        return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * (w + 1)

    def part(self, name, kind):
        w = self.w[name + ".weight"]
        return w.reshape(3, -1, w.shape[-1])[kind] if self.kinds > 1 else w

    def attention(self, x, video: int, cos, sin, blocks: Blocks, budget: int, work=Workset()):
        """Adds the attention to ``x``."""
        spans = ((slice(0, video), VIDEO), (slice(video, len(x)), TEXT))
        k = x.new_empty(len(x), KEY_HEADS, DIM, dtype=torch.bfloat16)
        v = torch.empty_like(k)
        ready = {}
        for span, kind in spans:
            weight = self.part("attention.linear_qkv", kind)
            for s in range(span.start, span.stop, work.feature_rows):
                e = min(s + work.feature_rows, span.stop)
                h = self.norm("attention.pre_norm", x[s:e], kind).bfloat16()
                keys, values = F.linear(h, weight[WIDTH:]).view(-1, 2, KEY_HEADS, DIM).unbind(1)
                k[s:e] = _turn(self.norm("attention.k_norm", keys, kind), cos[s:e], sin[s:e]).bfloat16()
                v[s:e] = values
                del h, keys, values
            ready[kind] = weight[:WIDTH], self.part("attention.linear_g", kind), self.part("attention.linear_proj", kind)

        def rows(at, kind, keys, values):
            """at [batch, rows]; keys [batch, 8, n, 128]. Adds to the rows of x."""
            batch, many = at.shape
            flat = at.reshape(-1)
            to_q, to_gate, to_out = ready[kind]
            h = self.norm("attention.pre_norm", x[flat], kind).bfloat16()
            q = self.norm("attention.q_norm", F.linear(h, to_q).view(-1, HEADS, DIM), kind)
            q = _turn(q, cos[flat], sin[flat]).bfloat16()
            q = q.view(batch, many, KEY_HEADS, 4, DIM).transpose(1, 2).reshape(batch, KEY_HEADS, many * 4, DIM)
            # Let PyTorch choose a compatible SDPA implementation. If an earlier
            # run exhausted memory, bound math-SDPA score tiles by splitting only
            # queries. Every query still attends to the same complete set of keys.
            if work.compact:
                q_step = max(1, (1 << 25) // (batch * KEY_HEADS * keys.shape[-2]))
                y = torch.cat([F.scaled_dot_product_attention(part, keys, values)
                               for part in q.split(q_step, dim=-2)], dim=-2)
            else:
                y = F.scaled_dot_product_attention(q, keys, values)
            y = y.view(batch, KEY_HEADS, many, 4, DIM).transpose(1, 2).reshape(-1, HEADS, DIM)
            y = y.float() * torch.sigmoid(F.linear(h, to_gate).float())[..., None]
            x[flat] += F.linear(y.view(-1, WIDTH).bfloat16(), to_out).to(x.dtype)

        text = torch.arange(video, len(x), device=x.device)
        for q_at, k_at in blocks.groups:
            step = max(1, budget // (k_at.shape[1] + len(text)))
            for s in range(0, len(q_at), step):
                near = k_at[s:s + step].long()
                near = torch.cat([near, text.expand(len(near), -1)], 1)
                rows(q_at[s:s + step], VIDEO, k[near].transpose(1, 2), v[near].transpose(1, 2))
        if len(text):
            rows(text[None], TEXT, k[None].transpose(1, 2), v[None].transpose(1, 2))
        return x

    def feed(self, x, video: int, work=Workset()):
        """Adds the feed-forward part to ``x``."""
        for start, stop, kind in ((0, video, VIDEO), (video, len(x), TEXT)):
            up, down = self.part("mlp.up_gate_proj", kind), self.part("mlp.down_proj", kind)
            for s in range(start, stop, work.feed_rows):
                e = min(s + work.feed_rows, stop)
                h = F.linear(self.norm("mlp.pre_norm", x[s:e], kind).bfloat16(), up).float()
                gate, line = h[..., ::2].clamp(max=7.0), h[..., 1::2].clamp(-7.0, 7.0)
                x[s:e] += F.linear((gate * torch.sigmoid(1.702 * gate) * (line + 1)).bfloat16(), down).to(x.dtype)
                del gate, line, h
        return x

    def __call__(self, x, video, cos, sin, blocks, budget=1 << 18, work=Workset()):
        keys = min(budget, work.attention_keys)
        return self.feed(self.attention(x, video, cos, sin, blocks, keys, work), video, work)


@torch.inference_mode()
def predict(latent, text, ends: dict, layer, budget: int = 1 << 18, tick=None, dtype=None, work=Workset()):
    """The refiner's direction for one latent [1, 48, T, H, W]. ``layer(i)`` gives the weights of layer i.

    The running sum is kept in float32 as in the official code, or in bfloat16 when the clip would not fit otherwise."""
    _, c, t, h, w = latent.shape
    blocks = Blocks(t, h, w, latent.device)
    video = t * h * w
    words = F.linear(text.float(), ends["pre_adapter.text_embedder.weight"].float(),
                     ends["pre_adapter.text_embedder.bias"].float())
    if dtype is None and work.compact:
        dtype = torch.bfloat16
    if dtype is None:
        dtype = torch.float32
        if latent.is_cuda:
            held = torch.cuda.memory_reserved(latent.device) - torch.cuda.memory_allocated(latent.device)
            free = torch.cuda.mem_get_info(latent.device)[0] + held
            # the sum, one layer's keys and values, and 3.5 GB for a layer's weights and the work itself
            if (video + len(words)) * (WIDTH * 4 + KEY_HEADS * DIM * 4) + 3.5e9 > free:
                dtype = torch.bfloat16
    x = torch.empty(video + len(words), WIDTH, device=latent.device, dtype=dtype)
    x[video:] = words.to(dtype)
    flat = latent[0].reshape(c, -1).T
    into, bias = ends["pre_adapter.video_embedder.weight"].float(), ends["pre_adapter.video_embedder.bias"].float()
    for s in range(0, video, work.feature_rows):
        x[s:min(s + work.feature_rows, video)] = F.linear(flat[blocks.order[s:s + work.feature_rows]].float(), into, bias).to(dtype)
    cos, sin = positions(t, h, w, blocks, len(words), latent.device)
    for i in range(LAYERS):
        x = Layer(layer(i), i)(x, video, cos, sin, blocks, budget, work)
        if tick:
            tick(i)
    norm, last = ends["post_adapter.final_norm_video.weight"].float() + 1, ends["post_adapter.final_linear_video.weight"].float()
    out = torch.empty(video, c, device=x.device)
    for s in range(0, video, work.feature_rows):
        y = x[s:min(s + work.feature_rows, video)].float()
        out[s:s + len(y)] = F.linear(y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * norm, last)
    return out[blocks.back].T.reshape(1, c, t, h, w)


# --- the files, and the whole stage -----------------------------------------------------------


def _files(path: str):
    from pathlib import Path

    p = Path(path)
    index = p / "model.safetensors.index.json"
    if p.is_dir() and index.exists():   # only the shards, when a single file lies next to them
        import json
        found = [p / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
    else:
        found = sorted(p.glob("*.safetensors")) if p.is_dir() else [p]
    if not found:
        raise FileNotFoundError(f"No .safetensors file of the MAGI-2 refiner in {p}")
    return found


def load(path: str, adapter: str = "", device="cuda", work=Workset()):
    """Keep INT8 projections packed in host memory until their layer runs."""
    import json
    from . import refiner_quant as quant
    from safetensors import safe_open

    low = {}
    if adapter:
        if str(adapter).endswith(".safetensors"):
            from safetensors.torch import load_file
            low = load_file(str(adapter))
        else:
            low = torch.load(str(adapter), map_location="cpu", weights_only=True, mmap=True)
    layers, ends, used = [{} for _ in range(LAYERS)], {}, 0
    def host(t):
        return t.pin_memory() if str(device).startswith("cuda") else t.clone()

    for file in _files(path):
        with safe_open(str(file), "pt") as f:
            meta = f.metadata() or {}
            fmt = meta.get("magi2_refiner")
            if fmt and fmt != quant.FORMAT:
                raise ValueError(f"Unknown refiner format: {fmt}")
            widths = json.loads(meta["original_widths"]) if fmt else {}
            keys = set(f.keys())
            if fmt and (not widths or any(k not in keys or k + quant.SCALE not in keys for k in widths)):
                raise ValueError("Incomplete INT8 ConvRot refiner")
            for name in f.keys():
                if name.endswith(quant.SCALE):
                    if name.removesuffix(quant.SCALE) not in widths:
                        raise ValueError(f"Unexpected ConvRot scale: {name}")
                    continue
                x = f.get_tensor(name)
                a = low.get(name.removesuffix(".weight") + ".lora_A.student_low")
                factors = None
                if a is not None:
                    b = low[name.removesuffix(".weight") + ".lora_B.student_low"]
                    factors = (a, b)
                    used += 1
                if name in widths:
                    if not name.startswith("block.layers."):
                        raise ValueError(f"Unexpected quantized tensor: {name}")
                    x = quant.PackedWeight(host(x), host(f.get_tensor(name + quant.SCALE)), widths[name], factors)
                elif x.dtype == torch.int8:
                    raise ValueError(f"Missing ConvRot metadata for {name}")
                elif factors is not None and work.weight_rows:
                    x = x.clone()
                    quant.merge_slices(x, factors, device, work.weight_rows)
                elif factors is not None:
                    y = x.to(device).float()
                    y += (b.to(device).float() @ a.to(device).float()).reshape(y.shape)
                    x = y.to(x.dtype).cpu()
                    del y
                if name.startswith("block.layers."):
                    i, rest = name[len("block.layers."):].split(".", 1)
                    if rest in layers[int(i)]:
                        raise ValueError("Multiple refiner checkpoints in one folder. Select a single file.")
                    layers[int(i)][rest] = x if name in widths else host(x)
                else:
                    ends[name] = x.to(device)
    if low and used != len(low) // 2:
        raise ValueError(f"The LoRA does not fit this refiner: {used} of {len(low) // 2} parts were used")
    if not all(layers) or "post_adapter.final_linear_video.weight" not in ends:
        raise ValueError("These are not the weights of the MAGI-2 refiner")
    return layers, ends


def refine(samples: dict, text, weights, width: int, height: int, seed: int, device="cuda", tick=None,
           noise: int = 220, work=Workset()) -> dict:
    """One step: a finished 12.5 fps clip becomes a larger one at 25 fps. The sound is kept as it is."""
    layers, ends = weights
    out = []
    for n, clip in enumerate(samples.get("video_lats") or [samples["video_lat"]]):
        generator = torch.Generator(device).manual_seed(int(seed) + n)
        x = enlarge(clip.reshape(1, *clip.shape[-4:]).to(device), height // 16, width // 16, generator, noise)
        words = text[min(n, len(text) - 1)].to(device)
        def get(i):
            def move(v):
                if work.weight_rows and not isinstance(v, torch.Tensor):
                    return v.to(device, non_blocking=True, row_chunk=work.weight_rows)
                return v.to(device, non_blocking=True)
            return {k: move(v) for k, v in layers[i].items()}

        x = x - predict(x, words.reshape(-1, words.shape[-1]), ends, get, tick=tick, work=work)
        out.append(x.reshape(*clip.shape[:-4], *x.shape[1:]).float().cpu())
    return {**samples, "video_lat": out[0], "video_lats": out, "fps": float(samples["fps"]) * 2,
            "width": width, "height": height}
