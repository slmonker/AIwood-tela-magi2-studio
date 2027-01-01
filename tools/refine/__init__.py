"""Refiner memory planning. Keep this module independent of the CUDA runtime."""
from typing import NamedTuple

MIB = 1 << 20
GIB = 1 << 30


class Workset(NamedTuple):
    feature_rows: int = 65536
    feed_rows: int = 16384
    attention_keys: int = 1 << 18
    weight_rows: int = 0       # Zero keeps the original transfer and merge.
    tile: int = 64
    compact: bool = False


class LayerCost(NamedTuple):
    packed: bool
    elements: int  # Largest layer, including mixed video, text and audio projections.
    projection: int  # Largest single matrix, before packing.
    widest: int


def reserve_bytes(value):
    if value.isascii() and value.isdecimal() and len(value) <= 4:
        amount = int(value)
        if 768 <= amount <= 4096:
            return amount * MIB
    return 0


def refined_rows(latent_frames, height, width, text_rows):
    return (2 * latent_frames - 1) * (height // 16) * (width // 16) + text_rows


# Keep the same upper limits and last-resort compact pass as manual mode.
_LEVELS = (
    Workset(),
    Workset(32768, 8192, 1 << 17, 2048, 48),
    Workset(16384, 4096, 1 << 16, 1024, 40),
    Workset(4096, 1024, 1 << 15, 512, 24),
    Workset(1024, 512, 1 << 14, 256, 16, True),
)


def estimate_peak(rows, model, work):
    """Conservative working estimate, not a reservation by the CUDA allocator."""
    # Residual, BF16 keys/values, RoPE, latent and block indices. Both INT8
    # and BF16 keep one decoded BF16 layer on the GPU, not all 30 layers.
    residual = rows * 4096 * (2 if work.compact else 4)
    layer = model.elements * 2
    base = residual + rows * 1280 + layer + 512 * MIB
    kv = rows * 2 * 8 * 128 * 2
    # FFN and attention run sequentially. Budget for FP32 gate intermediates
    # and gathered keys, without summing mutually exclusive allocations.
    ffn = min(rows, work.feed_rows) * (8 * model.widest + 4096) * 4
    project = min(rows, work.feature_rows) * 4096 * 16
    attention = kv + max(project, work.attention_keys * 4096 + 256 * MIB)
    # Packed weights need extra space for codes, rotation and LoRA merging.
    # BF16 merges happen at load time, before the residual is allocated.
    transfer = 0
    if model.packed:
        transfer = (work.weight_rows * model.widest * 12 if work.weight_rows
                    else model.projection * 5 + 4096 * model.widest * 8)
        # A cached FP32 rotation stripe can be too small to reuse for the next
        # contiguous activation even after the temporary tensors are released.
        base += (work.weight_rows or 4096) * model.widest * 4
    return base + max(ffn, attention, transfer)


def auto_workset(available, rows, model, ceiling=None, retry=0):
    """Never grow after staging or a failed pass. Retry first with smaller chunks."""
    first = _LEVELS.index(ceiling) if ceiling is not None else 0
    if retry >= 2:
        return _LEVELS[-1]
    if retry:
        first = max(2, first + 1)
    for work in _LEVELS[first:-1]:
        if estimate_peak(rows, model, work) <= available:
            return work
    return _LEVELS[-1]


def auto_tile(available, frames, height, width):
    """Choose the VAE tile from its own live budget and largest temporal window."""
    # A 64x64 latent patch with nine input planes can need over 15 GiB.
    # The decoder retains a halo and tensors at several spatial scales.
    for edge in (64, 56, 48, 40, 32, 24):
        area = min(height, edge) * min(width, edge)
        if 512 * MIB + 18 * GIB * area * frames // (64 * 64 * 9) <= available:
            return edge
    return 16
