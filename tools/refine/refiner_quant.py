"""Weight-only INT8 ConvRot for the MAGI-2 Preview refiner."""

import torch
import torch.nn.functional as F

FORMAT = "magi2_refiner_int8_convrot_v1"
SCALE = ".convrot_scale"
ROT = 256
GROUP = 64
ROWS = 4096


def _rotate(x):
    # The existing normalized H4 Kronecker transform is symmetric and self-inverse.
    from .w4a8_ops import rotate_groups
    return rotate_groups(x, ROT)


@torch.no_grad()
def pack(w, device):
    """Pad each row independently so rotations never mix output channels."""
    if w.ndim != 2 or w.dtype != torch.bfloat16:
        raise ValueError("Expected a 2D BF16 projection")
    pad = -w.shape[1] % ROT
    pieces, scales = [], []
    for rows in w.split(ROWS):
        x = _rotate(F.pad(rows.to(device, torch.float32), (0, pad))).reshape(len(rows), -1, GROUP)
        s = (x.abs().amax(-1) / 127).clamp_min(2**-24).half()
        if not torch.isfinite(s).all():
            raise ValueError("Non-finite INT8 scale")
        q = (x / s.float().unsqueeze(-1)).round().clamp_(-127, 127)
        pieces.append(q.flatten(1).to(torch.int8).cpu())
        scales.append(s.cpu())
    return torch.cat(pieces), torch.cat(scales)


@torch.no_grad()
def merge_slices(result, factors, device, row_chunk):
    """Merge the one-step LoRA without materializing a full FP32 delta.

    The mixed layers have three independent pairs of factors, with each
    modality occupying a consecutive section of the stored 2-D matrix.
    """
    a, b = factors
    a = a.reshape(-1, *a.shape[-2:])
    b = b.reshape(-1, *b.shape[-2:])
    if (len(a) != len(b) or a.shape[1] != b.shape[2] or
            result.shape != (len(b) * b.shape[1], a.shape[2])):
        raise ValueError("Refiner LoRA dimensions do not match the projection")
    for group in range(len(b)):
        left = a[group].to(device).float()
        right = b[group].to(device).float()
        for first in range(0, len(right), row_chunk):
            delta = right[first:first + row_chunk] @ left
            offset = group * len(right) + first
            dst = result[offset:offset + len(delta)]
            if dst.device == delta.device:
                dst.add_(delta)
            else:
                dst.copy_((dst.to(device).float() + delta).to(dst.dtype))
            del delta


class PackedWeight:
    """Hold only quantized weights, scales and optional LoRA factors between layers."""

    def __init__(self, q, scale, width, factors=None):
        if (q.dtype != torch.int8 or q.ndim != 2 or q.shape[1] % ROT
                or not 0 < width <= q.shape[1] or q.shape[1] - width >= ROT
                or scale.dtype != torch.float16 or scale.shape != (len(q), q.shape[1] // GROUP)):
            raise ValueError("Malformed INT8 ConvRot refiner weight or scale")
        self.q, self.scale, self.width, self.factors = q, scale, width, factors

    @torch.no_grad()
    def to(self, device, non_blocking=False, row_chunk=0):
        result = torch.empty((len(self.q), self.width), device=device, dtype=torch.bfloat16)
        if row_chunk:
            for start in range(0, len(self.q), row_chunk):
                rows = self.q[start:start + row_chunk].to(device, non_blocking=non_blocking)
                scales = self.scale[start:start + row_chunk].to(device, non_blocking=non_blocking)
                x = rows.view(len(rows), -1, GROUP).float() * scales[:, :, None].float()
                result[start:start + len(rows)].copy_(_rotate(x.flatten(1))[:, :self.width])
                del rows, scales, x
            if self.factors is not None:
                merge_slices(result, self.factors, device, row_chunk)
            return result
        q = self.q.to(device, non_blocking=non_blocking)
        scale = self.scale.to(device, non_blocking=non_blocking)
        for start in range(0, len(q), ROWS):
            rows = q[start:start + ROWS]
            x = rows.view(len(rows), -1, GROUP).float() * scale[start:start + ROWS, :, None].float()
            result[start:start + ROWS].copy_(_rotate(x.flatten(1))[:, :self.width])
        if self.factors is not None:
            a, b = self.factors
            delta = b.to(device).float() @ a.to(device).float()
            result.add_(delta.reshape_as(result))
        return result
