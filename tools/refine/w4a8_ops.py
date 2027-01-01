# MAGI-2-ComfyUI, backend/w4a8_ops.py. Only the eager ConvRot path is required.
import torch
from torch import Tensor
_H4 = ((1.0, 1.0, 1.0, -1.0), (1.0, 1.0, -1.0, 1.0), (1.0, -1.0, 1.0, 1.0), (-1.0, 1.0, 1.0, 1.0))
_HADAMARD_CACHE: dict[tuple[int, str], Tensor] = {}
def hadamard(size: int, device: torch.device) -> Tensor:
    key = (size, str(device))
    if key not in _HADAMARD_CACHE:
        base = torch.tensor(_H4, device=device, dtype=torch.float32)
        matrix = base
        while matrix.shape[0] < size:
            matrix = torch.kron(matrix, base)
        if matrix.shape[0] != size:
            raise ValueError(f"ConvRot group size must be a power of 4, got {size}.")
        _HADAMARD_CACHE[key] = (matrix / (size**0.5)).to(torch.bfloat16)
    return _HADAMARD_CACHE[key]


def rotate_groups(x: Tensor, size: int) -> Tensor:
    if not size:
        return x
    grouped = x.reshape(*x.shape[:-1], x.shape[-1] // size, size)
    h = hadamard(size, x.device)
    if h.dtype != x.dtype:
        h = h.to(x.dtype)
    return (grouped @ h).reshape(x.shape)
