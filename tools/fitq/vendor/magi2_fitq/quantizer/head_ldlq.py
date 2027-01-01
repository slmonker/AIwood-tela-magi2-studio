# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Head-batched rotated Cholesky, sparse-expert `H_head` shrinkage, and FITQ 2.0 head-bank quantization."""

from __future__ import annotations

import gc
import hashlib
import logging
import math
from typing import Callable, Optional, Sequence

import torch

from ..fitq_interop import FitqInterop, get_fitq_interop
from ..kernels.fitq2_moe_bank import Fitq2HeadWeights


def make_head_shared_sign_in(
    layer_idx: int,
    head_idx: int,
    role: str,
    width: int,
    rot_in: int,
    interop: FitqInterop,
) -> Optional[torch.Tensor]:
    """Deterministically generate one packed `int32` Hadamard sign vector shared by all `E` experts in a head."""
    if rot_in <= 1:
        return None
    digest = hashlib.sha256(f"magi2-fitq2:{layer_idx}:{head_idx}:{role}:{width}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (width,), generator=gen) * 2 - 1).numpy()
    packed = torch.from_numpy(interop.spec.pack_sign_bits(signs)).view(torch.int32).contiguous()
    return packed


def shrink_single_expert_hessian(
    h_e_sum: Optional[torch.Tensor],
    c_e_sum: Optional[torch.Tensor],
    n_e: float,
    h_head_norm: torch.Tensor,
    *,
    min_tokens: float = 64.0,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Shrink one expert's `(H_e, C_e)` toward pre-normalized `h_head_norm` (O(K^2) RAM, not O(E*K^2))."""
    if n_e <= 0.0 or h_e_sum is None:
        c_zero = None if c_e_sum is None else torch.zeros_like(h_head_norm)
        return h_head_norm.clone(), c_zero
    lam = float(n_e) / (float(n_e) + float(min_tokens))
    h_eff = lam * (h_e_sum.to(torch.float64) / float(n_e)) + (1.0 - lam) * h_head_norm
    c_eff = None if c_e_sum is None else lam * (c_e_sum.to(torch.float64) / float(n_e))
    return h_eff, c_eff


def shrink_sparse_expert_hessians(
    expert_hessians: torch.Tensor,
    expert_token_counts: torch.Tensor,
    head_hessian: torch.Tensor,
    *,
    head_token_count: float | None = None,
    min_tokens: float = 64.0,
) -> torch.Tensor:
    """Regularize low-count or dead experts toward the head-level Hessian `H_head`.

    Computes `H_eff[e] = lam[e] * (H_e / max(n_e, 1)) + (1 - lam[e]) * (H_head / max(N_head, 1))`
    with `lam[e] = n_e / (n_e + min_tokens)`, guaranteeing positive-definite conditioning even
    when some experts received 0 calibration tokens (prevents `encoder.py` zero-energy errors).
    """
    e_cnt, k, k2 = expert_hessians.shape
    if k != k2 or tuple(head_hessian.shape) != (k, k):
        raise ValueError(
            f"Incompatible Hessian shapes: experts={tuple(expert_hessians.shape)}, head={tuple(head_hessian.shape)}"
        )
    counts = expert_token_counts.to(device=expert_hessians.device, dtype=torch.float64)
    denom_head = float(counts.sum().item()) if head_token_count is None else float(head_token_count)
    h_head_norm = head_hessian.to(device=expert_hessians.device, dtype=torch.float64)
    if denom_head > 0.0:
        h_head_norm = h_head_norm / denom_head
    if float(h_head_norm.diagonal().sum().item()) <= 0.0:
        h_head_norm = torch.eye(k, device=expert_hessians.device, dtype=torch.float64)

    out = torch.empty((e_cnt, k, k), device=expert_hessians.device, dtype=torch.float64)
    for e in range(e_cnt):
        n_e = float(counts[e].item())
        h_eff, _ = shrink_single_expert_hessian(
            expert_hessians[e], None, n_e, h_head_norm, min_tokens=min_tokens
        )
        out[e] = h_eff
    return out


def rotated_reverse_cholesky_batch(
    hessians_3d: torch.Tensor,
    *,
    rot_in: int,
    sign_in: Optional[torch.Tensor],
    damp: float = 0.01,
    interop: Optional[FitqInterop] = None,
    device: Optional[torch.device | str] = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Optional small-batch utility: prepare/damp `H`, apply `U H U^T`, and run batched reverse Cholesky.

    Note: production 256-expert streaming in `quantize_head_projection_bank` intentionally delegates
    per-expert LDLQ directly to `fitq_comfy.encoder.quantize_matrix` so peak Hessian RAM stays O(K^2)
    instead of allocating `[E, K, K]` simultaneously.
    """
    interop = interop or get_fitq_interop()
    e_cnt = hessians_3d.shape[0]
    dev = torch.device(device) if device is not None else hessians_3d.device
    sb = None if sign_in is None else sign_in.to(device=dev).contiguous().view(torch.uint8)

    rotated_list: list[torch.Tensor] = []
    orig_deads: list[torch.Tensor] = []
    for e in range(e_cnt):
        h_prep, dead = interop.ldlq.prepare_hessian(hessians_3d[e], damp, device=dev)
        if rot_in > 1:
            h_prep = interop.hadamard.rotate_in(h_prep, sb, rot_in, dtype=torch.float64)
            h_prep = interop.hadamard.rotate_in(h_prep.T, sb, rot_in, dtype=torch.float64).T
        rotated_list.append(h_prep)
        orig_deads.append(dead)

    factors = interop.ldlq.reverse_cholesky_batch(
        rotated_list,
        damp=0.0,
        device=dev,
        rot_in=1,
    )
    return [(u, dead) for (u, _), dead in zip(factors, orig_deads)]


def select_rot_in(width: int, max_rot: int = 1024) -> int:
    """Select largest power-of-2 block Hadamard size dividing `width`, capped to `[1, 4096]`."""
    if max_rot < 1 or max_rot > 4096:
        raise ValueError(f"rot_in_max must be in [1, 4096], got {max_rot}")
    if width < 1:
        raise ValueError(f"width must be positive, got {width}")
    pow2 = width & -width
    cap = 1 << (int(max_rot).bit_length() - 1)
    return min(pow2, cap)


def resolve_encoder_device(
    compute_device: Optional[torch.device | str],
    *,
    allow_cpu_encoder: bool = False,
) -> Optional[torch.device]:
    """Validate `compute_device` before FITQ 2.0 encoding without ever turning explicit `'cpu'` into CUDA."""
    if compute_device is None:
        return None
    dev = torch.device(compute_device)
    if dev.type == "cpu" and not allow_cpu_encoder:
        raise ValueError(
            "FITQ 2.0 offline trellis encoding requires an NVIDIA CUDA GPU (SM80+); "
            "explicit `compute_device='cpu'` is only supported for `--dry-run` planning."
        )
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def resolve_encoder_devices(
    compute_devices: Optional[Sequence[torch.device | str] | str] = None,
    *,
    compute_device: Optional[torch.device | str] = None,
    allow_cpu_encoder: bool = False,
) -> list[torch.device]:
    """Resolve and validate 1+ unique encoder devices (supports `'all'` or comma-separated `'cuda:0,cuda:1,...'`)."""
    raw_items: list[torch.device | str] = []
    if compute_devices is not None:
        if isinstance(compute_devices, str):
            text = compute_devices.strip()
            if text.lower() == "all":
                n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
                if n_cuda <= 0:
                    raise ValueError("Requested encoder devices='all' but no CUDA GPUs are available")
                raw_items = [torch.device(f"cuda:{i}") for i in range(n_cuda)]
            elif text:
                raw_items = [part.strip() for part in text.split(",") if part.strip()]
        else:
            raw_items = list(compute_devices)
    elif compute_device is not None:
        if isinstance(compute_device, str) and ("," in compute_device or compute_device.strip().lower() == "all"):
            return resolve_encoder_devices(compute_device, allow_cpu_encoder=allow_cpu_encoder)
        raw_items = [compute_device]

    out: list[torch.device] = []
    seen: set[torch.device] = set()
    n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for item in raw_items:
        dev = resolve_encoder_device(item, allow_cpu_encoder=allow_cpu_encoder)
        if dev is None:
            continue
        if dev.type == "cuda":
            if n_cuda <= 0:
                raise ValueError(f"Requested CUDA encoder device {dev} but CUDA is not available")
            idx = 0 if dev.index is None else int(dev.index)
            if idx < 0 or idx >= n_cuda:
                raise ValueError(f"CUDA device index {idx} out of range (available GPUs: {n_cuda})")
            dev = torch.device("cuda", idx)
        if dev not in seen:
            seen.add(dev)
            out.append(dev)
    return out


def _batched_diag_block_inv(u_panel: torch.Tensor, b: int = 16) -> torch.Tensor:
    """Batched inverses of `b x b` upper-triangular diagonal blocks of `[B, P, P]` -> `[B, P//b, b, b]`."""
    bsz, p, p2 = u_panel.shape
    if p != p2 or (p % b) != 0:
        raise ValueError(f"Panel shape {tuple(u_panel.shape)} must be square and divisible by {b}")
    nb = p // b
    ub = u_panel.view(bsz, nb, b, nb, b).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()
    eye = torch.eye(b, device=u_panel.device, dtype=u_panel.dtype).expand_as(ub).contiguous()
    return torch.linalg.solve_triangular(ub, eye, upper=True)


@torch.no_grad()
def _single_rotated_reverse_cholesky_gpu(
    h_mat: torch.Tensor,
    *,
    damp: float,
    rot_in: int,
    sign_in_gpu: Optional[torch.Tensor],
    gpu: torch.device,
    interop: FitqInterop,
    force_fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lock-free single-expert reverse Cholesky on `gpu` (never acquires `_TF32_LOCK` when TF32 is already off)."""
    is_fast_fp64 = getattr(interop.ldlq, "_is_fast_fp64_gpu", lambda _d: False)(gpu)
    try_fp32 = (not force_fp64) and (not is_fast_fp64) and float(damp) >= 1e-3

    def _solve(solve_dtype: torch.dtype, verify: bool) -> tuple[torch.Tensor, torch.Tensor]:
        hc = h_mat.to(device=gpu, dtype=torch.float64 if solve_dtype == torch.float64 else torch.float32)
        if not bool(torch.isfinite(hc).all()):
            raise ValueError("Hessian contains non-finite values")
        hc = (hc + hc.transpose(-1, -2)).mul_(0.5)
        diag = hc.diagonal()
        dead = diag <= 0
        live = ~dead
        if bool(dead.all()):
            raise ValueError("Hessian has zero activation energy across all channels")
        if bool(dead.any()):
            hc.masked_fill_(dead.unsqueeze(0) | dead.unsqueeze(1), 0.0)
        mean_live = torch.where(live, diag, 0.0).sum() / live.sum().clamp_min(1)
        diag.add_(float(damp) * mean_live)
        if bool(dead.any()):
            diag.masked_fill_(dead, 1.0)

        need_tf32_lock = (
            solve_dtype == torch.float32
            and hasattr(interop.ldlq, "_no_tf32_ctx")
            and torch.backends.cuda.matmul.allow_tf32
        )
        ctx = interop.ldlq._no_tf32_ctx() if need_tf32_lock else None
        if ctx is not None:
            ctx.__enter__()
        try:
            if rot_in > 1:
                hc = interop.hadamard.rotate_in(hc, sign_in_gpu, rot_in, dtype=solve_dtype)
                hc = interop.hadamard.rotate_in(hc.t().contiguous(), sign_in_gpu, rot_in, dtype=solve_dtype).t().contiguous()
            h_flip = hc.flip((0, 1))
            del hc
            chol = torch.linalg.cholesky(h_flip)
            v_probe = None
            if verify and solve_dtype == torch.float32:
                diag_min = float(chol.diagonal().abs().min().item())
                if not math.isfinite(diag_min) or diag_min < 1e-6:
                    raise torch.linalg.LinAlgError("FP32 Cholesky diagonal near-singular")
                gen = torch.Generator(device=gpu).manual_seed(0)
                v_probe = torch.randn((chol.shape[0], 4), dtype=solve_dtype, device=gpu, generator=gen)
                lhs = chol @ (chol.t() @ v_probe)
                rhs = h_flip @ v_probe
                rel = float((lhs - rhs).norm().item()) / max(float(rhs.norm().item()), 1e-12)
                del lhs, rhs
                if not math.isfinite(rel) or rel > 1e-3:
                    raise torch.linalg.LinAlgError(f"FP32 Cholesky residual too high ({rel:.2e})")
            del h_flip
            eye = torch.eye(chol.shape[0], dtype=solve_dtype, device=gpu)
            inv = torch.linalg.solve_triangular(chol, eye, upper=False)
            del eye
            if verify and solve_dtype == torch.float32 and v_probe is not None:
                inv_res = float((chol @ (inv @ v_probe) - v_probe).norm().item()) / max(float(v_probe.norm().item()), 1e-12)
                del v_probe
                if not math.isfinite(inv_res) or inv_res > 1e-3:
                    raise torch.linalg.LinAlgError(f"FP32 inverse residual too high ({inv_res:.2e})")
            del chol
            u = inv.flip((0, 1))
            del inv
            if not bool(torch.isfinite(u).all()):
                raise torch.linalg.LinAlgError("reverse_cholesky produced non-finite values")
            return u.to(torch.float32), dead
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)

    if try_fp32:
        fp32_oom = False
        try:
            return _solve(torch.float32, verify=True)
        except torch.cuda.OutOfMemoryError:
            fp32_oom = True
        except torch.linalg.LinAlgError:
            pass
        if fp32_oom:
            gc.collect()
            if gpu.type == "cuda":
                torch.cuda.empty_cache()
            logging.warning(
                "GPU FP32 Cholesky OOM on %s (k=%d); retrying in FP64/CPU fallback",
                gpu,
                int(h_mat.shape[0]),
            )
    fp64_oom = False
    try:
        return _solve(torch.float64, verify=False)
    except torch.cuda.OutOfMemoryError:
        fp64_oom = True
    if fp64_oom:
        # Execute CPU FP64 fallback strictly OUTSIDE the OOM exception handler so failed GPU
        # temporaries are never retained by the active exception traceback before CUDA upload!
        gc.collect()
        if gpu.type == "cuda":
            torch.cuda.empty_cache()
        logging.warning(
            "GPU FP64 Cholesky OOM on %s (k=%d); falling back to CPU FP64 reverse_cholesky",
            gpu,
            int(h_mat.shape[0]),
        )
        sign_cpu = None if sign_in_gpu is None else sign_in_gpu.detach().cpu()
        u_e, dead_e = interop.ldlq.reverse_cholesky(
            h_mat.detach().cpu(), damp, device=torch.device("cpu"), rot_in=rot_in, sign_in=sign_cpu, cholesky_dtype="fp64"
        )
        return u_e.to(device=gpu, dtype=torch.float32), dead_e.to(device=gpu)
    raise AssertionError("Unreachable Cholesky fallback state")


@torch.no_grad()
def _batched_rotated_reverse_cholesky(
    h_list: list[torch.Tensor],
    *,
    damp: float,
    rot_in: int,
    sign_in_gpu: Optional[torch.Tensor],
    gpu: torch.device,
    interop: FitqInterop,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(U_batch [B, K, K], dead_batch [B, K])` on GPU without global `_TF32_LOCK` contention."""
    bsz_total = len(h_list)
    k = int(h_list[0].shape[0])
    is_fast_fp64 = getattr(interop.ldlq, "_is_fast_fp64_gpu", lambda _d: False)(gpu)
    use_fp32 = (not is_fast_fp64) and float(damp) >= 1e-3
    solve_dtype = torch.float32 if use_fp32 else torch.float64

    # Bound temporary Cholesky memory to ~1.5 GiB per sub-chunk so k=2048 NEVER triggers OOM fallback!
    bytes_per_mat = max(1, k * k * (40 if solve_dtype == torch.float32 else 80))
    chol_chunk = max(1, min(bsz_total, (1536 << 20) // bytes_per_mat))

    u_out = torch.empty((bsz_total, k, k), dtype=torch.float32, device=gpu)
    dead_out = torch.empty((bsz_total, k), dtype=torch.bool, device=gpu)
    fp64_retry_cnt = 0
    bad_info_cnt = 0
    bad_diag_cnt = 0
    bad_rel_cnt = 0
    bad_inv_cnt = 0
    oom_exc_cnt = 0
    last_exc_msg = ""

    need_tf32_lock = (
        solve_dtype == torch.float32
        and hasattr(interop.ldlq, "_no_tf32_ctx")
        and torch.backends.cuda.matmul.allow_tf32
    )

    def _run_cholesky_chunk(c0_loc: int, c1_loc: int, sub_loc: list[torch.Tensor]) -> None:
        nonlocal fp64_retry_cnt, bad_info_cnt, bad_diag_cnt, bad_rel_cnt, bad_inv_cnt
        bsz = c1_loc - c0_loc
        h_work = torch.empty((bsz, k, k), dtype=solve_dtype, device=gpu)
        for i, h_mat in enumerate(sub_loc):
            h_work[i].copy_(h_mat.to(device=gpu, dtype=solve_dtype, non_blocking=False))
        if not bool(torch.isfinite(h_work).all()):
            raise ValueError("Batch Hessian contains non-finite values")
        h_work = (h_work + h_work.transpose(-1, -2)).mul_(0.5)
        diag = h_work.diagonal(dim1=-2, dim2=-1)
        dead = diag <= 0
        live = ~dead
        if bool(dead.all(dim=1).any()):
            raise ValueError("Hessian has zero activation energy across all channels")
        if bool(dead.any()):
            h_work.masked_fill_(dead.unsqueeze(1) | dead.unsqueeze(2), 0.0)
        mean_live = torch.where(live, diag, 0.0).sum(dim=1) / live.sum(dim=1).clamp_min(1)
        diag.add_((float(damp) * mean_live).unsqueeze(1))
        if bool(dead.any()):
            diag.masked_fill_(dead, 1.0)

        ctx = interop.ldlq._no_tf32_ctx() if need_tf32_lock else None
        if ctx is not None:
            ctx.__enter__()
        try:
            if rot_in > 1:
                h_work = interop.hadamard.rotate_in(h_work.reshape(bsz * k, k), sign_in_gpu, rot_in, dtype=solve_dtype)
                h_work = h_work.reshape(bsz, k, k).transpose(-1, -2).contiguous()
                h_work = interop.hadamard.rotate_in(h_work.reshape(bsz * k, k), sign_in_gpu, rot_in, dtype=solve_dtype)
                h_work = h_work.reshape(bsz, k, k).transpose(-1, -2).contiguous()
            h_flip = h_work.flip(-2, -1)
            del h_work
            chol, info = torch.linalg.cholesky_ex(h_flip, check_errors=False)
            bad_info = info != 0
            bad_mask = bad_info
            v_probe = None
            if solve_dtype == torch.float32:
                diag_min = chol.diagonal(dim1=-2, dim2=-1).abs().amin(dim=1)
                bad_diag = (~torch.isfinite(diag_min)) | (diag_min < 1e-6)
                gen = torch.Generator(device=gpu).manual_seed(0)
                v_probe = torch.randn((bsz, k, 4), dtype=solve_dtype, device=gpu, generator=gen)
                lhs = torch.bmm(chol, torch.bmm(chol.transpose(-1, -2), v_probe))
                rhs = torch.bmm(h_flip, v_probe)
                rel = (lhs - rhs).flatten(1).norm(dim=1) / rhs.flatten(1).norm(dim=1).clamp_min(1e-12)
                del lhs, rhs
                bad_rel = (~torch.isfinite(rel)) | (rel > 1e-3)
                bad_info_cnt += int(bad_info.sum().item())
                bad_diag_cnt += int(bad_diag.sum().item())
                bad_rel_cnt += int(bad_rel.sum().item())
                bad_mask = bad_mask | bad_diag | bad_rel
            del h_flip

            # Solve good experts in one batched triangular solve; only retry truly failing experts in FP64!
            good_idx = torch.nonzero(~bad_mask, as_tuple=False).flatten()
            bad_idx = torch.nonzero(bad_mask, as_tuple=False).flatten()
            if good_idx.numel() > 0:
                chol_g = chol if bad_idx.numel() == 0 else chol.index_select(0, good_idx)
                eye = torch.eye(k, dtype=solve_dtype, device=gpu).expand_as(chol_g)
                inv_g = torch.linalg.solve_triangular(chol_g, eye, upper=False)
                del eye
                if solve_dtype == torch.float32 and v_probe is not None:
                    vp_g = v_probe if bad_idx.numel() == 0 else v_probe.index_select(0, good_idx)
                    inv_res = (
                        (torch.bmm(chol_g, torch.bmm(inv_g, vp_g)) - vp_g).flatten(1).norm(dim=1)
                        / vp_g.flatten(1).norm(dim=1).clamp_min(1e-12)
                    )
                    bad_inv = (~torch.isfinite(inv_res)) | (inv_res > 1e-3)
                    bad_inv_cnt += int(bad_inv.sum().item())
                else:
                    bad_inv = ~torch.isfinite(inv_g).flatten(1).all(dim=1)
                u_g = inv_g.flip(-2, -1).to(torch.float32)
                del inv_g
                if bad_idx.numel() == 0 and not bool(bad_inv.any()):
                    u_out[c0_loc:c1_loc].copy_(u_g)
                    dead_out[c0_loc:c1_loc].copy_(dead)
                else:
                    good_list = good_idx.tolist()
                    bad_inv_list = bad_inv.tolist()
                    retry_locals = list(bad_idx.tolist())
                    for pos, orig_i in enumerate(good_list):
                        if bad_inv_list[pos]:
                            retry_locals.append(orig_i)
                        else:
                            u_out[c0_loc + orig_i].copy_(u_g[pos])
                            dead_out[c0_loc + orig_i].copy_(dead[orig_i])
                    for orig_i in retry_locals:
                        fp64_retry_cnt += 1
                        u_e, d_e = _single_rotated_reverse_cholesky_gpu(
                            sub_loc[orig_i],
                            damp=damp,
                            rot_in=rot_in,
                            sign_in_gpu=sign_in_gpu,
                            gpu=gpu,
                            interop=interop,
                            force_fp64=True,
                        )
                        u_out[c0_loc + orig_i].copy_(u_e)
                        dead_out[c0_loc + orig_i].copy_(d_e)
                del chol_g, u_g
            else:
                for orig_i in range(bsz):
                    fp64_retry_cnt += 1
                    u_e, d_e = _single_rotated_reverse_cholesky_gpu(
                        sub_loc[orig_i],
                        damp=damp,
                        rot_in=rot_in,
                        sign_in_gpu=sign_in_gpu,
                        gpu=gpu,
                        interop=interop,
                        force_fp64=True,
                    )
                    u_out[c0_loc + orig_i].copy_(u_e)
                    dead_out[c0_loc + orig_i].copy_(d_e)
            del chol, v_probe, dead
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)

    for c0 in range(0, bsz_total, chol_chunk):
        c1 = min(c0 + chol_chunk, bsz_total)
        sub = h_list[c0:c1]
        bsz = c1 - c0
        chunk_failed = False
        try:
            _run_cholesky_chunk(c0, c1, sub)
        except (torch.cuda.OutOfMemoryError, torch.linalg.LinAlgError) as exc:
            oom_exc_cnt += bsz
            last_exc_msg = f"{type(exc).__name__}: {exc}"
            chunk_failed = True
        if chunk_failed:
            # Exited `_run_cholesky_chunk` + `except` scope so all failed GPU temporaries are released before fallback.
            gc.collect()
            if gpu.type == "cuda":
                torch.cuda.empty_cache()
            for orig_i, h_mat in enumerate(sub):
                u_e, d_e = _single_rotated_reverse_cholesky_gpu(
                    h_mat, damp=damp, rot_in=rot_in, sign_in_gpu=sign_in_gpu, gpu=gpu, interop=interop, force_fp64=False
                )
                u_out[c0 + orig_i].copy_(u_e)
                dead_out[c0 + orig_i].copy_(d_e)

    if fp64_retry_cnt > 0 or oom_exc_cnt > 0:
        logging.warning(
            "Batched Cholesky on %s (k=%d, bsz=%d): fp64_retries=%d (info=%d diag=%d rel=%d inv=%d), chunk_fallbacks=%d (%s)",
            gpu,
            k,
            bsz_total,
            fp64_retry_cnt,
            bad_info_cnt,
            bad_diag_cnt,
            bad_rel_cnt,
            bad_inv_cnt,
            oom_exc_cnt,
            last_exc_msg[:120],
        )
    return u_out, dead_out


@torch.no_grad()
def _quantize_head_bank_batched_cuda(
    weights_3d: torch.Tensor,
    *,
    code: str,
    rot_in: int,
    sign_u8: Optional[torch.Tensor],
    beam: int,
    starts: int,
    h_3d: Optional[torch.Tensor],
    c_3d: Optional[torch.Tensor],
    hc_provider: Optional[Callable[[int], tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]],
    gptaq_alpha: float,
    damp: float,
    gptaq_damp: float,
    gptaq_max_rel_shift: float,
    gpu: torch.device,
    interop: FitqInterop,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """High-throughput batched CUDA encoder for `[E, N, K]` expert banks (both `H=None` and Block LDLQ)."""
    spec, unit, beam_v, starts_v = interop.encoder._settings(code, None, beam, starts)
    e_cnt, n_out, k_in = weights_3d.shape
    streams = torch.empty((e_cnt, n_out // 16, (k_in // 16) * spec.W), dtype=torch.int32)
    s_row = torch.empty((e_cnt, n_out), dtype=torch.float32)

    has_hessian = hc_provider is not None or h_3d is not None
    if not has_hessian:
        # Bit-exact batched H=None path: reshape [B, N, K] -> [B*N, K] into quantize_matrix.
        bytes_per_exp = max(1, n_out * k_in * 4)
        batch_e = max(1, min(e_cnt, (128 << 20) // bytes_per_exp))
        sqnr_sum = 0.0
        for e0 in range(0, e_cnt, batch_e):
            e1 = min(e0 + batch_e, e_cnt)
            bsz = e1 - e0
            w_flat = weights_3d[e0:e1].reshape(bsz * n_out, k_in).contiguous()
            q = interop.encoder.quantize_matrix(
                w_flat,
                code,
                H=None,
                C=None,
                rot_in=rot_in,
                rot_out=1,
                sign_in=sign_u8,
                beam=beam_v,
                starts=starts_v,
                compute_device=gpu,
                output_device="cpu",
            )
            streams[e0:e1] = q.streams.reshape(bsz, n_out // 16, (k_in // 16) * spec.W)
            s_row[e0:e1] = q.s_row.float().reshape(bsz, n_out)
            if math.isfinite(q.sqnr_db):
                sqnr_sum += q.sqnr_db * bsz
            del w_flat, q
        return streams, s_row, float(unit), sqnr_sum / max(1, e_cnt)

    # Batched Block LDLQ across `batch_e` experts simultaneously (saturates all SMs on 128-170 SM GPUs!).
    torch.cuda.empty_cache()
    sign_in_gpu = None if sign_u8 is None else sign_u8.to(device=gpu, non_blocking=False)
    s_row_min = float(torch.finfo(torch.float32).tiny)
    s_row_max = float(torch.finfo(torch.float32).max)
    free_bytes, _ = torch.cuda.mem_get_info(gpu)
    budget_bytes = min(4 << 30, max(64 << 20, int(free_bytes * 0.40)))
    # Working matrix [B, N, K] fp32 + Hadamard temporaries (~24B/elem) + U [B, K, K] fp32 (~20B/elem) + panel scratch
    per_exp_bytes = max(1, (n_out * k_in * 24) + (k_in * k_in * 20) + (n_out * 128 * 4))
    max_batch_cap = 16 if k_in >= 2048 else 128
    batch_e = max(1, min(e_cnt, max_batch_cap, budget_bytes // per_exp_bytes))

    sqnr_sum = 0.0
    panel_size = 128
    max_tiles_launch = 32768

    def _encode_ldlq_batch_attempt(e0_loc: int, e1_loc: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Isolated scope for one batched LDLQ slice so OOM releases ALL provider/GPU temporaries before retry."""
        bsz = e1_loc - e0_loc
        h_list: list[Optional[torch.Tensor]] = []
        c_list: list[Optional[torch.Tensor]] = []
        for e in range(e0_loc, e1_loc):
            if hc_provider is not None:
                h_e, c_e = hc_provider(e)
            else:
                h_e = None if h_3d is None else h_3d[e]
                c_e = None if c_3d is None else c_3d[e]
            h_list.append(h_e)
            c_list.append(c_e)

        # If any expert in this slice has H=None (mixed provider), fall back cleanly to per-expert loop.
        if any(h_e is None for h_e in h_list):
            st_out = torch.empty((bsz, n_out // 16, (k_in // 16) * spec.W), dtype=torch.int32)
            sr_out = torch.empty((bsz, n_out), dtype=torch.float32)
            sq_part = 0.0
            for idx_local, e in enumerate(range(e0_loc, e1_loc)):
                q = interop.encoder.quantize_matrix(
                    weights_3d[e],
                    code,
                    H=h_list[idx_local],
                    C=c_list[idx_local],
                    rot_in=rot_in,
                    rot_out=1,
                    sign_in=sign_u8,
                    beam=beam_v,
                    starts=starts_v,
                    damp=damp,
                    gptaq_alpha=gptaq_alpha,
                    gptaq_damp=gptaq_damp,
                    gptaq_max_rel_shift=gptaq_max_rel_shift,
                    compute_device=gpu,
                    output_device="cpu",
                )
                st_out[idx_local] = q.streams
                sr_out[idx_local] = q.s_row.float()
                if math.isfinite(q.sqnr_db):
                    sq_part += q.sqnr_db
            return st_out, sr_out, sq_part

        # Optional GPTAQ asymmetric shift when alpha > 0 and C is provided (skipped for pure LDLQ alpha == 0).
        w_src_batch = torch.empty((bsz, n_out, k_in), dtype=torch.float32, device=gpu)
        for i in range(bsz):
            c_i = c_list[i]
            if c_i is not None and gptaq_alpha > 0.0:
                w_shifted = interop.ldlq.asymmetric_target_shift(
                    weights_3d[e0_loc + i],
                    h_list[i],
                    c_i,
                    damp=damp if gptaq_damp is None else gptaq_damp,
                    alpha=gptaq_alpha,
                    max_rel_shift=gptaq_max_rel_shift,
                    device=gpu,
                )
                w_src_batch[i].copy_(w_shifted.to(device=gpu, dtype=torch.float32))
                del w_shifted
            else:
                w_src_batch[i].copy_(weights_3d[e0_loc + i].to(device=gpu, dtype=torch.float32))

        u_batch, dead_batch = _batched_rotated_reverse_cholesky(
            [h_e for h_e in h_list if h_e is not None],
            damp=damp,
            rot_in=rot_in,
            sign_in_gpu=sign_in_gpu,
            gpu=gpu,
            interop=interop,
        )
        del h_list, c_list

        # Mask dead channels & apply head-shared input Hadamard rotation in one batched call.
        if bool(dead_batch.any()):
            work_in = w_src_batch.masked_fill(dead_batch[:, None, :], 0.0)
        else:
            work_in = w_src_batch
        work = interop.hadamard.rotate_weight(
            work_in.reshape(bsz * n_out, k_in), sign_in_gpu, rot_in, None, 1
        ).reshape(bsz, n_out, k_in)
        if not bool(torch.isfinite(work).all()):
            raise ValueError("W must produce finite rotated weights")
        # Save unmasked rotated reference energy for SQNR reporting (matches encoder.py).
        if bool(dead_batch.any()):
            ref_rot = interop.hadamard.rotate_weight(
                w_src_batch.reshape(bsz * n_out, k_in), sign_in_gpu, rot_in, None, 1
            ).reshape(bsz, n_out, k_in)
        else:
            ref_rot = work.clone()
        del w_src_batch, work_in, dead_batch

        rms = torch.linalg.vector_norm(work, dim=2) / math.sqrt(k_in)
        s_row_gpu = rms.clamp(s_row_min, s_row_max)  # [B, N] fp32
        s_row_col = s_row_gpu.unsqueeze(2)           # [B, N, 1]
        packed_gpu = torch.empty((bsz, n_out // 16, k_in // 16, spec.W), device=gpu, dtype=torch.int32)
        sig_e = ref_rot.double().square().sum(dim=(1, 2))
        err_e = torch.zeros((bsz,), device=gpu, dtype=torch.float64)

        for first in range(0, k_in, panel_size):
            end = min(first + panel_size, k_in)
            p_len = end - first
            coeffs = u_batch[:, first:end, first:end].contiguous()
            diag_inv = _batched_diag_block_inv(coeffs, 16)
            errors = torch.empty((bsz, n_out, p_len), device=gpu, dtype=torch.float32)

            for b_idx, col in enumerate(range(first, end, 16)):
                j = col - first
                block = work[:, :, col : col + 16]
                norm_tiles = (block / s_row_col).reshape(bsz * (n_out // 16), 256).contiguous()
                n_tiles = norm_tiles.shape[0]
                if n_tiles <= max_tiles_launch:
                    st_b, q_b = interop.encoder.encode_tiles(spec, norm_tiles, unit, beam_v, starts=starts_v)
                else:
                    st_b = torch.empty((n_tiles, spec.W), device=gpu, dtype=torch.int32)
                    q_b = torch.empty((n_tiles, 256), device=gpu, dtype=torch.uint8)
                    for t0 in range(0, n_tiles, max_tiles_launch):
                        t1 = min(t0 + max_tiles_launch, n_tiles)
                        st_b[t0:t1], q_b[t0:t1] = interop.encoder.encode_tiles(
                            spec, norm_tiles[t0:t1], unit, beam_v, starts=starts_v
                        )
                packed_gpu[:, :, col // 16, :] = st_b.reshape(bsz, n_out // 16, spec.W)
                q_block = (q_b.reshape(bsz, n_out, 16).float() - spec.centre) * unit * s_row_col
                err_e.add_((ref_rot[:, :, col : col + 16] - q_block).double().square().sum(dim=(1, 2)))
                residual = block - q_block
                error = torch.bmm(residual, diag_inv[:, b_idx])
                errors[:, :, j : j + 16] = error
                if col + 16 < end:
                    work[:, :, col + 16 : end].baddbmm_(error, coeffs[:, j : j + 16, j + 16 :], alpha=-1.0)
                del norm_tiles, st_b, q_b, q_block, residual, error

            if end < k_in:
                work[:, :, end:].baddbmm_(errors, u_batch[:, first:end, end:], alpha=-1.0)
            del coeffs, diag_inv, errors

        st_cpu = packed_gpu.flatten(2).to("cpu")
        sr_cpu = s_row_gpu.to("cpu")
        sq_part = 0.0
        sig_cpu = sig_e.cpu().tolist()
        err_cpu = err_e.cpu().tolist()
        for sv, ev in zip(sig_cpu, err_cpu):
            if sv > 0.0 and ev > 0.0:
                sq_part += -10.0 * math.log10(ev / sv)
        return st_cpu, sr_cpu, sq_part

    e0 = 0
    while e0 < e_cnt:
        e1 = min(e0 + batch_e, e_cnt)
        oom_hit = False
        try:
            st_slice, sr_slice, sqnr_part = _encode_ldlq_batch_attempt(e0, e1)
        except torch.cuda.OutOfMemoryError:
            if batch_e <= 1:
                raise
            oom_hit = True
        if oom_hit:
            # Exited both `_encode_ldlq_batch_attempt` and the `except` scope so all failed tensors
            # and exception tracebacks are released before reclaiming CUDA cache and halving `batch_e`.
            gc.collect()
            if gpu.type == "cuda":
                torch.cuda.empty_cache()
            next_batch = max(1, batch_e // 2)
            logging.warning(
                "Batched LDLQ OOM on %s at batch_e=%d (e0=%d); freed temporaries and retrying with batch_e=%d",
                gpu,
                batch_e,
                e0,
                next_batch,
            )
            batch_e = next_batch
            continue
        streams[e0:e1] = st_slice
        s_row[e0:e1] = sr_slice
        sqnr_sum += sqnr_part
        e0 = e1

    return streams, s_row, float(unit), sqnr_sum / max(1, e_cnt)


@torch.no_grad()
def quantize_head_projection_bank(
    weights_3d: torch.Tensor,
    *,
    layer_idx: int,
    head_idx: int,
    role: str,
    code: str,
    rot_in_max: int = 1024,
    beam: int = 32,
    starts: int = 1,
    h_3d: Optional[torch.Tensor] = None,
    c_3d: Optional[torch.Tensor] = None,
    hc_provider: Optional[Callable[[int], tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]] = None,
    gptaq_alpha: float = 1.0,
    damp: float = 0.01,
    gptaq_damp: float = 0.05,
    gptaq_max_rel_shift: float = 0.35,
    compute_device: Optional[torch.device | str] = None,
    allow_cpu_encoder: bool = False,
    use_batched_cuda: bool = True,
    interop: Optional[FitqInterop] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float, int, float]:
    """Quantize one 3D expert bank (`w13` or `w2`, shape `[E, N, K]`) with head-shared `sign_in`.

    Supports either precomputed 3D `(h_3d, c_3d)` or a streaming per-expert callback
    `hc_provider(e) -> (H_e, C_e)` so peak Hessian RAM is O(K^2) (~64 MiB) instead of O(E*K^2) (32 GiB).
    When running on SM80+ CUDA with `e_cnt > 1` and `use_batched_cuda=True`, uses GPU-batched
    multi-expert encoding (both `H=None` and exact panel Block LDLQ) to saturate wide GPUs.
    """
    interop = interop or get_fitq_interop()
    if not interop.spec.is_v2_code(code):
        raise ValueError(f"MHL-MoE bank requires a FITQ 2.0 code for {role}, got {code!r}")
    enc_dev = resolve_encoder_device(compute_device, allow_cpu_encoder=allow_cpu_encoder)

    e_cnt, n_out, k_in = weights_3d.shape
    rot_in = select_rot_in(k_in, rot_in_max)
    sign_in = make_head_shared_sign_in(layer_idx, head_idx, role, k_in, rot_in, interop)
    sign_u8 = None if sign_in is None else sign_in.view(torch.uint8)

    spec = interop.spec._spec(code)

    # Fast batched GPU path when running real CUDA FITQ 2.0 encoder on multiple experts.
    gpu_target: Optional[torch.device] = None
    if use_batched_cuda and not allow_cpu_encoder and e_cnt > 1:
        if enc_dev is not None and enc_dev.type == "cuda":
            gpu_target = enc_dev
        elif enc_dev is None and torch.cuda.is_available():
            gpu_target = torch.device("cuda", torch.cuda.current_device())
        if (
            gpu_target is not None
            and hasattr(interop, "cuda_rt")
            and hasattr(interop.cuda_rt, "is_v2_encoder_runtime_available")
            and interop.cuda_rt.is_v2_encoder_runtime_available(gpu_target)
            and hasattr(interop.encoder, "_settings")
            and hasattr(interop.encoder, "encode_tiles")
            and hasattr(interop, "hadamard")
            and hasattr(interop, "ldlq")
        ):
            streams, s_row, unit_final, mean_sqnr = _quantize_head_bank_batched_cuda(
                weights_3d,
                code=code,
                rot_in=rot_in,
                sign_u8=sign_u8,
                beam=beam,
                starts=starts,
                h_3d=h_3d,
                c_3d=c_3d,
                hc_provider=hc_provider,
                gptaq_alpha=gptaq_alpha,
                damp=damp,
                gptaq_damp=gptaq_damp,
                gptaq_max_rel_shift=gptaq_max_rel_shift,
                gpu=gpu_target,
                interop=interop,
            )
            return streams, s_row, sign_in, unit_final, rot_in, mean_sqnr

    streams = torch.empty((e_cnt, n_out // 16, (k_in // 16) * spec.W), dtype=torch.int32)
    s_row = torch.empty((e_cnt, n_out), dtype=torch.float32)

    unit_recorded: Optional[float] = None
    sqnr_sum = 0.0

    for e in range(e_cnt):
        if hc_provider is not None:
            h_e, c_e = hc_provider(e)
        else:
            h_e = None if h_3d is None else h_3d[e]
            c_e = None if c_3d is None else c_3d[e]

        q = interop.encoder.quantize_matrix(
            weights_3d[e],
            code,
            H=h_e,
            C=c_e,
            rot_in=rot_in,
            rot_out=1,
            sign_in=sign_u8,
            beam=beam,
            starts=starts,
            damp=damp,
            gptaq_alpha=gptaq_alpha,
            gptaq_damp=gptaq_damp,
            gptaq_max_rel_shift=gptaq_max_rel_shift,
            compute_device=enc_dev,
            output_device="cpu",
        )
        del h_e, c_e
        if unit_recorded is None:
            unit_recorded = float(q.unit)
        elif not math.isclose(unit_recorded, float(q.unit), rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError(f"Inconsistent {role}.unit across head {head_idx}: {unit_recorded} vs {q.unit}")
        streams[e] = q.streams
        s_row[e] = q.s_row.float()
        if math.isfinite(q.sqnr_db):
            sqnr_sum += q.sqnr_db

    unit_final = float(spec.default_unit if unit_recorded is None else unit_recorded)
    return streams, s_row, sign_in, unit_final, rot_in, sqnr_sum / max(1, e_cnt)


@torch.no_grad()
def quantize_head_expert_bank(
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    layer_idx: int,
    head_idx: int,
    code_w13: str,
    code_w2: str,
    rot_in_max: int = 1024,
    beam: int = 32,
    starts: int = 1,
    h_w13: Optional[torch.Tensor] = None,
    c_w13: Optional[torch.Tensor] = None,
    h_w2: Optional[torch.Tensor] = None,
    c_w2: Optional[torch.Tensor] = None,
    hc_w13_provider: Optional[Callable[[int], tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]] = None,
    hc_w2_provider: Optional[Callable[[int], tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]] = None,
    gptaq_alpha: float = 1.0,
    damp: float = 0.01,
    gptaq_damp: float = 0.05,
    gptaq_max_rel_shift: float = 0.35,
    compute_device: Optional[torch.device | str] = None,
    allow_cpu_encoder: bool = False,
    interop: Optional[FitqInterop] = None,
) -> tuple[Fitq2HeadWeights, dict[str, float]]:
    """Quantize all `E` experts of one routing head into a `Fitq2HeadWeights` bank with head-shared `sign_in`."""
    interop = interop or get_fitq_interop()
    e_cnt, n13, d_head = w_gate_up.shape
    e_cnt2, d_head2, d_expert = w_down.shape
    if e_cnt != e_cnt2 or d_head != d_head2 or n13 != 2 * d_expert:
        raise ValueError(f"Mismatched expert shapes: w13={tuple(w_gate_up.shape)}, w2={tuple(w_down.shape)}")

    s13, sr13, sin13, u13, rot13, sq13 = quantize_head_projection_bank(
        w_gate_up,
        layer_idx=layer_idx,
        head_idx=head_idx,
        role="w13",
        code=code_w13,
        rot_in_max=rot_in_max,
        beam=beam,
        starts=starts,
        h_3d=h_w13,
        c_3d=c_w13,
        hc_provider=hc_w13_provider,
        gptaq_alpha=gptaq_alpha,
        damp=damp,
        gptaq_damp=gptaq_damp,
        gptaq_max_rel_shift=gptaq_max_rel_shift,
        compute_device=compute_device,
        allow_cpu_encoder=allow_cpu_encoder,
        interop=interop,
    )
    s2, sr2, sin2, u2, rot2, sq2 = quantize_head_projection_bank(
        w_down,
        layer_idx=layer_idx,
        head_idx=head_idx,
        role="w2",
        code=code_w2,
        rot_in_max=rot_in_max,
        beam=beam,
        starts=starts,
        h_3d=h_w2,
        c_3d=c_w2,
        hc_provider=hc_w2_provider,
        gptaq_alpha=gptaq_alpha,
        damp=damp,
        gptaq_damp=gptaq_damp,
        gptaq_max_rel_shift=gptaq_max_rel_shift,
        compute_device=compute_device,
        allow_cpu_encoder=allow_cpu_encoder,
        interop=interop,
    )
    hw = Fitq2HeadWeights(
        code_w13=code_w13,
        unit_w13=u13,
        rot_in_w13=rot13,
        w13_streams=s13,
        w13_s_row=sr13,
        w13_sign_in=sin13,
        code_w2=code_w2,
        unit_w2=u2,
        rot_in_w2=rot2,
        w2_streams=s2,
        w2_s_row=sr2,
        w2_sign_in=sin2,
    )
    return hw, {"mean_sqnr_w13_db": sq13, "mean_sqnr_w2_db": sq2}
