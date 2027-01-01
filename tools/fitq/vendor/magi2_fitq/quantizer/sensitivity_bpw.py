# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""FITQ 2.0 2-point Hessian sensitivity probing & exact DP target-BPW allocator for MAGI-2."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

from ..fitq_interop import FitqInterop, get_fitq_interop
from .head_ldlq import select_rot_in

# All zero-centre FITQ 2.0 codes from 1.0 bpw to 6.0 bpw (rem_centre == 0.0 -> full Triton grouped INT8 speed!)
ZERO_CENTRE_V2_BUDGET_CODES: tuple[str, ...] = (
    "fq1",
    "fq1p25",
    "fq1p5",
    "fq1p75",
    "fq2",
    "fq2p5",
    "fq3",
    "fq3p5",
    "fq4",
    "fq4p5",
    "fq6",
)

# Full FITQ 2.0 code ladder (1.0 bpw .. 6.0 bpw including fq5/fq5p5 for Core linears)
FULL_V2_BUDGET_CODES: tuple[str, ...] = (
    "fq1",
    "fq1p25",
    "fq1p5",
    "fq1p75",
    "fq2",
    "fq2p5",
    "fq3",
    "fq3p5",
    "fq4",
    "fq4p5",
    "fq5",
    "fq5p5",
    "fq6",
)


def _get_fitq_sensitivity(interop: Optional[FitqInterop] = None):
    _ = interop or get_fitq_interop()
    return importlib.import_module("fitq_comfy.quantizer.sensitivity")


def moe_bank_code_key(layer_idx: int, role: str) -> str:
    if role not in ("w13", "w2"):
        raise ValueError(f"Unsupported MoE bank role {role!r}; expected 'w13' or 'w2'")
    return f"block.layers.{int(layer_idx)}.mlp.moe_mlp.{role}"


@torch.no_grad()
def probe_core_linear_sensitivity(
    weight: torch.Tensor,
    hessian: Optional[torch.Tensor] = None,
    *,
    low_code: str = "fq1p75",
    high_code: str = "fq4p5",
    rot_in_max: int = 1024,
    beam: int = 16,
    device: Optional[torch.device | str] = None,
    interop: Optional[FitqInterop] = None,
) -> dict[str, Any]:
    """Run exact FITQ 2.0 2-point H-weighted sensitivity probe on one 2D core linear."""
    sens_mod = _get_fitq_sensitivity(interop)
    return sens_mod.score_layer_hessian_2pt(
        weight,
        hessian=hessian,
        low_code=low_code,
        high_code=high_code,
        rot_in_max=rot_in_max,
        rot_out=1,
        beam=beam,
        device=device,
    )


@torch.no_grad()
def probe_moe_bank_sensitivity(
    sample_weights: list[torch.Tensor],
    sample_hessians: Optional[list[Optional[torch.Tensor]]] = None,
    *,
    total_heads: int,
    total_experts: int,
    n_out: int,
    k_in: int,
    low_code: str = "fq1p75",
    high_code: str = "fq4",
    rot_in_max: int = 1024,
    beam: int = 16,
    device: Optional[torch.device | str] = None,
    interop: Optional[FitqInterop] = None,
) -> dict[str, Any]:
    """Probe representative experts of one MoE layer bank (`w13` or `w2`) and scale to exact bank size.

    Encodes `shape = [total_heads * total_experts * n_out, k_in]` so `comfyui-fitq`'s
    `solve_bit_budget` accounts for EXACT FITQ 2.0 stream bytes + per-row FP32 `s_row` bytes
    across all `H * E` experts in the layer bank.
    """
    if not sample_weights:
        raise ValueError("sample_weights must be non-empty")
    sens_mod = _get_fitq_sensitivity(interop)
    rot_in = select_rot_in(k_in, rot_in_max)
    err_low_vals: list[float] = []
    err_high_vals: list[float] = []
    for idx, w_e in enumerate(sample_weights):
        h_e = None if sample_hessians is None else sample_hessians[idx]
        rec = sens_mod.score_layer_hessian_2pt(
            w_e,
            hessian=h_e,
            low_code=low_code,
            high_code=high_code,
            rot_in_max=rot_in_max,
            rot_out=1,
            beam=beam,
            device=device,
        )
        err_low_vals.append(float(rec["err_low"]))
        err_high_vals.append(float(rec["err_high"]))

    err_low = sum(err_low_vals) / len(err_low_vals)
    err_high = sum(err_high_vals) / len(err_high_vals)
    total_rows = int(total_heads) * int(total_experts) * int(n_out)
    return {
        "numel": int(total_rows * int(k_in)),
        "shape": [int(total_rows), int(k_in)],
        "rot_in": int(rot_in),
        "rot_out": 1,
        "err_low": err_low,
        "err_high": err_high,
        "sensitivity": max(0.0, err_low - err_high),
        "low_code": low_code,
        "high_code": high_code,
        "probed_experts": len(sample_weights),
    }


def _classify_magi2_tensor_group(key: str) -> str:
    """Classify a MAGI-2 probed tensor key into (`moe_w13`, `moe_w2`, `attn`, `shared`, `core_other`)."""
    if ".moe_mlp.w13" in key:
        return "moe_w13"
    if ".moe_mlp.w2" in key:
        return "moe_w2"
    if ".attention." in key:
        return "attn"
    if ".mlp.shared_" in key:
        return "shared"
    return "core_other"


def _filter_codes_by_floor(
    codes: tuple[str, ...],
    min_code: Optional[str],
    code_bpw: Mapping[str, float],
) -> tuple[str, ...]:
    if not min_code:
        return codes
    if min_code not in code_bpw:
        raise ValueError(f"Unknown min_code={min_code!r}")
    floor_b = float(code_bpw[min_code])
    filtered = tuple(c for c in codes if float(code_bpw[c]) >= floor_b - 1e-9)
    if not filtered:
        raise ValueError(f"No allowed codes >= min_code={min_code!r} in {codes}")
    return filtered


def _validate_v2_codes(
    codes: Sequence[str],
    interop: FitqInterop,
    *,
    label: str,
) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in codes:
        c = str(raw).strip()
        if not c:
            continue
        if not interop.spec.is_v2_code(c):
            raise ValueError(f"{label} contains unsupported FITQ 2.0 code {c!r}")
        if c not in seen:
            seen.add(c)
            out.append(c)
    if not out:
        raise ValueError(f"{label} must contain at least one valid FITQ 2.0 code")
    return tuple(out)


def _validate_moe_zero_centre_codes(
    codes: Sequence[str],
    interop: FitqInterop,
    *,
    label: str,
) -> tuple[str, ...]:
    validated = _validate_v2_codes(codes, interop, label=label)
    bad = [c for c in validated if not interop.is_zero_centre_v2_code(c)]
    if bad:
        raise ValueError(
            f"{label} contains non-zero-centre FITQ 2.0 code(s) {bad!r}; "
            "routed MoE banks require strictly zero-centre codes (rem_centre == 0.0)."
        )
    return validated


def _exact_mckp_pareto_dp(
    item_options: list[list[tuple[int, float, int]]],
    slack: int,
) -> list[int]:
    """Solve exact multiple-choice knapsack over unquantized integer byte deltas via GCD + Pareto-frontier DP.

    Each `item_options[i]` is a non-empty list of `(delta_bytes, gain, orig_cand_idx)` starting at
    `(0, 0.0, base_idx)` with strictly increasing `delta_bytes <= slack` and strictly increasing `gain`.
    Returns `chosen_cand_idx[i]` achieving the exact global maximum total gain with
    `sum_i delta_bytes[i] <= slack` (ties broken toward smaller exact byte cost).
    """
    if slack < 0:
        raise ValueError(f"Exact DP requires non-negative slack, got {slack}")
    if not item_options:
        return []

    chosen = [opts[0][2] for opts in item_options]
    positive_dbs = [db for opts in item_options for db, _, _ in opts if db > 0]
    if not positive_dbs or slack == 0:
        return chosen

    if sum(opts[-1][0] for opts in item_options) <= slack:
        return [opts[-1][2] for opts in item_options]

    # Exact common-divisor compression: every reachable subset sum is an exact multiple of `g_items`,
    # so `sum(db_i) <= slack` iff `sum(db_i // g_items) <= (slack // g_items)` with ZERO rounding error.
    g_items = math.gcd(*positive_dbs)
    scaled_slack = slack // g_items

    active_items: list[tuple[int, list[tuple[int, float, int]]]] = []
    for idx, opts in enumerate(item_options):
        if len(opts) <= 1:
            continue
        active_items.append((idx, [(db // g_items, gain, k_idx) for db, gain, k_idx in opts]))

    if not active_items:
        return chosen

    # Exact DP is order-invariant; placing large-stride items (e.g. MoE banks) before fine-stride core linears
    # keeps the Pareto frontier dramatically smaller across the first passes with zero loss of exactness.
    active_items.sort(key=lambda pair: (pair[1][-1][0], len(pair[1])), reverse=True)
    active_indices = [pair[0] for pair in active_items]
    scaled_opts_list = [pair[1] for pair in active_items]

    f_cost = np.array([0], dtype=np.int64)
    f_gain = np.array([0.0], dtype=np.float64)
    backptr_prev: list[np.ndarray] = []
    backptr_k: list[np.ndarray] = []

    for opts in scaled_opts_list:
        c_parts: list[np.ndarray] = []
        g_parts: list[np.ndarray] = []
        p_parts: list[np.ndarray] = []
        k_parts: list[np.ndarray] = []
        n_f = int(len(f_cost))
        for db_s, gain_v, k_idx in opts:
            if db_s == 0:
                cut = n_f
            else:
                limit = scaled_slack - db_s
                if limit < 0:
                    continue
                cut = int(np.searchsorted(f_cost, limit, side="right"))
            if cut <= 0:
                continue
            c_parts.append(f_cost[:cut] + db_s)
            g_parts.append(f_gain[:cut] + gain_v)
            p_parts.append(np.arange(cut, dtype=np.int32))
            k_parts.append(np.full(cut, k_idx, dtype=np.int16))

        cand_cost = np.concatenate(c_parts)
        cand_gain = np.concatenate(g_parts)
        cand_prev = np.concatenate(p_parts)
        cand_k = np.concatenate(k_parts)

        # Sort ascending by exact cost, descending by gain; prune every dominated state (c1 <= c2, g1 >= g2).
        order = np.lexsort((-cand_gain, cand_cost))
        c_s = cand_cost[order]
        g_s = cand_gain[order]
        run_max = np.maximum.accumulate(g_s)
        keep = np.empty(len(g_s), dtype=bool)
        keep[0] = True
        if len(g_s) > 1:
            keep[1:] = g_s[1:] > run_max[:-1]

        kept_order = order[keep]
        f_cost = c_s[keep]
        f_gain = g_s[keep]
        backptr_prev.append(cand_prev[kept_order])
        backptr_k.append(cand_k[kept_order])

    cur_state = int(len(f_cost) - 1)
    for step in range(len(active_indices) - 1, -1, -1):
        item_i = active_indices[step]
        chosen[item_i] = int(backptr_k[step][cur_state])
        cur_state = int(backptr_prev[step][cur_state])
    return chosen


def solve_magi2_fitq2_code_map(
    layer_stats: Mapping[str, dict[str, Any]],
    *,
    target_bpw: Optional[float] = 2.25,
    max_total_bytes: Optional[int] = None,
    protected_bytes: int = 0,
    header_overhead_bytes: int = 16 << 20,
    allowed_codes: Optional[tuple[str, ...]] = None,
    moe_allowed_codes: Optional[tuple[str, ...]] = None,
    min_attn_code: Optional[str] = None,
    min_shared_code: Optional[str] = None,
    min_core_code: Optional[str] = None,
    min_moe_code: Optional[str] = None,
    strict_cap: bool = True,
    interop: Optional[FitqInterop] = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Solve exact FITQ 2.0 per-linear / per-MoE-bank code assignment hitting `target_bpw` OR `max_total_bytes`.

    Objective & guarantees:
    - Minimizes the unweighted sum of per-tensor relative Hessian-weighted RD errors `sum_i E_i(c_i)`
      (equivalently maximizes total distortion reduction `sum_i (E_i(base_i) - E_i(c_i))`) directly using
      supplied `st["errors"]` curves or 2-point fitted RD curves. Because each tensor contributes its
      relative error irrespective of parameter count, small core linears naturally achieve higher
      error-reduction-per-byte than massive MoE banks.
    - Enforces exact unquantized byte budgets via GCD-compressed Pareto-frontier DP (zero bin rounding,
      upgrades with nonpositive distortion reduction are pruned).
    - Enforces zero-centre FITQ 2.0 codes (`rem_centre == 0.0`) on ALL MoE routed banks in both
      constrained and unconstrained modes, rejecting invalid explicit `moe_allowed_codes`.
    - Raises `ValueError` unconditionally whenever `max_total_bytes` (or `target_bpw` with `strict_cap=True`)
      is infeasible or overheads are invalid, and asserts final total bytes `<= max_total_bytes` before returning.
    """
    interop = interop or get_fitq_interop()
    sens_mod = _get_fitq_sensitivity(interop)

    if int(protected_bytes) < 0:
        raise ValueError(f"protected_bytes must be non-negative, got {protected_bytes}")
    if int(header_overhead_bytes) < 0:
        raise ValueError(f"header_overhead_bytes must be non-negative, got {header_overhead_bytes}")
    fixed_overhead_bytes = int(protected_bytes) + int(header_overhead_bytes)
    if max_total_bytes is not None and int(max_total_bytes) <= 0:
        raise ValueError(f"max_total_bytes must be positive, got {max_total_bytes}")
    if max_total_bytes is None and target_bpw is not None and float(target_bpw) <= 0.0:
        raise ValueError(f"target_bpw must be positive, got {target_bpw}")

    raw_allowed = FULL_V2_BUDGET_CODES if allowed_codes is None else allowed_codes
    validated_core = _validate_v2_codes(raw_allowed, interop, label="allowed_codes")
    code_bpw: Mapping[str, float] = sens_mod._CODE_BPW
    code_specs = sens_mod.CODE_SPECS
    ordered_core = tuple(sorted(validated_core, key=lambda c: (code_bpw[c], code_specs[c].code_id)))

    stats_dict = {str(k): dict(v) for k, v in layer_stats.items()}
    has_moe_keys = any(_classify_magi2_tensor_group(k) in ("moe_w13", "moe_w2") for k in stats_dict)

    if moe_allowed_codes is not None:
        validated_moe = _validate_moe_zero_centre_codes(moe_allowed_codes, interop, label="moe_allowed_codes")
    else:
        zc_from_core = tuple(c for c in ordered_core if interop.is_zero_centre_v2_code(c))
        if has_moe_keys and not zc_from_core:
            raise ValueError(
                f"No zero-centre FITQ 2.0 codes available in allowed_codes={ordered_core!r} for MoE banks"
            )
        validated_moe = zc_from_core
    ordered_moe = tuple(sorted(validated_moe, key=lambda c: (code_bpw[c], code_specs[c].code_id)))

    if not stats_dict:
        raise ValueError("Cannot solve FITQ 2.0 BPW code_map from empty sensitivity statistics (0 quantized parameters)")

    names = sorted(stats_dict.keys())
    total_params = sum(int(stats_dict[n]["numel"]) for n in names)
    if total_params <= 0:
        raise ValueError("Total parameter count must be positive")

    if max_total_bytes is not None:
        quant_budget = int(max_total_bytes) - fixed_overhead_bytes
        if quant_budget <= 0:
            raise ValueError(
                f"max_total_bytes={max_total_bytes} leaves non-positive budget ({quant_budget}) "
                f"after protected_bytes={protected_bytes} + header_overhead_bytes={header_overhead_bytes}"
            )
        eff_target_bpw = float(quant_budget) * 8.0 / float(total_params)
    else:
        eff_target_bpw = 2.25 if target_bpw is None else float(target_bpw)
        quant_budget = int(math.floor(eff_target_bpw * float(total_params) / 8.0 + 1e-6))
        if quant_budget <= 0:
            raise ValueError(
                f"target_bpw={eff_target_bpw} yields non-positive byte budget ({quant_budget}) for total_params={total_params}"
            )

    # Build per-tensor valid code domains, exact storage byte costs, exact nominal stream byte costs,
    # and per-tensor relative RD error curves.
    per_codes: dict[str, tuple[str, ...]] = {}
    byte_costs: dict[str, dict[str, int]] = {}
    stream_costs: dict[str, dict[str, int]] = {}
    curves: dict[str, dict[str, float]] = {}

    def _effective_core_floor(group_floor: Optional[str]) -> Optional[str]:
        if group_floor is None:
            return min_core_code
        if min_core_code is None:
            return group_floor
        # Advertised `min_core_code` is the floor for ALL core linears; a more permissive
        # group floor must never undercut `min_core_code`.
        return group_floor if code_bpw[group_floor] >= code_bpw[min_core_code] else min_core_code

    eff_attn_floor = _effective_core_floor(min_attn_code)
    eff_shared_floor = _effective_core_floor(min_shared_code)

    for name in names:
        grp = _classify_magi2_tensor_group(name)
        if grp in ("moe_w13", "moe_w2"):
            cands = _filter_codes_by_floor(ordered_moe, min_moe_code, code_bpw)
        elif grp == "attn":
            cands = _filter_codes_by_floor(ordered_core, eff_attn_floor, code_bpw)
        elif grp == "shared":
            cands = _filter_codes_by_floor(ordered_core, eff_shared_floor, code_bpw)
        else:
            cands = _filter_codes_by_floor(ordered_core, min_core_code, code_bpw)

        st = stats_dict[name]
        shp = st.get("shape")
        numel = int(st["numel"])
        rot_in = int(st.get("rot_in", 1))
        rot_out = int(st.get("rot_out", 1))
        costs_n = {
            c: int(sens_mod.layer_storage_bytes(shp, c, numel=numel, rot_in=rot_in, rot_out=rot_out))
            for c in cands
        }
        # Exact nominal stream bit-cost in integer quarter-bits (every FITQ 2.0 code bpw is a multiple of 0.25)
        # so `target_bpw` mode stays exact even for tiny matrices where per-row FP32 `s_row` dominates total bytes.
        scosts_n = {c: int(numel * int(round(float(code_bpw[c]) * 4.0))) for c in cands}
        # Explicit unweighted per-tensor relative RD distortion `E_i(c)` (minimizing `sum_i E_i(c_i)`).
        if "errors" in st and all(c in st["errors"] for c in cands):
            raw_c = {c: float(st["errors"][c]) for c in cands}
        else:
            raw_c = sens_mod._rd_curve_from_2pt(
                float(st.get("err_low", st.get("sensitivity", 0.0))),
                float(st.get("err_high", 0.0)),
                st.get("low_code", "fq1p75"),
                st.get("high_code", "fq4p5"),
                cands,
            )
        curves_n = {c: float(raw_c[c]) for c in cands}
        for c, ev in curves_n.items():
            if not math.isfinite(ev):
                raise ValueError(f"Non-finite RD error {ev!r} for tensor {name!r}, code {c!r}")
        # Order candidates by increasing budget cost, then lower error, then nominal bpw.
        active_costs_n = costs_n if max_total_bytes is not None else scosts_n
        cands_sorted = tuple(
            sorted(cands, key=lambda c: (active_costs_n[c], curves_n[c], code_bpw[c], code_specs[c].code_id))
        )
        per_codes[name] = cands_sorted
        byte_costs[name] = costs_n
        stream_costs[name] = scosts_n
        curves[name] = curves_n

    # In hard `max_total_bytes` mode, optimize exact storage bytes (`layer_storage_bytes`);
    # in `target_bpw` mode (`max_total_bytes is None`), optimize exact nominal quarter-bits (`4 * numel * bpw`).
    opt_costs = byte_costs if max_total_bytes is not None else stream_costs
    opt_budget = (
        quant_budget
        if max_total_bytes is not None
        else int(math.floor(eff_target_bpw * 4.0 * float(total_params) + 1e-6))
    )
    min_total_opt = sum(opt_costs[n][per_codes[n][0]] for n in names)
    feasible = opt_budget >= min_total_opt

    if not feasible:
        if max_total_bytes is not None:
            raise ValueError(
                f"Infeasible hard byte cap: minimum floor allocation requires "
                f"{min_total_opt + fixed_overhead_bytes:,} bytes ({min_total_opt:,} quantized + {fixed_overhead_bytes:,} overhead), "
                f"exceeding max_total_bytes={int(max_total_bytes):,} by "
                f"{(min_total_opt + fixed_overhead_bytes) - int(max_total_bytes):,} bytes."
            )
        if strict_cap:
            min_bpw = float(min_total_opt) / (4.0 * float(total_params))
            raise ValueError(
                f"Infeasible target_bpw={eff_target_bpw:.4f} under strict_cap=True: "
                f"minimum floor allocation requires {min_bpw:.4f} bpw > target_bpw={eff_target_bpw:.4f}."
            )
        pos = {n: 0 for n in names}
    else:
        slack = opt_budget - min_total_opt
        # Per-tensor Pareto pruning: reject any upgrade with nonpositive distortion reduction (gain <= 0)
        # or dominated by a cheaper-or-equal code on the same tensor.
        item_options: list[list[tuple[int, float, int]]] = []
        for n in names:
            cands = per_codes[n]
            b0 = opt_costs[n][cands[0]]
            e0 = curves[n][cands[0]]
            opts_n: list[tuple[int, float, int]] = [(0, 0.0, 0)]
            best_gain = 0.0
            for k_idx in range(1, len(cands)):
                c = cands[k_idx]
                db = opt_costs[n][c] - b0
                if db > slack:
                    continue
                gain = e0 - curves[n][c]
                if gain <= best_gain:
                    # Strictly reject nonpositive or dominated upgrades (db > 0 with gain <= best_gain).
                    continue
                if db == opts_n[-1][0]:
                    opts_n[-1] = (db, gain, k_idx)
                else:
                    opts_n.append((db, gain, k_idx))
                best_gain = gain
            item_options.append(opts_n)

        chosen_indices = _exact_mckp_pareto_dp(item_options, slack)
        pos = {n: int(chosen_indices[i]) for i, n in enumerate(names)}

        # In target_bpw mode with strict_cap=False ONLY (never when max_total_bytes is set!),
        # allow a single positive-gain upgrade past `opt_budget` if it moves achieved BPW strictly closer.
        if not strict_cap and max_total_bytes is None:
            cur_used = sum(opt_costs[n][per_codes[n][pos[n]]] for n in names)
            cur_dist = abs((float(cur_used) / (4.0 * float(total_params))) - eff_target_bpw)
            best_over: Optional[tuple[float, float, str, int]] = None
            for n in names:
                idx = pos[n]
                c0 = per_codes[n][idx]
                for next_idx in range(idx + 1, len(per_codes[n])):
                    c1 = per_codes[n][next_idx]
                    db = opt_costs[n][c1] - opt_costs[n][c0]
                    gain = curves[n][c0] - curves[n][c1]
                    if db <= 0 or gain <= 0.0:
                        continue
                    cand_used = cur_used + db
                    if cand_used <= opt_budget:
                        continue
                    cand_dist = abs((float(cand_used) / (4.0 * float(total_params))) - eff_target_bpw)
                    if cand_dist + 1e-12 < cur_dist:
                        key_rank = (-gain / float(db), cand_dist)
                        if best_over is None or key_rank < (best_over[0], best_over[1]):
                            best_over = (key_rank[0], key_rank[1], n, next_idx)
            if best_over is not None:
                _, _, nm, n_idx = best_over
                pos[nm] = n_idx

    code_map = {n: per_codes[n][pos[n]] for n in names}

    # Unconditional final domain, zero-centre MoE, and exact byte-cap assertions before returning.
    for n, c in code_map.items():
        if c not in per_codes[n]:
            raise RuntimeError(f"Internal solver error: assigned code {c!r} not in allowed domain for {n!r}")
        grp = _classify_magi2_tensor_group(n)
        if grp in ("moe_w13", "moe_w2") and not interop.is_zero_centre_v2_code(c):
            raise RuntimeError(
                f"Internal solver error: MoE bank {n!r} assigned non-zero-centre code {c!r}"
            )

    quant_used = sum(byte_costs[n][code_map[n]] for n in names)
    stream_qbits_used = sum(stream_costs[n][code_map[n]] for n in names)
    est_total_bytes = quant_used + fixed_overhead_bytes
    if max_total_bytes is not None and est_total_bytes > int(max_total_bytes):
        raise ValueError(
            f"Final allocation {est_total_bytes:,} bytes exceeds hard max_total_bytes={int(max_total_bytes):,}"
        )
    if strict_cap and max_total_bytes is None and stream_qbits_used > opt_budget:
        raise ValueError(
            f"Final nominal allocation {float(stream_qbits_used) / (4.0 * float(total_params)):.4f} bpw "
            f"exceeds strict target_bpw={eff_target_bpw:.4f}"
        )

    def _group_stats(pred):
        g_names = [n for n in names if pred(n)]
        if not g_names:
            return {"count": 0, "avg_bpw": 0.0, "min_bpw": 0.0, "bytes": 0, "error_sum": 0.0, "histogram": {}}
        g_params = sum(int(stats_dict[n]["numel"]) for n in g_names)
        g_bytes = sum(byte_costs[n][code_map[n]] for n in g_names)
        g_bpws = [float(code_bpw[code_map[n]]) for n in g_names]
        hist: dict[str, int] = {}
        for n in g_names:
            c = code_map[n]
            hist[c] = hist.get(c, 0) + 1
        return {
            "count": len(g_names),
            "avg_bpw": round(float(g_bytes) * 8.0 / float(max(1, g_params)), 4),
            "min_bpw": round(min(g_bpws), 4),
            "bytes": int(g_bytes),
            "gb": round(float(g_bytes) / 1e9, 3),
            "gib": round(float(g_bytes) / float(1 << 30), 3),
            "error_sum": round(float(sum(curves[n][code_map[n]] for n in g_names)), 6),
            "histogram": dict(sorted(hist.items(), key=lambda kv: code_bpw[kv[0]])),
        }

    achieved_nominal_bpw = round(float(stream_qbits_used) / (4.0 * float(total_params)), 4)
    achieved_storage_bpw = round(float(quant_used) * 8.0 / float(total_params), 4)
    fq1_moe = [n for n in names if ".moe_mlp." in n and code_map[n] == "fq1"]
    summary = {
        "feasible": feasible,
        "target_bpw_effective": round(eff_target_bpw, 4),
        "achieved_bpw": achieved_nominal_bpw,
        "achieved_effective_bpw": achieved_storage_bpw,
        "achieved_quant_bpw": achieved_storage_bpw,
        "quant_budget_bytes": int(quant_budget),
        "total_quantized_bytes": int(quant_used),
        "protected_bytes": int(protected_bytes),
        "header_overhead_bytes": int(header_overhead_bytes),
        "estimated_total_bytes": int(est_total_bytes),
        "estimated_total_gb": round(float(est_total_bytes) / 1e9, 3),
        "estimated_total_gib": round(float(est_total_bytes) / float(1 << 30), 3),
        "total_hessian_error_sum": round(float(sum(curves[n][code_map[n]] for n in names)), 6),
        "core": _group_stats(lambda n: ".moe_mlp." not in n),
        "attn": _group_stats(lambda n: _classify_magi2_tensor_group(n) == "attn"),
        "shared": _group_stats(lambda n: _classify_magi2_tensor_group(n) == "shared"),
        "moe_all": _group_stats(lambda n: ".moe_mlp." in n),
        "moe_w13": _group_stats(lambda n: _classify_magi2_tensor_group(n) == "moe_w13"),
        "moe_w2": _group_stats(lambda n: _classify_magi2_tensor_group(n) == "moe_w2"),
        "fq1_moe_banks_count": len(fq1_moe),
        "fq1_moe_banks": fq1_moe,
        "constraints": {
            "max_total_bytes": max_total_bytes,
            "min_attn_code": min_attn_code,
            "min_shared_code": min_shared_code,
            "min_core_code": min_core_code,
            "min_moe_code": min_moe_code,
            "strict_cap": bool(strict_cap),
        },
    }
    return code_map, summary


def load_code_map_json(path: str | Path) -> dict[str, str]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(doc, dict) and "code_map" in doc and isinstance(doc["code_map"], dict):
        doc = doc["code_map"]
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object mapping layer keys to FITQ 2.0 codes in {path}")
    return {str(k): str(v) for k, v in doc.items()}
