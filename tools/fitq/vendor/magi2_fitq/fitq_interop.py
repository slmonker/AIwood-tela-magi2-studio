# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Lazy, zero-edit runtime bridge to a co-installed `comfyui-fitq` custom node."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

_FITQ_BRIDGE_CACHE: "FitqInterop | None" = None

_REQUIRED_ATTRS = (
    ("spec", "CODE_SPECS_V2"),
    ("spec", "is_v2_code"),
    ("spec", "pack_sign_bits"),
    ("spec", "unpack_sign_bits"),
    ("spec", "decode_tiles"),
    ("hadamard", "rotate_in"),
    ("hadamard", "inv_rotate_out"),
    ("hadamard", "rotate_weight"),
    ("cuda_rt", "is_v2_inference_runtime_available"),
    ("cuda_rt", "dequant_s8_centered"),
    ("cuda_rt", "fwht_quant_i8"),
    ("ops", "fitq_linear"),
    ("ops", "fitq_dequantize"),
    ("ops", "centered_eff_scale"),
    ("encoder", "quantize_matrix"),
    ("encoder", "encode_tiles"),
    ("quantizer.ldlq", "reverse_cholesky"),
    ("quantizer.ldlq", "reverse_cholesky_batch"),
    ("quantizer.ldlq", "asymmetric_target_shift"),
)


class FitqInteropError(RuntimeError):
    """Raised when `comfyui-fitq` (FITQ 2.0 build) is missing or incompatible."""


def _candidate_fitq_roots() -> list[Path]:
    """Return candidate directories that contain a `fitq_comfy/` package."""
    roots: list[Path] = []
    env_dir = os.environ.get("COMFYUI_FITQ_DIR")
    if env_dir:
        roots.append(Path(env_dir).expanduser())

    # Repo root of ComfyUI-MAGI2-FITQ
    repo_root = Path(__file__).resolve().parent.parent
    # Sibling directories next to the repo checkout (e.g., workspace/comfyui-fitq)
    for name in ("comfyui-fitq", "ComfyUI-FITQ"):
        roots.append(repo_root.parent / name)
    # Also check logical (unresolved) parent when loaded via ComfyUI/custom_nodes symlink
    logical_root = Path(__file__).parent.parent
    for name in ("comfyui-fitq", "ComfyUI-FITQ"):
        roots.append(logical_root.parent / name)

    deduped: list[Path] = []
    seen: set[Path] = set()
    for candidate in roots:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved not in seen and (candidate / "fitq_comfy" / "__init__.py").is_file():
            seen.add(resolved)
            deduped.append(candidate)
    return deduped


def _ensure_fitq_on_sys_path() -> Path | None:
    try:
        mod = importlib.import_module("fitq_comfy")
        return Path(mod.__file__).resolve().parent.parent
    except ImportError:
        pass
    for root in _candidate_fitq_roots():
        root_str = str(root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        try:
            importlib.import_module("fitq_comfy")
            return root
        except ImportError:
            continue
    return None


class FitqInterop:
    """Validated handle to co-installed `fitq_comfy` modules (FITQ 2.0)."""

    def __init__(self, root: Path, pkg: ModuleType) -> None:
        self.root = root
        self.pkg = pkg
        self.spec = importlib.import_module("fitq_comfy.spec")
        self.hadamard = importlib.import_module("fitq_comfy.hadamard")
        self.cuda_rt = importlib.import_module("fitq_comfy.cuda_rt")
        self.ops = importlib.import_module("fitq_comfy.ops")
        self.encoder = importlib.import_module("fitq_comfy.encoder")
        self.ldlq = importlib.import_module("fitq_comfy.quantizer.ldlq")
        self.container_v2 = importlib.import_module("fitq_comfy.container_v2")
        self._layout: ModuleType | None = None
        self._bridge: ModuleType | None = None

        missing: list[str] = []
        for mod_suffix, attr in _REQUIRED_ATTRS:
            sub = importlib.import_module(f"fitq_comfy.{mod_suffix}")
            if not hasattr(sub, attr):
                missing.append(f"fitq_comfy.{mod_suffix}.{attr}")
        if missing:
            raise FitqInteropError(
                "Detected `comfyui-fitq` is missing required FITQ 2.0 APIs: "
                + ", ".join(missing)
                + ". Upgrade `comfyui-fitq` to commit >= 2baad99 (FITQ 2.0 support)."
            )

    @property
    def layout(self) -> ModuleType:
        if self._layout is None:
            self._layout = importlib.import_module("fitq_comfy.layout")
        return self._layout

    @property
    def comfy_bridge(self) -> ModuleType:
        if self._bridge is None:
            self._bridge = importlib.import_module("fitq_comfy.comfy_bridge")
        return self._bridge

    def ensure_comfy_bridge_installed(self) -> bool:
        """Idempotently install `comfyui-fitq`'s ComfyUI hooks when running inside ComfyUI."""
        try:
            self.comfy_bridge.install_comfy_fitq()
            return True
        except ImportError:
            return False

    def is_zero_centre_v2_code(self, code: str) -> bool:
        """Return True if `code` is a FITQ 2.0 code whose centered INT8 decode has rem_centre == 0."""
        sp = self.spec.CODE_SPECS_V2.get(code)
        if sp is None:
            return False
        _, rem_centre = self.ops._CENTERED_SPEC[sp.code_id]
        return rem_centre == 0.0

    def zero_centre_scale_mult(self, code: str) -> tuple[float, float]:
        """Return `(scale_mult, rem_centre)` for centered INT8 decoding of `code`."""
        sp = self.spec._spec(code)
        return self.ops._CENTERED_SPEC[sp.code_id]

    def summary(self) -> dict[str, Any]:
        return {
            "fitq_root": str(self.root),
            "v2_codes": sorted(self.spec.CODE_SPECS_V2.keys()),
            "zero_centre_v2_codes": [
                name for name in self.spec.CODE_SPECS_V2 if self.is_zero_centre_v2_code(name)
            ],
        }


def get_fitq_interop(*, force_reload: bool = False) -> FitqInterop:
    """Resolve and validate co-installed `comfyui-fitq` lazily without touching CUDA."""
    global _FITQ_BRIDGE_CACHE
    if _FITQ_BRIDGE_CACHE is not None and not force_reload:
        return _FITQ_BRIDGE_CACHE
    root = _ensure_fitq_on_sys_path()
    if root is None:
        raise FitqInteropError(
            "Could not locate co-installed `comfyui-fitq` (`fitq_comfy` package). "
            "Install `comfyui-fitq` next to `ComfyUI-MAGI2-FITQ` under `ComfyUI/custom_nodes/` "
            "or set COMFYUI_FITQ_DIR."
        )
    pkg = importlib.import_module("fitq_comfy")
    _FITQ_BRIDGE_CACHE = FitqInterop(root, pkg)
    return _FITQ_BRIDGE_CACHE
