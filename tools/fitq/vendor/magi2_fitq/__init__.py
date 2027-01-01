# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""ComfyUI-MAGI2-FITQ: FITQ 2.0 inference and quantization for Sand.ai MAGI-2 & MAGI-2-preview."""

from .config import (
    Magi2Config,
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2SamplingConfig,
    config_from_dict,
    detect_variant_from_keys,
    load_config_from_dir,
    magi2_flagship_config,
    magi2_preview_config,
    magi2_refiner_config,
)
from .fitq_interop import FitqInterop, FitqInteropError, get_fitq_interop
from .loader.lora import (
    Magi2LoRAStack,
    apply_lora_to_handle,
    load_magi2_lora_file,
    load_magi2_lora_state_dict,
)

__all__ = [
    "Magi2Config",
    "Magi2MHCConfig",
    "Magi2MoEConfig",
    "Magi2SamplingConfig",
    "config_from_dict",
    "detect_variant_from_keys",
    "load_config_from_dir",
    "magi2_preview_config",
    "magi2_refiner_config",
    "magi2_flagship_config",
    "FitqInterop",
    "FitqInteropError",
    "get_fitq_interop",
    "Magi2LoRAStack",
    "load_magi2_lora_state_dict",
    "load_magi2_lora_file",
    "apply_lora_to_handle",
]
