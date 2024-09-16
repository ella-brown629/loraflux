"""Save / load / merge LoRA adapters."""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import torch
import torch.nn as nn

from .inject import lora_state_dict
from .lora import LoRALinear

ADAPTER_FILE = "adapter_weights.pt"
ADAPTER_FILE_ST = "adapter_weights.safetensors"
CONFIG_FILE = "adapter_config.json"


def _has_safetensors() -> bool:
    try:
        import safetensors  # noqa: F401
        return True
    except ImportError:
        return False


def save_adapter(
    model: nn.Module,
    output_dir: str,
    config: Optional[dict] = None,
) -> str:
    """Persist only the adapter tensors (and optional metadata)."""
    os.makedirs(output_dir, exist_ok=True)
    state = lora_state_dict(model)
    if _has_safetensors():
        from safetensors.torch import save_file

        save_file(
            {k: v.contiguous().cpu() for k, v in state.items()},
            os.path.join(output_dir, ADAPTER_FILE_ST),
        )
    else:
        torch.save(state, os.path.join(output_dir, ADAPTER_FILE))
    if config is not None:
        with open(os.path.join(output_dir, CONFIG_FILE), "w", encoding="utf-8") as fh:
            json.dump(config, fh, indent=2)
    return output_dir


def load_adapter(model: nn.Module, path: str, strict: bool = False) -> nn.Module:
    """Load adapter tensors into an already-injected model.

    ``path`` may be a directory (containing :data:`ADAPTER_FILE`) or a file.
    """
    if os.path.isdir(path):
        st = os.path.join(path, ADAPTER_FILE_ST)
        path = st if os.path.exists(st) else os.path.join(path, ADAPTER_FILE)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    # only the non-adapter keys are expected to be "missing" here
    leftover = [k for k in missing if "lora_" in k]
    if strict and (leftover or unexpected):
        raise RuntimeError(
            f"adapter load mismatch: missing={leftover} unexpected={unexpected}"
        )
    return model


def merge_adapter(model: nn.Module) -> nn.Module:
    """Fold every :class:`LoRALinear` update into its base weight in-place."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
    return model


def merge_and_save(model: nn.Module, output_dir: str) -> str:
    """Merge adapters and write the full state dict (a standalone checkpoint)."""
    merge_adapter(model)
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "pytorch_model.bin")
    torch.save(model.state_dict(), out)
    return out
