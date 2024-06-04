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
CONFIG_FILE = "adapter_config.json"


def save_adapter(
    model: nn.Module,
    output_dir: str,
    config: Optional[dict] = None,
) -> str:
    """Persist only the adapter tensors (and optional metadata)."""
    os.makedirs(output_dir, exist_ok=True)
    state = lora_state_dict(model)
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
        path = os.path.join(path, ADAPTER_FILE)
    state = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    # only the non-adapter keys are expected to be "missing" here
    leftover = [k for k in missing if "lora_" in k]
    if strict and (leftover or unexpected):
        raise RuntimeError(
            f"adapter load mismatch: missing={leftover} unexpected={unexpected}"
        )
    return model
