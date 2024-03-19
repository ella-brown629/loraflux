"""Inject LoRA layers into an existing module tree."""
from __future__ import annotations

import re
from typing import Iterable, List, Optional

import torch.nn as nn

from .lora import LoRALinear

# Sensible defaults for a few common architectures. Users can always pass an
# explicit list instead.
TARGET_PRESETS = {
    "gpt2": ["c_attn", "c_proj"],
    "llama": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "bert": ["query", "key", "value"],
}


def _matches(name: str, targets: Iterable[str]) -> bool:
    leaf = name.split(".")[-1]
    for t in targets:
        if leaf == t or name.endswith("." + t):
            return True
        # allow regex patterns for power users
        if any(ch in t for ch in ".*+[](){}^$") and re.search(t, name):
            return True
    return False


def resolve_targets(target_modules) -> List[str]:
    if isinstance(target_modules, str):
        if target_modules in TARGET_PRESETS:
            return list(TARGET_PRESETS[target_modules])
        return [target_modules]
    return list(target_modules)


def inject_lora(
    model: nn.Module,
    target_modules,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
) -> nn.Module:
    """Replace matching ``nn.Linear`` modules with :class:`LoRALinear`.

    ``target_modules`` may be an explicit iterable of module suffixes / regex
    patterns, or the name of a preset in :data:`TARGET_PRESETS`.
    """
    targets = resolve_targets(target_modules)
    replaced: List[str] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and _matches(full, targets):
                setattr(
                    module,
                    child_name,
                    LoRALinear.from_linear(child, r=r, alpha=alpha, dropout=dropout),
                )
                replaced.append(full)
    if not replaced:
        raise ValueError(f"no modules matched target_modules={targets}")
    return model
