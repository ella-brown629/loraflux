"""Inject LoRA layers into an existing module tree."""
from __future__ import annotations

from typing import Iterable, List

import torch.nn as nn

from .lora import LoRALinear


def _matches(name: str, targets: Iterable[str]) -> bool:
    return any(name.split(".")[-1] == t or name.endswith("." + t) for t in targets)


def inject_lora(model: nn.Module, target_modules: Iterable[str], r: int = 8) -> nn.Module:
    """Replace matching ``nn.Linear`` modules with :class:`LoRALinear`."""
    targets = list(target_modules)
    replaced: List[str] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and _matches(full, targets):
                setattr(module, child_name, LoRALinear.from_linear(child, r=r))
                replaced.append(full)
    if not replaced:
        raise ValueError(f"no modules matched target_modules={targets}")
    return model
