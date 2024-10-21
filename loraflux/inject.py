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
    "opt": ["q_proj", "k_proj", "v_proj", "out_proj"],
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
            if isinstance(child, LoRALinear):
                continue  # idempotent: don't re-wrap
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


def mark_only_lora_as_trainable(model: nn.Module, train_bias: str = "none") -> None:
    """Freeze every parameter except the LoRA matrices.

    ``train_bias`` may be ``"none"``, ``"all"`` or ``"lora_only"``.
    """
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    if train_bias == "none":
        return
    for module in model.modules():
        if isinstance(module, LoRALinear) and module.bias is not None:
            module.bias.requires_grad = True
    if train_bias == "all":
        for name, param in model.named_parameters():
            if name.endswith(".bias"):
                param.requires_grad = True


def lora_state_dict(model: nn.Module) -> dict:
    """Return only the LoRA (and trainable bias) tensors."""
    return {
        k: v
        for k, v in model.state_dict().items()
        if "lora_" in k or (k.endswith(".bias") and _is_trainable(model, k))
    }


def _is_trainable(model: nn.Module, key: str) -> bool:
    for name, param in model.named_parameters():
        if name == key:
            return param.requires_grad
    return False
