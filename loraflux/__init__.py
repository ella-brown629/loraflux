"""loraflux: lightweight LoRA / adapter finetuning utilities."""

from .config import LoRAConfig, TrainConfig, load_config
from .inject import (
    inject_lora,
    lora_state_dict,
    mark_only_lora_as_trainable,
)
from .lora import LoRALinear
from .checkpoint import load_adapter, merge_adapter, merge_and_save, save_adapter
from .trainer import Trainer

__version__ = "0.3.0"

__all__ = [
    "LoRALinear",
    "LoRAConfig",
    "TrainConfig",
    "load_config",
    "inject_lora",
    "mark_only_lora_as_trainable",
    "lora_state_dict",
    "Trainer",
    "save_adapter",
    "load_adapter",
    "merge_adapter",
    "merge_and_save",
]
