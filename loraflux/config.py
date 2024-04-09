"""Typed configuration objects."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional


@dataclass
class LoRAConfig:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.0
    target_modules: object = "gpt2"  # preset name or list of suffixes
    train_bias: str = "none"

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError("r must be positive")
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass
class TrainConfig:
    model_name: str = "gpt2"
    dataset_path: str = "data/train.jsonl"
    output_dir: str = "out"
    epochs: int = 3
    batch_size: int = 8
    grad_accum: int = 1
    lr: float = 2e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    max_length: int = 512
    scheduler: str = "cosine"
    grad_clip: float = 1.0
    seed: int = 42
    log_every: int = 10
    eval_every: int = 0  # 0 disables eval
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    def to_dict(self) -> dict:
        return asdict(self)
