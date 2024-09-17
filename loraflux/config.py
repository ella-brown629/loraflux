"""Typed configuration objects."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Union


@dataclass
class LoRAConfig:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.0
    target_modules: Union[str, List[str]] = "gpt2"  # preset name or suffixes
    train_bias: str = "none"

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError("r must be positive")
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.train_bias not in {"none", "all", "lora_only"}:
            raise ValueError(f"invalid train_bias {self.train_bias!r}")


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


def load_config(path: str) -> TrainConfig:
    """Load a :class:`TrainConfig` from a YAML file.

    The ``lora`` sub-mapping is parsed into a :class:`LoRAConfig`.
    """
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    lora_raw = raw.pop("lora", {}) or {}
    lora = LoRAConfig(**lora_raw)
    known = {f for f in TrainConfig.__dataclass_fields__ if f != "lora"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return TrainConfig(lora=lora, **raw)
