"""Learning-rate schedules with linear warmup."""
from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_scheduler(
    name: str,
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
) -> LambdaLR:
    name = name.lower()
    if name == "linear":
        return _linear(optimizer, num_warmup_steps, num_training_steps)
    if name == "cosine":
        return _cosine(optimizer, num_warmup_steps, num_training_steps)
    if name == "constant":
        return _constant(optimizer, num_warmup_steps)
    raise ValueError(f"unknown scheduler {name!r}")


def _warmup_factor(step: int, num_warmup_steps: int) -> float:
    if num_warmup_steps <= 0:
        return 1.0
    return min(1.0, step / float(num_warmup_steps))


def _linear(optimizer, num_warmup_steps, num_training_steps):
    def fn(step: int) -> float:
        if step < num_warmup_steps:
            return _warmup_factor(step, num_warmup_steps)
        remaining = num_training_steps - step
        denom = max(1, num_training_steps - num_warmup_steps)
        return max(0.0, remaining / denom)

    return LambdaLR(optimizer, fn)


def _cosine(optimizer, num_warmup_steps, num_training_steps):
    def fn(step: int) -> float:
        if step < num_warmup_steps:
            return _warmup_factor(step, num_warmup_steps)
        progress = (step - num_warmup_steps) / max(
            1, num_training_steps - num_warmup_steps
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, fn)


def _constant(optimizer, num_warmup_steps):
    return LambdaLR(optimizer, lambda step: _warmup_factor(step, num_warmup_steps))
