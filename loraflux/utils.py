"""Small helpers shared across the package."""
from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch
import torch.nn as nn

_LOGGER_NAME = "loraflux"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module):
    """Return (trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def human_count(n: int) -> str:
    for unit in ["", "K", "M", "B"]:
        if abs(n) < 1000:
            return f"{n:.0f}{unit}" if unit == "" else f"{n:.1f}{unit}"
        n /= 1000.0
    return f"{n:.1f}T"


def get_logger() -> logging.Logger:
    logger = logging.getLogger(_LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(os.environ.get("LORAFLUX_LOGLEVEL", "INFO"))
    return logger


def trainable_report(model: nn.Module) -> str:
    """A short human-readable summary of which parameters are trainable."""
    lines = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            lines.append(f"  + {name:<40} {human_count(param.numel())}")
    trainable, total = count_parameters(model)
    header = (
        f"trainable {human_count(trainable)} / {human_count(total)} "
        f"({100.0 * trainable / max(1, total):.3f}%)"
    )
    return "\n".join([header, *lines])
