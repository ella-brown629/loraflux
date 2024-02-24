"""Low-rank adapter layers."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """A ``nn.Linear`` wrapped with a trainable low-rank update.

    The frozen base weight ``W`` is augmented with ``B @ A`` where ``A`` is
    ``(r, in)`` and ``B`` is ``(out, r)``. Only ``A`` and ``B`` are trained.
    """

    def __init__(self, in_features: int, out_features: int, r: int = 8):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x @ self.weight.t()
        out = out + (x @ self.lora_A.t()) @ self.lora_B.t()
        return out
