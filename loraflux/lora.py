"""Low-rank adapter layers."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """A linear layer augmented with a trainable low-rank update.

    The frozen base weight ``W`` (shape ``(out, in)``) is augmented with
    ``scaling * B @ A`` where ``A`` is ``(r, in)`` and ``B`` is ``(out, r)``.
    ``B`` is initialised to zero so the adapter is an identity at step 0.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError("rank r must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias: Optional[nn.Parameter]
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = nn.functional.linear(x, self.weight, self.bias)
        delta = (self.lora_dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
        return base + self.scaling * delta
