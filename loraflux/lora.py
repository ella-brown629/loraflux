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

    A larger ``alpha/r`` ratio gives the adapter more influence; a common
    starting point is ``alpha = 2 * r``.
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
        self.merged = False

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

    @classmethod
    def from_linear(cls, linear: nn.Linear, **kwargs) -> "LoRALinear":
        """Build a LoRALinear that reuses an existing ``nn.Linear`` weight."""
        layer = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            **kwargs,
        )
        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None:
                layer.bias.copy_(linear.bias)
        return layer

    def _delta_weight(self) -> torch.Tensor:
        # Accumulate in fp32 even for fp16 weights, otherwise the merge
        # introduces noticeable rounding error on small ranks.
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        return delta.to(self.weight.dtype)

    def merge(self) -> None:
        """Fold the low-rank update into the base weight (in-place).

        Idempotent: calling it twice does not double-apply the update.
        """
        if self.merged:
            return
        with torch.no_grad():
            self.weight.add_(self._delta_weight())
        self.merged = True

    def unmerge(self) -> None:
        if not self.merged:
            return
        with torch.no_grad():
            self.weight.sub_(self._delta_weight())
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = nn.functional.linear(x, self.weight, self.bias)
        if self.merged:
            return base
        delta = (self.lora_dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
        return base + self.scaling * delta

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.r}, alpha={self.alpha}, merged={self.merged}"
        )
