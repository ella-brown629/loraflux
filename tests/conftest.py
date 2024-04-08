import torch
import torch.nn as nn
import pytest


class TinyModel(nn.Module):
    """A minimal stand-in so tests don't need to download a HF checkpoint."""

    def __init__(self, dim: int = 16):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.mlp = nn.Linear(dim, dim)

    def forward(self, x):
        return self.mlp(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    return TinyModel()
