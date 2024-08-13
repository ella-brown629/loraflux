import torch

from loraflux.inject import inject_lora
from loraflux.lora import LoRALinear


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c_attn = torch.nn.Linear(12, 12)

    def forward(self, x):
        return self.c_attn(x)


def test_merge_preserves_output():
    torch.manual_seed(1)
    block = _Block()
    inject_lora(block, ["c_attn"], r=4, alpha=8)
    torch.nn.init.normal_(block.c_attn.lora_B, std=0.02)
    block.eval()

    x = torch.randn(2, 5, 12)
    ref = block(x)
    block.c_attn.merge()
    merged = block(x)
    assert torch.allclose(ref, merged, atol=1e-4)
    # double merge is a no-op
    block.c_attn.merge()
    assert torch.allclose(block(x), merged, atol=1e-6)
