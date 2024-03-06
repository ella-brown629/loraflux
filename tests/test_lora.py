import torch

from loraflux.lora import LoRALinear


def test_forward_shape():
    layer = LoRALinear(16, 8, r=4)
    x = torch.randn(3, 16)
    out = layer(x)
    assert out.shape == (3, 8)


def test_zero_init_is_identity():
    # With B initialised to zero the adapter contributes nothing at step 0.
    layer = LoRALinear(16, 8, r=4)
    x = torch.randn(5, 16)
    base = torch.nn.functional.linear(x, layer.weight, layer.bias)
    assert torch.allclose(layer(x), base, atol=1e-6)


def test_merge_matches_forward():
    layer = LoRALinear(16, 8, r=4)
    # give the adapter some non-trivial values
    torch.nn.init.normal_(layer.lora_B, std=0.02)
    layer.eval()
    x = torch.randn(7, 16)
    before = layer(x)
    layer.merge()
    after = layer(x)
    assert torch.allclose(before, after, atol=1e-5)
