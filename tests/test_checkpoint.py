import os

import torch

from loraflux.checkpoint import save_adapter, load_adapter, merge_adapter
from loraflux.inject import inject_lora, mark_only_lora_as_trainable
from loraflux.lora import LoRALinear


def _make(tiny_model):
    inject_lora(tiny_model, ["q_proj"], r=4)
    mark_only_lora_as_trainable(tiny_model)
    return tiny_model


def test_save_load_roundtrip(tiny_model, tmp_path):
    model = _make(tiny_model)
    torch.nn.init.normal_(model.q_proj.lora_B, std=0.05)
    save_adapter(model, str(tmp_path), config={"r": 4})
    assert os.path.exists(tmp_path / "adapter_weights.pt")

    before = model.q_proj.lora_B.detach().clone()
    # zero it out, then reload
    torch.nn.init.zeros_(model.q_proj.lora_B)
    load_adapter(model, str(tmp_path))
    assert torch.allclose(model.q_proj.lora_B, before)


def test_merge_sets_flag(tiny_model):
    model = _make(tiny_model)
    merge_adapter(model)
    assert model.q_proj.merged is True
