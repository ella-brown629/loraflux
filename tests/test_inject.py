import torch

from loraflux.inject import inject_lora, mark_only_lora_as_trainable, lora_state_dict
from loraflux.lora import LoRALinear


def test_inject_replaces_targets(tiny_model):
    inject_lora(tiny_model, ["q_proj", "v_proj"], r=4)
    assert isinstance(tiny_model.q_proj, LoRALinear)
    assert isinstance(tiny_model.v_proj, LoRALinear)
    # untargeted layers stay plain
    assert not isinstance(tiny_model.mlp, LoRALinear)


def test_no_match_raises(tiny_model):
    import pytest

    with pytest.raises(ValueError):
        inject_lora(tiny_model, ["does_not_exist"])


def test_mark_only_lora_trainable(tiny_model):
    inject_lora(tiny_model, ["q_proj"], r=4)
    mark_only_lora_as_trainable(tiny_model)
    trainable = {n for n, p in tiny_model.named_parameters() if p.requires_grad}
    assert all("lora_" in n for n in trainable)
    assert len(trainable) == 2  # lora_A + lora_B


def test_lora_state_dict_only_adapters(tiny_model):
    inject_lora(tiny_model, ["q_proj"], r=4)
    mark_only_lora_as_trainable(tiny_model)
    sd = lora_state_dict(tiny_model)
    assert all("lora_" in k for k in sd)


def test_inject_is_idempotent(tiny_model):
    inject_lora(tiny_model, ["q_proj"], r=4)
    first = tiny_model.q_proj
    inject_lora(tiny_model, ["q_proj"], r=4)  # should be a no-op
    assert tiny_model.q_proj is first
