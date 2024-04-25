import torch

from loraflux.data import CausalCollator


class _DummyTok:
    pad_token_id = 0


def _item(ids):
    t = torch.tensor(ids, dtype=torch.long)
    return {"input_ids": t, "attention_mask": torch.ones_like(t)}


def test_collator_pads_to_max():
    coll = CausalCollator(pad_token_id=0)
    batch = coll([_item([1, 2, 3]), _item([4, 5])])
    assert batch["input_ids"].shape == (2, 3)
    # the short sequence got padded with 0
    assert batch["input_ids"][1, 2].item() == 0


def test_collator_masks_padding_in_labels():
    coll = CausalCollator(pad_token_id=0, ignore_index=-100)
    batch = coll([_item([1, 2, 3]), _item([4, 5])])
    assert batch["labels"][1, 2].item() == -100
    # real tokens preserved
    assert batch["labels"][0, 0].item() == 1
