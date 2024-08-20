"""Text dataset + collation utilities."""
from __future__ import annotations

import json
from typing import Callable, Dict, List, Optional, Sequence

import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """Tokenises a list of strings for causal-LM finetuning.

    Tokenisation is done lazily in ``__getitem__`` so a large corpus does not
    have to be held in memory all at once.
    """

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer,
        max_length: int = 512,
    ):
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )
        ids = enc["input_ids"]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
        }


class CausalCollator:
    """Pads a batch and builds ``labels`` for causal-LM training.

    Padding positions are masked in the labels with ``ignore_index`` so they do
    not contribute to the loss.
    """

    def __init__(self, pad_token_id: int, ignore_index: int = -100):
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index

    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].size(0) for item in batch)
        input_ids, attn, labels = [], [], []
        for item in batch:
            ids = item["input_ids"]
            pad = max_len - ids.size(0)
            input_ids.append(
                torch.cat([ids, ids.new_full((pad,), self.pad_token_id)])
            )
            attn.append(
                torch.cat([item["attention_mask"], item["attention_mask"].new_zeros(pad)])
            )
            lab = ids.clone()
            labels.append(
                torch.cat([lab, lab.new_full((pad,), self.ignore_index)])
            )
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attn),
            "labels": torch.stack(labels),
        }


def load_jsonl_texts(path: str, text_field: str = "text") -> List[str]:
    """Read newline-delimited JSON and pull out one text field per record."""
    texts: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if text_field not in obj:
                raise KeyError(f"record missing field {text_field!r}: {obj.keys()}")
            texts.append(obj[text_field])
    return texts
