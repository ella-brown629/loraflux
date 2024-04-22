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
