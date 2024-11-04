"""Glue that wires config -> model -> data -> trainer.

Kept separate from :mod:`loraflux.cli` so the heavy ``transformers`` import is
only paid when a command actually needs it.
"""
from __future__ import annotations

from torch.utils.data import DataLoader

from .checkpoint import merge_and_save, save_adapter
from .config import TrainConfig
from .data import CausalCollator, TextDataset, load_jsonl_texts
from .inject import inject_lora, mark_only_lora_as_trainable
from .trainer import Trainer
from .utils import get_logger, set_seed

logger = get_logger()


def build_model(cfg: TrainConfig):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name)
    inject_lora(
        model,
        cfg.lora.target_modules,
        r=cfg.lora.r,
        alpha=cfg.lora.alpha,
        dropout=cfg.lora.dropout,
    )
    mark_only_lora_as_trainable(model, train_bias=cfg.lora.train_bias)
    return model


def _build_loader(cfg: TrainConfig, tokenizer) -> DataLoader:
    texts = load_jsonl_texts(cfg.dataset_path)
    dataset = TextDataset(texts, tokenizer, max_length=cfg.max_length)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    collator = CausalCollator(pad_token_id=pad_id)
    return DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=collator
    )


def run_finetune(cfg: TrainConfig) -> None:
    from transformers import AutoTokenizer

    set_seed(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = build_model(cfg)
    loader = _build_loader(cfg, tokenizer)

    trainer = Trainer(model, cfg, loader)
    trainer.train()

    meta = dict(cfg.lora.__dict__)
    meta["target_modules"] = list(
        meta["target_modules"]
        if isinstance(meta["target_modules"], (list, tuple))
        else [meta["target_modules"]]
    )
    meta["base_model"] = cfg.model_name
    save_adapter(model, cfg.output_dir, config=meta)
    logger.info("adapter saved to %s", cfg.output_dir)


def run_merge(base: str, adapter: str, out: str) -> None:
    from transformers import AutoModelForCausalLM

    from .checkpoint import load_adapter

    model = AutoModelForCausalLM.from_pretrained(base)
    # NOTE: target_modules must match what the adapter was trained with;
    # we read it back from the adapter config in build_model paths.
    import json
    import os

    cfg_path = os.path.join(adapter, "adapter_config.json")
    targets = ["c_attn"]
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as fh:
            targets = json.load(fh).get("target_modules", targets)
    inject_lora(model, targets)
    load_adapter(model, adapter)
    merge_and_save(model, out)
