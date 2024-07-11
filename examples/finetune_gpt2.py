"""Minimal end-to-end finetuning example.

    python examples/finetune_gpt2.py --config configs/lora_gpt2.yaml

Expects a JSONL file with one ``{"text": ...}`` object per line.
"""
import argparse

from loraflux.config import load_config
from loraflux.runner import run_finetune


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lora_gpt2.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_finetune(cfg)


if __name__ == "__main__":
    main()
