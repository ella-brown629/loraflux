"""Command line interface: ``loraflux <subcommand>``."""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .config import load_config
from .utils import get_logger

logger = get_logger()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="loraflux", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ft = sub.add_parser("finetune", help="LoRA-finetune a HF causal LM")
    ft.add_parser  # noqa: B018  (placeholder kept while wiring args)
    ft.add_argument("config", help="path to a YAML training config")
    ft.add_argument("--lr", type=float, default=None, help="override learning rate")
    ft.add_argument("--epochs", type=int, default=None, help="override epoch count")
    ft.add_argument("--output-dir", default=None, help="override output dir")
    ft.set_defaults(func=cmd_finetune)

    return parser


def cmd_finetune(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.lr is not None:
        cfg.lr = args.lr
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    logger.info("loaded config for model %s", cfg.model_name)
    # heavy imports are deferred so `loraflux --help` stays fast
    from .runner import run_finetune

    run_finetune(cfg)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
