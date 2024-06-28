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

    mg = sub.add_parser("merge", help="merge an adapter into the base model")
    mg.add_argument("--base", required=True, help="base HF model name or path")
    mg.add_argument("--adapter", required=True, help="adapter directory")
    mg.add_argument("--out", required=True, help="output directory")
    mg.set_defaults(func=cmd_merge)

    insp = sub.add_parser("inspect", help="report trainable parameter ratio")
    insp.add_argument("config", help="path to a YAML training config")
    insp.set_defaults(func=cmd_inspect)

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


def cmd_merge(args: argparse.Namespace) -> int:
    from .runner import run_merge

    run_merge(args.base, args.adapter, args.out)
    logger.info("merged model written to %s", args.out)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from .runner import build_model
    from .utils import count_parameters, human_count

    cfg = load_config(args.config)
    model = build_model(cfg)
    trainable, total = count_parameters(model)
    pct = 100.0 * trainable / max(1, total)
    print(f"model:     {cfg.model_name}")
    print(f"trainable: {human_count(trainable)} / {human_count(total)} ({pct:.3f}%)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
