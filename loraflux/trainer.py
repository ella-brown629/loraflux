"""A small training loop for LoRA finetuning."""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import TrainConfig
from .schedule import get_scheduler
from .utils import count_parameters, get_logger, human_count

logger = get_logger()


class Trainer:
    """Drives optimisation over a :class:`~torch.utils.data.DataLoader`.

    Supports gradient accumulation, gradient clipping, a warmup+decay LR
    schedule and an optional held-out evaluation loop.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        config: TrainConfig,
        train_loader: DataLoader,
        eval_loader: Optional[DataLoader] = None,
    ):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        steps_per_epoch = math.ceil(len(train_loader) / config.grad_accum)
        self.total_steps = steps_per_epoch * config.epochs
        warmup = int(self.total_steps * config.warmup_ratio)
        self.scheduler = get_scheduler(
            config.scheduler, self.optimizer, warmup, self.total_steps
        )
        self.global_step = 0
        self.start_epoch = 0
        self.best_eval = float("inf")

    def load_state(self, state: dict) -> None:
        """Restore optimizer / scheduler / step counters for resuming."""
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            self.scheduler.load_state_dict(state["scheduler"])
        self.global_step = state.get("global_step", 0)
        self.start_epoch = state.get("epoch", 0)

    def _to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.to(self.device) for k, v in batch.items()}

    def _forward(self, batch) -> torch.Tensor:
        out = self.model(**batch)
        # HF models return an object with `.loss`; a plain dict also works.
        return out.loss if hasattr(out, "loss") else out["loss"]

    def train(self) -> None:
        self.model.to(self.device)
        trainable, total = count_parameters(self.model)
        logger.info(
            "trainable params: %s / %s (%.2f%%)",
            human_count(trainable),
            human_count(total),
            100.0 * trainable / max(1, total),
        )

        self.model.train()
        accum = self.config.grad_accum
        for epoch in range(self.start_epoch, self.config.epochs):
            running = 0.0
            pbar = tqdm(self.train_loader, desc=f"epoch {epoch}")
            for step, batch in enumerate(pbar):
                batch = self._to_device(batch)
                loss = self._forward(batch)
                # scale so the accumulated gradient matches a full-size batch
                (loss / accum).backward()
                running += loss.item()

                if (step + 1) % accum == 0:
                    if self.config.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.grad_clip
                        )
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

                    if self.global_step % self.config.log_every == 0:
                        lr = self.scheduler.get_last_lr()[0]
                        pbar.set_postfix(loss=running / (step + 1), lr=f"{lr:.2e}")

                    if (
                        self.config.eval_every
                        and self.global_step % self.config.eval_every == 0
                    ):
                        self.evaluate()

    @torch.no_grad()
    def evaluate(self) -> Optional[float]:
        if self.eval_loader is None:
            return None
        self.model.eval()
        total_loss, n = 0.0, 0
        for batch in self.eval_loader:
            batch = self._to_device(batch)
            total_loss += self._forward(batch).item()
            n += 1
        self.model.train()
        avg = total_loss / max(1, n)
        ppl = math.exp(avg) if avg < 20 else float("inf")
        logger.info("eval loss %.4f (ppl %.2f)", avg, ppl)
        # TODO: persist the best adapter here once we thread output_dir through.
        self.best_eval = min(self.best_eval, avg)
        return avg
