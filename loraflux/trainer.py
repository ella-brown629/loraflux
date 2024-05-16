"""A small training loop for LoRA finetuning."""
from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import DataLoader

from .config import TrainConfig
from .utils import get_logger

logger = get_logger()


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        config: TrainConfig,
        train_loader: DataLoader,
    ):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

    def train(self) -> None:
        self.model.to(self.device)
        self.model.train()
        for epoch in range(self.config.epochs):
            for step, batch in enumerate(self.train_loader):
                loss = self._step(batch)
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
                if step % self.config.log_every == 0:
                    logger.info("epoch %d step %d loss %.4f", epoch, step, loss.item())

    def _step(self, batch) -> torch.Tensor:
        out = self.model(**batch)
        return out.loss
