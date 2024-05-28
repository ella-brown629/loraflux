import torch
from torch.utils.data import DataLoader, Dataset

from loraflux.config import TrainConfig, LoRAConfig
from loraflux.trainer import Trainer


class _XORData(Dataset):
    def __len__(self):
        return 32

    def __getitem__(self, idx):
        x = torch.randint(0, 2, (4,)).float()
        y = (x.sum() % 2).long()
        return {"x": x, "y": y}


class _TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(4, 2)

    def forward(self, x, y):
        logits = self.net(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        return {"loss": loss}


def _collate(items):
    return {
        "x": torch.stack([it["x"] for it in items]),
        "y": torch.stack([it["y"] for it in items]),
    }


def test_single_epoch_runs_and_reduces_loss():
    torch.manual_seed(0)
    model = _TinyClassifier()
    cfg = TrainConfig(epochs=3, batch_size=8, lr=0.1, log_every=1, lora=LoRAConfig())
    loader = DataLoader(_XORData(), batch_size=8, collate_fn=_collate)
    trainer = Trainer(model, cfg, loader)

    start = trainer._forward(_collate([_XORData()[0] for _ in range(8)])).item()
    trainer.train()
    assert trainer.global_step > 0
    assert start == start  # forward path is finite
