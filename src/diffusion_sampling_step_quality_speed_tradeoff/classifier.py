"""Small Fashion-MNIST CNN: its penultimate features give a domain-specific FID/KID,
and its confidence is used to pick failure samples."""

import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

FEATURE_DIM = 128


class FashionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, FEATURE_DIM), nn.ReLU(), nn.Dropout(0.3),
        )  # fmt: skip
        self.head = nn.Linear(FEATURE_DIM, 10)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """x in [-1, 1], shape (N, 1, 28, 28) -> (N, FEATURE_DIM)."""
        return self.body(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


@torch.no_grad()
def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        total += len(y)
    return correct / total


def train_classifier(
    train_ds: Dataset,
    val_ds: Dataset,
    out_path: Path,
    device: torch.device,
    epochs: int = 10,
    seed: int = 0,
) -> float:
    """Train with Adam, keep the best-val-accuracy weights, return that accuracy."""
    torch.manual_seed(seed)
    model = FashionClassifier().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader = DataLoader(
        train_ds,
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_ds, batch_size=512)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(epochs):
        model.train()
        t0 = time.perf_counter()
        for x, y in train_loader:
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        acc = accuracy(model, val_loader, device)
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "val_acc": acc,
                    "epoch_time_s": time.perf_counter() - t0,
                }
            )
        )
        if acc > best:
            best = acc
            torch.save(model.state_dict(), out_path)
    return best


def load_classifier(path: Path, device: torch.device) -> FashionClassifier:
    model = FashionClassifier()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()
