"""Fashion-MNIST loading: 55k train / 5k val split of the train set, test set as FID reference."""

from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset, TensorDataset
from torchvision import datasets

VAL_SIZE = 5000
SPLIT_SEED = 0


def to_model_range(images_uint8: torch.Tensor) -> torch.Tensor:
    """(N, 28, 28) uint8 -> (N, 1, 28, 28) float in [-1, 1]."""
    return images_uint8.unsqueeze(1).float() / 127.5 - 1


def to_uint8(images: torch.Tensor) -> torch.Tensor:
    """(N, 1, 28, 28) float in [-1, 1] -> (N, 28, 28) uint8."""
    return ((images.squeeze(1).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def load_raw(root: Path, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (images uint8 (N, 28, 28), labels int64 (N,))."""
    ds = datasets.FashionMNIST(root=str(root), train=train, download=True)
    return ds.data, ds.targets


def split_indices(
    n: int, val_size: int = VAL_SIZE, seed: int = SPLIT_SEED
) -> tuple[torch.Tensor, torch.Tensor]:
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return perm[val_size:], perm[:val_size]


def train_val_datasets(root: Path) -> tuple[Dataset, Dataset]:
    """Train/val datasets yielding (image in [-1, 1], label). No augmentation."""
    images, labels = load_raw(root, train=True)
    full = TensorDataset(to_model_range(images), labels)
    train_idx, val_idx = split_indices(len(full))
    return Subset(full, train_idx.tolist()), Subset(full, val_idx.tolist())


def test_images(root: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Test set (images in [-1, 1], labels), used only as the FID/KID reference."""
    images, labels = load_raw(root, train=False)
    return to_model_range(images), labels


def data_statistics(root: Path) -> dict:
    """Per-split size, pixel mean/std (in [0, 1]) and class counts."""
    train_images, train_labels = load_raw(root, train=True)
    test_imgs, test_labels = load_raw(root, train=False)
    train_idx, val_idx = split_indices(len(train_images))
    splits = {
        "train": (train_images[train_idx], train_labels[train_idx]),
        "val": (train_images[val_idx], train_labels[val_idx]),
        "test": (test_imgs, test_labels),
    }
    stats = {}
    for name, (imgs, labels) in splits.items():
        x = imgs.float() / 255
        stats[name] = {
            "size": len(imgs),
            "pixel_mean": x.mean().item(),
            "pixel_std": x.std().item(),
            "class_counts": torch.bincount(labels, minlength=10).tolist(),
        }
    return stats
