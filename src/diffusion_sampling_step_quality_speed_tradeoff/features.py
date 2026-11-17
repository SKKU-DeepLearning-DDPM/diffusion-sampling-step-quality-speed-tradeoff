"""Feature extractors for FID/KID: Inception-v3 pool3 (standard FID weights) and the Fashion-MNIST classifier."""

import numpy as np
import torch
from pytorch_fid.inception import InceptionV3
from torch import nn

from .classifier import FashionClassifier


class InceptionFeatures(nn.Module):
    """2048-d pool3 features. Input (N, 1, 28, 28) in [-1, 1] is replicated to 3 channels;
    pytorch-fid resizes to 299x299 (bilinear) and applies Inception normalization."""

    def __init__(self):
        super().__init__()
        self.net = InceptionV3(
            [InceptionV3.BLOCK_INDEX_BY_DIM[2048]],
            resize_input=True,
            normalize_input=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = ((x + 1) / 2).repeat(1, 3, 1, 1)
        return self.net(x)[0].flatten(1)


class ClassifierFeatures(nn.Module):
    def __init__(self, classifier: FashionClassifier):
        super().__init__()
        self.classifier = classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier.features(x)


@torch.no_grad()
def extract(
    extractor: nn.Module,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int = 200,
) -> np.ndarray:
    """images: (N, 1, 28, 28) in [-1, 1] on any device -> (N, D) float64 numpy array."""
    extractor.eval().to(device)
    out = [
        extractor(images[i : i + batch_size].to(device)).cpu().double()
        for i in range(0, len(images), batch_size)
    ]
    return torch.cat(out).numpy()
