import torch

from diffusion_sampling_step_quality_speed_tradeoff.classifier import (
    FEATURE_DIM,
    FashionClassifier,
)


def test_feature_and_logit_shapes():
    m = FashionClassifier().eval()
    x = torch.randn(5, 1, 28, 28)
    assert m.features(x).shape == (5, FEATURE_DIM)
    assert m(x).shape == (5, 10)
