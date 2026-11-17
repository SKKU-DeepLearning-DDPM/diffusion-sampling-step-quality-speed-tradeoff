import math

import pytest
import torch

from diffusion_sampling_step_quality_speed_tradeoff.schedule import make_schedule


@pytest.mark.parametrize("name", ["linear", "cosine"])
def test_alphas_cumprod_decreasing_in_unit_interval(name):
    s = make_schedule(name, 1000)
    assert s.T == 1000
    assert torch.all(s.alphas_cumprod[1:] < s.alphas_cumprod[:-1])
    assert 0 < s.alphas_cumprod[-1] < s.alphas_cumprod[0] < 1


def test_linear_endpoints():
    s = make_schedule("linear", 1000)
    assert s.betas[0].item() == pytest.approx(1e-4)
    assert s.betas[-1].item() == pytest.approx(0.02)


def test_cosine_matches_closed_form_and_caps_beta():
    T, eps = 1000, 0.008
    s = make_schedule("cosine", T)
    f = lambda t: math.cos((t / T + eps) / (1 + eps) * math.pi / 2) ** 2
    assert s.alphas_cumprod[499].item() == pytest.approx(f(500) / f(0), rel=1e-4)
    assert s.betas.max().item() <= 0.999 + 1e-6


def test_cosine_destroys_information_more_gradually():
    lin, cos = make_schedule("linear"), make_schedule("cosine")
    assert cos.alphas_cumprod[250] > lin.alphas_cumprod[250]


def test_unknown_schedule_raises():
    with pytest.raises(ValueError, match="unknown schedule"):
        make_schedule("quadratic")
