import numpy as np
import pytest

from diffusion_sampling_step_quality_speed_tradeoff.metrics import (
    fid,
    fid_from_stats,
    kid,
)


def test_fid_closed_form_for_diagonal_gaussians():
    mu1, mu2 = np.array([0.0, 1.0]), np.array([1.0, 1.0])
    s1, s2 = np.diag([1.0, 4.0]), np.diag([4.0, 1.0])
    # |mu1-mu2|^2 + tr(s1 + s2 - 2 sqrt(s1 s2)) = 1 + (1+4-4) + (4+1-4)
    assert fid_from_stats(mu1, s1, mu2, s2) == pytest.approx(3.0, abs=1e-6)


def test_fid_identical_sets_is_zero():
    x = np.random.default_rng(0).normal(size=(500, 8))
    assert fid(x, x) == pytest.approx(0.0, abs=1e-6)


def test_kid_near_zero_same_distribution_and_positive_when_shifted():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(800, 16)), rng.normal(size=(800, 16))
    same, _ = kid(a, b, n_subsets=20, subset_size=400)
    shifted, _ = kid(a, b + 1.0, n_subsets=20, subset_size=400)
    assert abs(same) < 0.01
    assert shifted > 10 * abs(same)
