import numpy as np
import pytest
import torch
from torch import nn

from diffusion_sampling_step_quality_speed_tradeoff.samplers import (
    ddim_sample,
    ddim_timesteps,
    ddpm_sample,
    draw_x_T,
    nfe,
    sample,
)
from diffusion_sampling_step_quality_speed_tradeoff.schedule import make_schedule


class OracleEps(nn.Module):
    """Exact noise prediction when the data distribution is a point mass at c."""

    def __init__(self, schedule, c: float):
        super().__init__()
        self.abar = schedule.alphas_cumprod
        self.c = c
        self.calls = 0

    def forward(self, x, t):
        self.calls += 1
        a = self.abar[t].view(-1, 1, 1, 1)
        # like a real network, return the input's dtype
        return ((x - a.sqrt() * self.c) / (1 - a).sqrt()).to(x.dtype)


@pytest.mark.parametrize("steps", [1000, 250, 100, 50, 20, 10])
def test_ddim_timesteps_length_and_range(steps):
    seq = ddim_timesteps(1000, steps)
    assert len(seq) == steps
    assert seq[0] == 0 and seq[-1] < 1000


@pytest.mark.parametrize("steps", [1000, 250, 100, 50, 20, 10, 30, 7])
def test_iddpm_timesteps_cover_both_ends(steps):
    seq = ddim_timesteps(1000, steps, "iddpm")
    assert len(seq) == len(set(seq)) == steps
    assert seq[0] == 0 and seq[-1] == 999
    assert seq == sorted(seq)


def test_spacings_agree_at_full_length_and_differ_below():
    assert ddim_timesteps(1000, 1000, "ddim") == ddim_timesteps(1000, 1000, "iddpm")
    assert ddim_timesteps(1000, 10, "ddim")[-1] == 900
    assert ddim_timesteps(1000, 10, "iddpm")[-1] == 999


def test_quad_matches_official_ddim_code():
    seq = ddim_timesteps(1000, 10, "quad")
    assert seq == [0, 9, 39, 88, 158, 246, 355, 483, 632, 800]


def test_quad_repeats_small_timesteps_for_many_steps():
    seq = ddim_timesteps(1000, 100, "quad")
    assert len(seq) == 100 and len(set(seq)) == 96
    assert seq[-1] == 800


@pytest.mark.parametrize("spacing", ["ddim", "iddpm", "quad", "trailing"])
def test_every_spacing_is_full_range_at_T(spacing):
    assert ddim_timesteps(1000, 1000, spacing) == list(range(1000))


def test_unknown_spacing_raises():
    with pytest.raises(ValueError, match="unknown spacing"):
        ddim_timesteps(1000, 10, "quadratic")
    with pytest.raises(ValueError, match="unknown spacing"):
        ddim_timesteps(1000, 1000, "quadratic")


def test_ddim_timesteps_rejects_non_divisor():
    with pytest.raises(ValueError, match="not divisible"):
        ddim_timesteps(1000, 30)


@pytest.mark.parametrize("schedule_name", ["linear", "cosine"])
@pytest.mark.parametrize(
    "sampler,steps", [("ddpm", 1000), ("ddim", 1000), ("ddim", 50), ("ddim", 10)]
)
def test_oracle_recovers_point_mass(schedule_name, sampler, steps):
    s = make_schedule(schedule_name)
    model = OracleEps(s, c=0.3)
    x = sample(model, s, sampler, steps, draw_x_T(4, 0), torch.Generator())
    assert model.calls == nfe(sampler, steps, s.T)
    torch.testing.assert_close(x, torch.full_like(x, 0.3), atol=1e-3, rtol=0)


@pytest.mark.parametrize("schedule_name", ["linear", "cosine"])
def test_ddpm_without_clip_is_algorithm_2(schedule_name):
    """Posterior-mean form without clipping == (x - beta/sqrt(1-abar) eps)/sqrt(alpha)."""
    s = make_schedule(schedule_name)
    torch.manual_seed(0)
    model = nn.Conv2d(1, 1, 3, padding=1)
    wrapped = lambda x, t: model(x)
    x_T = draw_x_T(2, 0)
    ours = sample(wrapped, s, "ddpm", 1000, x_T, torch.Generator().manual_seed(3),
                  clip_x0=False)  # fmt: skip
    gen = torch.Generator().manual_seed(3)
    x = x_T
    with torch.no_grad():
        for t in reversed(range(s.T)):
            b, ab = s.betas[t].item(), s.alphas_cumprod[t].item()
            x = (x - b / (1 - ab) ** 0.5 * wrapped(x, t)) / (1 - b) ** 0.5
            if t > 0:
                x = x + b**0.5 * torch.randn(x.shape, generator=gen)
    torch.testing.assert_close(ours, x.clamp(-1, 1), atol=1e-4, rtol=1e-4)


def test_ddpm_clip_bounds_x0_before_the_final_clamp():
    """Data at 3.0 (outside [-1, 1]): with clipping the trajectory ends at 1, without
    it at 3 -- checked on ddpm_sample, i.e. before sample()'s final clamp."""
    s = make_schedule("linear")
    x_T = draw_x_T(2, 0)
    clipped = ddpm_sample(OracleEps(s, 3.0), s, x_T, torch.Generator(), clip_x0=True)
    plain = ddpm_sample(OracleEps(s, 3.0), s, x_T, torch.Generator(), clip_x0=False)
    torch.testing.assert_close(clipped, torch.ones_like(x_T), atol=1e-4, rtol=0)
    torch.testing.assert_close(plain, torch.full_like(x_T, 3.0), atol=1e-3, rtol=0)


def test_draw_x_T_is_fixed_by_seed():
    torch.testing.assert_close(draw_x_T(3, 5), draw_x_T(3, 5))
    assert not torch.equal(draw_x_T(3, 5), draw_x_T(3, 6))
    assert torch.equal(draw_x_T(5, 5)[:3], draw_x_T(3, 5))


def test_ddim_is_deterministic_given_x_T():
    s = make_schedule("linear")
    model = nn.Conv2d(1, 1, 3, padding=1)
    wrapped = lambda x, t: model(x)
    a = sample(wrapped, s, "ddim", 10, draw_x_T(2, 7), torch.Generator().manual_seed(1))
    b = sample(wrapped, s, "ddim", 10, draw_x_T(2, 7), torch.Generator().manual_seed(2))
    torch.testing.assert_close(a, b)


def test_ddpm_rejects_other_step_counts():
    s = make_schedule("linear")
    with pytest.raises(ValueError, match="always uses"):
        sample(OracleEps(s, 0.0), s, "ddpm", 100, draw_x_T(1, 0), torch.Generator())


@pytest.mark.parametrize("schedule_name", ["linear", "cosine"])
@pytest.mark.parametrize(
    "spacing,steps", [("iddpm", 10), ("quad", 10), ("quad", 100), ("trailing", 10)]
)
def test_oracle_recovers_point_mass_with_other_spacings(schedule_name, spacing, steps):
    s = make_schedule(schedule_name)
    model = OracleEps(s, c=-0.4)
    x = sample(model, s, "ddim", steps, draw_x_T(3, 0), torch.Generator(), spacing)
    assert model.calls == steps
    torch.testing.assert_close(x, torch.full_like(x, -0.4), atol=1e-3, rtol=0)


@pytest.mark.parametrize("schedule_name", ["linear", "cosine"])
def test_ddim_clip_bounds_x0_before_the_final_clamp(schedule_name):
    """Data at 3.0 (outside [-1, 1]): with clipping DDIM ends at 1, without it at 3 --
    checked on ddim_sample, i.e. before sample()'s final clamp."""
    s = make_schedule(schedule_name)
    x_T = draw_x_T(2, 0)
    clipped = ddim_sample(
        OracleEps(s, 3.0), s, x_T, 50, torch.Generator(), clip_x0=True
    )
    plain = ddim_sample(OracleEps(s, 3.0), s, x_T, 50, torch.Generator(), clip_x0=False)
    torch.testing.assert_close(clipped, torch.ones_like(x_T), atol=1e-4, rtol=0)
    torch.testing.assert_close(plain, torch.full_like(x_T, 3.0), atol=1e-3, rtol=0)


@pytest.mark.parametrize("steps", [250, 100, 50, 20, 10, 8, 4])
def test_trailing_matches_diffusers(steps):
    """diffusers timestep_spacing="trailing": round(arange(T, 0, -T/S)) - 1, for
    step counts dividing T (all that the sweep uses)."""
    diffusers = np.round(np.arange(1000, 0, -1000 / steps)).astype(int) - 1
    assert ddim_timesteps(1000, steps, "trailing") == sorted(diffusers.tolist())


@pytest.mark.parametrize("steps", [250, 100, 50, 20, 10])
def test_trailing_is_the_ddim_stride_shifted_to_start_at_T_minus_1(steps):
    trailing = ddim_timesteps(1000, steps, "trailing")
    ddim = ddim_timesteps(1000, steps, "ddim")
    assert trailing[-1] == 999
    assert trailing == [t + 1000 // steps - 1 for t in ddim]


@pytest.mark.parametrize("steps", [61, 103, 998, 7, 3])
def test_trailing_has_exactly_steps_valid_timesteps(steps):
    """np.arange(1000, 0, -1000 / 61) has 62 elements; ours must not."""
    seq = ddim_timesteps(1000, steps, "trailing")
    assert len(seq) == len(set(seq)) == steps
    assert seq[0] >= 0 and seq[-1] == 999
