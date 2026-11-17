"""DDPM ancestral sampler (Ho et al. 2020) and DDIM sampler (Song et al. 2021, eq. 12).

The caller passes x_T (see draw_x_T: a CPU generator, so a seed gives the same x_T on
every device and for every sampler). Per-step noise (DDPM, DDIM with eta > 0) is drawn
on the device from a separate generator, so it costs no host-to-device copy inside the
sampling loop.
"""

import numpy as np
import torch
from torch import nn

from .schedule import NoiseSchedule

SAMPLERS = ("ddpm", "ddim")
SPACINGS = ("ddim", "iddpm", "quad", "trailing")


def _device_randn(like: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(
        like.shape, generator=generator, device=like.device, dtype=like.dtype
    )


def _t_batch(t: int, n: int, device: torch.device) -> torch.Tensor:
    return torch.full((n,), t, device=device, dtype=torch.long)


@torch.no_grad()
def ddpm_sample(
    model: nn.Module,
    schedule: NoiseSchedule,
    x_T: torch.Tensor,
    noise_generator: torch.Generator,
    clip_x0: bool = True,
) -> torch.Tensor:
    """T network evaluations, sigma_t^2 = beta_t ("fixedlarge").

    The mean is the posterior mean q(x_{t-1} | x_t, x0_hat) with x0_hat predicted from
    eps. clip_x0=True clips x0_hat to [-1, 1], as Ho et al.'s official sampler
    (p_sample, clip_denoised=True) and DDIM's ddpm_steps do. clip_x0=False is exactly
    Algorithm 2 of the paper, since without clipping the posterior mean equals
    (x_t - beta_t / sqrt(1 - abar_t) eps) / sqrt(alpha_t).
    """
    device = x_T.device
    betas = schedule.betas.tolist()
    abar = schedule.alphas_cumprod.tolist()
    x = x_T
    for t in reversed(range(schedule.T)):
        eps = model(x, _t_batch(t, x.shape[0], device))
        a_prev = abar[t - 1] if t > 0 else 1.0
        x0 = (x - (1 - abar[t]) ** 0.5 * eps) / abar[t] ** 0.5
        if clip_x0:
            x0 = x0.clamp(-1, 1)
        x = (
            a_prev**0.5 * betas[t] / (1 - abar[t]) * x0
            + (1 - betas[t]) ** 0.5 * (1 - a_prev) / (1 - abar[t]) * x
        )
        if t > 0:
            x = x + betas[t] ** 0.5 * _device_randn(x, noise_generator)
    return x


def ddim_timesteps(T: int, steps: int, spacing: str = "ddim") -> list[int]:
    """Increasing timestep sub-sequence of length `steps`.

    - "ddim": stride T // steps from 0, as in the official DDIM code ("uniform"); the
      first step is t = T - T // steps, e.g. 900 for S = 10. Requires T % steps == 0.
    - "iddpm": evenly spaced from 0 to T - 1 inclusive, as in Improved DDPM's
      timestep respacing, so sampling always starts at t = T - 1.
    - "quad": the official DDIM code's quadratic sequence, int((linspace(0,
      sqrt(0.8 T), steps))^2), used by [2] for CIFAR-10. It starts at t = 0.8 T
      (800) and, for steps >= ~30, repeats small timesteps; with eta = 0 a repeated
      step leaves x unchanged but still costs one network evaluation, as in the
      official code.
    - "trailing": the "ddim" stride shifted to end at T - 1, round(T - i T / steps)
      - 1, as proposed by Lin et al. (2024) and diffusers'
      timestep_spacing="trailing" (identical when T % steps == 0; otherwise a .5
      tie may round differently); e.g. 99, 199, ..., 999 for S = 10. Same step size
      as "ddim", but sampling starts at t = T - 1.
    Every spacing gives range(T) when steps == T.
    """
    if spacing not in SPACINGS:
        raise ValueError(f"unknown spacing {spacing!r}, expected one of {SPACINGS}")
    if steps == T:
        return list(range(T))
    if not 1 <= steps <= T:
        raise ValueError(f"steps must be in [1, {T}], got {steps}")
    if spacing == "ddim":
        if T % steps != 0:
            raise ValueError(
                f"T={T} is not divisible by steps={steps}; "
                f"the uniform sub-sequence would not have {steps} steps"
            )
        return list(range(0, T, T // steps))
    if spacing == "iddpm":
        if steps == 1:
            return [T - 1]
        return [round(i * (T - 1) / (steps - 1)) for i in range(steps)]
    if spacing == "trailing":
        # round(T - i T / steps) - 1 for i < steps. diffusers writes this as
        # np.arange(T, 0, -T / steps), whose float step yields steps + 1 elements
        # (incl. t = -1) for some steps, e.g. 61; indexing by i always gives `steps`.
        return sorted(round(T - i * T / steps) - 1 for i in range(steps))
    # "quad"
    return [int(s) for s in np.linspace(0, np.sqrt(T * 0.8), steps) ** 2]


@torch.no_grad()
def ddim_sample(
    model: nn.Module,
    schedule: NoiseSchedule,
    x_T: torch.Tensor,
    steps: int,
    noise_generator: torch.Generator,
    eta: float = 0.0,
    spacing: str = "ddim",
    clip_x0: bool = True,
) -> torch.Tensor:
    """`steps` network evaluations; eta = 0 is deterministic given x_T.

    clip_x0=True clips the x0 prediction to [-1, 1], as Improved DDPM's official
    ddim_sample does (clip_denoised=True); the official DDIM code does not clip
    (clip_x0=False). Without clipping, a schedule whose alphas_cumprod nearly reaches
    0 (cosine: 2.4e-9 at t=T-1) amplifies the eps error by 1/sqrt(alphas_cumprod)."""
    device = x_T.device
    abar = schedule.alphas_cumprod.tolist()
    seq = ddim_timesteps(schedule.T, steps, spacing)
    x = x_T
    for i in reversed(range(len(seq))):
        t = seq[i]
        a_t = abar[t]
        a_prev = abar[seq[i - 1]] if i > 0 else 1.0
        eps = model(x, _t_batch(t, x.shape[0], device))
        x0 = (x - (1 - a_t) ** 0.5 * eps) / a_t**0.5
        if clip_x0:
            x0 = x0.clamp(-1, 1)
            eps = (x - a_t**0.5 * x0) / (1 - a_t) ** 0.5
        sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)) ** 0.5
        x = a_prev**0.5 * x0 + (1 - a_prev - sigma**2) ** 0.5 * eps
        if sigma > 0:
            x = x + sigma * _device_randn(x, noise_generator)
    return x


def nfe(sampler: str, steps: int, T: int) -> int:
    """Number of network evaluations per image."""
    if sampler == "ddpm":
        return T
    if sampler == "ddim":
        return steps
    raise ValueError(f"unknown sampler {sampler!r}, expected one of {SAMPLERS}")


def draw_x_T(n: int, seed: int) -> torch.Tensor:
    """(n, 1, 28, 28) standard normal on the CPU, identical for a seed on any device."""
    return torch.randn((n, 1, 28, 28), generator=torch.Generator().manual_seed(seed))


def sample(
    model: nn.Module,
    schedule: NoiseSchedule,
    sampler: str,
    steps: int,
    x_T: torch.Tensor,
    noise_generator: torch.Generator,
    spacing: str = "ddim",
    clip_x0: bool = True,
) -> torch.Tensor:
    """Denoise x_T into images in [-1, 1].

    noise_generator must live on x_T's device. `spacing` selects the DDIM timestep
    sub-sequence and is ignored by DDPM; `clip_x0` clips the x0 prediction of either
    sampler to [-1, 1].
    """
    if sampler == "ddpm":
        if steps != schedule.T:
            raise ValueError(
                f"ddpm sampler always uses T={schedule.T} steps, got steps={steps}"
            )
        x = ddpm_sample(model, schedule, x_T, noise_generator, clip_x0)
    elif sampler == "ddim":
        x = ddim_sample(
            model,
            schedule,
            x_T,
            steps,
            noise_generator,
            spacing=spacing,
            clip_x0=clip_x0,
        )
    else:
        raise ValueError(f"unknown sampler {sampler!r}, expected one of {SAMPLERS}")
    return x.clamp(-1, 1)
