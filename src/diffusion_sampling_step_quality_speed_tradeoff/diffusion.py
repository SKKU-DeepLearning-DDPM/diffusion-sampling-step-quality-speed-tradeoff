"""Forward process and DDPM training loss (simple epsilon-prediction MSE)."""

import torch
from torch import nn
from torch.nn import functional as F

from .schedule import NoiseSchedule


def q_sample(
    schedule: NoiseSchedule, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
) -> torch.Tensor:
    """x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps."""
    abar = schedule.alphas_cumprod.to(x0.dtype).to(x0.device)[t].view(-1, 1, 1, 1)
    return abar.sqrt() * x0 + (1 - abar).sqrt() * noise


def ddpm_loss(
    model: nn.Module,
    schedule: NoiseSchedule,
    x0: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample t ~ U{0..T-1} and eps ~ N(0, I) on the CPU generator, return MSE(eps, eps_hat)."""
    b = x0.shape[0]
    t = torch.randint(0, schedule.T, (b,), generator=generator).to(x0.device)
    noise = torch.randn(x0.shape, generator=generator).to(x0.device)
    return F.mse_loss(model(q_sample(schedule, x0, t, noise), t), noise)
