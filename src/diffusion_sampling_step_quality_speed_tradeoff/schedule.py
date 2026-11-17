"""Noise schedules: linear (Ho et al. 2020) and cosine (Nichol & Dhariwal 2021)."""

import math
from dataclasses import dataclass

import torch

SCHEDULES = ("linear", "cosine")


def linear_betas(
    T: int, beta_start: float = 1e-4, beta_end: float = 0.02
) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)


def cosine_betas(T: int, s: float = 0.008, max_beta: float = 0.999) -> torch.Tensor:
    def alpha_bar(t: float) -> float:
        return math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2

    betas = [min(1 - alpha_bar(i + 1) / alpha_bar(i), max_beta) for i in range(T)]
    return torch.tensor(betas, dtype=torch.float64)


@dataclass(frozen=True)
class NoiseSchedule:
    """betas[t] and alphas_cumprod[t] for t = 0..T-1 (paper timestep t+1), in float64.

    float64 matters: in float32, 1 - alphas_cumprod[0] (about 1e-4) carries a ~6e-4
    relative error, which skews the sampler coefficients near t = 0. Cast to float32
    only when moving to a device (MPS has no float64)."""

    name: str
    betas: torch.Tensor
    alphas_cumprod: torch.Tensor

    @property
    def T(self) -> int:
        return len(self.betas)


def make_schedule(name: str, T: int = 1000) -> NoiseSchedule:
    if name == "linear":
        betas = linear_betas(T)
    elif name == "cosine":
        betas = cosine_betas(T)
    else:
        raise ValueError(f"unknown schedule {name!r}, expected one of {SCHEDULES}")
    alphas_cumprod = torch.cumprod(1 - betas, dim=0)
    return NoiseSchedule(name=name, betas=betas, alphas_cumprod=alphas_cumprod)
