"""FID (Heusel et al. 2017) and KID (Binkowski et al. 2018) on precomputed features."""

import numpy as np
from scipy import linalg


def feature_stats(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return feats.mean(axis=0), np.cov(feats, rowvar=False)


def fid_from_stats(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """|mu1 - mu2|^2 + tr(S1 + S2 - 2 (S1 S2)^(1/2)).

    Same procedure as pytorch-fid's calculate_frechet_distance, which cannot be used
    directly because it passes `disp` to scipy.linalg.sqrtm (removed in SciPy 1.18).
    """
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if not np.isfinite(covmean).all():
        offset = np.eye(len(sigma1)) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            max_imag = np.abs(covmean.imag).max()
            raise ValueError(f"sqrtm has a large imaginary component ({max_imag:.3g})")
        covmean = covmean.real
    diff = mu1 - mu2
    return float(
        diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)
    )


def fid(feats1: np.ndarray, feats2: np.ndarray) -> float:
    return fid_from_stats(*feature_stats(feats1), *feature_stats(feats2))


def _mmd2_unbiased(x: np.ndarray, y: np.ndarray) -> float:
    """Unbiased MMD^2 with the cubic polynomial kernel k(a, b) = (a.b / d + 1)^3."""
    d = x.shape[1]
    kxx = (x @ x.T / d + 1) ** 3
    kyy = (y @ y.T / d + 1) ** 3
    kxy = (x @ y.T / d + 1) ** 3
    m, n = len(x), len(y)
    return float(
        (kxx.sum() - np.trace(kxx)) / (m * (m - 1))
        + (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
        - 2 * kxy.mean()
    )


def kid(
    feats1: np.ndarray,
    feats2: np.ndarray,
    n_subsets: int = 100,
    subset_size: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Mean and std of unbiased MMD^2 over random subsets (torch-fidelity defaults)."""
    size = min(subset_size, len(feats1), len(feats2))
    if size < 2:
        raise ValueError(
            f"KID needs at least 2 samples per set, got {len(feats1)} and {len(feats2)}"
        )
    rng = np.random.default_rng(seed)
    vals = [
        _mmd2_unbiased(
            feats1[rng.choice(len(feats1), size, replace=False)],
            feats2[rng.choice(len(feats2), size, replace=False)],
        )
        for _ in range(n_subsets)
    ]
    return float(np.mean(vals)), float(np.std(vals))
