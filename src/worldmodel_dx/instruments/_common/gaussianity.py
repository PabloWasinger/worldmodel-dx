"""instruments._common.gaussianity: the gaussianity ladder shared by
`instruments.geometry.gaussianity` (design "Contracts": `instruments/_common/
gaussianity.py`).

Ports, math unchanged (port-module skill, "Port": "Keep the math byte for byte, change only
the interface"), from `WMDX_LEGACY_REPO` at commit 2e5abcb,
`src/jepa_interp/diagnostics/gaussianity.py`, the whole module: `whitening_gap`,
`marginal_moments`, `shapiro_reject_fraction`, `effective_sample_size`,
`sliced_wasserstein_to_gaussian`, `eigen_spectrum_deviation`, `ou_dynamic_gaussianity`
(design "Contracts": "ported unchanged").

An identity covariance does not imply multivariate gaussianity, so each level is reported
separately rather than collapsed into one verdict (design "Context"): level 0
(`whitening_gap`) catches only the second moment, level 1 (`marginal_moments`) per-dimension
skewness and kurtosis, level 2 (`shapiro_reject_fraction`, with `effective_sample_size` for
the capped subsample) per-dimension univariate normality, level 3
(`sliced_wasserstein_to_gaussian`) multivariate non-gaussianity that marginals can miss,
level 4 (`ou_dynamic_gaussianity`) the dynamic gaussianity of consecutive frames that
`instruments.geometry.gaussianity`'s OU level reports, level 5
(`eigen_spectrum_deviation`) localizes where the whitening gap comes from. The same
functions apply to latents and to the state targets stored beside them (design decision 3:
"the control is the same ladder on the states").

Implemented by task 2.2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import kurtosis, shapiro, skew, wasserstein_distance


def whitening_gap(z: np.ndarray) -> float:
    """Level 0: `epsilon = ||Sigma_hat - I||_F`."""
    _require_2d(z)
    cov = np.cov(z, rowvar=False)
    cov = np.atleast_2d(cov)
    return float(np.linalg.norm(cov - np.eye(cov.shape[0]), ord="fro"))


def marginal_moments(z: np.ndarray) -> dict[str, np.ndarray]:
    """Level 1: per-dimension skewness and excess kurtosis (target 0 for both)."""
    _require_2d(z)
    return {
        "skewness": skew(z, axis=0),
        "excess_kurtosis": kurtosis(z, axis=0, fisher=True),
    }


def shapiro_reject_fraction(
    z: np.ndarray, *, alpha: float = 0.05, max_samples: int | None = 5000, seed: int = 0
) -> float:
    """Level 2: fraction of dimensions whose Shapiro-Wilk test rejects normality.

    For `N > max_samples`, scipy's Shapiro-Wilk p-value becomes unreliable
    (and warns about it) -- subsample deterministically instead of running
    on the full set. Use `effective_sample_size` to report the `N` this
    actually ran on alongside the fraction.
    """
    _require_2d(z)
    if max_samples is not None and len(z) > max_samples:
        rng = np.random.default_rng(seed)
        z = z[rng.choice(len(z), size=max_samples, replace=False)]
    rejections = [shapiro(z[:, d]).pvalue < alpha for d in range(z.shape[1])]
    return float(np.mean(rejections))


def effective_sample_size(n: int, *, max_samples: int | None = 5000) -> int:
    """The `N` `shapiro_reject_fraction` actually ran on for a given input size."""
    return n if max_samples is None else min(n, max_samples)


def sliced_wasserstein_to_gaussian(z: np.ndarray, *, n_proj: int = 256, seed: int = 0) -> float:
    """Level 3: mean 1-D Wasserstein distance, over random projections, to
    `N(0,1)` -- captures multivariate non-gaussianity that marginals can miss.
    """
    _require_2d(z)
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n_proj, z.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    reference = rng.normal(size=len(z))
    distances = [wasserstein_distance(z @ direction, reference) for direction in directions]
    return float(np.mean(distances))


def eigen_spectrum_deviation(z: np.ndarray) -> np.ndarray:
    """Level 5: eigenvalues of `Sigma_hat` minus 1, sorted descending --
    localizes where the whitening gap of Level 0 comes from."""
    _require_2d(z)
    cov = np.atleast_2d(np.cov(z, rowvar=False))
    eigenvalues = np.linalg.eigvalsh(cov)
    return np.sort(eigenvalues - 1.0)[::-1]


@dataclass(frozen=True)
class OUDynamicsResult:
    rho_hat: float
    residual_shapiro_reject_fraction: float
    residual_shapiro_n_effective: int
    residual_sliced_wasserstein: float


def ou_dynamic_gaussianity(
    z_t: np.ndarray,
    z_tp1: np.ndarray,
    *,
    alpha: float = 0.05,
    max_samples: int | None = 5000,
    n_proj: int = 256,
    seed: int = 0,
) -> OUDynamicsResult:
    """Level 4: is `z_{t+1} | z_t ~ N(rho * z_t, (1-rho^2) I)` (an OU process)?

    Fits the scalar `rho` by least squares (closed form), then checks that
    the standardized residuals are gaussian -- the dynamic assumption Thm 1-3
    actually need, not just a marginal one.
    """
    _require_2d(z_t)
    _require_2d(z_tp1)
    if z_t.shape != z_tp1.shape:
        raise ValueError(f"z_t and z_tp1 must share shape, got {z_t.shape} and {z_tp1.shape}")

    rho_hat = float(np.sum(z_t * z_tp1) / np.sum(z_t**2))
    residual = z_tp1 - rho_hat * z_t
    scale = np.sqrt(max(1.0 - rho_hat**2, 1e-6))
    standardized = residual / scale

    return OUDynamicsResult(
        rho_hat=rho_hat,
        residual_shapiro_reject_fraction=shapiro_reject_fraction(
            standardized, alpha=alpha, max_samples=max_samples, seed=seed
        ),
        residual_shapiro_n_effective=effective_sample_size(
            len(standardized), max_samples=max_samples
        ),
        residual_sliced_wasserstein=sliced_wasserstein_to_gaussian(
            standardized, n_proj=n_proj, seed=seed
        ),
    )


def _require_2d(z: np.ndarray) -> None:
    if z.ndim != 2:
        raise ValueError(f"Expected array shape (N,D), got {z.shape}")
