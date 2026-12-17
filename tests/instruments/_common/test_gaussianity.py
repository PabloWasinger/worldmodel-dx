"""Tests for the shared gaussianity ladder (design "Contracts": `instruments/_common/
gaussianity.py`; task 2.1).

Ported, imports changed only (port-module skill, "Tests first": "Rewrite the old tests
against the new interfaces before the implementation compiles"), from `WMDX_LEGACY_REPO` at
commit 2e5abcb: `tests/test_gaussianity.py`, all seven tests, in the same order. Every symbol
the origin imported from `jepa_interp.diagnostics.gaussianity` now comes from
`worldmodel_dx.instruments._common.gaussianity` (proposal "What Changes":
"`instruments/_common/gaussianity.py`: the ported functions, math unchanged"); this file's
diff against the original is import-path-only.

Red phase (task 2.1): `worldmodel_dx.instruments._common.gaussianity` is a docstring-only
skeleton (task 1.2), so every test below fails on import. Task 2.2 makes them pass.
"""

from __future__ import annotations

import numpy as np

from worldmodel_dx.instruments._common.gaussianity import (
    effective_sample_size,
    eigen_spectrum_deviation,
    marginal_moments,
    ou_dynamic_gaussianity,
    shapiro_reject_fraction,
    sliced_wasserstein_to_gaussian,
    whitening_gap,
)


def test_standard_gaussian_passes_the_ladder():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(3000, 6))

    assert whitening_gap(z) < 0.3
    assert shapiro_reject_fraction(z, alpha=0.05) < 0.34
    assert sliced_wasserstein_to_gaussian(z, n_proj=128, seed=0) < 0.1
    moments = marginal_moments(z)
    assert np.all(np.abs(moments["skewness"]) < 0.3)
    assert np.all(np.abs(moments["excess_kurtosis"]) < 0.5)


def test_uniform_distribution_fails_the_ladder():
    rng = np.random.default_rng(1)
    # zero-mean, unit-variance uniform: matches a N(0,1) up to 2nd moment,
    # but is clearly non-gaussian in shape (negative excess kurtosis).
    z = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=(3000, 6))

    assert shapiro_reject_fraction(z, alpha=0.05) > 0.8
    gaussian = sliced_wasserstein_to_gaussian(rng.normal(size=(3000, 6)), n_proj=128, seed=0)
    uniform = sliced_wasserstein_to_gaussian(z, n_proj=128, seed=0)
    assert uniform > gaussian


def test_eigen_spectrum_deviation_is_near_zero_for_whitened_data():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(4000, 5))

    deviation = eigen_spectrum_deviation(z)

    assert deviation.shape == (5,)
    assert np.all(np.abs(deviation) < 0.3)


def test_ou_dynamic_gaussianity_recovers_rho_with_gaussian_noise():
    rng = np.random.default_rng(3)
    rho = 0.7
    n, d = 5000, 3
    z = np.zeros((n, d))
    for t in range(1, n):
        z[t] = rho * z[t - 1] + np.sqrt(1 - rho**2) * rng.normal(size=d)

    result = ou_dynamic_gaussianity(z[:-1], z[1:], seed=0)

    assert abs(result.rho_hat - rho) < 0.05
    assert result.residual_shapiro_reject_fraction < 0.34


def test_shapiro_reject_fraction_subsamples_above_max_samples():
    rng = np.random.default_rng(5)
    z = rng.normal(size=(20000, 4))

    # Same deterministic seed -> same subsample -> same result, no matter how
    # large the input is; this is what keeps scipy's large-N p-value warning
    # from firing while staying reproducible.
    first = shapiro_reject_fraction(z, max_samples=1000, seed=0)
    second = shapiro_reject_fraction(z, max_samples=1000, seed=0)
    assert first == second
    assert effective_sample_size(len(z), max_samples=1000) == 1000


def test_effective_sample_size_is_a_noop_under_the_cap():
    assert effective_sample_size(200, max_samples=5000) == 200
    assert effective_sample_size(8000, max_samples=None) == 8000


def test_ou_dynamic_gaussianity_flags_non_gaussian_innovations():
    rng = np.random.default_rng(4)
    rho = 0.5
    n, d = 5000, 3
    # Heavy-tailed (Laplace) innovations: rho is still recoverable by least
    # squares, but the residuals should fail the gaussianity check.
    z = np.zeros((n, d))
    for t in range(1, n):
        z[t] = rho * z[t - 1] + rng.laplace(scale=1.0, size=d)

    result = ou_dynamic_gaussianity(z[:-1], z[1:], seed=0)

    assert result.residual_shapiro_reject_fraction > 0.5


def test_ou_dynamic_gaussianity_forwards_shapiro_cap_and_seed() -> None:
    rng = np.random.default_rng(123)
    n, d = 1000, 4
    z_t = rng.normal(size=(n, d))
    z_tp1 = 0.5 * z_t + rng.laplace(size=(n, d))

    result = ou_dynamic_gaussianity(z_t, z_tp1, max_samples=50, seed=7)

    rho_hat = np.sum(z_t * z_tp1) / np.sum(z_t**2)
    residual = z_tp1 - rho_hat * z_t
    scale = np.sqrt(max(1.0 - rho_hat**2, 1e-6))
    expected = shapiro_reject_fraction(residual / scale, max_samples=50, seed=7)
    assert result.residual_shapiro_reject_fraction == expected
    assert result.residual_shapiro_n_effective == 50
    assert result.residual_shapiro_reject_fraction != shapiro_reject_fraction(
        residual / scale, max_samples=50, seed=0
    )
