"""`measure(latents, *, n_proj=256, shapiro_alpha=0.05, shapiro_max_samples=5000, seed=0,
params) -> {"epsilon_whitening_gap", "marginal_moments", "shapiro_reject_fraction",
"shapiro_n_effective", "sliced_wasserstein_to_gaussian", "eigen_spectrum_deviation", "ou"?}`
(design "Contracts": `instruments/geometry/gaussianity/measure.py`): the thin adapter from
the `latents` artifact's arrays to `instruments._common.gaussianity`'s ladder, a pure
function over arrays that imports no model, no environment and no Hydra.

The five static levels run on the last frame of each window, as the origin's
`test_features` (design decision 2: "latents are the last frame of each window"); the OU
dynamic level takes consecutive frames of the same `(N, T, D)` array and is omitted with a
reason when only one frame is stored. Random projections and the Shapiro subsample are
seeded by the instrument parameter (design decision 4), so the reference reproduces.

Ports the protocol of `run_probe_experiment.py`'s `diagnostics.embedding` block
(`WMDX_LEGACY_REPO` at commit 2e5abcb, port-module skill "Provenance"). The origin's own
`_diagnostics_bundle` left level 4 (OU dynamics) out on purpose -- its last-step-only
`test["features"]` carried no paired `(z_t, z_{t+1})` to draw on. Here `produce_latents`
stores the full `(N, T, D)` window (`core/artifacts/latents.py`), so every consecutive pair
of frames across the window is available and pooled into one closed-form `rho_hat` fit
(`instruments._common.gaussianity.ou_dynamic_gaussianity`); `n_proj`/`shapiro_max_samples`/
`seed` reach the OU level's own residual checks the same way they reach the static levels.

Implemented by task 3.2.
"""

from __future__ import annotations

from typing import Any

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


def measure(
    latents: np.ndarray,
    *,
    n_proj: int = 256,
    shapiro_alpha: float = 0.05,
    shapiro_max_samples: int | None = 5000,
    seed: int = 0,
    params: dict[str, Any],
) -> dict[str, Any]:
    """The gaussianity ladder on `latents` (design decisions 1, 2): the five static levels
    (levels 0-3, 5 of `instruments._common.gaussianity`) run on the last frame of each
    window when `latents` is a 3D `(N, T, D)` array, or directly on a plain 2D `(N, D)`
    array -- the same reduction `dummy/latent_norm`'s `measure` uses (the runner never
    slices arrays itself). The OU dynamic level (level 4) runs on every consecutive pair of
    frames the window carries, pooled into one fit, and is present as `"ou"` only when
    `latents` is 3D with at least two frames; otherwise it is *omitted with a reason*
    (`"ou_omitted_reason"`), never silently absent. `params` is accepted, unused, per the
    instrument contract.
    """
    del params  # accepted for the runner's dispatch contract; this instrument needs none of it
    latents = np.asarray(latents)
    if latents.dtype == np.float16:
        latents = latents.astype(np.float32)
    elif not np.issubdtype(latents.dtype, np.floating):
        latents = latents.astype(float)

    if latents.ndim == 3:
        static = latents[:, -1, :]
    elif latents.ndim == 2:
        static = latents
    else:
        raise ValueError(
            f"latents must be a 2D array of (N, D) or a 3D array of (N, T, D), got shape "
            f"{latents.shape}"
        )

    moments = marginal_moments(static)
    result: dict[str, Any] = {
        "epsilon_whitening_gap": whitening_gap(static),
        "marginal_moments": {key: value.tolist() for key, value in moments.items()},
        "shapiro_reject_fraction": shapiro_reject_fraction(
            static, alpha=shapiro_alpha, max_samples=shapiro_max_samples, seed=seed
        ),
        "shapiro_n_effective": effective_sample_size(len(static), max_samples=shapiro_max_samples),
        "sliced_wasserstein_to_gaussian": sliced_wasserstein_to_gaussian(
            static, n_proj=n_proj, seed=seed
        ),
        "eigen_spectrum_deviation": eigen_spectrum_deviation(static).tolist(),
    }

    if latents.ndim == 3 and latents.shape[1] >= 2:
        z_t = latents[:, :-1, :].reshape(-1, latents.shape[-1])
        z_tp1 = latents[:, 1:, :].reshape(-1, latents.shape[-1])
        ou = ou_dynamic_gaussianity(
            z_t,
            z_tp1,
            alpha=shapiro_alpha,
            max_samples=shapiro_max_samples,
            n_proj=n_proj,
            seed=seed,
        )
        result["ou"] = {
            "rho_hat": ou.rho_hat,
            "residual_shapiro_reject_fraction": ou.residual_shapiro_reject_fraction,
            "residual_shapiro_n_effective": ou.residual_shapiro_n_effective,
            "residual_sliced_wasserstein": ou.residual_sliced_wasserstein,
        }
    elif latents.ndim == 2:
        result["ou_omitted_reason"] = (
            "latents is a 2D (N, D) array with no frame axis to draw consecutive frames from"
        )
    else:
        result["ou_omitted_reason"] = (
            f"latents carries only {latents.shape[1]} frame(s) per window; the OU level "
            "needs at least 2 to form a consecutive pair"
        )

    return result
