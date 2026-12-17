"""`measure(...)` of `symmetry/equivariance_encoder` (change `add-equivariance-encoder`, design
decisions 3-4). Pure: arrays in, metrics out; imports no model, environment or Hydra.

Each frame's orbit is its four latents `(z_0, z_1, z_2, z_3)`: the frame and its 90°, 180° and
270° turns. One affine generator `z_{j+1} ≈ A z_j + b` is fitted on the train orbits' four
consecutive pairs (j = 0..3, the 270° → 0° pair closing the orbit) by minimum-norm least
squares. Fitting on the orbit, not on `(z_0, z_k)` per turn, matters when a direction is
constant across the original frames (PushT's goal marker): it varies among the turned
latents, so the generator is identified there too. Three claims, reported apart, on test:

- **a linear map exists:** `generator_residual` over the test orbits' consecutive pairs, and
  `rel_residual[k]` / `fit_r2[k]` of `z_k` predicted from `z_0` by applying the generator `k`
  times (180° and 270° are predicted, never fitted);
- **it is a group representation:** `h_order = ‖B⁴ − I‖_F / √r` and the spectrum of `B`
  (eigenvalues, and counts within `spectrum_tol` of `±i`, `1` and `−1`);
- **it is an isometry:** `orth_defect = ‖Bᵀ B − I‖_F / √r`.

`B = Qᵀ A Q` restricts `A` to the principal subspace of the train orbits (all four turns pooled,
`variance_kept` of their variance), closed under the generator (`span{U, AU, A²U, A³U}`), in
raw coordinates: whitening would make any distribution-preserving map orthogonal, and without
the closure a stretching map leaves the subspace and reads as zero. `principal_rank` and
`subspace_rank` report both sizes. `invariance_distance[k] = ‖Z_k − Z_0‖_F /
‖Z_0 − mean(Z_0)‖_F` separates equivariance from invariance. `n_over_d` is the number of
train pairs per latent dimension, the overfitting risk of an unregularized fit.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from worldmodel_dx.instruments.symmetry.turns import REQUIRED_TURNS

#: Relative singular-value cutoff of the least-squares fit.
_RCOND = 1e-10

#: Relative singular-value cutoff when closing the principal subspace under the generator.
_CLOSURE_TOL = 1e-8

#: The orbit needs every quarter turn (shared with the other symmetry instruments).
_REQUIRED_TURNS = REQUIRED_TURNS


def _check_turns(params: Mapping[str, Any] | None, n_turns: int) -> None:
    meta = (params or {}).get("meta") or {}
    declared = {
        alias: tuple(meta[alias]["turns"])
        for alias in ("train", "test")
        if isinstance(meta.get(alias), Mapping) and meta[alias].get("turns") is not None
    }
    for alias, turns in declared.items():
        if turns != _REQUIRED_TURNS:
            raise ValueError(
                f"equivariance_encoder needs transformed_pairs with turns [1, 2, 3] in order; "
                f"{alias} has {list(turns)}"
            )
    if n_turns != len(_REQUIRED_TURNS):
        raise ValueError(
            f"equivariance_encoder needs the three quarter turns, got {n_turns} turn arrays"
        )


def _orbit(z: np.ndarray, z_turns: np.ndarray) -> list[np.ndarray]:
    return [z, *list(z_turns)]


def _consecutive_pairs(orbit: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    inputs = np.concatenate([orbit[j] for j in range(4)])
    targets = np.concatenate([orbit[(j + 1) % 4] for j in range(4)])
    return inputs, targets


def _fit_affine(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares `y ≈ x Aᵀ + b`; returns `(A (D, D), b (D,))`."""
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    solution, *_ = np.linalg.lstsq(x - mean_x, y - mean_y, rcond=_RCOND)
    a = solution.T
    return a, mean_y - a @ mean_x


def _principal_basis(x: np.ndarray, variance_kept: float) -> np.ndarray:
    """`U_r (D, r)`: the top principal directions of `x` covering `variance_kept` of its
    variance (at least one)."""
    centered = x - x.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    variance = singular**2
    total = variance.sum()
    if total <= 0:
        return vt[:1].T
    cumulative = np.cumsum(variance) / total
    rank = int(np.searchsorted(cumulative, variance_kept - 1e-12) + 1)
    return vt[: min(rank, len(variance))].T


def _closed_under(generator: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """An orthonormal basis of `span{U, A U, A² U, A³ U}`: the principal subspace closed under
    the quarter turn. Without the closure, a non-isometric map whose high-variance directions
    turn into low-variance ones (a pair stored as `(x, 10 y)`) is restricted to a subspace it
    leaves, and the restriction reads as zero."""
    blocks = [basis]
    for _ in range(3):
        blocks.append(generator @ blocks[-1])
    stacked = np.concatenate(blocks, axis=1)
    u, singular, _ = np.linalg.svd(stacked, full_matrices=False)
    keep = singular > _CLOSURE_TOL * singular.max()
    return u[:, keep]


def _relative(numerator: np.ndarray, denominator: np.ndarray) -> float:
    scale = float(np.linalg.norm(denominator))
    return float(np.linalg.norm(numerator)) / scale if scale > 0 else float("nan")


def _residual(target: np.ndarray, predicted: np.ndarray) -> float:
    return _relative(target - predicted, target - target.mean(axis=0))


def _spectrum(b: np.ndarray, tol: float) -> dict[str, Any]:
    eigenvalues = np.linalg.eigvals(b)
    near_i = int(np.sum(np.abs(eigenvalues - 1j) < tol))
    near_minus_i = int(np.sum(np.abs(eigenvalues + 1j) < tol))
    n_fixed = int(np.sum(np.abs(eigenvalues - 1.0) < tol))
    n_flip = int(np.sum(np.abs(eigenvalues + 1.0) < tol))
    n_rotation_pairs = min(near_i, near_minus_i)
    order = np.lexsort((eigenvalues.imag, eigenvalues.real))
    return {
        "eigenvalues_real": [float(value) for value in eigenvalues.real[order]],
        "eigenvalues_imag": [float(value) for value in eigenvalues.imag[order]],
        "n_rotation_pairs": n_rotation_pairs,
        "n_fixed": n_fixed,
        "n_flip": n_flip,
        "n_unassigned": int(len(eigenvalues) - 2 * n_rotation_pairs - n_fixed - n_flip),
        "tol": tol,
    }


def measure(
    train_z: np.ndarray,
    train_z_turns: np.ndarray,
    test_z: np.ndarray,
    test_z_turns: np.ndarray,
    *,
    params: Mapping[str, Any] | None = None,
    variance_kept: float = 0.99,
    spectrum_tol: float = 0.1,
) -> dict[str, Any]:
    """Equivariance metrics of the encoder that produced the pairs (module docstring)."""
    train_turns = np.asarray(train_z_turns, dtype=np.float64)
    test_turns = np.asarray(test_z_turns, dtype=np.float64)
    if train_turns.ndim != 3 or test_turns.ndim != 3:
        raise ValueError("z_turns arrays must be (turns, windows, dim)")
    if train_turns.shape[0] != test_turns.shape[0]:
        raise ValueError("train and test hold a different number of turns")
    if not 0.0 < variance_kept <= 1.0:
        raise ValueError("variance_kept must lie in (0, 1]")
    _check_turns(params, train_turns.shape[0])

    train_orbit = _orbit(np.asarray(train_z, dtype=np.float64), train_turns)
    test_orbit = _orbit(np.asarray(test_z, dtype=np.float64), test_turns)
    inputs, targets = _consecutive_pairs(train_orbit)
    a, b = _fit_affine(inputs, targets)
    dim = a.shape[0]

    test_inputs, test_targets = _consecutive_pairs(test_orbit)
    metrics: dict[str, Any] = {
        "turns": list(_REQUIRED_TURNS),
        "n_train_pairs": int(len(inputs)),
        "latent_dim": int(dim),
        "n_over_d": float(len(inputs) / dim),
        "generator_residual": _residual(test_targets, test_inputs @ a.T + b),
        "rel_residual": {},
        "fit_r2": {},
        "invariance_distance": {},
    }
    test_z0 = test_orbit[0]
    predicted = test_z0
    for k in _REQUIRED_TURNS:
        predicted = predicted @ a.T + b
        target = test_orbit[k]
        residual = _residual(target, predicted)
        metrics["rel_residual"][str(k)] = residual
        metrics["fit_r2"][str(k)] = 1.0 - residual**2
        metrics["invariance_distance"][str(k)] = _relative(
            target - test_z0, test_z0 - test_z0.mean(axis=0)
        )

    principal = _principal_basis(np.concatenate(train_orbit), variance_kept)
    basis = _closed_under(a, principal)
    rank = basis.shape[1]
    identity = np.eye(rank)
    restricted = basis.T @ a @ basis
    metrics.update(
        {
            "principal_rank": int(principal.shape[1]),
            "subspace_rank": rank,
            "variance_kept": variance_kept,
            "orth_defect": float(
                np.linalg.norm(restricted.T @ restricted - identity) / np.sqrt(rank)
            ),
            "h_order": float(
                np.linalg.norm(np.linalg.matrix_power(restricted, 4) - identity) / np.sqrt(rank)
            ),
            "spectrum": _spectrum(restricted, spectrum_tol),
        }
    )
    return metrics
