"""J-space solver: a clip vocabulary pulled back through a Jacobian lens, decomposed by
plain non-negative matching pursuit.

Pure torch functions with no model and no store, imported by the `jspace` units kind
(`core/model/units.py`, `add-jspace` design decision 4) and by `instruments/probing/jspace`
(design decision 3). Callers own the device: every function here runs on whatever device its
input tensors are already on.

Coefficients returned by `nonneg_matching_pursuit` are on the normalized atoms passed in. A
caller that needs coefficients on the atoms' own pre-normalization scale divides by the norms
`pullback` returns; nothing in this module does.
"""

from __future__ import annotations

import torch

#: Below this centered norm, a clip is dropped rather than normalized (spec "Clip vocabulary"):
#: normalizing it would divide by (near) zero and yield a NaN atom.
_MIN_CLIP_NORM = 1e-8


def clip_vocabulary(
    target_act: torch.Tensor, target_mean: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build the clip vocabulary: one atom per window of `target_act`, centered on
    `target_mean` and normalized to unit norm.

    Args:
        target_act: `(N, d_target)`, one row per train window's target activation at the lens
            position.
        target_mean: `(d_target,)`, the lens artifact's own `target_mean`.

    Returns:
        `U`: `(M, d_target)` kept atoms, each a centered activation divided by its own norm.
        `kept_index`: `(M,)` long tensor, the original row index of each kept atom.
        `n_dropped`: the number of rows whose centered norm fell below `1e-8` and were
            dropped rather than normalized into a NaN atom.
    """
    centered = target_act - target_mean
    norms = centered.norm(dim=-1)
    keep = norms >= _MIN_CLIP_NORM
    kept_index = torch.nonzero(keep, as_tuple=False).flatten()
    n_dropped = int((~keep).sum().item())
    U = centered[keep] / norms[keep].unsqueeze(-1)
    return U, kept_index, n_dropped


def random_vocabulary(n: int, d: int, seed: int) -> torch.Tensor:
    """Build a seeded, reproducible vocabulary of `n` unit-norm Gaussian vectors in `R^d`,
    for the matched random control (spec "Random vocabulary control").
    """
    generator = torch.Generator().manual_seed(seed)
    U = torch.randn(n, d, generator=generator)
    norms = U.norm(dim=-1, keepdim=True)
    return U / norms


def pullback(U: torch.Tensor, J: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pull vocabulary atoms back through a source's Jacobian: `V = U @ J`, rows normalized
    to unit norm; a zero row (a disconnected source's zero Jacobian) stays zero rather than
    becoming NaN.

    Args:
        U: `(N, d_target)` vocabulary atoms.
        J: `(d_target, d_source)`, the lens artifact's `jacobian.<source>`.

    Returns:
        `A`: `(N, d_source)` pulled-back atoms, each row-normalized (zero rows stay zero).
        `norms`: `(N,)`, each row's pre-normalization norm (0 for a zero row).
    """
    V = U @ J
    norms = V.norm(dim=-1)
    safe_norms = torch.where(norms > 0, norms, torch.ones_like(norms))
    A = V / safe_norms.unsqueeze(-1)
    return A, norms


def nonneg_matching_pursuit(
    x: torch.Tensor, atoms: torch.Tensor, n_atoms: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain non-negative matching pursuit, batched over `x` (spec "Non-negative matching
    pursuit"). Starting from `r = x`, for up to `n_atoms` iterations: take, per row, the atom
    with the largest inner product with the residual; stop that row once its best correlation
    is not positive; otherwise add the correlation to that atom's coefficient and subtract its
    multiple of the atom from the residual. Re-selecting an atom across iterations is allowed.

    Args:
        x: `(B, d)`.
        atoms: `(N, d)`, expected row-normalized (as `clip_vocabulary`/`pullback` produce).
        n_atoms: maximum number of iterations (and so the maximum support size per row).

    Returns:
        `coef`: `(B, N)`, non-negative.
        `residual`: `(B, d)`.
    """
    B = x.shape[0]
    N = atoms.shape[0]
    coef = torch.zeros(B, N, dtype=x.dtype, device=x.device)
    residual = x.clone()
    if N == 0:
        return coef, residual

    atoms_t = atoms.t()  # (d, N)
    active = torch.ones(B, dtype=torch.bool, device=x.device)
    for _ in range(n_atoms):
        if not active.any():
            break
        corr = residual @ atoms_t  # (B, N)
        best_corr, best_j = corr.max(dim=-1)
        positive = active & (best_corr > 0)
        if not positive.any():
            active = active & positive
            continue
        rows = torch.nonzero(positive, as_tuple=False).flatten()
        chosen_j = best_j[rows]
        chosen_corr = best_corr[rows]
        coef[rows, chosen_j] += chosen_corr
        residual[rows] = residual[rows] - chosen_corr.unsqueeze(-1) * atoms[chosen_j]
        active = active & positive

    return coef, residual


def explained_fraction(x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """`1 - Σ‖r‖² / Σ‖x‖²`, batched over the last dimension, `0` when `Σ‖x‖² = 0`."""
    x_energy = (x**2).sum(dim=-1)
    residual_energy = (residual**2).sum(dim=-1)
    safe_energy = torch.where(x_energy > 0, x_energy, torch.ones_like(x_energy))
    fraction = 1.0 - residual_energy / safe_energy
    return torch.where(x_energy > 0, fraction, torch.zeros_like(fraction))
