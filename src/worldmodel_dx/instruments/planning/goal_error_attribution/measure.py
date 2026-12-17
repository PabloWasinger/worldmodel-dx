"""`measure(plans_episodes, lens_jacobian, test_task_episodes, test_goal_latent,
test_rollout_latent, *, readout_param, readout_standardization, groups=None, n_resamples=1000,
confidence=0.95, seed=0, random_subspace=False, shuffle_success=False) -> {"sites": {site:
{"groups": {group: {"solved_mean", "failed_mean", "difference", "difference_ci", "auroc"}, ...,
"remainder": {...}}}, ...}, "groups": {name: [indices]}, "n_episodes", "n_solved", "n_failed"}`
(design.md decisions 1, 3, 4; `specs/lens-diagnosis/spec.md` "Goal error decomposed on state
directions", "Solved against failed", "Groups").

A pure function over arrays: imports no model, no
environment, no Hydra. Parameter names match the runner's own alias/group naming
(`core/runner/run.py::_named_arrays`): `plans_episodes` is the `plans` alias's dot-grouped
`episodes.*` dict (`episode_ids`, `final_success`); `lens_jacobian` is the `lens` alias's
dot-grouped `jacobian.<source>` dict, one `(d_target, d_source)` matrix per source site;
`test_task_episodes`/`test_goal_latent`/`test_rollout_latent` are the `test` alias's own
horizon-activations arrays (`core/artifacts/activations.py::output_schema`'s task-window
branch); `readout_param`/`readout_standardization` are the `readout` alias's dot-grouped
`param.*`/`standardization.*` dicts, folded to a raw-unit linear head by the shared
`_common/lenses.py::linear_head_from_arrays` -- never a second implementation of that fold.

Design decision 1: for episode `e` and source site `l`, `g_l = J_lᵀ (ẑ_H - z_goal)`, restated
as the row-vector product `(ẑ_H - z_goal) @ J_l` (`J_l` stored `(d_target, d_source)`, the same
orientation `_common/lenses.py::jacobian_transport` applies as `(h - mean) @ J.T`). A group
`G`'s directions are `[J_lᵀ w_k]_{k∈G}`, restated the same way as `W[G] @ J_l`, `W` the head's
raw-unit weight (`out_dim, d_source` after the pull-back). The latent-space reference is one
more "site" alongside every real source, with `J = I`: `g = ẑ_H - z_goal` and the directions
are `W` itself, never transported. Each group's orthonormal basis is the left singular vectors
of its stacked directions above a relative tolerance (design.md decision 1: "a rank-revealing
QR (or SVD with a tolerance)") -- SVD is used here because norm-invariant span projection is
all either construction gives, and it needs no pivoting logic. The remainder is `1 - |P_all
g|²/|g|²` (`P_all` the union of every declared group's directions), the Pythagorean identity
for an orthogonal projection standing in for a second, redundant projection of `g - P_all g`
directly.

Design decision 4: solved is `plans_episodes["final_success"]`; per site and group, the mean
fraction over solved and over failed episodes, their difference (failed minus solved) with an
episode-clustered bootstrap interval (`_common/bootstrap.py::clustered_bootstrap_ci`, one
cluster per episode since there is exactly one window per episode here), and the AUROC of
failure from the fraction. No shared AUROC helper exists yet in `_common`
(`instruments/_common/probes.py`, `_common/lenses.py` -- neither defines one), so `_auroc_of_
failure` below is a small local Mann-Whitney-rank helper; issue #114 tracks promoting it to
`_common` if a second instrument needs it (design.md decision 4). A class with zero episodes
degrades to `None` for the difference, its interval and the AUROC, never a raised error
(spec.md "All solved").

Design decision 3: the episode join checks `plans_episodes["episode_ids"]` against
`test_task_episodes` in order, before any array shape is otherwise touched, and fails naming
the first differing position (spec.md "Episodes must join").

Design decision 5: `random_subspace`/`shuffle_success` are the flags `controls.py`'s own
`random_subspace`/`shuffled_success` functions flip (the same "a bare flag control" pattern
`probing/jacobian_lens/controls.py::random_transport` uses for its own `random_control`).
`random_subspace` replaces every site's whole `(out_dim, d_source)` pulled-back-directions
matrix with a seeded Gaussian matrix of the same shape -- independent Gaussian rows are
generically full rank, so every group's own directions keep the same count ("equal rank",
spec.md "Controls") without this function tracking each group's rank separately.
`shuffle_success` permutes the `solved` array with a `seed`-derived generator, leaving every
other array (including episode identity) untouched.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.stats import rankdata

from worldmodel_dx.instruments._common.bootstrap import clustered_bootstrap_ci
from worldmodel_dx.instruments._common.lenses import linear_head_from_arrays


def _check_episode_join(episode_ids: np.ndarray, task_episodes: np.ndarray) -> None:
    """Refuse arrays whose episodes differ, naming the first mismatch (design.md decision 3;
    spec.md "Episodes must join")."""
    if len(episode_ids) != len(task_episodes):
        raise ValueError(
            "plans episodes and lens task episodes have different counts: "
            f"{len(episode_ids)} != {len(task_episodes)}"
        )
    mismatches = np.flatnonzero(episode_ids != task_episodes)
    if mismatches.size:
        first = int(mismatches[0])
        raise ValueError(
            "plans episode ids differ from the lens task episodes at position "
            f"{first}: plans has {episode_ids[first]!r}, lens has {task_episodes[first]!r}"
        )


def _out_dim_from_vector(vector_length: int, in_dim: int) -> int:
    """The head's own `out_dim`, solved algebraically from `param.vector`'s length and
    `in_dim` (`vector_length == out_dim * in_dim + out_dim`) -- this instrument has no
    `readout_test_pred` array (unlike `probing/jacobian_lens/measure.py`) to read `out_dim`
    from directly."""
    if in_dim <= 0:
        raise ValueError(f"in_dim must be positive, got {in_dim}")
    if vector_length % (in_dim + 1) != 0:
        raise ValueError(
            f"readout param.vector has {vector_length} entries, not divisible by "
            f"in_dim + 1 = {in_dim + 1}"
        )
    return vector_length // (in_dim + 1)


def _resolve_groups(groups: Mapping[str, Any] | None, out_dim: int) -> dict[str, list[int]]:
    """`groups`, validated against the head's own `out_dim` (design.md "Groups"; spec.md
    "Groups"): default one group per output, named by its index; an index outside `[0,
    out_dim)` raises naming it."""
    if groups is None:
        return {str(i): [i] for i in range(out_dim)}
    resolved: dict[str, list[int]] = {}
    for name, indices in groups.items():
        index_list = [int(index) for index in indices]
        for index in index_list:
            if index < 0 or index >= out_dim:
                raise ValueError(
                    f"group {name!r} names head output index {index}, outside "
                    f"[0, {out_dim}) of the head's {out_dim} output(s)"
                )
        resolved[name] = index_list
    return resolved


def _site_directions(weight: np.ndarray, jacobian: np.ndarray | None) -> np.ndarray:
    """`(out_dim, d_source)`, one pulled-back direction `J_lᵀ w_k` per row -- `weight @
    jacobian` restates `J_lᵀ w_k` for every row `w_k` at once (module docstring), or `weight`
    itself when `jacobian` is `None` (the latent-space reference, `J = I`)."""
    if jacobian is None:
        return weight
    return weight @ jacobian


def _site_goal_error(delta: np.ndarray, jacobian: np.ndarray | None) -> np.ndarray:
    """`(n_episodes, d_source)`, `g_l = J_lᵀ (ẑ_H - z_goal)` per episode, restated as `delta @
    jacobian` (module docstring), or `delta` itself when `jacobian` is `None`."""
    if jacobian is None:
        return delta
    return delta @ jacobian


def _random_directions(shape: tuple[int, int], *, site_index: int, seed: int) -> np.ndarray:
    """Seeded Gaussian directions of `shape`, for `controls.py::random_subspace` (design.md
    decision 5): one independent Gaussian row per head output, in the site's own source
    space -- generically full rank, so every group built from these rows keeps its own
    directions' rank. Seeded by `(seed, site_index)` so every site gets its own, reproducible
    substitute."""
    rng = np.random.default_rng((seed, site_index))
    return rng.normal(size=shape)


def _orthonormal_basis(directions: np.ndarray, *, tol: float = 1e-8) -> np.ndarray:
    """`(d_source, rank)` orthonormal basis for the column space of `directions` (`d_source,
    k`), via SVD above a relative tolerance (module docstring: "SVD ... needs no pivoting
    logic")."""
    if directions.shape[1] == 0:
        return np.zeros((directions.shape[0], 0))
    u, s, _vt = np.linalg.svd(directions, full_matrices=False)
    if s.size == 0 or s[0] <= 0:
        return np.zeros((directions.shape[0], 0))
    rank = int(np.sum(s > tol * s[0]))
    return u[:, :rank]


def _fraction_from_basis(g: np.ndarray, basis: np.ndarray, norm_sq: np.ndarray) -> np.ndarray:
    """`|P_G g|² / |g|²` per episode, `P_G` the orthogonal projection onto `basis`'s span
    (design.md decision 1). A zero-norm `g` reads as fraction `0` rather than `nan` -- no
    scenario exercises it, so this only avoids a division warning."""
    if basis.shape[1] == 0:
        projected_sq = np.zeros(g.shape[0])
    else:
        coeffs = g @ basis
        projected_sq = np.sum(coeffs**2, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = np.where(norm_sq > 0, projected_sq / norm_sq, 0.0)
    return fraction


def _auroc_of_failure(fraction: np.ndarray, solved: np.ndarray) -> float | None:
    """The AUROC of `solved`'s complement (failure) from `fraction`, by the Mann-Whitney rank
    formula -- `None` when either class is empty (module docstring; spec.md "Solved against
    failed")."""
    failed_mask = ~solved
    n_pos = int(failed_mask.sum())
    n_neg = int(solved.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(fraction)
    rank_sum_pos = float(ranks[failed_mask].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _class_stats(
    fraction: np.ndarray,
    solved: np.ndarray,
    episode_ids: np.ndarray,
    *,
    n_resamples: int,
    confidence: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """One group's or the remainder's own reported stats (design.md decision 4): the mean
    fraction over solved and over failed episodes, their difference with an episode-clustered
    bootstrap interval, and the AUROC of failure -- all three of the last absent when either
    class is empty."""
    failed_mask = ~solved
    n_solved = int(solved.sum())
    n_failed = int(failed_mask.sum())
    solved_mean = float(fraction[solved].mean()) if n_solved else None
    failed_mean = float(fraction[failed_mask].mean()) if n_failed else None

    difference: float | None = None
    difference_ci: list[float] | None = None
    auroc: float | None = None
    if n_solved and n_failed:
        assert solved_mean is not None and failed_mean is not None
        difference = failed_mean - solved_mean

        def _diff_stat(indices: np.ndarray) -> float:
            resampled_fraction = fraction[indices]
            resampled_solved = solved[indices]
            if not resampled_solved.any() or resampled_solved.all():
                return float("nan")
            return float(
                resampled_fraction[~resampled_solved].mean()
                - resampled_fraction[resampled_solved].mean()
            )

        difference_ci = list(
            clustered_bootstrap_ci(
                _diff_stat,
                episode_ids,
                n_resamples=n_resamples,
                confidence=confidence,
                rng=rng,
            )
        )
        auroc = _auroc_of_failure(fraction, solved)

    return {
        "solved_mean": solved_mean,
        "failed_mean": failed_mean,
        "difference": difference,
        "difference_ci": difference_ci,
        "auroc": auroc,
    }


def measure(
    plans_episodes: Mapping[str, np.ndarray],
    lens_jacobian: Mapping[str, np.ndarray],
    test_task_episodes: np.ndarray,
    test_goal_latent: np.ndarray,
    test_rollout_latent: np.ndarray,
    *,
    readout_param: Mapping[str, np.ndarray],
    readout_standardization: Mapping[str, np.ndarray],
    groups: Mapping[str, Any] | None = None,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    random_subspace: bool = False,
    shuffle_success: bool = False,
) -> dict[str, Any]:
    episode_ids = np.asarray(plans_episodes["episode_ids"])
    task_episodes = np.asarray(test_task_episodes)
    _check_episode_join(episode_ids, task_episodes)

    solved = np.asarray(plans_episodes["final_success"], dtype=bool)
    rng = np.random.default_rng(seed)
    if shuffle_success:
        solved = rng.permutation(solved)

    goal_latent = np.asarray(test_goal_latent, dtype=np.float64)
    rollout_latent = np.asarray(test_rollout_latent, dtype=np.float64)
    delta = rollout_latent - goal_latent
    in_dim = delta.shape[-1]

    vector = np.asarray(readout_param["vector"], dtype=np.float64)
    out_dim = _out_dim_from_vector(vector.shape[0], in_dim)
    weight, _bias = linear_head_from_arrays(
        vector,
        mean=readout_standardization["mean"],
        std=readout_standardization["std"],
        in_dim=in_dim,
        out_dim=out_dim,
    )

    resolved_groups = _resolve_groups(groups, out_dim)
    all_indices = sorted({index for indices in resolved_groups.values() for index in indices})

    ordered_sites: list[tuple[str, np.ndarray | None]] = [("latent", None)]
    ordered_sites += [
        (name, np.asarray(lens_jacobian[name], dtype=np.float64)) for name in sorted(lens_jacobian)
    ]

    sites_out: dict[str, Any] = {}
    for site_index, (site_name, jacobian) in enumerate(ordered_sites):
        directions = _site_directions(weight, jacobian)
        if random_subspace:
            directions = _random_directions(directions.shape, site_index=site_index, seed=seed)
        g = _site_goal_error(delta, jacobian)
        norm_sq = np.sum(g**2, axis=-1)

        groups_out: dict[str, Any] = {}
        for name, indices in resolved_groups.items():
            basis = _orthonormal_basis(directions[indices].T)
            fraction = _fraction_from_basis(g, basis, norm_sq)
            groups_out[name] = _class_stats(
                fraction,
                solved,
                episode_ids,
                n_resamples=n_resamples,
                confidence=confidence,
                rng=rng,
            )

        basis_all = _orthonormal_basis(directions[all_indices].T)
        fraction_all = _fraction_from_basis(g, basis_all, norm_sq)
        groups_out["remainder"] = _class_stats(
            1.0 - fraction_all,
            solved,
            episode_ids,
            n_resamples=n_resamples,
            confidence=confidence,
            rng=rng,
        )
        sites_out[site_name] = {"groups": groups_out}

    return {
        "sites": sites_out,
        "groups": resolved_groups,
        "n_episodes": int(len(episode_ids)),
        "n_solved": int(solved.sum()),
        "n_failed": int((~solved).sum()),
    }
