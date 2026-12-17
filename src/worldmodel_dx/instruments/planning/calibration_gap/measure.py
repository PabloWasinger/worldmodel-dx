"""`measure(fixed_pool) -> {selector: {"rho_predicted_mean", "rho_real_latent_mean",
"calibration_gap_mean", "spearman_mean", "selection_regret_median",
"oracle_best_rank_percentile_median", "selector_best_final_success_rate"}}` (design.md
"Contracts"): a pure function over the `fixed_pool` array of a `plans` artifact, porting
`score_calibration` and `score_scsa` from `mpc/audit.py` at `2e5abcb` (WMDX_LEGACY_REPO).
Spearman comes from `instruments/_common/ranking.py` (design.md decision 5). Refuses arrays
produced under a contract with another `protocol` or `goal_offset` than its own parameters
(design.md decision 1).

Imports no model, no environment, no Hydra.

Skeleton by task 1.1; implemented by task 3.2 (spec `planning-instruments`: "Calibration
gap").
"""

from __future__ import annotations

from typing import Any

import numpy as np

from worldmodel_dx.instruments._common.contracts import (
    boolean_candidate_matrix,
    check_contract,
    finite_candidate_matrix,
    validate_candidate_ids,
)
from worldmodel_dx.instruments._common.ranking import (
    finite_spearman,
    oracle_best_rank_percentile,
    rank_order,
)

_PREDICTED_SUFFIX = "_predicted_costs"
_REAL_SUFFIX = "_real_costs"


def _selector_names(fixed_pool: dict[str, np.ndarray]) -> list[str]:
    """Discover selector names from the array keys themselves (module docstring; ported from
    `legacy.py::_validate_candidate_arrays`'s own `name.endswith("_predicted_costs")` /
    `name.endswith("_real_costs")` check): every key ending in `_predicted_costs` names a
    selector, and its matching `_real_costs` key is required.
    """
    names = sorted(
        key[: -len(_PREDICTED_SUFFIX)] for key in fixed_pool if key.endswith(_PREDICTED_SUFFIX)
    )
    missing = [name for name in names if f"{name}{_REAL_SUFFIX}" not in fixed_pool]
    orphaned = [
        key[: -len(_REAL_SUFFIX)]
        for key in fixed_pool
        if key.endswith(_REAL_SUFFIX)
        and f"{key[: -len(_REAL_SUFFIX)]}{_PREDICTED_SUFFIX}" not in fixed_pool
    ]
    if missing or orphaned:
        raise ValueError(
            f"fixed_pool selector cost arrays are incomplete: missing real={missing}, "
            f"missing predicted={orphaned}"
        )
    if any(not name for name in names):
        raise ValueError("fixed_pool selector names must be nonempty")
    return names


def _score_episode(
    *,
    predicted_costs: np.ndarray,
    real_costs: np.ndarray,
    task_final_costs: np.ndarray,
    final_success: np.ndarray,
) -> dict[str, Any]:
    """One episode's shared candidate pool, scored the way `mpc/audit.py::score_scsa` scores
    a selector's own pick against the pool's true-best candidate, and the way
    `score_calibration` compares the selector's predicted ranking to the ranking it would
    have gotten from the real (rather than predicted) terminal latents.
    """
    order = rank_order(predicted_costs)
    selected = int(order[0])
    oracle_index = int(np.argmin(task_final_costs))
    pool_best = float(task_final_costs.min())
    rho_predicted = finite_spearman(predicted_costs, task_final_costs)
    rho_real = finite_spearman(real_costs, task_final_costs)
    gap = None if rho_predicted is None or rho_real is None else rho_real - rho_predicted
    return {
        "rho_predicted": rho_predicted,
        "rho_real_latent": rho_real,
        "calibration_gap": gap,
        "spearman": rho_predicted,
        "selection_regret": float(task_final_costs[selected] - pool_best),
        "oracle_best_rank_percentile": oracle_best_rank_percentile(order, oracle_index),
        "selector_best_final_success": bool(final_success[selected]),
    }


def _mean_of_defined(values: list[float | None]) -> float | None:
    defined = [value for value in values if value is not None]
    return float(np.mean(defined)) if defined else None


def _correlation_status(n_rows: int, defined: list[float | None]) -> str:
    if not n_rows:
        return "unavailable_no_episodes"
    if not defined:
        return "undefined_constant_input"
    if len(defined) < n_rows:
        return "partially_undefined_constant_input"
    return "defined"


def measure(
    fixed_pool: dict[str, np.ndarray],
    *,
    protocol: str | None = None,
    goal_offset: int | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calibration gap: per selector, how much of its rank correlation with true cost comes
    from the model's own terminal-latent prediction rather than from the selector's ranking
    formula itself -- `rho_real_latent` (real terminal latents) minus `rho_predicted`
    (predicted terminal latents), plus the SCSA report (`score_scsa`) of the selector's own
    pick against the shared pool.
    """
    check_contract(
        params, protocol=protocol, goal_offset=goal_offset, instrument_name="calibration_gap"
    )

    task_final_costs = finite_candidate_matrix(
        fixed_pool["task_final_costs"], name="task_final_costs"
    )
    n_episodes, n_candidates = task_final_costs.shape
    expected_shape = (n_episodes, n_candidates)
    final_success = boolean_candidate_matrix(
        fixed_pool["final_success"], name="final_success", shape=expected_shape
    )
    validate_candidate_ids(fixed_pool["candidate_ids"], shape=expected_shape)

    result: dict[str, Any] = {}
    for name in _selector_names(fixed_pool):
        predicted_costs = finite_candidate_matrix(
            fixed_pool[f"{name}{_PREDICTED_SUFFIX}"], name=f"{name}_predicted_costs"
        )
        real_costs = finite_candidate_matrix(
            fixed_pool[f"{name}{_REAL_SUFFIX}"], name=f"{name}_real_costs"
        )
        if predicted_costs.shape != expected_shape or real_costs.shape != expected_shape:
            raise ValueError(
                f"selector {name!r} candidate costs must align with candidate identities"
            )
        reports = [
            _score_episode(
                predicted_costs=predicted_costs[i],
                real_costs=real_costs[i],
                task_final_costs=task_final_costs[i],
                final_success=final_success[i],
            )
            for i in range(n_episodes)
        ]
        predicted_defined = [r["rho_predicted"] for r in reports if r["rho_predicted"] is not None]
        real_defined = [r["rho_real_latent"] for r in reports if r["rho_real_latent"] is not None]
        gap_defined = [r["calibration_gap"] for r in reports if r["calibration_gap"] is not None]
        correlation_status = _correlation_status(n_episodes, predicted_defined)
        real_correlation_status = _correlation_status(n_episodes, real_defined)
        gap_status = _correlation_status(n_episodes, gap_defined)
        result[name] = {
            "rho_predicted_mean": _mean_of_defined([r["rho_predicted"] for r in reports]),
            "rho_real_latent_mean": _mean_of_defined([r["rho_real_latent"] for r in reports]),
            "calibration_gap_mean": _mean_of_defined([r["calibration_gap"] for r in reports]),
            "spearman_mean": _mean_of_defined([r["spearman"] for r in reports]),
            "spearman_status": correlation_status,
            "rho_real_latent_status": real_correlation_status,
            "calibration_gap_status": gap_status,
            "selection_regret_median": (
                float(np.median([r["selection_regret"] for r in reports])) if n_episodes else None
            ),
            "oracle_best_rank_percentile_median": (
                float(np.median([r["oracle_best_rank_percentile"] for r in reports]))
                if n_episodes
                else None
            ),
            "selector_best_final_success_rate": (
                float(np.mean([r["selector_best_final_success"] for r in reports]))
                if n_episodes
                else 0.0
            ),
        }
    return result
