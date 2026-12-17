"""`measure(adaptive) -> {"candidate_available_official_rate",
"candidate_available_final_rate", "argmin_final_success_rate",
"refined_mean_final_success_rate", "spearman_final_mean", "argmin_regret_median",
"refined_mean_regret_median", "oracle_best_rank_percentile_median", "n_replans",
"selection_failure_fraction"}` (design.md "Contracts"): a pure function over the `adaptive`
array of a `plans` artifact, porting `score_adaptive_pool` and its summary from
`mpc/audit.py` at `2e5abcb` (WMDX_LEGACY_REPO). Spearman comes from
`instruments/_common/ranking.py`, ported from `mpc/diagnostics.py`, not scipy (design.md
decision 5). `selection_failure_fraction` is derived: `1 - argmin_final_success_rate /
candidate_available_final_rate` when availability is positive, else undefined (design.md
decision 4). Refuses arrays produced under a contract with another `protocol` or
`goal_offset` than its own parameters (design.md decision 1).

Imports no model, no environment, no Hydra.

Skeleton by task 1.1; implemented by task 3.2 (spec `planning-instruments`: "Selection versus
availability").
"""

from __future__ import annotations

from typing import Any

import numpy as np

from worldmodel_dx.instruments._common.contracts import (
    boolean_candidate_matrix,
    boolean_episode_vector,
    check_contract,
    finite_candidate_matrix,
    finite_episode_vector,
    validate_candidate_ids,
)
from worldmodel_dx.instruments._common.ranking import (
    finite_spearman,
    oracle_best_rank_percentile,
    rank_order,
)


def _score_replan(
    *,
    selector_costs: np.ndarray,
    final_costs: np.ndarray,
    official_success: np.ndarray,
    final_success: np.ndarray,
    refined_mean_final_cost: float,
    refined_mean_final_success: bool,
    comparable_audit: bool,
) -> dict[str, Any]:
    """One replan's row, scored the way `mpc/audit.py::score_adaptive_pool` scores one
    audited pool: the selector's own argmin against the pool's true-best candidate, plus
    where the truly-best candidate landed in the selector's own ranking.
    """
    order = rank_order(selector_costs)
    argmin_index = int(order[0])
    oracle_index = int(np.argmin(final_costs))
    pool_best = float(final_costs.min())
    return {
        "any_official_successful": bool(official_success.any()),
        "any_final_successful": bool(final_success.any()),
        "spearman_final": finite_spearman(selector_costs, final_costs),
        "oracle_best_rank_percentile": oracle_best_rank_percentile(order, oracle_index),
        "argmin_final_success": bool(final_success[argmin_index]),
        "refined_mean_final_success": bool(refined_mean_final_success),
        "argmin_regret": float(final_costs[argmin_index] - pool_best),
        "refined_mean_regret": (
            float(refined_mean_final_cost - pool_best) if comparable_audit else None
        ),
        "legacy_unmatched_refined_mean_regret": float(refined_mean_final_cost - pool_best),
    }


def _validate_audit_contract(
    adaptive: dict[str, np.ndarray], *, n_replans: int, n_candidates: int
) -> bool:
    """Validate comparable audit evidence; return False only for legacy arrays without it."""
    horizon_names = {
        "requested_horizons",
        "refined_mean_evaluated_horizons",
        "candidate_evaluated_horizons",
        "receding_prefix_horizons",
        "audit_reducers",
    }
    physical_names = {
        "refined_mean_actions",
        "actions",
        "action_block_sizes",
        "refined_mean_realized_action_lengths",
        "candidate_realized_action_lengths",
    }
    # ``actions`` predates comparable audit evidence in imported v3 artifacts. Its presence
    # alone therefore remains legacy; any new evidence marker requires the whole contract.
    new_markers = horizon_names | physical_names - {"actions"}
    if not (new_markers & adaptive.keys()):
        return False
    if not horizon_names <= adaptive.keys():
        raise ValueError("comparable audit horizon and reducer metadata must be complete")
    if not physical_names <= adaptive.keys():
        raise ValueError("comparable audit action evidence must be complete")

    requested = np.asarray(adaptive["requested_horizons"])
    mean = np.asarray(adaptive["refined_mean_evaluated_horizons"])
    candidates = np.asarray(adaptive["candidate_evaluated_horizons"])
    prefix = np.asarray(adaptive["receding_prefix_horizons"])
    reducers = np.asarray(adaptive["audit_reducers"]).astype(str)
    action_blocks = np.asarray(adaptive["action_block_sizes"])
    if (
        requested.shape != (n_replans,)
        or mean.shape != (n_replans,)
        or candidates.shape != (n_replans, n_candidates)
        or prefix.shape != (n_replans,)
        or reducers.shape != (n_replans,)
        or action_blocks.shape != (n_replans,)
    ):
        raise ValueError("comparable audit horizon and reducer metadata are misaligned")
    for values in (requested, mean, candidates, prefix, action_blocks):
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("comparable audit horizons and action blocks must be integers")
    if (
        np.any(requested < 1)
        or np.any(prefix < 1)
        or np.any(prefix > requested)
        or np.any(action_blocks < 1)
        or not np.array_equal(mean, requested)
        or not np.array_equal(candidates, np.broadcast_to(requested[:, None], candidates.shape))
        or np.any(reducers != "terminal_distance")
    ):
        raise ValueError("comparable audit horizon and reducer metadata do not match")

    try:
        candidate_actions = np.asarray(adaptive["actions"], dtype=np.float64)
        mean_actions = np.asarray(adaptive["refined_mean_actions"], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("comparable audit action evidence must be numeric") from exc
    mean_realized = np.asarray(adaptive["refined_mean_realized_action_lengths"])
    candidate_realized = np.asarray(adaptive["candidate_realized_action_lengths"])
    if (
        candidate_actions.ndim != 4
        or candidate_actions.shape[:2] != (n_replans, n_candidates)
        or mean_actions.ndim != 3
        or mean_actions.shape[0] != n_replans
        or mean_actions.shape[2] != candidate_actions.shape[3]
        or mean_actions.shape[1] != candidate_actions.shape[2]
        or mean_realized.shape != (n_replans,)
        or candidate_realized.shape != (n_replans, n_candidates)
    ):
        raise ValueError("comparable audit action evidence is misaligned or truncated")
    if not np.all(np.isfinite(candidate_actions)) or not np.all(np.isfinite(mean_actions)):
        raise ValueError("comparable audit action evidence must be finite")
    requested_action_lengths = requested * action_blocks
    if not np.all(candidate_actions.shape[2] == requested_action_lengths) or not np.all(
        mean_actions.shape[1] == requested_action_lengths
    ):
        raise ValueError("comparable audit action evidence does not cover the requested horizon")
    for values in (mean_realized, candidate_realized):
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("comparable audit realized action lengths must be integers")
    if (
        np.any(mean_realized < 0)
        or np.any(candidate_realized < 0)
        or np.any(mean_realized > requested_action_lengths)
        or np.any(candidate_realized > requested_action_lengths[:, None])
    ):
        raise ValueError("comparable audit action evidence: realized lengths exceed request")
    return True


def measure(
    adaptive: dict[str, np.ndarray],
    *,
    protocol: str | None = None,
    goal_offset: int | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Selection versus availability: how often *some* candidate in the audited pool
    succeeded (availability) against how often the selector's own pick (the argmin of its
    predicted cost) and the CEM-refined mean candidate succeeded, plus the rank correlation
    of predicted against true cost and the derived selection-failure fraction (design
    decision 4).
    """
    check_contract(
        params,
        protocol=protocol,
        goal_offset=goal_offset,
        instrument_name="selection_availability",
    )

    selector_costs = finite_candidate_matrix(adaptive["selector_costs"], name="selector_costs")
    n_replans, n_candidates = selector_costs.shape
    expected_shape = (n_replans, n_candidates)
    final_costs = finite_candidate_matrix(adaptive["final_costs"], name="final_costs")
    if final_costs.shape != expected_shape:
        raise ValueError("final_costs must align with selector_costs candidate identities")
    official_success = boolean_candidate_matrix(
        adaptive["official_success"], name="official_success", shape=expected_shape
    )
    final_success = boolean_candidate_matrix(
        adaptive["final_success"], name="final_success", shape=expected_shape
    )
    candidate_ids = validate_candidate_ids(adaptive["candidate_ids"], shape=expected_shape)
    del candidate_ids  # Validation proves the shared candidate axis before any ranking.
    refined_mean_final_cost = finite_episode_vector(
        adaptive["refined_mean_final_cost"], name="refined_mean_final_cost", length=n_replans
    )
    refined_mean_final_success = boolean_episode_vector(
        adaptive["refined_mean_final_success"],
        name="refined_mean_final_success",
        length=n_replans,
    )

    comparable_audit = _validate_audit_contract(
        adaptive, n_replans=n_replans, n_candidates=n_candidates
    )
    reports = [
        _score_replan(
            selector_costs=selector_costs[i],
            final_costs=final_costs[i],
            official_success=official_success[i],
            final_success=final_success[i],
            refined_mean_final_cost=float(refined_mean_final_cost[i]),
            refined_mean_final_success=bool(refined_mean_final_success[i]),
            comparable_audit=comparable_audit,
        )
        for i in range(n_replans)
    ]

    spearman_values = [r["spearman_final"] for r in reports if r["spearman_final"] is not None]
    if not n_replans:
        spearman_status = "unavailable_no_replans"
    elif not spearman_values:
        spearman_status = "undefined_constant_input"
    elif len(spearman_values) < n_replans:
        spearman_status = "partially_undefined_constant_input"
    else:
        spearman_status = "defined"
    candidate_available_final_rate = (
        float(np.mean([r["any_final_successful"] for r in reports])) if n_replans else 0.0
    )
    argmin_final_success_rate = (
        float(np.mean([r["argmin_final_success"] for r in reports])) if n_replans else 0.0
    )
    selection_failure_fraction = (
        1.0 - argmin_final_success_rate / candidate_available_final_rate
        if candidate_available_final_rate > 0
        else None
    )

    return {
        "candidate_available_official_rate": (
            float(np.mean([r["any_official_successful"] for r in reports])) if n_replans else 0.0
        ),
        "candidate_available_final_rate": candidate_available_final_rate,
        "argmin_final_success_rate": argmin_final_success_rate,
        "refined_mean_final_success_rate": (
            float(np.mean([r["refined_mean_final_success"] for r in reports])) if n_replans else 0.0
        ),
        "spearman_final_mean": float(np.mean(spearman_values)) if spearman_values else None,
        "spearman_status": spearman_status,
        "argmin_regret_median": (
            float(np.median([r["argmin_regret"] for r in reports])) if n_replans else None
        ),
        "refined_mean_regret_median": (
            float(np.median([r["refined_mean_regret"] for r in reports]))
            if n_replans and comparable_audit
            else None
        ),
        "refined_mean_regret_status": "comparable" if comparable_audit else "unavailable",
        "legacy_unmatched_refined_mean_regret_median": (
            float(np.median([r["legacy_unmatched_refined_mean_regret"] for r in reports]))
            if n_replans and not comparable_audit
            else None
        ),
        "legacy_unmatched_status": "descriptive" if n_replans and not comparable_audit else None,
        "oracle_best_rank_percentile_median": (
            float(np.median([r["oracle_best_rank_percentile"] for r in reports]))
            if n_replans
            else None
        ),
        "n_replans": n_replans,
        "selection_failure_fraction": selection_failure_fraction,
    }
