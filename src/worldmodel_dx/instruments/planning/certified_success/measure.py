"""`measure(episodes, *, oracle_episodes=None, screening=None, n_resamples=1000,
confidence=0.95, seed=0, params=None, protocol=None, goal_offset=None) -> {"success_rate",
"success_rate_ci", "official_success_rate", "threshold_units_median", "per_dim_final_error",
"n_episodes", "oracle_success_rate", "model_over_oracle", "screened_out", "already_solved"}`
(design.md "Contracts"): a pure function over the `episodes` array of a `plans` artifact,
porting `summarize_outcomes` and its percentile-bootstrap intervals from `mpc/metrics.py` at
`2e5abcb` (WMDX_LEGACY_REPO). Per-dimension final error is keyed by `state_layout` names from
`params["meta"]` (design.md decision 7), never a `pose_error`/`angle_error` field -- the
generic replacement for the origin's `episode_outcomes`' PushT-only pose/angle split, computed
here purely from `final_states`/`goal_states` when both are given. Refuses arrays produced
under a contract with another `protocol` or `goal_offset` than its own parameters (design.md
decision 1) and reads finite, nonnegative best criterion distances when present through the shared
accessor for native plural and legacy singular keys. This module and
`control_resolution/measure.py` reuse that accessor and the shared contract check.

Imports no model, no environment, no Hydra.

Design decision 2: "Success is `final_success` ... with `official_success` beside it;
intervals are percentile bootstraps over episodes with a seeded numpy generator; medians and
fractions keep the origin's formulas." Design decision 3: "reports the screened-out and
already-solved counts from the producer's goal screening, the oracle's success on the same
windows as the ceiling and `model_over_oracle` as the ratio."
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from worldmodel_dx.instruments._common.contracts import (
    check_contract,
    state_semantics,
    threshold_units,
)


def _clustered_bootstrap_ci(
    stat_fn: Callable[[np.ndarray], float],
    cluster_ids: np.ndarray,
    *,
    n_resamples: int,
    confidence: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Port of `probing/bootstrap.py::clustered_bootstrap_ci` (design decision 2's own
    "percentile bootstraps over episodes with a seeded numpy generator"): resamples whole
    episodes with replacement, so windows within one episode -- which the origin doesn't have
    here, episodes are already the unit -- never get treated as independent.
    """
    unique = np.unique(cluster_ids)
    members = {cluster: np.flatnonzero(cluster_ids == cluster) for cluster in unique}
    stats = []
    for _ in range(n_resamples):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([members[cluster] for cluster in sampled])
        stats.append(stat_fn(indices))
    tail = (1.0 - confidence) / 2.0
    return (
        float(np.nanquantile(stats, tail)),
        float(np.nanquantile(stats, 1.0 - tail)),
    )


def _per_dim_final_error(
    episodes: dict[str, np.ndarray],
    semantics: tuple[tuple[str, ...], tuple[str, ...]] | None,
) -> dict[str, float] | None:
    """Compute linear or shortest-circular final error from validated pure array semantics."""
    if semantics is None or not episodes:
        return None
    layout, kinds = semantics
    has_final = "final_states" in episodes
    has_goal = "goal_states" in episodes
    if not has_final and not has_goal:
        return None
    if has_final != has_goal:
        raise ValueError("final_states and goal_states must be present together")
    try:
        final_states = np.asarray(episodes["final_states"], dtype=np.float64)
        goal_states = np.asarray(episodes["goal_states"], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("state arrays must contain numeric values") from exc
    episode_ids = np.asarray(episodes["episode_ids"])
    expected_shape = (len(episode_ids), len(layout))
    if (
        final_states.shape != expected_shape
        or goal_states.shape != expected_shape
        or final_states.ndim != 2
    ):
        raise ValueError("final_states and goal_states must align with episodes and state_layout")
    if not np.all(np.isfinite(final_states)) or not np.all(np.isfinite(goal_states)):
        raise ValueError("state arrays must contain only finite values")
    if len(episode_ids) == 0:
        return None

    delta = final_states - goal_states
    for index, kind in enumerate(kinds):
        if kind == "angle":
            delta[:, index] = (delta[:, index] + np.pi) % (2.0 * np.pi) - np.pi
    errors = np.abs(delta)
    return {name: float(errors[:, index].mean()) for index, name in enumerate(layout)}


def measure(
    episodes: dict[str, np.ndarray],
    *,
    oracle_episodes: dict[str, np.ndarray] | None = None,
    screening: dict[str, Any] | None = None,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    params: dict[str, Any] | None = None,
    protocol: str | None = None,
    goal_offset: int | None = None,
    certification: dict[str, Any] | None = None,
    consumer_run_id: str | None = None,
    random_policy_episodes: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Certified success: final-state success (the env criterion, `final_success`) as the
    headline rate, `official_success` (any-time) beside it, both with the graded
    `threshold_units_median`, plus the oracle ceiling, the model-over-oracle ratio and the
    producer's goal-screening counts when given.
    """
    check_contract(
        params, protocol=protocol, goal_offset=goal_offset, instrument_name="certified_success"
    )

    episode_ids = np.asarray(episodes["episode_ids"])
    official_success = np.asarray(episodes["official_success"], dtype=bool)
    final_success = np.asarray(episodes["final_success"], dtype=bool)
    threshold_units_arr = threshold_units(episodes)
    n = len(final_success)
    if threshold_units_arr is not None and len(threshold_units_arr) != n:
        raise ValueError("best criterion distances must align with success arrays by episode")

    final_success_float = final_success.astype(np.float64)
    success_rate = float(final_success_float.mean()) if n else 0.0
    official_success_rate = float(official_success.mean()) if n else 0.0

    success_rate_ci: list[float] | None = None
    if n:
        rng = np.random.default_rng(seed)
        success_rate_ci = list(
            _clustered_bootstrap_ci(
                lambda idx: float(np.mean(final_success_float[idx])),
                episode_ids,
                n_resamples=n_resamples,
                confidence=confidence,
                rng=rng,
            )
        )

    oracle_success_rate: float | None = None
    model_over_oracle: float | None = None
    if oracle_episodes is not None:
        oracle_final = np.asarray(oracle_episodes["final_success"], dtype=bool)
        oracle_success_rate = float(oracle_final.mean()) if len(oracle_final) else 0.0
        model_over_oracle = success_rate / oracle_success_rate if oracle_success_rate else None

    screened_out = screening.get("screened_out") if screening is not None else None
    already_solved = screening.get("already_solved") if screening is not None else None

    semantics = state_semantics(params)
    per_dim_final_error = _per_dim_final_error(episodes, semantics)
    if semantics is None:
        per_dim_final_error_status = "unavailable_state_semantics"
    elif per_dim_final_error is None:
        per_dim_final_error_status = "unavailable_state_arrays"
    else:
        per_dim_final_error_status = "defined"

    result = {
        "success_rate": success_rate,
        "success_rate_ci": success_rate_ci,
        "official_success_rate": official_success_rate,
        "threshold_units_median": (
            float(np.median(threshold_units_arr)) if threshold_units_arr is not None and n else None
        ),
        "per_dim_final_error": per_dim_final_error,
        "per_dim_final_error_status": per_dim_final_error_status,
        "n_episodes": n,
        "oracle_success_rate": oracle_success_rate,
        "model_over_oracle": model_over_oracle,
        "screened_out": screened_out,
        "already_solved": already_solved,
    }
    meta = (params or {}).get("meta", {})
    plans_meta = meta.get("plans", {}) if isinstance(meta, dict) else {}
    if certification is not None or "certification_contract" in plans_meta:
        from worldmodel_dx.instruments._common.planning_certification import (
            evaluate_planning_evidence,
        )

        evidence = evaluate_planning_evidence(
            episodes,
            controls={
                **({"oracle": oracle_episodes} if oracle_episodes is not None else {}),
                **(
                    {"random_policy": random_policy_episodes}
                    if random_policy_episodes is not None
                    else {}
                ),
            },
            params=params,
            certification=certification,
            consumer_run_id=consumer_run_id or (params or {}).get("consumer_run_id"),
        )
        result.update(evidence)
    return result
