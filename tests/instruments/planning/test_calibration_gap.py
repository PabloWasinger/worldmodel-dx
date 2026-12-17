"""Known-answer tests for `planning/calibration_gap` (design.md "Contracts", decisions 1, 5, 9;
spec `planning-instruments`: "Calibration gap", "Contract check and controls"; tasks.md 3.1).
Red phase: `measure` does not exist yet (task 1.1's docstring-only skeleton), so every test
below fails at collection with `ImportError` until task 3.2 implements it.

**The contract this file pins down for task 3.2.** `calibration_gap/measure.py`'s own skeleton
docstring (task 1.1) already fixes the headline shape: ``measure(fixed_pool) -> {selector:
{"rho_predicted_mean", "rho_real_latent_mean", "calibration_gap_mean", "spearman_mean",
"selection_regret_median", "oracle_best_rank_percentile_median",
"selector_best_final_success_rate"}}``. `test_selection_availability.py`'s own module
docstring works out the shared `generalize-runner-dispatch`/contract-check convention this
instrument grows too: `measure` gains keyword-only `protocol: str | None = None`, `goal_offset:
int | None = None` and `params: dict[str, Any] | None = None` beyond the bare `fixed_pool` the
skeleton names, checked at `params["meta"]["plans"]["contract"]` (design decision 1) -- the same
"plans" artifact alias every planning instrument shares.

**Where the `fixed_pool` field names come from.** Same provenance chain
`test_selection_availability.py` traces for `adaptive`: `mpc/audit.py::score_calibration`/
`score_scsa`'s own keyword arguments (`predicted_costs`, `real_latent_costs`, `task_costs`,
`selector_costs`, `truth.final_costs`, `truth.final_success`, `WMDX_LEGACY_REPO` at `2e5abcb`)
and `mpc/evaluation.py::_fixed_payload`'s own "arrays" dict, which
`mpc/artifacts.py::write_evaluation_artifacts` serializes verbatim into `fixed_pool.npz` and
`core/artifacts/plans/legacy.py::import_v3_artifact` stores unchanged under the `fixed_pool.*`
prefix: `task_final_costs` (per-candidate true cost, shaped `(n_episodes, n_candidates)`),
`final_success` (per-candidate, same shape) and, per selector name, `f"{selector}
_predicted_costs"`/`f"{selector}_real_costs"` (`legacy.py::_validate_candidate_arrays`'s own
`name.endswith("_predicted_costs")`/`name.endswith("_real_costs")` check, ported verbatim, is
exactly how an instrument is meant to discover which selectors a `fixed_pool` group carries).
Design.md's contract needs no `official_success`/`task_best_costs`/`actions`: `score_calibration`
never reads them and `score_scsa`'s own use of `official_success` (`n_official_successful`) has
no counterpart among the design's seven per-selector output keys, so `_fixed_pool()` below omits
both.

**A documented, out-of-scope gap.** This repository's *native* `producer.py::
_produce_fixed_pool` currently writes a narrower, single-selector `fixed_pool.*` group --
`episode_ids`/`actions`/`selector_costs`/`oracle_costs` only, no per-selector `_predicted_costs`/
`_real_costs` split, no `task_final_costs`, no `final_success` -- so `calibration_gap`, like
`selection_availability`, is presently only exercisable end to end on *imported* v3 bundles, the
same shape of gap already documented there and tracked in `progress.md` for task 4.0/4.2.
`producer.py`/`execution.py` are outside this task's protected-surface allowance; not resolved
here.

**Which legacy tests this ports.** Task 3.1 names `test_calibration_gap_localizes_rollout_error`
from `tests/test_mpc_audit.py`, ported directly below as
`test_ported_calibration_gap_localizes_rollout_error` -- `score_calibration`'s own call shape
collapses onto one selector's one-episode row. `score_scsa`'s own selection/ranking machinery
(the `selection_regret`/`oracle_best_rank_percentile`/`selector_best_final_success` trio) has no
single named legacy test of its own (it is exercised only inside
`test_fixed_pool_scores_every_selector_on_identical_actions_and_endpoints`, an
integration-shaped test over `FixedPoolAuditor` that needs a live rollout/selector
bank/simulator -- out of a pure instrument's reach);
`test_selection_regret_and_oracle_rank_percentile_use_the_median_across_episodes` below instead
pins `score_scsa`'s formulas directly from hand-built per-episode arrays, the same translation
`test_selection_availability.py` performs for `score_adaptive_pool`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from worldmodel_dx.instruments.planning.calibration_gap.measure import measure
from worldmodel_dx.instruments.planning.calibration_gap.report import report


def _fixed_pool(
    *,
    task_final_costs: list[list[float]],
    final_success: list[list[bool]],
    **selector_costs: tuple[list[list[float]], list[list[float]]],
) -> dict[str, np.ndarray]:
    """One hand-built `fixed_pool` dict: `task_final_costs`/`final_success` (module docstring)
    plus, per selector, a `(predicted, real)` pair passed as a keyword named after the
    selector -- e.g. `_fixed_pool(..., latent_mse=(predicted, real))` builds
    `latent_mse_predicted_costs`/`latent_mse_real_costs`, mirroring how `_validate_candidate_
    arrays` (module docstring) discovers selector names from the array keys themselves.
    """
    task_array = np.asarray(task_final_costs, dtype=np.float64)
    fixed_pool: dict[str, np.ndarray] = {
        "candidate_ids": np.tile(np.arange(task_array.shape[1]), (task_array.shape[0], 1)),
        "task_final_costs": task_array,
        "final_success": np.asarray(final_success, dtype=bool),
    }
    for name, (predicted, real) in selector_costs.items():
        fixed_pool[f"{name}_predicted_costs"] = np.asarray(predicted, dtype=np.float64)
        fixed_pool[f"{name}_real_costs"] = np.asarray(real, dtype=np.float64)
    return fixed_pool


def _meta(*, protocol: str = "v3", goal_offset: int = 24) -> dict[str, Any]:
    """Mirrors `test_selection_availability.py::_meta`."""
    return {
        "meta": {
            "plans": {"contract": {"protocol": protocol, "task": {"goal_offset": goal_offset}}}
        }
    }


def test_ported_calibration_gap_localizes_rollout_error() -> None:
    """Port of `test_calibration_gap_localizes_rollout_error` (module docstring): one selector,
    one episode, three candidates. `real_latent_costs` tracks `task_final_costs` exactly
    (`rho_real_latent_mean == 1.0`) while `predicted_costs` ranks them almost backwards
    (`rho_predicted_mean == -0.5`) -- the origin's own numbers, unchanged by the aggregation
    over a single episode row. `spearman_mean` (from `score_scsa`, computed over the same
    `(predicted_costs, task_final_costs)` pair `score_calibration`'s own `rho_predicted` reduces)
    is numerically identical to `rho_predicted_mean` here, since both origins score the same
    selector cost array against the same task costs.
    """
    fixed_pool = _fixed_pool(
        task_final_costs=[[0.0, 1.0, 2.0]],
        final_success=[[True, False, False]],
        latent_mse=([[2.0, 0.0, 1.0]], [[0.0, 1.0, 2.0]]),
    )

    result = measure(fixed_pool)

    report = result["latent_mse"]
    assert report["rho_real_latent_mean"] == pytest.approx(1.0)
    assert report["rho_predicted_mean"] == pytest.approx(-0.5)
    assert report["calibration_gap_mean"] == pytest.approx(1.5)
    assert report["spearman_mean"] == pytest.approx(-0.5)


def test_equal_predicted_and_real_costs_give_zero_gap() -> None:
    """Spec `planning-instruments`, "Calibration gap" > "Zero gap and reference": "predicted
    costs equal real-latent costs ... THEN the gap is 0." `predicted`/`real` are the identical
    array here, so `rho_predicted_mean == rho_real_latent_mean` regardless of their actual
    value (both reduce the same `(costs, task_final_costs)` pair) -- `calibration_gap_mean`
    collapses to exactly 0.
    """
    fixed_pool = _fixed_pool(
        task_final_costs=[[0.3, 1.8, 0.9]],
        final_success=[[True, False, False]],
        cost=([[0.5, 2.0, 1.0]], [[0.5, 2.0, 1.0]]),
    )

    result = measure(fixed_pool)

    assert result["cost"]["calibration_gap_mean"] == pytest.approx(0.0)


def test_result_is_keyed_by_selector_name() -> None:
    """Design.md's own contract shape: `measure(fixed_pool) -> {selector: {...}}`, one entry
    per selector the `fixed_pool` array group carries, each entry the full seven-key report.
    Two selectors here, `latent_mse` and `cosine`, with deliberately different predicted
    rankings, prove `measure` reports both rather than picking one.
    """
    fixed_pool = _fixed_pool(
        task_final_costs=[[0.0, 1.0]],
        final_success=[[True, False]],
        latent_mse=([[0.0, 1.0]], [[0.0, 1.0]]),
        cosine=([[1.0, 0.0]], [[1.0, 0.0]]),
    )

    result = measure(fixed_pool)

    assert set(result) == {"latent_mse", "cosine"}
    assert set(result["latent_mse"]) == {
        "rho_predicted_mean",
        "rho_real_latent_mean",
        "calibration_gap_mean",
        "spearman_mean",
        "selection_regret_median",
        "oracle_best_rank_percentile_median",
        "selector_best_final_success_rate",
        "spearman_status",
        "rho_real_latent_status",
        "calibration_gap_status",
    }


def test_selection_regret_and_oracle_rank_percentile_use_the_median_across_episodes() -> None:
    """Port of `score_scsa`'s own selection/ranking formulas (module docstring), pinned across
    three episodes so the aggregation is a real median, not a one-row coincidence. The selector
    always ranks candidate 0 cheapest (`predicted_costs=[0.0, 1.0]` every episode); the oracle
    (`argmin(task_final_costs)`) agrees only in episode 1 -- per-episode regret is `[0.0, 1.0,
    5.0]` (median `1.0`, distinct from the mean `2.0`) and the oracle rank percentile is
    `[0.0, 100.0, 100.0]` (median `100.0`); the selector's own pick (candidate 0) only succeeds
    in episode 1, so `selector_best_final_success_rate == 1/3`.
    """
    fixed_pool = _fixed_pool(
        task_final_costs=[[0.0, 1.0], [3.0, 2.0], [9.0, 4.0]],
        final_success=[[True, False], [False, True], [False, True]],
        cost=([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]),
    )

    result = measure(fixed_pool)

    report = result["cost"]
    assert report["selection_regret_median"] == pytest.approx(1.0)
    assert report["oracle_best_rank_percentile_median"] == pytest.approx(100.0)
    assert report["selector_best_final_success_rate"] == pytest.approx(1 / 3)


def test_selector_best_final_success_rate_is_zero_when_the_pick_fails() -> None:
    """The selector ranks candidate 0 cheapest, but the true oracle (candidate 1, the only one
    that succeeds) ranks dead last by the selector's own cost -- `selector_best_final_success_
    rate == 0.0` despite an available success existing, and `oracle_best_rank_percentile_median
    == 100.0` names exactly how badly the selector missed it.
    """
    fixed_pool = _fixed_pool(
        task_final_costs=[[2.0, 0.5]],
        final_success=[[False, True]],
        cost=([[0.0, 1.0]], [[0.0, 1.0]]),
    )

    result = measure(fixed_pool)

    report = result["cost"]
    assert report["selector_best_final_success_rate"] == pytest.approx(0.0)
    assert report["oracle_best_rank_percentile_median"] == pytest.approx(100.0)
    assert report["selection_regret_median"] == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cost_predicted_costs", [[np.nan, 1.0]]),
        ("cost_predicted_costs", [[np.inf, 1.0]]),
        ("cost_real_costs", [[0.0, np.inf]]),
        ("task_final_costs", [[0.0, np.nan]]),
        ("cost_real_costs", [[0.0]]),
        ("task_final_costs", [[0.0]]),
        ("final_success", [[True]]),
        ("candidate_ids", [[0, 0]]),
        ("candidate_ids", [[0]]),
    ],
)
def test_rejects_nonfinite_or_misaligned_candidate_pool(
    field: str, value: list[list[float]] | list[list[bool]]
) -> None:
    fixed_pool = _fixed_pool(
        task_final_costs=[[0.0, 1.0]],
        final_success=[[True, False]],
        cost=([[0.0, 1.0]], [[0.0, 1.0]]),
    )
    fixed_pool[field] = np.asarray(value)

    with pytest.raises(ValueError, match="finite|shape|candidate|identity|aligned"):
        measure(fixed_pool)


@pytest.mark.parametrize("field", ["final_success"])
def test_rejects_nonboolean_candidate_success_mask(field: str) -> None:
    fixed_pool = _fixed_pool(
        task_final_costs=[[0.0, 1.0]],
        final_success=[[True, False]],
        cost=([[0.0, 1.0]], [[0.0, 1.0]]),
    )
    fixed_pool[field] = np.array([[1, 0]], dtype=np.int64)

    with pytest.raises(ValueError, match="boolean"):
        measure(fixed_pool)


def test_constant_rank_inputs_report_undefined_correlation_reason() -> None:
    fixed_pool = _fixed_pool(
        task_final_costs=[[0.0, 1.0]],
        final_success=[[True, False]],
        cost=([[1.0, 1.0]], [[0.0, 1.0]]),
    )

    result = measure(fixed_pool)["cost"]

    assert result["spearman_mean"] is None
    assert result["calibration_gap_mean"] is None
    assert result["spearman_status"] == "undefined_constant_input"
    assert result["calibration_gap_status"] == "undefined_constant_input"
    assert "undefined_constant_input" in report({"cost": result})


def test_refuses_an_artifact_with_a_mismatched_goal_offset() -> None:
    """Spec `planning-instruments`, "Contract check and controls" > "Wrong contract" -- the
    same requirement `test_selection_availability.py::
    test_refuses_an_artifact_with_a_mismatched_goal_offset` checks, over this instrument's own
    `measure`.
    """
    fixed_pool = _fixed_pool(
        task_final_costs=[[0.0, 1.0]],
        final_success=[[True, False]],
        cost=([[0.0, 1.0]], [[0.0, 1.0]]),
    )
    params = _meta(protocol="v3", goal_offset=24)

    with pytest.raises(ValueError, match="goal_offset"):
        measure(fixed_pool, protocol="v3", goal_offset=99, params=params)


def test_refuses_an_artifact_with_a_mismatched_protocol() -> None:
    """Same requirement as above, over `protocol` rather than `task.goal_offset`."""
    fixed_pool = _fixed_pool(
        task_final_costs=[[0.0, 1.0]],
        final_success=[[True, False]],
        cost=([[0.0, 1.0]], [[0.0, 1.0]]),
    )
    params = _meta(protocol="v3", goal_offset=24)

    with pytest.raises(ValueError, match="protocol"):
        measure(fixed_pool, protocol="v2", goal_offset=24, params=params)
