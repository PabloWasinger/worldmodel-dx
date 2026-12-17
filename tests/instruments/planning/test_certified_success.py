"""Known-answer tests for `planning/certified_success` (design.md "Contracts", decisions 1-3,
7; spec `planning-instruments`: "Certified success", "Contract check and controls"; tasks.md
2.1). Red phase: `measure` does not exist yet (task 1.1's docstring-only skeleton), so every
test below fails at collection with `ImportError` until task 2.2 implements it.

**The contract this file pins down for task 2.2.** `certified_success/measure.py`'s own
skeleton docstring (task 1.1) already fixes the headline shape: ``measure(episodes, *,
oracle_episodes=None, screening=None, n_resamples, confidence, seed) -> {"success_rate",
"success_rate_ci", "official_success_rate", "threshold_units_median", "per_dim_final_error",
"n_episodes", "oracle_success_rate", "model_over_oracle", "screened_out", "already_solved"}``.
Two things that shape leaves open are exactly what this file's own known answers settle:

1. **Where the per-dimension names and the contract-to-check-against come from.** Task 2.1's
   own wording -- "per dimension by `state_layout` name from `params["meta"]`" -- is the
   `generalize-runner-dispatch` convention (design.md there, decision 6): the runner supplies a
   `params` dict carrying `meta` (an alias to the artifact's own `meta.json`, which already
   holds `contract` -- `producer.py`'s own `meta = {"contract": contract.to_dict(), ...}`).
   `measure` therefore grows one more keyword-only argument beyond the four the skeleton
   already names: `params: dict[str, Any] | None = None`, read as `params["meta"]
   ["state_layout"]` (a tuple of names) and `params["meta"]["plans"]["contract"]` (the
   artifact's own
   `EvaluationContract.to_dict()`, `plans/contracts.py`). Two more keyword-only arguments name
   what *this* instrument call expects, per design decision 1 ("an instrument refuses arrays
   produced under a contract with another `protocol` or `goal_offset` **than its parameters
   name**"): `protocol: str | None = None` and `goal_offset: int | None = None`. Both default
   to `None` (no check) so the other known-answer tests below, which are not about the contract
   check, do not have to fabricate one.

2. **What "the adapter's `criterion_distance`" means for a *pure* instrument.** Design decision
   7 defines `threshold_units` as "the adapter's `criterion_distance`" -- but project rules
   instruments.md` forbids `measure.py` from importing an environment at all, and neither
   `state_layout` (names only) nor `state_kinds` (`linear`/`angle` labels only, task 4.0) carry
   the per-world numeric scale `criterion_distance` needs (`SyntheticWorldAdapter.
   criterion_distance`: object distance over `self.world.config.success_tolerance`, a
   simulator-config number). So that scalar is data the instrument *receives*, already reduced
   by whichever producer-side code called the adapter, exactly as `legacy.py`'s own
   `_REQUIRED_EPISODE_FIELDS` already requires it of every closed_loop `episodes` payload:
   `{"episode_ids", "official_success", "final_success", "best_criterion_distance",
   "final_criterion_distance"}` (`core/artifacts/plans/legacy.py`, ported from the origin's own
   v3 schema, unmodified by this change). This file's `episodes["best_criterion_distance"]` is
   that same field -- `threshold_units_median` is its median, not something `measure`
   recomputes from raw states. What *is* left for `measure` to compute purely from arrays is the
   **per-dimension final error**: `abs(final_states[:, i] - goal_states[:, i])` averaged over
   episodes, keyed by `state_layout[i]` -- generic across worlds, needing no threshold scale,
   and replacing the origin's PushT-only `pose_error`/`angle_error` split (design decision 7:
   "never a pose or angle error named in the instrument").

**Which legacy tests this ports, and why not all of them.** Task 2.1 names two: `test_mpc_v1.
py::test_outcomes_use_the_env_criterion` and `test_mpc_audit.py::test_trace_truth_*`, "where
they concern reductions".

- `test_outcomes_use_the_env_criterion` asserted that a state `POS_THRESHOLD/2` away grades to
  `0.5` and one `POS_THRESHOLD*3` away grades to `3.0` -- i.e. the graded score is exactly
  `criterion_distance`, boundary at `1.0`. Under this design that computation itself has moved
  to the producer side (point 2 above); what a pure `measure` can still pin is the *aggregation*
  over already-graded distances -- `test_threshold_units_median_reflects_the_env_criterion`
  below reuses the same two numbers (`0.5`, `3.0`) as `best_criterion_distance` directly.
- `test_trace_truth_separates_anytime_and_final_success` is the one `test_trace_truth_*` test
  that "concerns reductions": official (any-time) success can hold while final success does
  not, and the two costs (`best_cost`, `final_cost`) differ accordingly. That distinction is
  exactly `certified_success`'s own `success_rate` (from `final_success`) versus
  `official_success_rate` (from `official_success`) split (design decision 2), ported below as
  `test_official_and_final_success_diverge_like_trace_truth`.
- `test_trace_truth_uses_both_pose_and_angle_thresholds` is **not** ported: it is a test of how
  `criterion_distance` itself is computed (pose L2 combined with wrapped angle error, both
  PushT-specific), which by point 2 above is producer/adapter territory this pure instrument
  never touches.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from worldmodel_dx.core.artifacts.plans.contracts import certification_contract_from_mapping
from worldmodel_dx.instruments._common.planning_certification import _paired_gate
from worldmodel_dx.instruments.planning.certified_success.measure import measure
from worldmodel_dx.instruments.planning.certified_success.report import report


def _episodes(
    *,
    official_success: list[bool],
    final_success: list[bool],
    best_criterion_distance: list[float],
    episode_ids: list[int] | None = None,
    final_states: list[list[float]] | None = None,
    goal_states: list[list[float]] | None = None,
) -> dict[str, np.ndarray]:
    """One hand-built `episodes` dict: the fields `legacy.py::_REQUIRED_EPISODE_FIELDS` always
    carries (`episode_ids`, `official_success`, `final_success`, `best_criterion_distance`),
    plus `final_states`/`goal_states` only where a test needs `per_dim_final_error` (module
    docstring, point 2) -- kept optional so the other tests stay minimal.
    """
    official = np.asarray(official_success, dtype=bool)
    episodes: dict[str, np.ndarray] = {
        "episode_ids": np.arange(len(official)) if episode_ids is None else np.asarray(episode_ids),
        "official_success": official,
        "final_success": np.asarray(final_success, dtype=bool),
        "best_criterion_distance": np.asarray(best_criterion_distance, dtype=np.float64),
    }
    if final_states is not None:
        episodes["final_states"] = np.asarray(final_states, dtype=np.float64)
    if goal_states is not None:
        episodes["goal_states"] = np.asarray(goal_states, dtype=np.float64)
    return episodes


def _meta(*, protocol: str = "v3", goal_offset: int = 24) -> dict[str, Any]:
    """A minimal `params` dict whose `params["meta"]["plans"]["contract"]` is shaped like
    `EvaluationContract.to_dict()` (`core/artifacts/plans/contracts.py`) but carries only the
    two fields design decision 1 checks -- `protocol` and `task.goal_offset` -- so the
    contract-refusal tests below do not have to fabricate a planner/task contract this
    instrument never reads.
    """
    return {
        "meta": {
            "plans": {"contract": {"protocol": protocol, "task": {"goal_offset": goal_offset}}}
        }
    }


def test_all_success_gives_success_rate_one_with_a_degenerate_interval() -> None:
    """Spec `planning-instruments`, "Certified success" > "Known answer and reference": "an
    all-success episodes array is measured ... [gives] success 1 with a degenerate interval."
    Every episode below succeeds both officially and at the final state, so a percentile
    bootstrap over a constant array has to collapse to a point, regardless of `n_resamples` or
    `seed` (module docstring's own contract leaves the CI algorithm to task 2.2; this only
    pins the property any correct percentile bootstrap has on constant data).
    """
    episodes = _episodes(
        official_success=[True, True, True, True, True],
        final_success=[True, True, True, True, True],
        best_criterion_distance=[0.1, 0.2, 0.05, 0.3, 0.15],
    )

    result = measure(episodes, n_resamples=200, confidence=0.95, seed=0)

    assert result["success_rate"] == pytest.approx(1.0)
    assert result["official_success_rate"] == pytest.approx(1.0)
    assert result["n_episodes"] == 5
    ci = result["success_rate_ci"]
    assert len(ci) == 2
    assert ci[0] == pytest.approx(1.0)
    assert ci[1] == pytest.approx(1.0)
    # No oracle, no screening artifact was given: nothing to report for either (module
    # docstring point 1; the skeleton's own key list keeps them in the dict regardless).
    assert result["oracle_success_rate"] is None
    assert result["model_over_oracle"] is None
    assert result["screened_out"] is None
    assert result["already_solved"] is None
    # No `params`/`final_states`/`goal_states` given: nothing to key by `state_layout` either.
    assert result["per_dim_final_error"] is None


def test_best_criterion_distances_must_align_with_success_arrays() -> None:
    episodes = _episodes(
        official_success=[False], final_success=[False, True], best_criterion_distance=[1.0]
    )
    with pytest.raises(ValueError, match="best criterion distances must align"):
        measure(episodes, n_resamples=20, confidence=0.95, seed=0)


def test_threshold_units_median_reflects_the_env_criterion() -> None:
    """Port of `test_mpc_v1.py::test_outcomes_use_the_env_criterion` (module docstring): the
    origin graded a state `POS_THRESHOLD/2` from goal at `0.5` and one `POS_THRESHOLD*3` away
    at `3.0`, both below/above the `1.0` success boundary respectively. This design receives
    those same two threshold-unit numbers directly as `best_criterion_distance` (module
    docstring, point 2) rather than recomputing them from raw states; what `measure` itself
    contributes is the median aggregation `threshold_units_median` names.
    """
    episodes = _episodes(
        official_success=[True, False],
        final_success=[True, False],
        best_criterion_distance=[0.5, 3.0],
    )

    result = measure(episodes, n_resamples=200, confidence=0.95, seed=0)

    assert result["threshold_units_median"] == pytest.approx(1.75)
    assert result["success_rate"] == pytest.approx(0.5)
    assert result["official_success_rate"] == pytest.approx(0.5)
    assert result["n_episodes"] == 2


def test_official_and_final_success_diverge_like_trace_truth() -> None:
    """Port of `test_mpc_audit.py::test_trace_truth_separates_anytime_and_final_success`
    "where [it] concern[s] reductions" (module docstring's own account of which
    `test_trace_truth_*` case applies): the origin's episode dipped below the criterion
    mid-trajectory (official/any-time success) and drifted back out by the final step (final
    success false), with `best_cost=0.5` and `final_cost=1.5`. `certified_success` reports
    that same split as two separate rates rather than one `TraceTruth` (design decision 2:
    "Success is `final_success` ... with `official_success` beside it") -- `success_rate` (from
    `final_success`) must read the failure, `official_success_rate` (from `official_success`)
    must still read the any-time success, and `threshold_units_median` must reflect the best
    (lower) cost, not the final one.
    """
    episodes = _episodes(
        official_success=[True],
        final_success=[False],
        best_criterion_distance=[0.5],
    )

    result = measure(episodes, n_resamples=200, confidence=0.95, seed=0)

    assert result["success_rate"] == pytest.approx(0.0)
    assert result["official_success_rate"] == pytest.approx(1.0)
    assert result["threshold_units_median"] == pytest.approx(0.5)


def test_per_dim_final_error_is_keyed_by_state_layout_with_no_pose_or_angle_field() -> None:
    """Design decision 7: "a per-dimension final error keyed by `state_layout` names ... never
    a pose or angle error named in the instrument." Two episodes, two named dims: dim `x` ends
    `1.0` and `3.0` away from goal (mean `2.0`), dim `y` ends `2.0` and `0.0` away (mean `1.0`).
    `state_layout` reaches `measure` through `params["meta"]` (module docstring, point 1).
    """
    episodes = _episodes(
        official_success=[False, False],
        final_success=[False, False],
        best_criterion_distance=[1.0, 3.0],
        final_states=[[1.0, 2.0], [3.0, 0.0]],
        goal_states=[[0.0, 0.0], [0.0, 0.0]],
    )
    params = {
        "meta": {
            "plans": {
                "state_layout": ("x", "y"),
                "state_kinds": ("linear", "linear"),
            }
        }
    }

    result = measure(episodes, n_resamples=200, confidence=0.95, seed=0, params=params)

    assert result["per_dim_final_error"] == pytest.approx({"x": 2.0, "y": 1.0})
    assert result["per_dim_final_error_status"] == "defined"
    assert "per_dim_final_error_status\tdefined" in report(result)
    assert "pose_error" not in result
    assert "angle_error" not in result


def test_per_dim_final_error_uses_shortest_circular_angle_distance() -> None:
    episodes = _episodes(
        official_success=[False, False],
        final_success=[False, False],
        best_criterion_distance=[1.0, 1.0],
        final_states=[[np.pi - 0.1, 2.0], [-np.pi + 0.1, -2.0]],
        goal_states=[[-np.pi + 0.1, 0.0], [np.pi - 0.1, 0.0]],
    )
    params = {
        "meta": {
            "plans": {
                "state_layout": ("heading", "x"),
                "state_kinds": ("angle", "linear"),
            }
        }
    }

    result = measure(episodes, n_resamples=20, confidence=0.95, seed=0, params=params)

    assert result["per_dim_final_error"] == pytest.approx({"heading": 0.2, "x": 2.0})


def test_per_dim_final_error_is_unavailable_without_state_kinds() -> None:
    episodes = _episodes(
        official_success=[False],
        final_success=[False],
        best_criterion_distance=[1.0],
        final_states=[[1.0, 2.0]],
        goal_states=[[0.0, 0.0]],
    )
    params = {"meta": {"plans": {"state_layout": ("x", "y")}}}

    result = measure(episodes, n_resamples=20, confidence=0.95, seed=0, params=params)

    assert result["per_dim_final_error"] is None
    assert result["per_dim_final_error_status"] == "unavailable_state_semantics"
    assert "per_dim_final_error_status\tunavailable_state_semantics" in report(result)


@pytest.mark.parametrize(
    ("layout", "kinds"),
    [
        (("heading", "x"), ("angle",)),
        (("heading", "x"), ("angle", "quaternion")),
        (("heading", "heading"), ("angle", "linear")),
    ],
)
def test_per_dim_final_error_rejects_malformed_state_semantics(
    layout: tuple[str, ...], kinds: tuple[str, ...]
) -> None:
    episodes = _episodes(
        official_success=[False],
        final_success=[False],
        best_criterion_distance=[1.0],
        final_states=[[1.0, 2.0]],
        goal_states=[[0.0, 0.0]],
    )
    params = {"meta": {"plans": {"state_layout": layout, "state_kinds": kinds}}}

    with pytest.raises(ValueError, match="state_layout|state_kinds"):
        measure(episodes, n_resamples=20, confidence=0.95, seed=0, params=params)


def test_per_dim_final_error_rejects_unhashable_state_kind() -> None:
    episodes = _episodes(
        official_success=[False],
        final_success=[False],
        best_criterion_distance=[1.0],
        final_states=[[1.0]],
        goal_states=[[0.0]],
    )
    params = {"meta": {"plans": {"state_layout": ("x",), "state_kinds": (["linear"],)}}}

    with pytest.raises(ValueError, match="state_kinds"):
        measure(episodes, n_resamples=20, confidence=0.95, seed=0, params=params)


def test_per_dim_final_error_rejects_misaligned_or_nonfinite_state_arrays() -> None:
    episodes = _episodes(
        official_success=[False, False],
        final_success=[False, False],
        best_criterion_distance=[1.0, 1.0],
        final_states=[[1.0, 2.0], [np.nan, 3.0]],
        goal_states=[[0.0, 0.0], [0.0, 0.0]],
    )
    params = {
        "meta": {
            "plans": {
                "state_layout": ("x", "y"),
                "state_kinds": ("linear", "linear"),
            }
        }
    }

    with pytest.raises(ValueError, match="state|finite"):
        measure(episodes, n_resamples=20, confidence=0.95, seed=0, params=params)


def test_oracle_ceiling_and_model_over_oracle_ratio() -> None:
    """Design decision 3: "the oracle's success on the same windows as the ceiling and
    `model_over_oracle` as the ratio." Model succeeds on half its four episodes; the oracle
    (same contract, `mode: control`, `selector: oracle`, decision 9) succeeds on three of the
    same four, the ceiling `model_over_oracle` reads the model's rate against.
    """
    episodes = _episodes(
        official_success=[True, True, False, False],
        final_success=[True, True, False, False],
        best_criterion_distance=[0.2, 0.4, 1.5, 2.0],
    )
    oracle_episodes = _episodes(
        official_success=[True, True, True, False],
        final_success=[True, True, True, False],
        best_criterion_distance=[0.1, 0.2, 0.3, 1.1],
    )

    result = measure(
        episodes, oracle_episodes=oracle_episodes, n_resamples=200, confidence=0.95, seed=0
    )

    assert result["success_rate"] == pytest.approx(0.5)
    assert result["oracle_success_rate"] == pytest.approx(0.75)
    assert result["model_over_oracle"] == pytest.approx(0.5 / 0.75)


def test_screening_counts_pass_through_from_metadata() -> None:
    """Design decision 3: "reports the screened-out and already-solved counts from the
    producer's goal screening." `screening` is the producer's own tally (`goals.py::
    select_goal_windows`'s origin, `screened_out`/`already_solved` counters -- module docstring
    of `goals.py` notes this repository's port dropped the counters themselves, not their
    consumer's contract) -- `measure` reports the two counts it is handed, unchanged.
    """
    episodes = _episodes(
        official_success=[True],
        final_success=[True],
        best_criterion_distance=[0.1],
    )

    result = measure(
        episodes,
        screening={"screened_out": 12, "already_solved": 3},
        n_resamples=200,
        confidence=0.95,
        seed=0,
    )

    assert result["screened_out"] == 12
    assert result["already_solved"] == 3


def test_refuses_an_artifact_with_a_mismatched_goal_offset() -> None:
    """Spec `planning-instruments`, "Contract check and controls" > "Wrong contract": "an
    artifact with another goal offset is passed THEN the instrument raises naming the contract
    field." `params["meta"]["plans"]["contract"]` names `task.goal_offset=24` (module
    docstring, point 1); this call expects `99`.
    """
    episodes = _episodes(
        official_success=[True], final_success=[True], best_criterion_distance=[0.1]
    )
    params = _meta(protocol="v3", goal_offset=24)

    with pytest.raises(ValueError, match="goal_offset"):
        measure(episodes, protocol="v3", goal_offset=99, params=params)


def test_missing_best_criterion_distance_degrades_to_none_instead_of_raising() -> None:
    """Round-2 review finding: native `produce_plans` closed-loop output does not yet persist
    `best_criterion_distance` (`core/artifacts/plans/execution.py`'s `ClosedLoopEvaluator`
    computes it locally via `adapter.criterion_distance` but discards it; only an *imported* v3
    bundle enforces the field, `legacy.py::_REQUIRED_EPISODE_FIELDS`). `measure` must not raise
    `KeyError` on a natively produced closed_loop episodes array that omits it -- every
    threshold-derived quantity degrades to `None`, an explicit precondition instead of a crash,
    while the success rates (from `official_success`/`final_success`, which the native producer
    always writes) still compute.
    """
    episodes = {
        "episode_ids": np.arange(3),
        "official_success": np.array([True, False, True], dtype=bool),
        "final_success": np.array([True, False, True], dtype=bool),
    }

    result = measure(episodes, n_resamples=200, confidence=0.95, seed=0)

    assert result["success_rate"] == pytest.approx(2 / 3)
    assert result["official_success_rate"] == pytest.approx(2 / 3)
    assert result["n_episodes"] == 3
    assert result["threshold_units_median"] is None


def test_refuses_an_artifact_with_a_mismatched_protocol() -> None:
    """Same requirement as above, over `protocol` rather than `task.goal_offset` -- design
    decision 1 names both fields explicitly ("another `protocol` or `goal_offset`")."""
    episodes = _episodes(
        official_success=[True], final_success=[True], best_criterion_distance=[0.1]
    )
    params = _meta(protocol="v3", goal_offset=24)

    with pytest.raises(ValueError, match="protocol"):
        measure(episodes, protocol="v2", goal_offset=24, params=params)


def _native_certification_params(
    *,
    ids: list[str] | None = None,
    certification: dict[str, Any] | None = None,
    uncertainty_seed: int = 0,
) -> dict[str, Any]:
    import hashlib

    from worldmodel_dx.core.artifacts.identity import canonical_json_bytes
    from worldmodel_dx.core.artifacts.plans.contracts import certification_contract_from_mapping

    selected = ["task-a", "task-b"] if ids is None else ids
    profile = certification or {"evidence_target": "certification"}
    typed = certification_contract_from_mapping(profile)
    if "uncertainty_seed" not in profile and uncertainty_seed:
        from dataclasses import replace

        typed = replace(typed, uncertainty_seed=uncertainty_seed)
    certification_record = typed.to_dict()
    screening_record = {
        "schema": "planning-goal-screening-v1",
        "split": "test",
        "stride": 1,
        "episode_cap": max(1, len(selected)),
        "visited_episodes": {"count": len(selected), "unit": "episodes", "ids": selected},
        "candidate_start_counts": [],
        "candidate_starts": {"count": 0, "unit": "candidate_starts"},
        "screened_out": {"count": 0, "unit": "candidate_starts"},
        "already_solved": {"count": 0, "unit": "candidate_starts"},
        "eligible_candidates": {"count": len(selected), "unit": "candidate_starts"},
        "selected_goals": {
            "count": len(selected),
            "unit": "goals",
            "ids": [{"episode_uid": item} for item in selected],
        },
        "not_visited_due_to_episode_cap": {"count": 0, "unit": "episodes", "ids": []},
    }
    selection_id = "sha256:" + hashlib.sha256(canonical_json_bytes(screening_record)).hexdigest()
    semantics = {
        "schema": "planning-simulation-semantics-v1",
        "env_id": "synthetic/PushWorld-v1",
        "live_execution": "observed_adapter_steps",
        "candidate_simulation": "canonical_public_state",
        "exact_live_continuation": True,
    }
    comparison = {
        "schema": "planning-comparison-v1",
        "evaluation_contract": {"protocol": "v3", "seed": 0},
        "dataset_identity": {"dataset_id": "fixture", "content_hash": "sha256:data"},
        "world": {
            "env_id": "synthetic/PushWorld-v1",
            "env_kwargs": {},
            "simulation_semantics": semantics,
        },
        "action_coordinates": {"schema": "action-coordinates-v1"},
        "criterion": {
            "id": "synthetic:criterion_distance",
            "units": "success_thresholds",
            "threshold": 1.0,
            "comparison_operator": "<",
            "success_relation": "criterion_distance < 1.0",
        },
        "taskset": {
            "selected_task_ids": selected,
            "selection_id": selection_id,
            "record": screening_record,
        },
        "rng_protocol": "episode-seed-v1",
        "effective_budget": {"episodes": len(selected), "windows": len(selected)},
        "observed_stop_policy": "success-termination-truncation-budget-v1",
        "certification": certification_record,
    }
    comparison_id = "sha256:" + hashlib.sha256(canonical_json_bytes(comparison)).hexdigest()
    import copy

    alias_meta = {
        "native_execution": True,
        "comparison": comparison,
        "comparison_id": comparison_id,
        "simulation_semantics": semantics,
        "screening": copy.deepcopy(screening_record),
        "certification_contract": certification_record,
    }
    return {
        "meta": {
            "plans": alias_meta,
            "oracle_plans": dict(alias_meta),
            "random_plans": dict(alias_meta),
        },
        "artifact_refs": {
            "oracle_plans": "artifact:oracle-fixture",
            "random_plans": "artifact:random-fixture",
        },
    }


def _paired_episodes(successes: list[bool], ids: list[str]) -> dict[str, np.ndarray]:
    result = _episodes(
        official_success=successes,
        final_success=successes,
        best_criterion_distance=[0.2] * len(successes),
        episode_ids=list(range(len(successes))),
    )
    result["task_ids"] = np.asarray(ids, dtype=str)
    return result


def test_native_certification_uses_the_paired_gate_and_real_acceptance_decision() -> None:
    ids = ["task-a", "task-b", "task-c", "task-d"]
    episodes = _paired_episodes([True, True, True, True], ids)
    oracle = _paired_episodes([True, True, True, True], ids)
    random = _paired_episodes([False, False, False, False], ids)
    contract = {
        "schema": "planning-certification-v1",
        "evidence_target": "certification",
        "claim_scope": "live_success",
        "independent_unit": "episode",
        "required_control_kinds": ["oracle", "random_policy"],
        "intentionally_unavailable": [],
        "gate_id": "paired-oracle-discrimination-v1",
        "gate_boundary": 0.0,
        "uncertainty_method": "paired_episode_bootstrap",
        "n_resamples": 1000,
        "confidence": 0.95,
        "uncertainty_seed": 17,
    }

    result = measure(
        episodes,
        oracle_episodes=oracle,
        random_policy_episodes=random,
        certification=contract,
        consumer_run_id="run:native-fixture",
        params=_native_certification_params(ids=ids, certification=contract),
    )

    assert result["gate"] == {
        "status": "passed",
        "reason": "lower_bound_above_boundary",
        "lower": 1.0,
        "upper": 1.0,
        "reference": result["comparison_id"],
    }
    assert result["eligibility"] == "certified"
    assert result["eligibility_reason"] == "native_evidence_complete"
    evidence = result["measurement_evidence"]
    assert evidence["measurement_run_id"] == "run:native-fixture"
    assert {item["run_id"] for item in evidence["controls"]} == {"run:native-fixture"}
    rendered = report(result)
    assert "eligibility\tcertified" in rendered
    assert "validity_gate\tpassed" in rendered
    assert f"comparison_id\t{result['comparison_id']}" in rendered


@pytest.mark.parametrize(
    ("oracle_success", "random_success", "expected_status", "expected_decision"),
    [
        ([True, True, True, True], [False, False, False, False], "passed", "certified"),
        ([False, False, False, False], [True, True, True, True], "failed", "invalid"),
        ([True, False, True, False], [False, True, False, True], "inconclusive", "incomplete"),
        ([True, True, False, False], [False, False, True, True], "inconclusive", "incomplete"),
        ([True, False], [False, False], "inconclusive", "incomplete"),
        ([True], [False], "unavailable", "incomplete"),
    ],
)
def test_paired_gate_maps_positive_negative_crossing_and_singleton_through_acceptance(
    oracle_success: list[bool],
    random_success: list[bool],
    expected_status: str,
    expected_decision: str,
) -> None:
    ids = [f"task-{index}" for index in range(len(oracle_success))]
    episodes = _paired_episodes([True] * len(ids), ids)
    oracle = _paired_episodes(oracle_success, ids)
    random = _paired_episodes(random_success, ids)
    contract = {
        "schema": "planning-certification-v1",
        "evidence_target": "certification",
        "claim_scope": "live_success",
        "independent_unit": "episode",
        "required_control_kinds": ["oracle", "random_policy"],
        "intentionally_unavailable": [],
        "gate_id": "paired-oracle-discrimination-v1",
        "gate_boundary": 0.0,
        "uncertainty_method": "paired_episode_bootstrap",
        "n_resamples": 1000,
        "confidence": 0.95,
        "uncertainty_seed": 0,
    }

    result = measure(
        episodes,
        oracle_episodes=oracle,
        random_policy_episodes=random,
        certification=contract,
        consumer_run_id="run:gate-fixture",
        params=_native_certification_params(ids=ids),
    )

    assert result["gate"]["status"] == expected_status
    assert result["eligibility"] == expected_decision
    if expected_status == "unavailable":
        assert result["gate"]["lower"] is None
        assert result["gate"]["upper"] is None
    else:
        assert result["gate"]["lower"] <= result["gate"]["upper"]


def test_empty_cohort_is_incomplete_without_fabricating_measurement_evidence(monkeypatch) -> None:
    from worldmodel_dx.instruments._common import acceptance

    called = False

    def unexpected_assessment(_evidence):
        nonlocal called
        called = True
        raise AssertionError("empty cohorts must not construct MeasurementEvidence")

    monkeypatch.setattr(acceptance, "assess_measurement", unexpected_assessment)
    empty = _paired_episodes([], [])
    result = measure(
        empty,
        certification={"evidence_target": "certification"},
        consumer_run_id="run:empty",
        params=_native_certification_params(ids=[]),
    )

    assert result["estimate"] is None
    assert result["estimate_available"] is False
    assert result["eligibility"] == "incomplete"
    assert result["eligibility_reason"] == "empty_population"
    assert result["measurement_evidence"] is None
    assert not called


def test_empty_cohort_rejects_malformed_supplied_screening_before_incomplete_return() -> None:
    ids: list[str] = []
    episodes = _paired_episodes([], ids)
    params = _native_certification_params(ids=ids)
    params["meta"]["plans"]["screening"]["schema"] = "unsupported-screening-v0"

    with pytest.raises(ValueError, match="screening"):
        measure(
            episodes,
            certification={"evidence_target": "certification"},
            consumer_run_id="run:empty-malformed-screening",
            params=params,
        )


def test_control_fidelity_must_match_the_primary_comparison_record() -> None:
    ids = ["task-a", "task-b"]
    episodes = _paired_episodes([True, False], ids)
    controls = _paired_episodes([True, True], ids)
    params = _native_certification_params(ids=ids)
    params["meta"]["oracle_plans"]["simulation_semantics"] = {
        **params["meta"]["oracle_plans"]["simulation_semantics"],
        "exact_live_continuation": False,
    }

    with pytest.raises(ValueError, match="fidelity"):
        measure(
            episodes,
            oracle_episodes=controls,
            random_policy_episodes=controls,
            certification={"evidence_target": "certification"},
            consumer_run_id="run:control-fidelity-mismatch",
            params=params,
        )


def test_foreign_taskset_or_malformed_native_identity_fails_closed() -> None:
    ids = ["task-a", "task-b"]
    episodes = _paired_episodes([True, False], ids)
    foreign_control = _paired_episodes([True, False], ["task-a", "foreign"])
    contract = {"evidence_target": "certification"}
    with pytest.raises(ValueError, match="task|identity|population"):
        measure(
            episodes,
            oracle_episodes=foreign_control,
            random_policy_episodes=foreign_control,
            certification=contract,
            consumer_run_id="run:foreign",
            params=_native_certification_params(ids=ids),
        )


def test_imported_or_missing_native_identity_stays_incomplete_without_fabrication() -> None:
    ids = ["task-a", "task-b"]
    episodes = _paired_episodes([True, False], ids)
    result = measure(
        episodes,
        certification={
            "evidence_target": "descriptive",
            "required_control_kinds": [],
            "intentionally_unavailable": ["native_execution", "matched_controls"],
        },
        params={"meta": {"plans": {"imported_from": "legacy-run"}}},
    )

    assert result["eligibility"] == "incomplete"
    assert result["measurement_evidence"] is None
    assert result["eligibility_reason"] == "identity_incomplete"


def test_native_certification_requires_the_recorded_fidelity_guard() -> None:
    ids = ["task-a", "task-b"]
    episodes = _paired_episodes([True, False], ids)
    params = _native_certification_params(ids=ids)
    params["meta"]["plans"].pop("simulation_semantics")

    with pytest.raises(ValueError, match="simulation|fidelity|semantic"):
        measure(
            episodes,
            certification={"evidence_target": "certification"},
            consumer_run_id="run:missing-fidelity",
            params=params,
        )


def test_push_t_exact_counterfactual_claim_is_refused_by_recorded_fidelity_guard() -> None:
    from worldmodel_dx.core.artifacts.plans.contracts import simulation_semantics_for

    ids = ["task-a", "task-b"]
    episodes = _paired_episodes([True, False], ids)
    certification = {
        "evidence_target": "descriptive",
        "claim_scope": "exact_counterfactual",
        "required_control_kinds": [],
        "intentionally_unavailable": ["matched_controls", "validity_gate"],
    }

    params = _native_certification_params(ids=ids, certification=certification)
    params["meta"]["plans"]["simulation_semantics"] = simulation_semantics_for("swm/PushT-v1")
    with pytest.raises(ValueError, match="exact|continuation|physical"):
        measure(
            episodes,
            certification=certification,
            consumer_run_id="run:pusht-exact",
            params=params,
        )


def test_missing_required_native_controls_remain_incomplete() -> None:
    ids = ["task-a", "task-b"]
    episodes = _paired_episodes([True, False], ids)

    result = measure(
        episodes,
        certification={"evidence_target": "certification"},
        consumer_run_id="run:missing-controls",
        params=_native_certification_params(ids=ids),
    )

    assert result["eligibility"] == "incomplete"
    assert result["eligibility_reason"] == "compatible_control_missing:oracle"


def test_descriptive_target_must_predeclare_each_unavailable_prerequisite() -> None:
    ids = ["task-a", "task-b"]
    episodes = _paired_episodes([True, False], ids)
    profile = {
        "evidence_target": "descriptive",
        "required_control_kinds": [],
        "intentionally_unavailable": ["matched_controls"],
    }

    result = measure(
        episodes,
        certification=profile,
        consumer_run_id="run:underdeclared-descriptive",
        params=_native_certification_params(ids=ids, certification=profile),
    )

    assert result["eligibility"] == "incomplete"
    assert "validity_gate" in result["eligibility_reason"]


def test_primary_rows_can_reorder_when_unique_task_ids_preserve_shared_identity() -> None:
    ids = ["task-a", "task-b"]
    primary = _paired_episodes([True, False], ["task-b", "task-a"])
    oracle = _paired_episodes([True, True], ids)
    random = _paired_episodes([False, False], ids)
    contract = {"evidence_target": "certification"}

    result = measure(
        primary,
        oracle_episodes=oracle,
        random_policy_episodes=random,
        certification=contract,
        consumer_run_id="run:reordered-primary",
        params=_native_certification_params(ids=ids),
    )

    assert result["gate"]["status"] == "passed"
    assert result["eligibility"] == "certified"


def _rehash_native_identity(params: dict[str, Any]) -> None:
    import hashlib

    from worldmodel_dx.core.artifacts.identity import canonical_json_bytes

    primary = params["meta"]["plans"]
    comparison = primary["comparison"]
    selection_record = comparison["taskset"]["record"]
    comparison["taskset"]["selection_id"] = (
        "sha256:" + hashlib.sha256(canonical_json_bytes(selection_record)).hexdigest()
    )
    screening = primary["screening"]
    comparison_id = "sha256:" + hashlib.sha256(canonical_json_bytes(comparison)).hexdigest()
    for alias in ("plans", "oracle_plans", "random_plans"):
        params["meta"][alias]["comparison"] = comparison
        params["meta"][alias]["comparison_id"] = comparison_id
        params["meta"][alias]["screening"] = screening


def test_malformed_selection_record_ids_are_not_filtered_out() -> None:
    ids = ["task-a", "task-b"]
    params = _native_certification_params(ids=ids)
    params["meta"]["plans"]["comparison"]["taskset"]["record"]["selected_goals"]["ids"].append(
        "malformed"
    )
    _rehash_native_identity(params)
    episodes = _paired_episodes([True, False], ids)

    with pytest.raises(ValueError, match="screening record|task IDs"):
        measure(
            episodes,
            certification={"evidence_target": "certification"},
            consumer_run_id="run:malformed-selection",
            params=params,
        )


def test_malformed_screening_ids_are_rejected_instead_of_filtered() -> None:
    ids = ["task-a", "task-b"]
    params = _native_certification_params(ids=ids)
    params["meta"]["plans"]["screening"]["selected_goals"]["ids"].append({"episode_uid": []})
    episodes = _paired_episodes([True, False], ids)

    with pytest.raises(ValueError, match="screening|task IDs"):
        measure(
            episodes,
            certification={"evidence_target": "certification"},
            consumer_run_id="run:malformed-screening",
            params=params,
        )


def test_paired_gate_is_invariant_to_primary_episode_row_order() -> None:
    ids = ["task-a", "task-b", "task-c", "task-d"]
    contract = certification_contract_from_mapping(
        {
            "schema": "planning-certification-v1",
            "evidence_target": "certification",
            "claim_scope": "live_success",
            "independent_unit": "episode",
            "required_control_kinds": ["oracle", "random_policy"],
            "intentionally_unavailable": [],
            "gate_id": "paired-oracle-discrimination-v1",
            "gate_boundary": 0.0,
            "uncertainty_method": "paired_episode_bootstrap",
            "n_resamples": 1000,
            "confidence": 0.95,
            "uncertainty_seed": 23,
        }
    )
    oracle = _paired_episodes([False, False, False, True], ids)
    random = _paired_episodes([True, False, True, False], ids)
    results = [
        _paired_gate(oracle, random, order, contract, "comparison:fixed")
        for order in (tuple(ids), tuple(reversed(ids)))
    ]
    assert results[0] == results[1]
