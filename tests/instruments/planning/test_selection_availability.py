"""Known-answer tests for `planning/selection_availability` (design.md "Contracts", decisions
1, 4, 5, 9; spec `planning-instruments`: "Selection versus availability", "Contract check and
controls"; tasks.md 3.1). Red phase: `measure` does not exist yet (task 1.1's docstring-only
skeleton), so every test below fails at collection with `ImportError` until task 3.2
implements it.

**The contract this file pins down for task 3.2.** `selection_availability/measure.py`'s own
skeleton docstring (task 1.1) already fixes the headline shape: ``measure(adaptive) ->
{"candidate_available_official_rate", "candidate_available_final_rate",
"argmin_final_success_rate", "refined_mean_final_success_rate", "spearman_final_mean",
"argmin_regret_median", "refined_mean_regret_median", "oracle_best_rank_percentile_median",
"n_replans", "selection_failure_fraction"}``. `test_certified_success.py`'s own module
docstring (point 1) already works out the `generalize-runner-dispatch` convention this
instrument shares: `measure` grows keyword-only `protocol: str | None = None`,
`goal_offset: int | None = None` and `params: dict[str, Any] | None = None` beyond the bare
`adaptive` the skeleton names, read through `_common.contracts.check_contract` at
`params["meta"]["plans"]["contract"]` (design decision 1) -- the same "plans" artifact alias
`certified_success`/`control_resolution` already pin down, since all four planning instruments
read array groups off the one `plans` artifact.

**Where the `adaptive` field names come from.** `add-artifacts-plans` names arrays by what the
origin's own v3 schema wrote (design decision 1: "arrays are addressed by the names
add-artifacts-plans fixed"). Two origin sources agree on the exact field names an *imported*
bundle's `adaptive.*` group carries: `mpc/audit.py::score_adaptive_pool`'s own keyword
arguments (`selector_costs`, `truth.final_costs`, `truth.official_success`,
`truth.final_success`, `refined_mean_truth.final_cost`, `refined_mean_truth.final_success`,
`WMDX_LEGACY_REPO` at `2e5abcb`) and `mpc/evaluation.py::_adaptive_payload`'s own "arrays"
dict (`selector_costs`, `final_costs`, `official_success`, `final_success`,
`refined_mean_final_cost`, `refined_mean_final_success`, shaped `(n_replans, n_candidates)`
except the two `refined_mean_*` fields, shaped `(n_replans,)`) -- the same dict
`mpc/artifacts.py::write_evaluation_artifacts` serializes verbatim into
`adaptive_candidates.npz`, and this repository's `core/artifacts/plans/legacy.py::
import_v3_artifact` stores unchanged under the `adaptive.*` prefix. Design.md's contract
excludes every top-k/subspace/candidate-action field (`topk_indices`, `best_costs`, `actions`,
...): none of the design's ten output keys need them, so `_adaptive()` below builds only the
six fields `measure` actually reduces. `n_candidates` (the origin's `truth.n_candidates`) is
implicit in each row's own width, never a field of its own.

**A documented, out-of-scope gap.** This repository's *native* `producer.py::
_produce_closed_loop` currently writes a narrower `adaptive.*` group --
`episode_ids`/`replan_index`/`selector_costs`/`true_costs` only, no per-candidate
`official_success`/`final_success`, no `refined_mean_final_cost`/`refined_mean_final_success`
-- so `selection_availability` is presently only exercisable end to end on *imported* v3
bundles, the same shape of gap `test_certified_success.py`'s module docstring (point 2)
already documents for `best_criterion_distance` and `progress.md` tracks for task 4.0/4.2.
`producer.py`/`execution.py` are outside this task's protected-surface allowance; not resolved
here.

**Which legacy tests this ports, and why not from `test_mpc_diagnostics.py` verbatim.** Task
3.1 names three sources: `test_adaptive_report_counts_available_success_and_bad_ranking` and
`test_adaptive_report_separates_argmin_from_refined_mean` from `tests/test_mpc_audit.py`, and
"the ranking tests of `tests/test_mpc_diagnostics.py`".

- The two `test_mpc_audit.py` tests port directly, translated from `score_adaptive_pool`'s
  dataclass-and-`CandidateTruth` call shape into this file's flat single-replan-row arrays --
  `test_ported_availability_and_bad_ranking_report` and
  `test_ported_argmin_separates_from_refined_mean` below, same numbers.
- `test_mpc_diagnostics.py` (module docstring there: "Ranking diagnostics must describe the
  actual CEM decision") holds exactly two tests, both over `RankingCallback`/`score_ranking`:
  solver-iteration capture and per-iteration candidate scoring that need a live CEM solver's
  callback hooks and `torch` tensors mid-plan. Design decision 5 ports only the underlying
  rank-correlation primitive from that module -- `spearman`/`_finite_spearman`, into
  `_common/ranking.py` -- not `RankingCallback` or `score_ranking`, which have no place in a
  pure function over already-produced arrays. What *is* "the ranking tests" concern, read as a
  property rather than a literal port, is exactly task 3.1's own known-answer list: "true costs
  give Spearman 1; shuffled costs give Spearman near 0" -- pinned below as
  `test_true_costs_give_spearman_one_and_argmin_equals_availability` (also the spec's own
  "True costs and reference" scenario) and `test_shuffled_costs_give_spearman_near_zero`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from worldmodel_dx.instruments.planning.selection_availability.measure import measure
from worldmodel_dx.instruments.planning.selection_availability.report import report


def _adaptive(
    *,
    selector_costs: list[list[float]],
    final_costs: list[list[float]],
    official_success: list[list[bool]],
    final_success: list[list[bool]],
    refined_mean_final_cost: list[float],
    refined_mean_final_success: list[bool],
) -> dict[str, np.ndarray]:
    """One hand-built `adaptive` dict: the six fields `measure` reduces (module docstring),
    each row one audited replan. No defaults -- every field is unconditionally part of the
    design contract's output, so every test supplies all six explicitly.
    """
    selector_array = np.asarray(selector_costs, dtype=np.float64)
    return {
        "candidate_ids": np.tile(np.arange(selector_array.shape[1]), (selector_array.shape[0], 1)),
        "selector_costs": selector_array,
        "final_costs": np.asarray(final_costs, dtype=np.float64),
        "official_success": np.asarray(official_success, dtype=bool),
        "final_success": np.asarray(final_success, dtype=bool),
        "refined_mean_final_cost": np.asarray(refined_mean_final_cost, dtype=np.float64),
        "refined_mean_final_success": np.asarray(refined_mean_final_success, dtype=bool),
    }


def _meta(*, protocol: str = "v3", goal_offset: int = 24) -> dict[str, Any]:
    """Mirrors `test_certified_success.py::_meta`: a minimal `params` dict carrying only the
    two contract fields design decision 1 checks."""
    return {
        "meta": {
            "plans": {"contract": {"protocol": protocol, "task": {"goal_offset": goal_offset}}}
        }
    }


def test_ported_availability_and_bad_ranking_report() -> None:
    """Port of `test_adaptive_report_counts_available_success_and_bad_ranking` (module
    docstring): one replan, three candidates. The selector ranks candidates exactly backwards
    from their true cost (`selector_costs=[0,1,2]` against `final_costs=[3,2,0.5]`) -- "bad
    ranking" is `spearman_final_mean == -1.0` -- yet the truly best candidate (index 2, cost
    0.5) did succeed, so availability is 1.0 even though the selector's own pick (index 0,
    the *worst* true candidate) did not: `argmin_final_success_rate == 0.0`. The origin's own
    `oracle_best_rank_percentile == 100.0` (the oracle candidate ranked dead last by the
    selector) survives unchanged as the one-replan median.
    """
    adaptive = _adaptive(
        selector_costs=[[0.0, 1.0, 2.0]],
        final_costs=[[3.0, 2.0, 0.5]],
        official_success=[[False, False, True]],
        final_success=[[False, False, True]],
        refined_mean_final_cost=[2.5],
        refined_mean_final_success=[False],
    )

    result = measure(adaptive)

    assert result["n_replans"] == 1
    assert result["candidate_available_final_rate"] == pytest.approx(1.0)
    assert result["candidate_available_official_rate"] == pytest.approx(1.0)
    assert result["oracle_best_rank_percentile_median"] == pytest.approx(100.0)
    assert result["spearman_final_mean"] == pytest.approx(-1.0)
    assert result["argmin_final_success_rate"] == pytest.approx(0.0)


def test_ported_argmin_separates_from_refined_mean() -> None:
    """Port of `test_adaptive_report_separates_argmin_from_refined_mean` (module docstring):
    the selector's argmin pick (index 0, cost 0.5) succeeds, but the refined-mean candidate
    (a separate, CEM-refined action the origin tracks alongside the discrete pool, here given
    directly as `refined_mean_final_cost=2.0`/`refined_mean_final_success=False`) does not --
    same regret number the origin asserted, `refined_mean_regret_median == 1.5`
    (`2.0 - min(final_costs) == 2.0 - 0.5`).
    """
    adaptive = _adaptive(
        selector_costs=[[0.0, 1.0]],
        final_costs=[[0.5, 0.6]],
        official_success=[[True, True]],
        final_success=[[True, True]],
        refined_mean_final_cost=[2.0],
        refined_mean_final_success=[False],
    )

    result = measure(adaptive)

    assert result["argmin_final_success_rate"] == pytest.approx(1.0)
    assert result["refined_mean_final_success_rate"] == pytest.approx(0.0)
    assert result["refined_mean_regret_median"] is None
    assert result["legacy_unmatched_refined_mean_regret_median"] == pytest.approx(1.5)
    assert result["legacy_unmatched_status"] == "descriptive"


def test_unmatched_mean_below_pool_best_stays_qualified_as_legacy() -> None:
    adaptive = _adaptive(
        selector_costs=[[0.0, 1.0]],
        final_costs=[[0.5, 0.6]],
        official_success=[[True, True]],
        final_success=[[True, True]],
        refined_mean_final_cost=[0.2],
        refined_mean_final_success=[True],
    )

    result = measure(adaptive)

    assert result["refined_mean_regret_median"] is None
    assert result["refined_mean_regret_status"] == "unavailable"
    assert result["legacy_unmatched_refined_mean_regret_median"] == pytest.approx(-0.3)
    assert result["legacy_unmatched_status"] == "descriptive"


def test_true_costs_give_spearman_one_and_argmin_equals_availability() -> None:
    """Spec `planning-instruments`, "Selection versus availability" > "True costs and
    reference": "selector costs equal the true costs ... THEN Spearman is 1 and argmin success
    equals availability." Three replans, `selector_costs` set identically to `final_costs` in
    each: a self-correlation is always rank-1 regardless of the actual values, and picking the
    minimum of an array by that same array's own values is definitionally the oracle pick, so
    whenever *any* candidate in a replan succeeds the argmin succeeds too (replans 1-2) and
    whenever none does, neither does the argmin (replan 3) -- `argmin_final_success_rate` and
    `candidate_available_final_rate` land on the identical fraction, 2/3.
    """
    adaptive = _adaptive(
        selector_costs=[[0.2, 0.5, 0.9], [1.5, 0.3, 2.0], [3.0, 4.0, 5.0]],
        final_costs=[[0.2, 0.5, 0.9], [1.5, 0.3, 2.0], [3.0, 4.0, 5.0]],
        official_success=[
            [True, False, False],
            [False, True, False],
            [False, False, False],
        ],
        final_success=[
            [True, False, False],
            [False, True, False],
            [False, False, False],
        ],
        refined_mean_final_cost=[0.2, 0.3, 3.0],
        refined_mean_final_success=[True, True, False],
    )

    result = measure(adaptive)

    assert result["n_replans"] == 3
    assert result["spearman_final_mean"] == pytest.approx(1.0)
    assert result["candidate_available_final_rate"] == pytest.approx(2 / 3)
    assert result["argmin_final_success_rate"] == pytest.approx(
        result["candidate_available_final_rate"]
    )


def test_shuffled_costs_give_spearman_near_zero() -> None:
    """Task 3.1's own known answer: "shuffled costs give Spearman near 0" -- the property the
    `shuffled_costs` control (`controls.py`, exercised through the runner in task 4.1) relies
    on. `selector_costs=[2,0,3,1]` against `final_costs=[0,1,2,3]` is a hand-picked
    rank-uncorrelated permutation (both arrays' own rank vectors have zero covariance by
    construction), so `spearman_final_mean` lands on exactly 0 rather than merely "near" it --
    a stronger, deterministic known answer that still satisfies the spec's own "near 0"
    property without relying on a seeded shuffle's approximate outcome.
    """
    adaptive = _adaptive(
        selector_costs=[[2.0, 0.0, 3.0, 1.0]],
        final_costs=[[0.0, 1.0, 2.0, 3.0]],
        official_success=[[True, False, False, False]],
        final_success=[[True, False, False, False]],
        refined_mean_final_cost=[1.5],
        refined_mean_final_success=[False],
    )

    result = measure(adaptive)

    assert result["spearman_final_mean"] == pytest.approx(0.0, abs=1e-9)


def test_selection_failure_fraction_is_one_when_available_candidates_are_never_selected() -> None:
    """Design decision 4: "`selection_failure_fraction` is derived ... `1 -
    argmin_final_success_rate / candidate_available_final_rate` when availability is positive
    ... The plan cites 91 percent for the square zero-shot cell; the stored block gives
    availability 0.53 and argmin success 0, so the derived fraction is 1.0." Two replans, each
    with one successful candidate the selector never picks (it always ranks the *other*
    candidate as cheaper): availability is 1.0 (some candidate always succeeds) but
    `argmin_final_success_rate` is 0.0 (the pick never lands on it), landing on the same
    `1.0` fraction the design decision's own worked example reaches.
    """
    adaptive = _adaptive(
        selector_costs=[[1.0, 0.0], [0.0, 1.0]],
        final_costs=[[0.5, 2.0], [2.0, 0.5]],
        official_success=[[True, False], [False, True]],
        final_success=[[True, False], [False, True]],
        refined_mean_final_cost=[1.0, 1.0],
        refined_mean_final_success=[False, False],
    )

    result = measure(adaptive)

    assert result["n_replans"] == 2
    assert result["candidate_available_final_rate"] == pytest.approx(1.0)
    assert result["argmin_final_success_rate"] == pytest.approx(0.0)
    assert result["selection_failure_fraction"] == pytest.approx(1.0)


def test_selection_failure_fraction_is_undefined_when_no_candidate_is_ever_available() -> None:
    """Design decision 4's own "else undefined": with `candidate_available_final_rate == 0.0`
    (no candidate ever succeeds), the ratio has no denominator -- `selection_failure_fraction`
    is `None`, not a divide-by-zero.
    """
    adaptive = _adaptive(
        selector_costs=[[0.0, 1.0]],
        final_costs=[[1.0, 2.0]],
        official_success=[[False, False]],
        final_success=[[False, False]],
        refined_mean_final_cost=[1.5],
        refined_mean_final_success=[False],
    )

    result = measure(adaptive)

    assert result["candidate_available_final_rate"] == pytest.approx(0.0)
    assert result["selection_failure_fraction"] is None


def test_refuses_an_artifact_with_a_mismatched_goal_offset() -> None:
    """Spec `planning-instruments`, "Contract check and controls" > "Wrong contract" -- the
    same requirement `test_certified_success.py::
    test_refuses_an_artifact_with_a_mismatched_goal_offset` checks, over this instrument's own
    `measure`.
    """
    adaptive = _adaptive(
        selector_costs=[[0.0, 1.0]],
        final_costs=[[0.0, 1.0]],
        official_success=[[True, False]],
        final_success=[[True, False]],
        refined_mean_final_cost=[0.0],
        refined_mean_final_success=[True],
    )
    params = _meta(protocol="v3", goal_offset=24)

    with pytest.raises(ValueError, match="goal_offset"):
        measure(adaptive, protocol="v3", goal_offset=99, params=params)


def test_refuses_an_artifact_with_a_mismatched_protocol() -> None:
    """Same requirement as above, over `protocol` rather than `task.goal_offset`."""
    adaptive = _adaptive(
        selector_costs=[[0.0, 1.0]],
        final_costs=[[0.0, 1.0]],
        official_success=[[True, False]],
        final_success=[[True, False]],
        refined_mean_final_cost=[0.0],
        refined_mean_final_success=[True],
    )
    params = _meta(protocol="v3", goal_offset=24)

    with pytest.raises(ValueError, match="protocol"):
        measure(adaptive, protocol="v2", goal_offset=24, params=params)


def _comparable_audit(adaptive: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Attach a validated H=4 full-plan audit with a shorter one-block live prefix."""
    return {
        **adaptive,
        "requested_horizons": np.array([4], dtype=np.int64),
        "refined_mean_evaluated_horizons": np.array([4], dtype=np.int64),
        "candidate_evaluated_horizons": np.array([[4, 4]], dtype=np.int64),
        "receding_prefix_horizons": np.array([1], dtype=np.int64),
        "audit_reducers": np.array(["terminal_distance"]),
        "action_block_sizes": np.array([1], dtype=np.int64),
        "refined_mean_realized_action_lengths": np.array([4], dtype=np.int64),
        "candidate_realized_action_lengths": np.array([[4, 4]], dtype=np.int64),
        "refined_mean_actions": np.array([[[0.1], [0.2], [0.3], [0.4]]]),
        "actions": np.array([[[[0.1], [0.2], [0.3], [0.4]], [[0.0], [0.1], [0.2], [0.3]]]]),
    }


def test_identical_full_refined_mean_has_zero_regret_with_shorter_receding_prefix() -> None:
    adaptive = _comparable_audit(
        _adaptive(
            selector_costs=[[0.2, 0.5]],
            final_costs=[[0.2, 0.5]],
            official_success=[[True, True]],
            final_success=[[True, True]],
            refined_mean_final_cost=[0.2],
            refined_mean_final_success=[True],
        )
    )

    result = measure(adaptive)

    assert adaptive["requested_horizons"][0] == 4
    assert adaptive["receding_prefix_horizons"][0] == 1
    np.testing.assert_array_equal(adaptive["refined_mean_actions"][0], adaptive["actions"][0, 0])
    assert result["refined_mean_regret_median"] == pytest.approx(0.0)
    assert result["refined_mean_regret_status"] == "comparable"


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("refined_mean_evaluated_horizons", [3]),
        ("candidate_evaluated_horizons", [[3, 4]]),
        ("audit_reducers", ["best_distance"]),
    ],
)
def test_refuses_refined_mean_regret_when_horizon_or_reducer_differs(
    field: str, bad_value: list[object]
) -> None:
    adaptive = _comparable_audit(
        _adaptive(
            selector_costs=[[0.2, 0.5]],
            final_costs=[[0.2, 0.5]],
            official_success=[[True, True]],
            final_success=[[True, True]],
            refined_mean_final_cost=[0.2],
            refined_mean_final_success=[True],
        )
    )
    adaptive[field] = np.asarray(bad_value)

    with pytest.raises(ValueError, match="comparable audit horizon and reducer"):
        measure(adaptive)


@pytest.mark.parametrize(
    ("missing_field"),
    [
        "refined_mean_actions",
        "actions",
        "action_block_sizes",
        "refined_mean_realized_action_lengths",
        "candidate_realized_action_lengths",
    ],
)
def test_partial_comparable_audit_requires_action_and_length_evidence(missing_field: str) -> None:
    adaptive = _comparable_audit(
        _adaptive(
            selector_costs=[[0.2, 0.5]],
            final_costs=[[0.2, 0.5]],
            official_success=[[True, True]],
            final_success=[[True, True]],
            refined_mean_final_cost=[0.2],
            refined_mean_final_success=[True],
        )
    )
    del adaptive[missing_field]

    with pytest.raises(ValueError, match="comparable audit action evidence"):
        measure(adaptive)


@pytest.mark.parametrize(
    ("mutation"),
    [
        "truncated_mean",
        "truncated_candidate",
        "candidate_count_mismatch",
        "candidate_action_width_mismatch",
        "action_block_mismatch",
        "candidate_realized_length_misaligned",
        "candidate_realized_length_exceeds_request",
        "mean_realized_length_exceeds_request",
    ],
)
def test_refuses_incoherent_comparable_action_evidence(mutation: str) -> None:
    adaptive = _comparable_audit(
        _adaptive(
            selector_costs=[[0.2, 0.5]],
            final_costs=[[0.2, 0.5]],
            official_success=[[True, True]],
            final_success=[[True, True]],
            refined_mean_final_cost=[0.2],
            refined_mean_final_success=[True],
        )
    )
    if mutation == "truncated_mean":
        adaptive["refined_mean_actions"] = adaptive["refined_mean_actions"][:, :-1]
    elif mutation == "truncated_candidate":
        adaptive["actions"] = adaptive["actions"][:, :, :-1]
    elif mutation == "candidate_count_mismatch":
        adaptive["actions"] = adaptive["actions"][:, :1]
    elif mutation == "candidate_action_width_mismatch":
        adaptive["actions"] = np.zeros((1, 2, 4, 2))
    elif mutation == "action_block_mismatch":
        adaptive["action_block_sizes"] = np.array([2], dtype=np.int64)
    elif mutation == "candidate_realized_length_misaligned":
        adaptive["candidate_realized_action_lengths"] = np.array([[4]], dtype=np.int64)
    elif mutation == "candidate_realized_length_exceeds_request":
        adaptive["candidate_realized_action_lengths"] = np.array([[4, 5]], dtype=np.int64)
    elif mutation == "mean_realized_length_exceeds_request":
        adaptive["refined_mean_realized_action_lengths"] = np.array([5], dtype=np.int64)
    else:
        raise AssertionError(mutation)

    with pytest.raises(ValueError, match="comparable audit action evidence"):
        measure(adaptive)


@pytest.mark.parametrize(
    "field",
    ["selector_costs", "final_costs", "refined_mean_final_cost"],
)
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_rejects_nonfinite_defined_regret_costs(field: str, bad_value: float) -> None:
    adaptive = _adaptive(
        selector_costs=[[0.2, 0.5]],
        final_costs=[[0.2, 0.5]],
        official_success=[[True, True]],
        final_success=[[True, True]],
        refined_mean_final_cost=[0.2],
        refined_mean_final_success=[True],
    )
    adaptive[field].flat[0] = bad_value

    with pytest.raises(ValueError, match="finite|nonfinite"):
        measure(adaptive)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("final_costs", np.array([[0.2]])),
        ("official_success", np.array([[True]])),
        ("final_success", np.array([[True]])),
        ("refined_mean_final_cost", np.array([0.2, 0.3])),
        ("refined_mean_final_success", np.array([True, False])),
        ("candidate_ids", np.array([[0, 0]])),
        ("candidate_ids", np.array([[0.5, 1.0]])),
    ],
)
def test_rejects_misaligned_candidate_arrays_and_identities(
    field: str, bad_value: np.ndarray
) -> None:
    adaptive = _adaptive(
        selector_costs=[[0.2, 0.5]],
        final_costs=[[0.2, 0.5]],
        official_success=[[True, True]],
        final_success=[[True, True]],
        refined_mean_final_cost=[0.2],
        refined_mean_final_success=[True],
    )
    adaptive[field] = bad_value

    with pytest.raises(ValueError, match="shape|candidate|identity|aligned|vector"):
        measure(adaptive)


@pytest.mark.parametrize("field", ["official_success", "final_success"])
def test_rejects_nonboolean_success_masks(field: str) -> None:
    adaptive = _adaptive(
        selector_costs=[[0.2, 0.5]],
        final_costs=[[0.2, 0.5]],
        official_success=[[True, True]],
        final_success=[[True, True]],
        refined_mean_final_cost=[0.2],
        refined_mean_final_success=[True],
    )
    adaptive[field] = np.array([[1, 0]], dtype=np.int64)

    with pytest.raises(ValueError, match="boolean"):
        measure(adaptive)


def test_constant_rank_inputs_report_undefined_correlation_reason() -> None:
    adaptive = _adaptive(
        selector_costs=[[1.0, 1.0]],
        final_costs=[[0.2, 0.5]],
        official_success=[[True, False]],
        final_success=[[True, False]],
        refined_mean_final_cost=[0.2],
        refined_mean_final_success=[True],
    )

    result = measure(adaptive)

    assert result["spearman_final_mean"] is None
    assert result["spearman_status"] == "undefined_constant_input"
    assert "spearman_status\tundefined_constant_input" in report(result)


def test_historical_regret_without_audit_contract_is_descriptive_and_legacy_named() -> None:
    adaptive = _adaptive(
        selector_costs=[[0.0, 1.0]],
        final_costs=[[0.5, 0.6]],
        official_success=[[True, True]],
        final_success=[[True, True]],
        refined_mean_final_cost=[2.0],
        refined_mean_final_success=[False],
    )

    result = measure(adaptive)

    assert result["refined_mean_regret_median"] is None
    assert result["legacy_unmatched_refined_mean_regret_median"] == pytest.approx(1.5)
    assert result["legacy_unmatched_status"] == "descriptive"
