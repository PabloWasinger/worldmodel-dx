"""Known-answer tests for `planning/control_resolution` (design.md "Contracts", decisions 1, 6;
spec `planning-instruments`: "Control resolution", "Contract check and controls"; tasks.md
2.1). Red phase: `measure` does not exist yet (task 1.1's docstring-only skeleton), so every
test below fails at collection with `ImportError` until task 2.2 implements it.

**The contract this file pins down for task 2.2.** `control_resolution/measure.py`'s own
skeleton docstring (task 1.1) fixes the headline shape: ``measure(episodes) ->
{"frac_within_2_thresholds", "frac_within_5_thresholds", "threshold_units_mean",
"threshold_units_median", "difficulty_bins"}``, porting `summarize_difficulty_bins` from
`mpc/metrics.py` (`WMDX_LEGACY_REPO` at `2e5abcb`). `test_certified_success.py`'s own module
docstring (point 1 there) works out why the runner's `params` convention (`generalize-runner-
dispatch` design.md decision 6) and design decision 1's "an instrument refuses arrays produced
under a contract with another `protocol` or `goal_offset` than its parameters name" together
mean this instrument, too, grows keyword-only `protocol: str | None = None`, `goal_offset: int
| None = None` and `params: dict[str, Any] | None = None` beyond the bare `episodes` the
skeleton names -- the same two extra checks `certified_success` needs, both defaulting to
`None` (no check) so the graded-outcome tests below need not fabricate a contract.

Unlike `certified_success`, `control_resolution` never breaks a state down by dimension, so it
needs no `state_layout` from `params["meta"]` -- only `params["meta"]["plans"]["contract"]`, for the
wrong-contract test.

**`episodes`'s fields.** `test_certified_success.py`'s module docstring (point 2) already
establishes that the graded distance in threshold units is data this pure instrument receives,
not something it recomputes from raw states -- `episodes["best_criterion_distance"]` is exactly
that field, ported unchanged from `legacy.py::_REQUIRED_EPISODE_FIELDS`. `summarize_
difficulty_bins` additionally reads `initial_criterion_distance` (bin membership), `official_
success`/`final_success` (per-bin rates) and `final_criterion_distance` (the final-cost median
per bin) -- all ported field names, unchanged from the origin's own `episode_outcomes` output
dict (`mpc/metrics.py`) the origin's `summarize_difficulty_bins` already consumed.

**Which legacy tests this ports.** Both are already over `metrics.summarize_difficulty_bins`/
`summarize_outcomes`, the two functions `control_resolution/measure.py`'s own skeleton names as
what it ports, so both transfer directly (task 2.1's "known answers ... known criterion
distances" and spec `planning-instruments`'s "Scenario: Graded outcomes" -- "episodes end at
known criterion distances THEN the fractions and bins follow from those distances exactly"):

- `test_mpc_v1.py::test_summary_reports_a_graded_floor_when_nothing_succeeds`: four episodes at
  `1.5`, `1.9`, `4.0`, `9.0` threshold units, none successful, give `frac_within_2_thresholds
  == 0.5` and `frac_within_5_thresholds == 0.75` -- the same two fractions and the same four
  numbers, ported verbatim as `test_fractions_and_mean_follow_from_known_criterion_distances`.
- `test_mpc_v1.py::test_difficulty_bins_preserve_empty_bins_and_episode_values`: two episodes
  at initial distances `1.5` and `3.5` fall into bins `(1,2)` and `(3,4)`, leaving `(2,3)` and
  `(4,inf)` empty with `n=0` and `None` medians rather than dropped -- ported verbatim as
  `test_difficulty_bins_preserve_empty_bins_and_episode_values`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import worldmodel_dx.instruments._common.plans_controls as plans_controls
from worldmodel_dx.core.runner.run import run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.instruments.planning.control_resolution.measure import measure


def _episodes(
    *,
    best_criterion_distance: list[float],
    initial_criterion_distance: list[float] | None = None,
    final_criterion_distance: list[float] | None = None,
    official_success: list[bool] | None = None,
    final_success: list[bool] | None = None,
    episode_ids: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """One hand-built `episodes` dict. `best_criterion_distance` is the only field every test
    below needs (`frac_within_*_thresholds`/`threshold_units_mean`/`threshold_units_median`);
    the difficulty-bin fields are optional so the fraction-only tests stay minimal (module
    docstring).
    """
    best = np.asarray(best_criterion_distance, dtype=np.float64)
    n = len(best)
    episodes: dict[str, np.ndarray] = {
        "episode_ids": np.arange(n) if episode_ids is None else np.asarray(episode_ids),
        "best_criterion_distance": best,
    }
    if initial_criterion_distance is not None:
        episodes["initial_criterion_distance"] = np.asarray(
            initial_criterion_distance, dtype=np.float64
        )
    if final_criterion_distance is not None:
        episodes["final_criterion_distance"] = np.asarray(
            final_criterion_distance, dtype=np.float64
        )
    if official_success is not None:
        episodes["official_success"] = np.asarray(official_success, dtype=bool)
    if final_success is not None:
        episodes["final_success"] = np.asarray(final_success, dtype=bool)
    return episodes


def _meta(*, protocol: str = "v3", goal_offset: int = 24) -> dict[str, Any]:
    """A minimal `params` dict whose `params["meta"]["plans"]["contract"]` (mirrors
    `test_certified_success.py::_meta`) carries only the two fields design decision 1
    checks."""
    return {
        "meta": {
            "plans": {"contract": {"protocol": protocol, "task": {"goal_offset": goal_offset}}}
        }
    }


def test_fractions_and_mean_follow_from_known_criterion_distances() -> None:
    """Port of `test_mpc_v1.py::test_summary_reports_a_graded_floor_when_nothing_succeeds`
    (module docstring): four episodes end at `1.5`, `1.9`, `4.0` and `9.0` threshold units --
    all outside the `1.0` success boundary, but two within `2.0` and three within `5.0`, "a
    graded floor when nothing succeeds."
    """
    episodes = _episodes(best_criterion_distance=[1.5, 1.9, 4.0, 9.0])

    result = measure(episodes)

    assert result["frac_within_2_thresholds"] == pytest.approx(0.5)
    assert result["frac_within_5_thresholds"] == pytest.approx(0.75)
    assert result["threshold_units_mean"] == pytest.approx(4.1)
    assert result["threshold_units_median"] == pytest.approx((1.9 + 4.0) / 2)


def test_native_plural_distance_arrays_drive_thresholds_and_difficulty_bins() -> None:
    episodes = {
        "best_criterion_distances": np.asarray([1.5, 4.0]),
        "initial_criterion_distances": np.asarray([1.5, 3.5]),
        "final_criterion_distances": np.asarray([1.0, 2.0]),
        "official_success": np.asarray([True, False]),
        "final_success": np.asarray([False, False]),
    }

    result = measure(episodes)

    assert result["frac_within_2_thresholds"] == pytest.approx(0.5)
    assert result["frac_within_5_thresholds"] == pytest.approx(1.0)
    assert result["threshold_units_mean"] == pytest.approx(2.75)
    assert result["threshold_units_median"] == pytest.approx(2.75)
    bins = result["difficulty_bins"]
    assert [entry["n"] for entry in bins] == [1, 0, 1, 0]
    assert bins[0]["best_criterion_distance_median"] == pytest.approx(1.5)
    assert bins[0]["final_criterion_distance_median"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "episodes",
    [
        {
            "best_criterion_distances": np.asarray([1.0]),
            "best_criterion_distance": np.asarray([2.0]),
        },
        {
            "best_criterion_distances": np.asarray([1.0, 2.0]),
            "initial_criterion_distances": np.asarray([1.0]),
        },
        {"best_criterion_distances": np.asarray([np.nan])},
        {"best_criterion_distances": np.asarray([-1.0])},
    ],
)
def test_native_distance_arrays_reject_conflicts_and_malformed_values(episodes) -> None:
    with pytest.raises(ValueError):
        measure(episodes)


def test_difficulty_bins_preserve_empty_bins_and_episode_values() -> None:
    """Port of `test_mpc_v1.py::test_difficulty_bins_preserve_empty_bins_and_episode_values`
    (module docstring), same two episodes and same four values: initial distances `1.5`
    (bin `(1,2)`) and `3.5` (bin `(3,4)`), leaving bins `(2,3)` and `(4,inf)` empty.
    """
    episodes = _episodes(
        best_criterion_distance=[0.5, 2.5],
        initial_criterion_distance=[1.5, 3.5],
        final_criterion_distance=[1.5, 3.5],
        official_success=[True, False],
        final_success=[False, False],
    )

    result = measure(episodes)
    bins = result["difficulty_bins"]

    assert [entry["n"] for entry in bins] == [1, 0, 1, 0]
    assert bins[0]["official_success_rate"] == pytest.approx(1.0)
    assert bins[1]["best_criterion_distance_median"] is None
    assert bins[2]["n"] == 1
    assert bins[2]["official_success_rate"] == pytest.approx(0.0)


def test_missing_best_criterion_distance_degrades_to_none_instead_of_raising() -> None:
    """Round-2 review finding, same root cause as `certified_success`'s: native
    `produce_plans` closed-loop output does not yet persist `best_criterion_distance`
    (`core/artifacts/plans/execution.py`'s `ClosedLoopEvaluator` computes it locally but
    discards it). `measure` must not raise `KeyError` -- every threshold-derived field
    degrades to `None` and `difficulty_bins` falls back to its already-established
    no-`initial_criterion_distance` shape (empty bins, `n=0`).
    """
    episodes = {"episode_ids": np.arange(2)}

    result = measure(episodes)

    assert result["frac_within_2_thresholds"] is None
    assert result["frac_within_5_thresholds"] is None
    assert result["threshold_units_mean"] is None
    assert result["threshold_units_median"] is None
    assert [entry["n"] for entry in result["difficulty_bins"]] == [0, 0, 0, 0]


def test_difficulty_bins_degrade_best_cost_median_when_best_criterion_distance_is_absent() -> None:
    """Same precondition, exercised through the `initial_criterion_distance`-present branch of
    `_difficulty_bins`: a natively produced closed_loop episodes array could plausibly carry
    `initial_criterion_distance` while still missing `best_criterion_distance` -- the per-bin
    `best_criterion_distance_median` degrades to `None` rather than raising `KeyError`,
    `final_criterion_distance_median` still computes from whatever cost field is present.
    """
    episodes = {
        "episode_ids": np.arange(2),
        "initial_criterion_distance": np.array([1.5, 3.5]),
        "final_criterion_distance": np.array([1.5, 3.5]),
        "official_success": np.array([True, False]),
        "final_success": np.array([False, False]),
    }

    result = measure(episodes)
    bins = result["difficulty_bins"]

    assert bins[0]["n"] == 1
    assert bins[0]["best_criterion_distance_median"] is None
    assert bins[0]["final_criterion_distance_median"] == pytest.approx(1.5)


def test_difficulty_bins_final_cost_degrades_to_none_when_final_criterion_distance_is_absent() -> (
    None
):
    """Round-3 review finding: with `initial_criterion_distance` and `best_criterion_distance`
    present but `final_criterion_distance` absent, `final_criterion_distance_median` is `None`
    (the module's degrade-to-`None` rule), never the best-state distance reused under the
    final-state name.
    """
    episodes = _episodes(
        best_criterion_distance=[1.5, 3.5],
        initial_criterion_distance=[1.5, 3.5],
        official_success=[True, False],
        final_success=[False, False],
    )

    bins = measure(episodes)["difficulty_bins"]

    assert bins[0]["n"] == 1
    assert bins[0]["best_criterion_distance_median"] == pytest.approx(1.5)
    assert bins[0]["final_criterion_distance_median"] is None


def test_refuses_an_artifact_with_a_mismatched_goal_offset() -> None:
    """Spec `planning-instruments`, "Contract check and controls" > "Wrong contract" -- the
    same requirement `test_certified_success.py::
    test_refuses_an_artifact_with_a_mismatched_goal_offset` checks, over this instrument's own
    `measure`.
    """
    episodes = _episodes(best_criterion_distance=[0.5])
    params = _meta(protocol="v3", goal_offset=24)

    with pytest.raises(ValueError, match="goal_offset"):
        measure(episodes, protocol="v3", goal_offset=99, params=params)


def test_refuses_an_artifact_with_a_mismatched_protocol() -> None:
    """Same requirement as above, over `protocol` rather than `task.goal_offset`."""
    episodes = _episodes(best_criterion_distance=[0.5])
    params = _meta(protocol="v3", goal_offset=24)

    with pytest.raises(ValueError, match="protocol"):
        measure(episodes, protocol="v2", goal_offset=24, params=params)


def test_control_resolution_instrument_does_not_produce_its_own_control_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only core may resolve the random-control alias; this instrument consumes arrays."""

    def forbidden_resolution(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("instrument-side control production bypassed the runner aliases")

    monkeypatch.setattr(plans_controls, "resolve_artifacts", forbidden_resolution, raising=False)
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "control_resolution_is_pure",
            "why": "control artifact production belongs to the core runner",
            "instrument": "planning/control_resolution",
            "model": "synthetic:perfect",
            "dataset": "synthetic",
            "env": "synthetic/PushWorld-v1",
            "params": {
                "contract": {
                    "protocol": "v3",
                    "mode": "closed_loop",
                    "selector": "latent_mse",
                    "seed": 0,
                    "planner": {
                        "horizon": 3,
                        "num_samples": 8,
                        "n_steps": 1,
                        "topk": 2,
                        "var_scale": 1.0,
                        "receding_horizon": 1,
                        "warm_start": False,
                        "cost": "latent_mse",
                        "open_loop": False,
                    },
                    "task": {
                        "episodes": 1,
                        "goal_offset": 5,
                        "eval_budget": 2,
                        "min_block_displacement": 0.02,
                    },
                },
                "stride": 3,
            },
        }
    )

    run_resolved(spec, outputs_root=tmp_path)
