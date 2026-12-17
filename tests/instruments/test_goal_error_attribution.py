"""Pure-array known answers for `planning/goal_error_attribution` (tasks.md 1.1; design.md
decision 6; `specs/lens-diagnosis/spec.md`). Calls `measure` and the `controls.py` functions
directly with synthetic arrays -- no runner, no model, no environment, plus one runner integration
run (tasks.md 2.1; design.md
decisions 2, 3; spec.md "Attribution through the runner")."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.instruments.planning.goal_error_attribution.controls import (
    random_subspace,
    shuffled_success,
)
from worldmodel_dx.instruments.planning.goal_error_attribution.measure import measure
from worldmodel_dx.instruments.planning.goal_error_attribution.report import report


def _head_arrays(weight: np.ndarray, bias: np.ndarray) -> tuple[dict, dict]:
    """`(readout_param, readout_standardization)` for a linear head with `std=1`, `mean=0`
    (`_common/lenses.py::linear_head_from_arrays` folds to `weight' = weight`, `bias' = bias`
    at that standardization), `param.vector` in `named_parameters` order (weight then bias)."""
    out_dim, in_dim = weight.shape
    vector = np.concatenate([weight.reshape(-1), bias])
    readout_param = {"vector": vector}
    readout_standardization = {"mean": np.zeros(in_dim), "std": np.ones(in_dim)}
    return readout_param, readout_standardization


def _plans_episodes(episode_ids: np.ndarray, final_success: np.ndarray) -> dict:
    return {
        "episode_ids": np.asarray(episode_ids),
        "final_success": np.asarray(final_success, dtype=bool),
    }


def test_planted_goal_error_along_one_group():
    """Spec "A planted goal error along one group": every episode's goal error lies in the span
    of group A's (index 0's) directions -- its fraction is 1, every other group's is 0, each
    within 1e-6."""
    weight = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    bias = np.zeros(2)
    readout_param, readout_standardization = _head_arrays(weight, bias)

    n = 4
    episode_ids = np.arange(n)
    goal_latent = np.zeros((n, 3))
    rollout_latent = np.tile(np.array([5.0, 0.0, 0.0]), (n, 1))  # along w_0 only
    final_success = np.array([True, False, True, False])

    result = measure(
        _plans_episodes(episode_ids, final_success),
        {},
        episode_ids,
        goal_latent,
        rollout_latent,
        readout_param=readout_param,
        readout_standardization=readout_standardization,
        n_resamples=200,
        seed=0,
    )

    latent = result["sites"]["latent"]["groups"]
    assert latent["0"]["solved_mean"] == pytest.approx(1.0, abs=1e-6)
    assert latent["0"]["failed_mean"] == pytest.approx(1.0, abs=1e-6)
    assert latent["1"]["solved_mean"] == pytest.approx(0.0, abs=1e-6)
    assert latent["1"]["failed_mean"] == pytest.approx(0.0, abs=1e-6)
    assert latent["remainder"]["solved_mean"] == pytest.approx(0.0, abs=1e-6)
    assert latent["remainder"]["failed_mean"] == pytest.approx(0.0, abs=1e-6)


def test_orthogonal_error():
    """Spec "Orthogonal error": every goal error is orthogonal to all head directions -- the
    remainder fraction is 1 within 1e-6."""
    weight = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    bias = np.zeros(2)
    readout_param, readout_standardization = _head_arrays(weight, bias)

    n = 4
    episode_ids = np.arange(n)
    goal_latent = np.zeros((n, 3))
    rollout_latent = np.tile(np.array([0.0, 0.0, 3.0]), (n, 1))  # orthogonal to w_0, w_1
    final_success = np.array([True, False, True, False])

    result = measure(
        _plans_episodes(episode_ids, final_success),
        {},
        episode_ids,
        goal_latent,
        rollout_latent,
        readout_param=readout_param,
        readout_standardization=readout_standardization,
        n_resamples=200,
        seed=0,
    )

    latent = result["sites"]["latent"]["groups"]
    assert latent["0"]["solved_mean"] == pytest.approx(0.0, abs=1e-6)
    assert latent["1"]["solved_mean"] == pytest.approx(0.0, abs=1e-6)
    assert latent["remainder"]["solved_mean"] == pytest.approx(1.0, abs=1e-6)
    assert latent["remainder"]["failed_mean"] == pytest.approx(1.0, abs=1e-6)


def test_planted_difference():
    """Spec "A planted difference": failed episodes' errors lie along group A (index 0) and
    solved episodes' along group B (index 1) -- group A's difference (failed minus solved) is
    1, its interval excludes 0, and its AUROC is 1."""
    weight = np.array([[1.0, 0.0], [0.0, 1.0]])
    bias = np.zeros(2)
    readout_param, readout_standardization = _head_arrays(weight, bias)

    n_each = 4
    n = 2 * n_each
    episode_ids = np.arange(n)
    goal_latent = np.zeros((n, 2))
    rollout_latent = np.concatenate(
        [
            np.tile(np.array([1.0, 0.0]), (n_each, 1)),  # failed: along group A
            np.tile(np.array([0.0, 1.0]), (n_each, 1)),  # solved: along group B
        ],
        axis=0,
    )
    final_success = np.array([False] * n_each + [True] * n_each)

    result = measure(
        _plans_episodes(episode_ids, final_success),
        {},
        episode_ids,
        goal_latent,
        rollout_latent,
        readout_param=readout_param,
        readout_standardization=readout_standardization,
        n_resamples=200,
        seed=0,
    )

    group_a = result["sites"]["latent"]["groups"]["0"]
    assert group_a["difference"] == pytest.approx(1.0, abs=1e-6)
    ci = group_a["difference_ci"]
    assert ci is not None
    assert ci[0] > 0.0
    assert group_a["auroc"] == pytest.approx(1.0, abs=1e-6)


def test_all_solved():
    """Spec "All solved": every episode is solved -- the difference and AUROC are absent and
    no error is raised."""
    weight = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    bias = np.zeros(2)
    readout_param, readout_standardization = _head_arrays(weight, bias)

    n = 4
    episode_ids = np.arange(n)
    goal_latent = np.zeros((n, 3))
    rollout_latent = np.tile(np.array([5.0, 0.0, 0.0]), (n, 1))
    final_success = np.array([True, True, True, True])

    result = measure(
        _plans_episodes(episode_ids, final_success),
        {},
        episode_ids,
        goal_latent,
        rollout_latent,
        readout_param=readout_param,
        readout_standardization=readout_standardization,
        n_resamples=200,
        seed=0,
    )

    group_0 = result["sites"]["latent"]["groups"]["0"]
    assert group_0["solved_mean"] == pytest.approx(1.0, abs=1e-6)
    assert group_0["failed_mean"] is None
    assert group_0["difference"] is None
    assert group_0["difference_ci"] is None
    assert group_0["auroc"] is None


def test_default_groups():
    """Spec "Default groups": no `groups` given -- there is one group per head output, named by
    its index."""
    weight = np.eye(3)
    bias = np.zeros(3)
    readout_param, readout_standardization = _head_arrays(weight, bias)

    n = 2
    episode_ids = np.arange(n)
    goal_latent = np.zeros((n, 3))
    rollout_latent = np.zeros((n, 3))
    final_success = np.array([True, False])

    result = measure(
        _plans_episodes(episode_ids, final_success),
        {},
        episode_ids,
        goal_latent,
        rollout_latent,
        readout_param=readout_param,
        readout_standardization=readout_standardization,
        n_resamples=50,
        seed=0,
    )

    assert result["groups"] == {"0": [0], "1": [1], "2": [2]}
    assert set(result["sites"]["latent"]["groups"]) == {"0", "1", "2", "remainder"}


def test_mismatched_episodes():
    """Spec "Mismatched episodes": the plans artifact and the lens activations cover different
    episodes -- the measure fails naming the first differing episode."""
    weight = np.array([[1.0]])
    bias = np.zeros(1)
    readout_param, readout_standardization = _head_arrays(weight, bias)

    plans_episode_ids = np.array([0, 1, 2])
    lens_task_episodes = np.array([0, 1, 3])
    goal_latent = np.zeros((3, 1))
    rollout_latent = np.zeros((3, 1))
    final_success = np.array([True, False, True])

    with pytest.raises(ValueError, match="2"):
        measure(
            _plans_episodes(plans_episode_ids, final_success),
            {},
            lens_task_episodes,
            goal_latent,
            rollout_latent,
            readout_param=readout_param,
            readout_standardization=readout_standardization,
        )


def test_shuffled_success_erases_a_planted_difference():
    """Spec "Shuffled success erases a planted difference": the shuffled-success control runs
    on the planted-difference arrays -- the absolute difference is at most 0.2."""
    weight = np.array([[1.0, 0.0], [0.0, 1.0]])
    bias = np.zeros(2)
    readout_param, readout_standardization = _head_arrays(weight, bias)

    n_each = 50
    n = 2 * n_each
    episode_ids = np.arange(n)
    goal_latent = np.zeros((n, 2))
    rollout_latent = np.concatenate(
        [
            np.tile(np.array([1.0, 0.0]), (n_each, 1)),
            np.tile(np.array([0.0, 1.0]), (n_each, 1)),
        ],
        axis=0,
    )
    final_success = np.array([False] * n_each + [True] * n_each)

    control_kwargs = shuffled_success()
    assert control_kwargs == {"shuffle_success": True}

    result = measure(
        _plans_episodes(episode_ids, final_success),
        {},
        episode_ids,
        goal_latent,
        rollout_latent,
        readout_param=readout_param,
        readout_standardization=readout_standardization,
        n_resamples=200,
        seed=1,
        **control_kwargs,
    )

    difference = result["sites"]["latent"]["groups"]["0"]["difference"]
    assert difference is not None
    assert abs(difference) <= 0.2


def test_random_subspace_control_flag():
    """`controls.py::random_subspace` flips `measure`'s own `random_subspace` flag (design.md
    decision 5) -- a smoke check that the control is wired, not a known-answer scenario (the
    other six scenarios above are)."""
    assert random_subspace() == {"random_subspace": True}


def test_random_subspace_control_breaks_a_planted_signal():
    """Known-answer test for the failure mode tasks.md 1.1 names but
    `test_random_subspace_control_flag` never exercises: "a control that fails to break the
    planted signal". Reuses `test_planted_goal_error_along_one_group`'s fixture, where every
    goal error lies exactly in group A's (index 0's) span and its fraction is 1 -- replacing
    the pulled-back directions with seeded random directions of the same rank (design.md
    decision 5) must knock that fraction well below 1, with the remainder picking up what group
    A no longer explains."""
    weight = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    bias = np.zeros(2)
    readout_param, readout_standardization = _head_arrays(weight, bias)

    n = 4
    episode_ids = np.arange(n)
    goal_latent = np.zeros((n, 3))
    rollout_latent = np.tile(np.array([5.0, 0.0, 0.0]), (n, 1))
    final_success = np.array([True, False, True, False])

    control_kwargs = random_subspace()
    assert control_kwargs == {"random_subspace": True}

    result = measure(
        _plans_episodes(episode_ids, final_success),
        {},
        episode_ids,
        goal_latent,
        rollout_latent,
        readout_param=readout_param,
        readout_standardization=readout_standardization,
        n_resamples=200,
        seed=0,
        **control_kwargs,
    )

    latent = result["sites"]["latent"]["groups"]
    assert latent["0"]["solved_mean"] <= 0.5
    assert latent["0"]["failed_mean"] <= 0.5
    # The planted-fixture baseline (no control) has remainder fixed at 0 for both classes
    # (`test_planted_goal_error_along_one_group`); once group A's real directions are replaced
    # by random ones, the goal error's mass that group A no longer explains has to show up
    # somewhere outside every declared group's span -- the remainder rises correspondingly.
    assert latent["remainder"]["solved_mean"] > 0.0
    assert latent["remainder"]["failed_mean"] > 0.0


def test_report_renders_a_non_empty_table_with_every_site():
    """Smoke test for `report.py::report`
     -- reuses the integration-free planted
    fixture, runs it through `measure`, and checks the rendered table is non-empty and names
    every site (here just `latent`, since this fixture calls `measure` directly with no source
    sites)."""
    weight = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    bias = np.zeros(2)
    readout_param, readout_standardization = _head_arrays(weight, bias)

    n = 4
    episode_ids = np.arange(n)
    goal_latent = np.zeros((n, 3))
    rollout_latent = np.tile(np.array([5.0, 0.0, 0.0]), (n, 1))
    final_success = np.array([True, False, True, False])

    metrics = measure(
        _plans_episodes(episode_ids, final_success),
        {},
        episode_ids,
        goal_latent,
        rollout_latent,
        readout_param=readout_param,
        readout_standardization=readout_standardization,
        n_resamples=200,
        seed=0,
    )

    table = report(metrics)

    assert table.strip() != ""
    for site_name in metrics["sites"]:
        assert f"site: {site_name}" in table


# == tasks.md 2.1: "Integration run" (design.md decisions 2, 3; spec.md "Attribution through
# the runner") ==================================================================================

#: `synthetic:linear` (`tests/core/test_lens_goals.py`'s own model) with `dataset: synthetic`
#: always composes at `frameskip: 1` (`resolve_data`'s own `_build_synthetic_composition`,
#: `preflight.py::_resolve_lens_frameskip`), so `horizon * 1 <= goal_offset` is the only bound
#: on `_GOAL_OFFSET`/`_HORIZON` below.
_ENV_ID = "synthetic/PushWorld-v1"
_MODEL_REF = "synthetic:linear"
_DATA_REF = "synthetic"
_SEED = 0
_HORIZON = 2
_GOAL_OFFSET = 4
_SOURCES = ["encoder.blocks.1.resid_post", "predictor.blocks.0.resid_post"]
_TARGET = "predictor.out"


def _integration_contract() -> dict[str, Any]:
    """The cheapest `EvaluationContract.to_dict()`-shaped mapping this instrument's own `plans`
    alias (`requires.yaml`: `mode: closed_loop`) accepts: `selector: latent_mse`
    (`CONTROL_SELECTOR_NAMES` excludes it from `control`-only modes, `plans/cost.py::
    LatentMSECost`) is the one selector that actually calls the model, mirroring `tests/
    instruments/planning/test_runner_integration.py`'s own fixture contract shape but at a
    smaller budget (module docstring: "keep it cheap, mirror existing tests' tiny budgets")."""
    return {
        "protocol": "v3",
        "mode": "closed_loop",
        "selector": "latent_mse",
        "seed": _SEED,
        "planner": {
            "horizon": _HORIZON,
            "num_samples": 4,
            "n_steps": 1,
            "topk": 2,
            "var_scale": 1.0,
            "receding_horizon": 1,
            "warm_start": False,
            "cost": "latent_mse",
            "open_loop": False,
        },
        "task": {
            "episodes": 2,
            "goal_offset": _GOAL_OFFSET,
            "eval_budget": 2,
            "min_block_displacement": 0.0,
        },
    }


def _integration_run_spec() -> dict[str, Any]:
    return {
        "kind": "instrument",
        "name": "goal-error-attribution-integration",
        "why": "add-lens-diagnosis tasks.md 2.1: runner integration on the synthetic fixture",
        "instrument": "planning/goal_error_attribution",
        "model": _MODEL_REF,
        "dataset": _DATA_REF,
        "env": _ENV_ID,
        "params": {
            "lens": {"sources": _SOURCES, "target": _TARGET, "readout": "planning_cost"},
            "contract": _integration_contract(),
        },
    }


def test_integration_run_leaves_an_indexed_metrics_json(tmp_path) -> None:
    """spec.md "Integration run": `planning/goal_error_attribution` runs through the runner on
    the synthetic fixture with a `contract` and a `lens` with `readout: planning_cost` -- the
    run is indexed and its `metrics.json` holds per-site, per-group fractions, differences,
    intervals and AUROCs (or absent-when-one-class), and the plans episodes equal the lens task
    episodes (design.md decision 3's own join, `measure.py::_check_episode_join`, which would
    otherwise raise here if the runner ever fed the two aliases different windows)."""
    spec = parse_run(_integration_run_spec())
    record = run_resolved(spec, outputs_root=tmp_path)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)["planning/goal_error_attribution"]

    assert "skipped" not in metrics, f"skipped: {metrics.get('skipped')!r}"
    assert metrics["n_episodes"] >= 1
    assert metrics["n_solved"] + metrics["n_failed"] == metrics["n_episodes"]

    expected_sites = {"latent", *_SOURCES}
    assert set(metrics["sites"]) == expected_sites
    for site in metrics["sites"].values():
        groups = site["groups"]
        assert "remainder" in groups
        for group in groups.values():
            assert "solved_mean" in group
            assert "failed_mean" in group
            assert "difference" in group
            assert "difference_ci" in group
            assert "auroc" in group
            if metrics["n_solved"] == 0 or metrics["n_failed"] == 0:
                assert group["difference"] is None
                assert group["auroc"] is None
            else:
                assert group["difference"] is not None or group["auroc"] is None
