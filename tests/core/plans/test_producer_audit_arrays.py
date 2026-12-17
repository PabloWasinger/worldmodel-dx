"""Tests for the native producer's v3 audit group (design.md decision 10 of
`port-planning-instruments`; task 4.4). Task 4.4's own wording: on the fixture (`perfect`
preset, five screened goals) the native `closed_loop` artifact stores the audit group of the
origin's `_adaptive_payload` at `2e5abcb` (`adaptive.{episode_ids,replan_indices,candidate_ids,
actions,selector_costs,topk_indices,final_costs,best_costs,official_success,final_success,
refined_mean_final_cost,refined_mean_final_success}`, one row per audited replan, candidates
along the second axis, the truth arrays from `adapter.simulate` of each candidate), and the
native `fixed_pool` artifact stores the group `_fixed_payload` wrote per selector
(`fixed_pool.<selector>_predicted_costs`, `fixed_pool.<selector>_real_costs`,
`fixed_pool.task_final_costs`, `fixed_pool.official_success`, `fixed_pool.final_success`),
with the names `selection_availability/measure.py` and `calibration_gap/measure.py` read; an
imported v3 bundle and a native artifact of the same mode expose the same array names.

`producer.py::_produce_closed_loop`/`_produce_fixed_pool` currently store only the narrower
group task 5.2 shipped (`adaptive.{episode_ids,replan_index,selector_costs,true_costs}`;
`fixed_pool.{episode_ids,actions,selector_costs,oracle_costs}`) -- neither the origin's own
field names (`replan_index` singular, not `replan_indices`) nor the per-candidate truth split
(`final_costs`/`best_costs`/`official_success`/`final_success`, not one `true_costs` scalar per
candidate) task 4.4 requires. Every assertion below that reads a name from the list above (not
already present today) is this task's own red phase: it fails on the missing array, per this
task's own "Verify".

Two structural pieces beyond mere presence, both tied to the module docstring of `execution.py`
("every context frame ... rendered fresh", "the audit-time read of data the evaluator already
produces") and to `cost.py::SimulatorCost` (already proven, task 4.2, to score a candidate as
`criterion_distance(adapter.simulate(start, raw_actions)[-1], goal)`):

- `adaptive.final_costs`/`adaptive.best_costs`/`adaptive.official_success`/
  `adaptive.final_success` are recomputed here independently, per candidate, by calling
  `adapter.simulate` on the stored `adaptive.actions` from the stored `episodes.initial_states`
  -- the origin's own `simstate.trace_truth` reduction (`WMDX_LEGACY_REPO` at `2e5abcb`:
  `mpc/simstate.py::trace_truth`, `mpc/audit.py::SimulatorCandidateEvaluator.evaluate`): the
  states scored are the pre-action start state *and* every post-action state, `best` is the
  minimum criterion distance over that whole list, `final` is the last entry's distance, and
  `official_success`/`final_success` are "any of those states is a success"/"the last one is".
- `fixed_pool.<selector>_predicted_costs`/`fixed_pool.task_final_costs` are compared against a
  freshly-derived reference built the same way `producer.py::_produce_fixed_pool`'s own loop
  does it: one `run_fixed_pool` call per window, sharing one solver/oracle pair across windows
  in window order (task 4.1's own CRN test, `test_execution.py`, already proved a *single*
  `run_fixed_pool` call bitwise-reproducible under a matching seed; this reuses that same
  entry point rather than re-deriving its arithmetic).

`fixed_pool.<selector>_real_costs` has no independent oracle here (it needs the selector's own
ranking formula re-applied to the *real* terminal latent, `mpc/audit.py::score_calibration`'s
own input -- reproducing that bit-exactly would duplicate task 4.5's own implementation rather
than test it) and is checked only structurally: present, finite, non-negative, candidate-shaped.

Fixture: `SyntheticWorldAdapter`/`SyntheticModel.from_preset("perfect", ...)`/`SyntheticSource`,
`test_producer.py`'s own screening parameters (`_GOAL_OFFSET=5, _STRIDE=3,
_MIN_BLOCK_DISPLACEMENT=0.02, _SEED=0`; that module's own docstring: "already known non-empty
and reliable") and deliberately small, fast planner numbers (`_NUM_SAMPLES=8, _N_STEPS=1,
_HORIZON=3, _TOPK=2, _EVAL_BUDGET=6`) -- `episodes=5` for this task's own "five screened goals".
Module-scoped fixtures (`closed_loop_case`/`fixed_pool_case`) produce each artifact once; every
test in this file only asserts on the result, the same pattern `test_plans_reference.py` and
`test_data_reference.py` already use for an expensive, read-only fixture.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gymnasium.spaces import Box
from stable_worldmodel.policy import PlanConfig

from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.plans.cost import LatentMSECost, SimulatorCost
from worldmodel_dx.core.artifacts.plans.execution import run_fixed_pool
from worldmodel_dx.core.artifacts.plans.goals import GoalWindow, select_goal_windows
from worldmodel_dx.core.artifacts.plans.legacy import import_v3_artifact
from worldmodel_dx.core.artifacts.plans.policy import Planner
from worldmodel_dx.core.artifacts.plans.producer import produce_plans
from worldmodel_dx.core.artifacts.plans.solver import BoundedCEMSolver
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.env.protocol import EnvAdapter
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel
from worldmodel_dx.synthetic.world import PushWorld

_DATASET_UID = "producer-audit-fixture-uid"
_SPLIT_SALT = "producer-audit-fixture-salt"
_WORLD_CONFIG = SyntheticConfig()
_MODEL_CONFIG = SyntheticConfig(history=1)
_MODEL_IDENTITY = {"preset": "perfect", "seed": 0}

# Screening parameters: test_producer.py's own proven values (this module's own docstring) --
# the pool `select_goal_windows` returns from these is already known non-empty and reliable.
_GOAL_OFFSET = 5
_MIN_BLOCK_DISPLACEMENT = 0.02
_STRIDE = 3
_SEED = 0

# "Five screened goals" (task 4.4's own wording).
_EPISODES = 5

# Planner numbers: deliberately small and fast (test_producer.py's own convention) -- no test
# below depends on these actually solving anything.
_EVAL_BUDGET = 6
_NUM_SAMPLES = 8
_N_STEPS = 1
_HORIZON = 3
_TOPK = 2
_VAR_SCALE = 1.0
_ACTION_DIM = 2


# ================================================================================================
# Fixture plumbing, copied from test_producer.py (this module's own docstring: each test file
# in this tree fixes its own concrete fixture surface rather than importing another file's).
# ================================================================================================


def _composition(
    dataset: SyntheticDataset,
) -> tuple[CombinedDataset, DatasetManifest, CompositionSpec]:
    source = SyntheticSource(dataset, dataset_uid=_DATASET_UID, name="producer-audit-fixture")
    manifest = DatasetManifest(
        dataset_id="producer-audit-fixture",
        content_hash="sha256:0",
        dataset_uid=_DATASET_UID,
        env_id="synthetic/PushWorld-v1",
        n_episodes=len(source.lengths),
        split_salt=_SPLIT_SALT,
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("producer-audit-fixture", "all")])
    return combined, manifest, spec


def _contract(*, mode: str, selector: str, episodes: int) -> EvaluationContract:
    planner = PlannerContract(
        horizon=_HORIZON,
        num_samples=_NUM_SAMPLES,
        n_steps=_N_STEPS,
        topk=_TOPK,
        var_scale=_VAR_SCALE,
        receding_horizon=1,
        warm_start=True,
        cost=selector,
        open_loop=False,
    )
    task = TaskContract(
        episodes=episodes,
        goal_offset=_GOAL_OFFSET,
        eval_budget=_EVAL_BUDGET,
        min_block_displacement=_MIN_BLOCK_DISPLACEMENT,
    )
    contract = EvaluationContract(
        protocol="v3", mode=mode, selector=selector, seed=_SEED, planner=planner, task=task
    )
    contract.validate()
    return contract


def _adapter() -> SyntheticWorldAdapter:
    return SyntheticWorldAdapter(PushWorld(_WORLD_CONFIG))


def _perfect_model() -> SyntheticModelAdapter:
    return SyntheticModelAdapter(SyntheticModel.from_preset("perfect", _MODEL_CONFIG, seed=0))


def _configured_solver(
    model, *, contract: EvaluationContract, n_steps: int | None = None
) -> BoundedCEMSolver:
    solver = BoundedCEMSolver(
        model,
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed], dtype=np.float32),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed], dtype=np.float32),
        action_scaler=None,
        num_samples=contract.planner.num_samples,
        n_steps=contract.planner.n_steps if n_steps is None else n_steps,
        topk=contract.planner.topk,
        var_scale=contract.planner.var_scale,
        seed=contract.seed,
    )
    solver.configure(
        action_space=Box(
            -_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed, shape=(1, 2), dtype=np.float32
        ),
        n_envs=1,
        config=PlanConfig(
            horizon=contract.planner.horizon,
            receding_horizon=contract.planner.receding_horizon,
            action_block=1,
        ),
    )
    return solver


def _planner(solver: BoundedCEMSolver, *, contract: EvaluationContract) -> Planner:
    return Planner(
        solver,
        horizon=contract.planner.horizon,
        receding_horizon=contract.planner.receding_horizon,
        warm_start=contract.planner.warm_start,
        action_block=1,
    )


def _screen(
    dataset: CombinedDataset, manifest: DatasetManifest, adapter, *, contract: EvaluationContract
) -> list[GoalWindow]:
    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split="train",
        stride=_STRIDE,
        rng=np.random.default_rng(_SEED),
    )
    assert windows, "the fixture's proven screening parameters (module docstring) yielded none"
    return windows


# ================================================================================================
# Module-scoped fixtures: each artifact is produced once, every test below only asserts on it
# (module docstring: the same pattern test_plans_reference.py/test_data_reference.py already
# use for an expensive, read-only fixture).
# ================================================================================================


@dataclass(frozen=True)
class _ClosedLoopCase:
    artifact: Artifact
    contract: EvaluationContract
    windows: list[GoalWindow]
    adapter: EnvAdapter


@dataclass(frozen=True)
class _FixedPoolCase:
    artifact: Artifact
    contract: EvaluationContract
    windows: list[GoalWindow]
    adapter: EnvAdapter
    dataset: CombinedDataset


@pytest.fixture(scope="module")
def closed_loop_case(synthetic_dataset: SyntheticDataset, tmp_path_factory) -> _ClosedLoopCase:
    store = ArtifactStore(tmp_path_factory.mktemp("producer-audit-closed-loop"))
    dataset, manifest, spec = _composition(synthetic_dataset)
    adapter = _adapter()
    contract = _contract(mode="closed_loop", selector="latent_mse", episodes=_EPISODES)
    windows = _screen(dataset, manifest, adapter, contract=contract)[: contract.task.episodes]
    assert len(windows) == _EPISODES, "expected exactly five screened goals (task 4.4)"

    model = _perfect_model()
    cost = LatentMSECost(model, history=1, action_scaler=None)
    oracle = SimulatorCost(adapter, action_scaler=None, action_block=1)
    solver = _configured_solver(cost, contract=contract)
    planner = _planner(solver, contract=contract)

    artifact = produce_plans(
        store,
        model,
        _MODEL_IDENTITY,
        dataset,
        spec,
        adapter,
        windows,
        contract=contract,
        screening_stride=_STRIDE,
        planner=planner,
        cost=cost,
        oracle=oracle,
    )
    return _ClosedLoopCase(artifact=artifact, contract=contract, windows=windows, adapter=adapter)


@pytest.fixture(scope="module")
def fixed_pool_case(synthetic_dataset: SyntheticDataset, tmp_path_factory) -> _FixedPoolCase:
    store = ArtifactStore(tmp_path_factory.mktemp("producer-audit-fixed-pool"))
    dataset, manifest, spec = _composition(synthetic_dataset)
    adapter = _adapter()
    contract = _contract(mode="fixed_pool", selector="latent_mse", episodes=_EPISODES)
    windows = _screen(dataset, manifest, adapter, contract=contract)[: contract.task.episodes]
    assert len(windows) == _EPISODES, "expected exactly five screened goals (task 4.4)"

    model = _perfect_model()
    cost = LatentMSECost(model, history=1, action_scaler=None)
    oracle = SimulatorCost(adapter, action_scaler=None, action_block=1)
    solver = _configured_solver(cost, contract=contract, n_steps=1)

    artifact = produce_plans(
        store,
        model,
        _MODEL_IDENTITY,
        dataset,
        spec,
        adapter,
        windows,
        contract=contract,
        screening_stride=_STRIDE,
        solver=solver,
        oracle=oracle,
    )
    return _FixedPoolCase(
        artifact=artifact, contract=contract, windows=windows, adapter=adapter, dataset=dataset
    )


def _names_under(artifact: Artifact, prefix: str) -> set[str]:
    return {key[len(prefix) :] for key in artifact.arrays if key.startswith(prefix)}


# ================================================================================================
# closed_loop: the full `adaptive.*` audit group (task 4.4's own name list), one row per
# audited replan, candidates along the second axis.
# ================================================================================================

_ADAPTIVE_NAMES = frozenset(
    {
        "episode_ids",
        "replan_indices",
        "candidate_ids",
        "actions",
        "selector_costs",
        "topk_indices",
        "final_costs",
        "best_costs",
        "official_success",
        "final_success",
        "refined_mean_final_cost",
        "refined_mean_final_success",
        "refined_mean_actions",
        "requested_horizons",
        "action_block_sizes",
        "refined_mean_evaluated_horizons",
        "candidate_evaluated_horizons",
        "receding_prefix_horizons",
        "audit_reducers",
        "refined_mean_realized_action_lengths",
        "candidate_realized_action_lengths",
    }
)


def test_closed_loop_artifact_stores_the_full_adaptive_audit_group(
    closed_loop_case: _ClosedLoopCase,
) -> None:
    """Task 4.4's own name list, verbatim: `adaptive.{episode_ids,replan_indices,candidate_ids,
    actions,selector_costs,topk_indices,final_costs,best_costs,official_success,final_success,
    refined_mean_final_cost,refined_mean_final_success}`. Fails on the missing arrays today --
    `producer.py::_produce_closed_loop` currently writes only `adaptive.{episode_ids,
    replan_index,selector_costs,true_costs}` (this file's own module docstring)."""
    artifact = closed_loop_case.artifact
    n_episodes = len(closed_loop_case.windows)

    present = _names_under(artifact, "adaptive.")
    missing = _ADAPTIVE_NAMES - present
    assert not missing, (
        f"adaptive.* is missing the origin's own audit array names: {sorted(missing)}"
    )

    n_candidates = artifact.arrays["adaptive.selector_costs"].shape[1]
    assert n_candidates == _NUM_SAMPLES

    # One row per audited replan: one audited replan per episode (spec "Closed loop with
    # audited candidates"; producer.py's own invariant check).
    for name in (
        "episode_ids",
        "replan_indices",
        "refined_mean_final_cost",
        "refined_mean_final_success",
    ):
        assert artifact.arrays[f"adaptive.{name}"].shape == (n_episodes,), name
    assert artifact.arrays["adaptive.episode_ids"].tolist() == [
        w.episode for w in closed_loop_case.windows
    ]
    assert artifact.arrays["adaptive.replan_indices"].tolist() == [0] * n_episodes

    # Candidates along the second axis.
    for name in (
        "candidate_ids",
        "selector_costs",
        "final_costs",
        "best_costs",
        "official_success",
        "final_success",
    ):
        assert artifact.arrays[f"adaptive.{name}"].shape == (n_episodes, n_candidates), name
    assert artifact.arrays["adaptive.actions"].shape[:2] == (n_episodes, n_candidates)
    topk_indices = artifact.arrays["adaptive.topk_indices"]
    assert topk_indices.shape == (n_episodes, closed_loop_case.contract.planner.topk)

    # `candidate_ids` is the origin's own alignment convention
    # (`legacy.py::_validate_candidate_arrays`): row `i` is `arange(n_candidates)`.
    expected_ids = np.tile(np.arange(n_candidates), (n_episodes, 1))
    np.testing.assert_array_equal(artifact.arrays["adaptive.candidate_ids"], expected_ids)

    selector_costs = artifact.arrays["adaptive.selector_costs"]
    final_costs = artifact.arrays["adaptive.final_costs"]
    best_costs = artifact.arrays["adaptive.best_costs"]
    official_success = artifact.arrays["adaptive.official_success"]
    final_success = artifact.arrays["adaptive.final_success"]
    assert np.all(np.isfinite(selector_costs))
    assert np.all(np.isfinite(final_costs))
    assert np.all(np.isfinite(best_costs))
    assert official_success.dtype == np.bool_
    assert final_success.dtype == np.bool_

    # `topk_indices` names the selector's own topk-lowest-cost candidates.
    for row_costs, row_topk in zip(selector_costs, topk_indices, strict=True):
        expected_topk = set(
            np.argsort(row_costs, kind="mergesort")[
                : closed_loop_case.contract.planner.topk
            ].tolist()
        )
        assert set(row_topk.tolist()) == expected_topk

    # `best` is a minimum over a trajectory that includes the `final` state, so it can never
    # exceed it; `SyntheticWorldAdapter.success` is exactly `criterion_distance < 1` (its own
    # docstring), so `final_success` follows from `final_costs` alone, and any final success is
    # also an official one (official is "any visited state", final is one of those states).
    assert np.all(best_costs <= final_costs + 1e-9)
    np.testing.assert_array_equal(final_success, final_costs < 1.0)
    assert np.all(official_success | ~final_success)

    refined_cost = artifact.arrays["adaptive.refined_mean_final_cost"]
    refined_success = artifact.arrays["adaptive.refined_mean_final_success"]
    assert np.all(np.isfinite(refined_cost))
    assert refined_success.dtype == np.bool_
    np.testing.assert_array_equal(refined_success, refined_cost < 1.0)
    assert artifact.arrays["adaptive.refined_mean_actions"].shape[:2] == (n_episodes, _HORIZON)
    np.testing.assert_array_equal(artifact.arrays["adaptive.requested_horizons"], _HORIZON)
    np.testing.assert_array_equal(
        artifact.arrays["adaptive.action_block_sizes"],
        artifact.arrays["adaptive.refined_mean_actions"].shape[1] // _HORIZON,
    )
    np.testing.assert_array_equal(
        artifact.arrays["adaptive.refined_mean_evaluated_horizons"], _HORIZON
    )
    np.testing.assert_array_equal(
        artifact.arrays["adaptive.candidate_evaluated_horizons"], _HORIZON
    )
    np.testing.assert_array_equal(artifact.arrays["adaptive.receding_prefix_horizons"], 1)
    assert set(artifact.arrays["adaptive.audit_reducers"].tolist()) == {"terminal_distance"}
    np.testing.assert_array_equal(
        artifact.arrays["adaptive.refined_mean_realized_action_lengths"], _HORIZON
    )
    np.testing.assert_array_equal(
        artifact.arrays["adaptive.candidate_realized_action_lengths"], _HORIZON
    )


def test_closed_loop_adaptive_group_feeds_selection_availability_measure(
    closed_loop_case: _ClosedLoopCase,
) -> None:
    """Task 4.4's own wording: "with the names `selection_availability/measure.py` ... read"
    -- proven here by actually calling it, not merely by transcribing its own field reads: the
    `adaptive.*` group, stripped of its prefix (`core/runner/run.py`'s own convention for a
    `plans` artifact array group), must give exactly the keys `measure` indexes; a missing one
    raises `KeyError` today (this file's own red phase), the same reason the previous test's
    own presence check fails."""
    from worldmodel_dx.instruments.planning.selection_availability.measure import measure

    artifact = closed_loop_case.artifact
    adaptive = {
        key[len("adaptive.") :]: value
        for key, value in artifact.arrays.items()
        if key.startswith("adaptive.")
    }

    result = measure(adaptive)

    assert result["n_replans"] == len(closed_loop_case.windows)
    assert 0.0 <= result["candidate_available_final_rate"] <= 1.0
    assert 0.0 <= result["argmin_final_success_rate"] <= 1.0


def test_closed_loop_adaptive_truth_arrays_come_from_adapter_simulate_of_each_candidate(
    closed_loop_case: _ClosedLoopCase,
) -> None:
    """Task 4.4's own wording: "the truth arrays from `adapter.simulate` of each candidate".
    Recomputes `final_costs`/`best_costs`/`official_success` independently per candidate, the
    same way the origin's `simstate.trace_truth` does over `SimulatorCandidateEvaluator.
    evaluate`'s own trajectory (`WMDX_LEGACY_REPO` at `2e5abcb`): the audited replan happens
    from the episode's own start state before any action is taken (`execution.py`'s own module
    docstring), so `states = [initial_state] + adapter.simulate(initial_state, raw_actions)`.
    """
    artifact = closed_loop_case.artifact
    adapter = closed_loop_case.adapter
    n_episodes = len(closed_loop_case.windows)

    initial_states = artifact.arrays["episodes.initial_states"]
    goal_states = artifact.arrays["episodes.goal_states"]
    actions = artifact.arrays["adaptive.actions"]
    final_costs = artifact.arrays["adaptive.final_costs"]
    best_costs = artifact.arrays["adaptive.best_costs"]
    official_success = artifact.arrays["adaptive.official_success"]
    n_candidates = actions.shape[1]

    for i in range(n_episodes):
        start = initial_states[i]
        goal = goal_states[i]
        for c in range(n_candidates):
            trajectory = adapter.simulate(start, actions[i, c])
            visited = [start, *trajectory]
            costs = [adapter.criterion_distance(state, goal) for state in visited]

            assert final_costs[i, c] == pytest.approx(costs[-1], rel=1e-4, abs=1e-6)
            assert best_costs[i, c] == pytest.approx(min(costs), rel=1e-4, abs=1e-6)
            expected_official = any(adapter.success(state, goal) for state in visited)
            assert bool(official_success[i, c]) == expected_official


# ================================================================================================
# fixed_pool: the names `selection_availability/measure.py` and `calibration_gap/measure.py`
# read (task 4.4's own wording).
# ================================================================================================


def test_fixed_pool_artifact_stores_the_names_the_two_downstream_instruments_read(
    fixed_pool_case: _FixedPoolCase,
) -> None:
    """`selection_availability/measure.py` never touches `fixed_pool.*`;
    `calibration_gap/measure.py` reads `fixed_pool["task_final_costs"]`,
    `fixed_pool["final_success"]`, and per selector `fixed_pool[f"{selector}_predicted_costs"]`/
    `fixed_pool[f"{selector}_real_costs"]` (both read directly off the two modules in this
    tree). Fails on the missing arrays today -- `producer.py::_produce_fixed_pool` currently
    writes only `fixed_pool.{episode_ids,actions,selector_costs,oracle_costs}` (this file's own
    module docstring)."""
    artifact = fixed_pool_case.artifact
    selector = fixed_pool_case.contract.selector
    n_episodes = len(fixed_pool_case.windows)

    expected_names = {
        f"{selector}_predicted_costs",
        f"{selector}_real_costs",
        "task_final_costs",
        "official_success",
        "final_success",
    }
    present = _names_under(artifact, "fixed_pool.")
    missing = expected_names - present
    assert not missing, (
        f"fixed_pool.* is missing the names calibration_gap/measure.py reads: {sorted(missing)}"
    )

    predicted = artifact.arrays[f"fixed_pool.{selector}_predicted_costs"]
    real = artifact.arrays[f"fixed_pool.{selector}_real_costs"]
    task_final_costs = artifact.arrays["fixed_pool.task_final_costs"]
    official_success = artifact.arrays["fixed_pool.official_success"]
    final_success = artifact.arrays["fixed_pool.final_success"]

    n_candidates = predicted.shape[1]
    assert n_candidates == _NUM_SAMPLES
    for name, values in (
        ("predicted_costs", predicted),
        ("real_costs", real),
        ("task_final_costs", task_final_costs),
        ("official_success", official_success),
        ("final_success", final_success),
    ):
        assert values.shape == (n_episodes, n_candidates), name

    assert np.all(np.isfinite(predicted)) and np.all(predicted >= 0)
    assert np.all(np.isfinite(real)) and np.all(real >= 0)
    assert np.all(np.isfinite(task_final_costs))
    assert official_success.dtype == np.bool_
    assert final_success.dtype == np.bool_

    # Same invariant as the closed-loop group: success is exactly criterion_distance < 1, and
    # any final success is also an official one.
    np.testing.assert_array_equal(final_success, task_final_costs < 1.0)
    assert np.all(official_success | ~final_success)


def test_fixed_pool_group_feeds_calibration_gap_measure(fixed_pool_case: _FixedPoolCase) -> None:
    """Task 4.4's own wording: "with the names ... `calibration_gap/measure.py` read" -- proven
    here by actually calling it, not merely by transcribing its own field reads: the
    `fixed_pool.*` group, stripped of its prefix, must give exactly the keys `measure` indexes
    for the deployed selector; a missing one raises `KeyError` today (this file's own red
    phase)."""
    from worldmodel_dx.instruments.planning.calibration_gap.measure import measure

    artifact = fixed_pool_case.artifact
    selector = fixed_pool_case.contract.selector
    fixed_pool = {
        key[len("fixed_pool.") :]: value
        for key, value in artifact.arrays.items()
        if key.startswith("fixed_pool.")
    }

    result = measure(fixed_pool)

    assert selector in result
    assert set(result[selector]) == {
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


def test_fixed_pool_predicted_and_task_final_costs_reproduce_run_fixed_pool(
    fixed_pool_case: _FixedPoolCase,
) -> None:
    """`fixed_pool.<selector>_predicted_costs`/`fixed_pool.task_final_costs` are the model's own
    predicted cost and the oracle's own true final cost per candidate -- exactly what
    `execution.py::run_fixed_pool` already computes and returns as `FixedPoolResult.
    selector_costs`/`.oracle_costs` (task 4.1, already proven bitwise-reproducible under a
    shared seed by `test_execution.py`). `producer.py::_produce_fixed_pool` shares *one* solver
    across every window in the loop (its own source, read during this task's own research), so
    the reference below reproduces that same solver-reuse-across-windows sequence rather than
    reseeding fresh per window."""
    artifact = fixed_pool_case.artifact
    contract = fixed_pool_case.contract
    selector = contract.selector
    adapter = fixed_pool_case.adapter
    dataset = fixed_pool_case.dataset

    predicted = artifact.arrays[f"fixed_pool.{selector}_predicted_costs"]
    task_final_costs = artifact.arrays["fixed_pool.task_final_costs"]

    reference_model = _perfect_model()
    reference_cost = LatentMSECost(reference_model, history=1, action_scaler=None)
    reference_oracle = SimulatorCost(adapter, action_scaler=None, action_block=1)
    reference_solver = _configured_solver(reference_cost, contract=contract, n_steps=1)
    reference = [
        run_fixed_pool(
            adapter,
            reference_solver,
            reference_oracle,
            contract=contract,
            dataset=dataset,
            window=window,
        )
        for window in fixed_pool_case.windows
    ]

    for index, result in enumerate(reference):
        np.testing.assert_allclose(
            predicted[index], result.selector_costs.numpy(), rtol=1e-4, atol=1e-6
        )
        np.testing.assert_allclose(
            task_final_costs[index], result.oracle_costs.numpy(), rtol=1e-4, atol=1e-6
        )


# ================================================================================================
# Import parity: an imported v3 bundle and a native artifact of the same mode expose the same
# array names (design.md decision 10).
# ================================================================================================


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    np.savez(path, schema_version=np.asarray(3), **arrays)


def _origin_contract_dict(
    *, mode: str, selector: str, episodes: int, n_candidates: int
) -> dict[str, Any]:
    """The origin's own `asdict(EvaluationContract)` shape (`tests/core/plans/test_legacy.py`'s
    own module docstring): a 7-field `planner`, no `cost`/`open_loop`."""
    return {
        "protocol": "v3",
        "mode": mode,
        "selector": selector,
        "seed": 0,
        "planner": {
            "horizon": _HORIZON,
            "num_samples": n_candidates,
            "n_steps": _N_STEPS,
            "topk": _TOPK,
            "var_scale": _VAR_SCALE,
            "receding_horizon": 1,
            "warm_start": True,
        },
        "task": {
            "episodes": episodes,
            "goal_offset": _GOAL_OFFSET,
            "eval_budget": _EVAL_BUDGET,
            "min_block_displacement": _MIN_BLOCK_DISPLACEMENT,
        },
    }


def _minimal_episode_arrays(episodes: int) -> dict[str, np.ndarray]:
    """`legacy.py::_REQUIRED_EPISODE_FIELDS`, the minimum `closed_loop` mode needs beside the
    adaptive group under test -- values are placeholders, only the array *names* matter here."""
    return {
        "episode_ids": np.arange(episodes, dtype=np.int64),
        "official_success": np.zeros(episodes, dtype=bool),
        "final_success": np.zeros(episodes, dtype=bool),
        "best_criterion_distance": np.ones(episodes),
        "final_criterion_distance": np.ones(episodes),
    }


def _full_adaptive_arrays(*, episodes: int, n_candidates: int) -> dict[str, np.ndarray]:
    """`mpc/evaluation.py::_adaptive_payload`'s own array names at `2e5abcb` (task 4.4's own
    name list) -- placeholder values, `legacy.py`'s own shape/finiteness checks satisfied."""
    return {
        "episode_ids": np.arange(episodes, dtype=np.int64),
        "replan_indices": np.zeros(episodes, dtype=np.int64),
        "candidate_ids": np.tile(np.arange(n_candidates), (episodes, 1)),
        "actions": np.zeros((episodes, n_candidates, _HORIZON, _ACTION_DIM)),
        "selector_costs": np.ones((episodes, n_candidates)),
        "topk_indices": np.tile(np.arange(_TOPK), (episodes, 1)),
        "final_costs": np.ones((episodes, n_candidates)),
        "best_costs": np.ones((episodes, n_candidates)),
        "official_success": np.zeros((episodes, n_candidates), dtype=bool),
        "final_success": np.zeros((episodes, n_candidates), dtype=bool),
        "refined_mean_final_cost": np.ones(episodes),
        "refined_mean_final_success": np.zeros(episodes, dtype=bool),
    }


def _full_fixed_pool_arrays(
    *, episodes: int, n_candidates: int, selector: str
) -> dict[str, np.ndarray]:
    """`mpc/evaluation.py::_fixed_payload`'s own array names at `2e5abcb`."""
    return {
        "episode_ids": np.arange(episodes, dtype=np.int64),
        "candidate_ids": np.tile(np.arange(n_candidates), (episodes, 1)),
        "actions": np.zeros((episodes, n_candidates, _HORIZON, _ACTION_DIM)),
        "task_final_costs": np.ones((episodes, n_candidates)),
        "official_success": np.zeros((episodes, n_candidates), dtype=bool),
        "final_success": np.zeros((episodes, n_candidates), dtype=bool),
        f"{selector}_predicted_costs": np.ones((episodes, n_candidates)),
        f"{selector}_real_costs": np.ones((episodes, n_candidates)),
    }


def _write_v3_bundle(
    output_dir: Path, *, mode: str, selector: str, episodes: int, n_candidates: int
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = _origin_contract_dict(
        mode=mode, selector=selector, episodes=episodes, n_candidates=n_candidates
    )
    _write_json(
        output_dir / "metrics.json",
        {"schema_version": 3, "protocol": "v3", "contract": contract, "artifacts": {}},
    )
    _write_json(
        output_dir / "provenance.json",
        {
            "schema_version": 3,
            "commit": "abc123",
            "dirty": False,
            "command": ["python", "run.py"],
            "run_id": "run-0",
            "checkpoint": "/tmp/model.ckpt",
            "dataset_id": "fixture",
            "dataset_content_hash": "sha256:data",
            "seed": 0,
        },
    )
    if mode == "closed_loop":
        _write_npz(output_dir / "episodes.npz", _minimal_episode_arrays(episodes))
        _write_npz(
            output_dir / "adaptive_candidates.npz",
            _full_adaptive_arrays(episodes=episodes, n_candidates=n_candidates),
        )
    elif mode == "fixed_pool":
        _write_npz(
            output_dir / "fixed_pool.npz",
            _full_fixed_pool_arrays(
                episodes=episodes, n_candidates=n_candidates, selector=selector
            ),
        )
    else:
        raise ValueError(f"unsupported mode for this fixture: {mode!r}")
    return output_dir


def test_imported_closed_loop_bundle_omits_new_comparable_audit_names(
    closed_loop_case: _ClosedLoopCase, tmp_path: Path
) -> None:
    """Imported v3 arrays retain their historical names; only native runs have horizon proof."""
    directory = _write_v3_bundle(
        tmp_path / "v3-closed-loop",
        mode="closed_loop",
        selector=closed_loop_case.contract.selector,
        episodes=len(closed_loop_case.windows),
        n_candidates=_NUM_SAMPLES,
    )
    imported = import_v3_artifact(directory, ArtifactStore(tmp_path / "imported"))

    historical_names = _names_under(imported, "adaptive.")
    native_names = _names_under(closed_loop_case.artifact, "adaptive.")
    comparable_audit_names = {
        "refined_mean_actions",
        "requested_horizons",
        "action_block_sizes",
        "refined_mean_evaluated_horizons",
        "candidate_evaluated_horizons",
        "receding_prefix_horizons",
        "audit_reducers",
        "refined_mean_realized_action_lengths",
        "candidate_realized_action_lengths",
    }
    assert native_names - historical_names == comparable_audit_names
    assert historical_names <= native_names


def test_imported_fixed_pool_bundle_and_native_artifact_expose_the_same_fixed_pool_names(
    fixed_pool_case: _FixedPoolCase, tmp_path: Path
) -> None:
    """Same parity check as above, `fixed_pool` mode (design.md decision 10)."""
    directory = _write_v3_bundle(
        tmp_path / "v3-fixed-pool",
        mode="fixed_pool",
        selector=fixed_pool_case.contract.selector,
        episodes=len(fixed_pool_case.windows),
        n_candidates=_NUM_SAMPLES,
    )
    imported = import_v3_artifact(directory, ArtifactStore(tmp_path / "imported"))

    assert _names_under(imported, "fixed_pool.") == _names_under(
        fixed_pool_case.artifact, "fixed_pool."
    )
