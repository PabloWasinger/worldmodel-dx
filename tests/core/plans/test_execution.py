"""Tests for closed-loop execution (design "Contracts": execution.py; decisions 2, 3, 8, 9;
spec.md "Closed loop with audited candidates", "Fixed pool and control under common random
numbers"). Three groups, per task 4.1:

1. A port of `tests/test_mpc_execution.py` at `2e5abcb`: `EpisodeRecord`/`EvaluationTrace` are
   unchanged by this design (design.md "Contracts" lists them with no departure noted, unlike
   every other module in this change), so the origin's own tests port verbatim.
2. The closed-loop known-answer test (task 4.1's own wording): five screened goals, the
   `perfect` model preset, 64 candidates, 3 solver steps, horizon 5, receding 1 -- at least four
   successes, the oracle at least as many, one audited replan per episode with a true cost per
   candidate. Round 2 (blocking finding on the previous round's second, `SimulatorCost`-as-
   deployed-solver-cost run): "the oracle at least as many" is read directly off that same
   audited pool's true costs -- `true_costs.min() < 1.0` per episode -- never a second,
   independent `Planner`-driven closed loop. `SimulatorCost.get_cost` (cost.py, task 3.2)
   hard-requires `info_dict['state']`/`['goal_state']`; `Planner.plan(context, goal)` (policy.py,
   task 4.2, pinned by `test_policy.py`) only ever builds `info_dict['pixels']`/`['goal']` from a
   pixel context and a pixel goal frame -- there is no path for `SimulatorCost` to reach a
   `Planner`-mediated solve without a `KeyError`, and no such path is documented in design.md's
   Contracts (`plan(context, goal) -> actions`, nothing more). The oracle's own success is
   instead exactly what `EnvAdapter.criterion_distance`'s own protocol contract already defines
   it to be ("below one if and only if `success` holds", `protocol.py`): the best (lowest true
   cost) candidate of the audited pool `oracle.get_cost` already scores succeeds if and only if
   that minimum is below one -- an audit-time read of data `ClosedLoopEvaluator` already
   produces (design decision 2: "the oracle scores candidates with `adapter.simulate` from the
   current state"), not a second solver run.
3. The fixed-pool and control CRN tests: same seed, bitwise pool, matching noise hash (design
   decision 3: "the fixed pool is drawn once and scored by every selector and by the oracle...
   the control policy draws from the same seed... `meta.json` records the seed and the noise
   hash so a CRN audit can compare cells").

`ClosedLoopEvaluator(adapter, planner, cost, oracle, *, contract)`, `run_fixed_pool`, and
`run_control` are new (task 4.1): design.md "Contracts" names only the four symbols above plus
`EpisodeRecord`/`EvaluationTrace` for `execution.py`, not their own parameter shapes, so groups
2-3 below fix a concrete, minimal surface for them, empirically validated against the *already
implemented* pieces this design is built from (`contracts.py`, `goals.py`, `worlds.py`,
`solver.py`, `cost.py` -- tasks 2.2 and 3.2, both green) before being written here:

- `ClosedLoopEvaluator.run(dataset, windows) -> EvaluationTrace` runs one episode per
  `GoalWindow` sequentially on the one `EnvAdapter` (decision 2), replaying each to its own
  start and stopping at `adapter.success` or `contract.task.eval_budget` steps. `cost` is the
  deployed cost model wired into `planner`'s own solver (design decision 1's `LatentMSECost`,
  typically); `oracle` (`SimulatorCost`) additionally scores exactly one replan's candidate
  pool per episode with the true simulator cost, directly (`oracle.get_cost` on a state-based
  info dict the evaluator itself builds, never through `planner`/`Planner.plan`, which only
  ever builds a pixel-based one -- round 2's fix, group 2 below), so every episode's
  `adaptive_captures` entry carries a true cost per candidate the known-answer test reads "the
  oracle succeeds" off of, with no second closed loop.
- `run_fixed_pool(adapter, solver, oracle, *, contract, dataset, window) -> FixedPoolResult`
  draws one candidate population via `solver.solve` (constructed with `n_steps=1`: one sampling
  pass, no CEM refinement -- the "fixed pool" the name promises) and scores it with both
  `solver`'s own deployed cost and `oracle`. Verified below (`validate_fixed_pool` in this
  session's own scratch exploration, mirrored inline) that `BoundedCEMSolver.solve`'s candidate
  sampling depends only on its own seeded `torch_gen` plus the population's mean/var, not on
  which cost model scores it -- so two solvers built with the same seed and configuration, one
  per call, sample bitwise-identical noise.
- `run_control(adapter, *, contract, dataset, window, action_low, action_high) -> ControlResult`
  draws `contract.task.eval_budget` raw actions from a generator seeded by `contract.seed`,
  uniform in `[action_low, action_high]`, and executes them open-loop (decision 8: "the control
  policy draws from the same seed").

Every new integration test below (groups 2-3) runs the *real* `SyntheticWorldAdapter`,
`SyntheticModelAdapter`, `BoundedCEMSolver` and cost models end to end -- design decision 9,
"the fixture is the integration test" -- not fakes: this file's own job is to pin the fixture's
known answer, which only a real run can give.

Task 4.1's red phase: `execution.py` is still the docstring-only stub task 1.2 wrote, so every
import below fails with `ImportError`. Task 4.2 implements `execution.py` against these tests.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from stable_worldmodel.policy import PlanConfig

from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.plans.cost import ACTION_HISTORY_KEY, LatentMSECost, SimulatorCost
from worldmodel_dx.core.artifacts.plans.episodes import ModelContext
from worldmodel_dx.core.artifacts.plans.execution import (
    ClosedLoopEvaluator,
    EpisodeRecord,
    EvaluationTrace,
    _trace_truth,
    run_control,
    run_fixed_pool,
)
from worldmodel_dx.core.artifacts.plans.goals import select_goal_windows
from worldmodel_dx.core.artifacts.plans.policy import CandidateCapture, Planner
from worldmodel_dx.core.artifacts.plans.solver import BoundedCEMSolver
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import CombinedDataset, LoadedSource, parse_selection
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel
from worldmodel_dx.synthetic.world import PushWorld

# ============================================================================================
# 1. Port of tests/test_mpc_execution.py at 2e5abcb: EpisodeRecord/EvaluationTrace are unchanged
#    by this design (module docstring), so the origin's own tests port verbatim.
# ============================================================================================


def _record(episode_id: int, *, n_actions: int = 2) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=episode_id,
        initial_state=np.zeros(7),
        goal_state=np.ones(7),
        final_state=np.full(7, 2.0),
        best_state=np.full(7, 0.5),
        initial_criterion_distance=2.0,
        best_criterion_distance=0.5,
        final_criterion_distance=1.5,
        official_success=episode_id == 7,
        final_success=False,
        first_success_step=3 if episode_id == 7 else None,
        best_step=2,
        executed_actions=np.zeros((n_actions, 2), dtype=np.float32),
        terminated=False,
        truncated=False,
        budget_exhausted=n_actions == 2,
        stop_reason="success" if episode_id == 7 else "budget",
    )


def test_evaluation_trace_preserves_one_record_per_episode() -> None:
    """Origin: `test_evaluation_trace_preserves_one_record_per_episode`."""
    trace = EvaluationTrace.from_episode_records([_record(7), _record(9, n_actions=1)])

    assert trace.episode_ids.tolist() == [7, 9]
    assert trace.official_success.shape == (2,)
    assert trace.final_success.shape == (2,)
    assert trace.executed_actions.shape == (2, 2, 2)
    assert trace.executed_action_lengths.tolist() == [2, 1]
    assert np.isnan(trace.executed_actions[1, 1]).all()


def test_evaluation_trace_rejects_duplicate_episode_ids() -> None:
    """Origin: `test_evaluation_trace_rejects_duplicate_episode_ids`."""
    try:
        EvaluationTrace.from_episode_records([_record(7), _record(7)])
    except ValueError as exc:
        assert "episode IDs" in str(exc)
    else:
        raise AssertionError("duplicate episodes must be rejected")


# ============================================================================================
# Shared fixture-building helpers for groups 2-3 below: one composition, over the shared
# `synthetic_dataset` fixture (tests/conftest.py: 64 episodes, seed 0, "mixed" policy -- the
# exact dataset this session's own scratch exploration validated these parameters against).
# ============================================================================================

_DATASET_UID = "execution-fixture-uid"
_SPLIT_SALT = "execution-fixture-salt"
_WORLD_CONFIG = SyntheticConfig()
_MODEL_CONFIG = SyntheticConfig(history=1)  # design "Risks": the origin's own history_len: 1

# Screening parameters for the closed-loop known-answer test's five goals: chosen and verified
# in this round's own scratch exploration (a manual closed loop and a manual first-replan
# audit over the *already-implemented* contracts.py/goals.py/worlds.py/solver.py/cost.py,
# tasks 2.2/3.2 -- episodes.py/policy.py/execution.py hand-rolled for the exploration only,
# never touched). `goal_offset=5` matches `horizon=5` on purpose: every screened goal is one
# that the dataset's own policy reached in exactly the planner's own horizon, so a single
# CEM-refined plan from the start is itself a comfortable, non-borderline solve (verified:
# every one of the five goals' first-replan pool held a true-cost-best candidate under 0.6,
# threshold 1.0, not a near-miss) -- both the perfect-model closed loop (5/5, 2-6 steps to
# success) and the first-replan audited pool (5/5) solved all five.
_GOAL_OFFSET = 5
_MIN_BLOCK_DISPLACEMENT = 0.02
_STRIDE = 3
_SEED = 0
_EVAL_BUDGET = 25
_NUM_SAMPLES = 64
_N_STEPS = 3
_HORIZON = 5
_TOPK = 8
_VAR_SCALE = 1.0


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, DatasetManifest]:
    """One-source composition over `dataset` (the same pattern `test_goals.py::_composition`
    and `tests/core/test_producers.py::_composition` use)."""
    source = SyntheticSource(dataset, dataset_uid=_DATASET_UID, name="execution-fixture")
    manifest = DatasetManifest(
        dataset_id="execution-fixture",
        content_hash="sha256:0",
        dataset_uid=_DATASET_UID,
        n_episodes=len(source.lengths),
        split_salt=_SPLIT_SALT,
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    return combined, manifest


def _closed_loop_contract(
    *, mode: str, selector: str, budget: int = _EVAL_BUDGET
) -> EvaluationContract:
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
        episodes=5,
        goal_offset=_GOAL_OFFSET,
        eval_budget=budget,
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
    """A `BoundedCEMSolver` wired to `model` and `contract.planner`, configured for this
    fixture's one-env action space (`+-max_speed` per axis, `action_block=1`: the synthetic
    world has no frameskip to fold, unlike PushT)."""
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


# ============================================================================================
# 2. The closed-loop known-answer test (task 4.1's own wording, spec.md "Closed loop with
#    audited candidates").
# ============================================================================================


def test_closed_loop_solves_at_least_four_of_five_screened_goals_and_the_oracle_at_least_as_many(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """task 4.1: "five screened goals, `perfect` preset, 64 candidates, 3 solver steps, horizon
    5, receding 1: at least four successes, the oracle at least as many, one audited replan with
    a true cost per candidate" (spec.md "Fixture episodes"). Runs `ClosedLoopEvaluator` *once*
    on the five `select_goal_windows`-screened goals, with the `perfect`-model `LatentMSECost`
    as the deployed selector; "the oracle at least as many" is then read directly off the same
    run's own audited pool (module docstring, round 2): per episode, the audited pool's true-
    cost-best candidate succeeds exactly when `true_costs.min() < 1.0`
    (`EnvAdapter.criterion_distance`'s own documented invariant, `protocol.py`: "below one if
    and only if `success` holds") -- never a second, independent closed loop built by wiring
    `SimulatorCost` in as a `Planner`-driven solver's deployed cost (round 1's approach, which
    `KeyError`s: `Planner.plan` never builds `info_dict['state']`/`['goal_state']`, only
    `['pixels']`/`['goal']`, per `test_policy.py`)."""
    dataset, manifest = _composition(synthetic_dataset)
    adapter = _adapter()
    screening_contract = _closed_loop_contract(mode="closed_loop", selector="latent_mse")
    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=screening_contract,
        split="train",
        stride=_STRIDE,
        rng=np.random.default_rng(_SEED),
    )
    assert len(windows) == 5, "the five-goal known-answer budget assumes this fixture screens five"

    model = _perfect_model()
    cost = LatentMSECost(model, history=1, action_scaler=None)
    oracle = SimulatorCost(adapter, action_scaler=None, action_block=1)

    model_contract = _closed_loop_contract(mode="closed_loop", selector="latent_mse")
    model_solver = _configured_solver(cost, contract=model_contract)
    model_evaluator = ClosedLoopEvaluator(
        adapter,
        _planner(model_solver, contract=model_contract),
        cost,
        oracle,
        contract=model_contract,
    )
    model_trace = model_evaluator.run(dataset, windows)

    assert model_trace.episode_ids.tolist() == [w.episode for w in windows]

    # spec.md "Fixture episodes": "each record holds initial, goal, final and best states and
    # executed actions" -- pinned here against this real closed-loop run (round 3's finding:
    # the group-1 port above only exercises `EvaluationTrace.from_episode_records` on a
    # hand-built record, so it cannot catch execution.py wiring the wrong state into a field).
    states = np.asarray(dataset.get_col_data("state"), dtype=np.float64)
    row_starts = np.concatenate([[0], np.cumsum(list(dataset.lengths))]).astype(int)
    n_episodes, state_dim = len(windows), states.shape[1]
    for field in ("initial_states", "goal_states", "final_states", "best_states"):
        values = getattr(model_trace, field)
        assert values.shape == (n_episodes, state_dim), field
        assert np.all(np.isfinite(values)), field
    lengths = model_trace.executed_action_lengths
    assert lengths.shape == (n_episodes,)
    assert np.all(lengths >= 1) and np.all(lengths <= _EVAL_BUDGET)
    assert model_trace.executed_actions.shape == (n_episodes, int(lengths.max()), 2)
    for i, window in enumerate(windows):
        row = row_starts[window.episode] + window.start
        expected_initial, expected_goal = states[row], states[row + window.offset]
        # The episode starts where the window says and aims at the window's own goal frame.
        np.testing.assert_allclose(model_trace.initial_states[i], expected_initial, atol=1e-6)
        np.testing.assert_allclose(model_trace.goal_states[i], expected_goal, atol=1e-6)
        # Executed actions: finite within the episode's length, NaN padding beyond it, inside
        # the fixture's action box.
        actions = model_trace.executed_actions[i, : lengths[i]]
        assert np.all(np.isfinite(actions))
        assert np.isnan(model_trace.executed_actions[i, lengths[i] :]).all()
        assert np.all(np.abs(actions) <= _WORLD_CONFIG.max_speed + 1e-6)
        # The final state is what the world does with those actions from that start:
        # `simulate` is pure over (state, actions) and the fixture is deterministic.
        trajectory = adapter.simulate(expected_initial, actions)
        np.testing.assert_allclose(model_trace.final_states[i], trajectory[-1], atol=1e-6)
        # The best state lies on that trajectory (or is the start) and is no farther from the
        # goal than the final one.
        best_step = int(model_trace.best_steps[i])
        assert 0 <= best_step <= int(lengths[i])
        expected_best = expected_initial if best_step == 0 else trajectory[best_step - 1]
        np.testing.assert_allclose(model_trace.best_states[i], expected_best, atol=1e-6)
        assert (
            adapter.criterion_distance(model_trace.best_states[i], expected_goal)
            <= adapter.criterion_distance(model_trace.final_states[i], expected_goal) + 1e-9
        )
    model_successes = int(model_trace.official_success.sum())
    assert model_successes >= 4, (
        f"expected >= 4/5 successes with the perfect model, got {model_successes}"
    )

    # One audited replan per episode (spec.md "the audited pool holds a true cost per
    # candidate"): five episodes, five captures, each covering the full candidate population,
    # each candidate's true cost already computed by `oracle.get_cost` from the replan's own
    # real state (design decision 2) -- no second solver run needed to know whether the pool's
    # best candidate would have succeeded (round 2, module docstring): `criterion_distance`'s
    # own contract makes that read-off exact, not an approximation.
    assert len(model_trace.adaptive_captures) == 5
    oracle_successes = 0
    for capture in model_trace.adaptive_captures:
        assert capture["n_candidates"] == _NUM_SAMPLES
        assert len(capture["selector_costs"]) == _NUM_SAMPLES
        assert len(capture["true_costs"]) == _NUM_SAMPLES
        true_costs = np.asarray(capture["true_costs"])
        assert np.all(np.isfinite(true_costs))
        assert capture["refined_mean_actions"].shape[0] == model_contract.planner.horizon
        assert capture["requested_horizon"] == model_contract.planner.horizon
        assert capture["refined_mean_evaluated_horizon"] == model_contract.planner.horizon
        assert capture["receding_prefix_horizon"] == model_contract.planner.receding_horizon
        assert model_contract.planner.receding_horizon < model_contract.planner.horizon
        if bool(true_costs.min() < 1.0):
            oracle_successes += 1

    assert oracle_successes >= model_successes, (
        f"expected the audited pool's true-cost-best candidate to succeed at least as often as "
        f"the model's own closed loop ({model_successes}/5), got {oracle_successes}/5"
    )


# ============================================================================================
# 3. Fixed-pool and control CRN tests: same seed, bitwise pool, matching noise hash.
# ============================================================================================


@pytest.fixture
def _one_window(synthetic_dataset: SyntheticDataset):
    """One screened goal, reused by both CRN tests below -- the CRN property under test
    ("produced twice with one seed") does not depend on *which* goal is used, only that it is
    held fixed across the two calls being compared."""
    dataset, manifest = _composition(synthetic_dataset)
    adapter = _adapter()
    contract = _closed_loop_contract(mode="fixed_pool", selector="latent_mse")
    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split="train",
        stride=_STRIDE,
        rng=np.random.default_rng(_SEED),
    )
    assert windows
    return dataset, adapter, windows[0]


def test_fixed_pool_is_bitwise_reproducible_under_the_same_seed(_one_window) -> None:
    """spec.md "Same seed, same pool": "the fixed pool is produced twice with one seed" ->
    "the candidate actions are bitwise identical and the recorded noise hash matches" (design
    decision 3). `run_fixed_pool` draws one un-refined candidate population per call
    (`n_steps=1`: module docstring); two independently-constructed solvers sharing the same
    seed/configuration must sample the identical population."""
    dataset, adapter, window = _one_window
    model = _perfect_model()
    cost = LatentMSECost(model, history=1, action_scaler=None)
    oracle = SimulatorCost(adapter, action_scaler=None, action_block=1)
    contract = _closed_loop_contract(mode="fixed_pool", selector="latent_mse")

    first_solver = _configured_solver(cost, contract=contract, n_steps=1)
    second_solver = _configured_solver(cost, contract=contract, n_steps=1)

    first = run_fixed_pool(
        adapter, first_solver, oracle, contract=contract, dataset=dataset, window=window
    )
    second = run_fixed_pool(
        adapter, second_solver, oracle, contract=contract, dataset=dataset, window=window
    )

    assert torch.equal(first.actions, second.actions)
    assert first.noise_hash == second.noise_hash
    torch.testing.assert_close(first.selector_costs, second.selector_costs)
    torch.testing.assert_close(first.oracle_costs, second.oracle_costs)


def test_control_policy_is_bitwise_reproducible_under_the_same_seed(_one_window) -> None:
    """design decision 8: "the control policy draws from the same seed" (spec.md "Fixed pool
    and control under common random numbers"). Two independent `run_control` calls sharing
    `contract.seed` must draw the identical raw action sequence."""
    dataset, adapter, window = _one_window
    contract = _closed_loop_contract(mode="control", selector="random")
    bounds = dict(
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed]),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed]),
    )

    first = run_control(adapter, contract=contract, dataset=dataset, window=window, **bounds)
    second = run_control(adapter, contract=contract, dataset=dataset, window=window, **bounds)

    np.testing.assert_array_equal(first.actions, second.actions)
    assert first.noise_hash == second.noise_hash
    assert np.all(np.abs(first.actions) <= _WORLD_CONFIG.max_speed + 1e-9)


def test_oracle_control_executes_adapter_actions_and_records_the_trace(
    _one_window, monkeypatch
) -> None:
    dataset, adapter, window = _one_window
    contract = _closed_loop_contract(mode="control", selector="oracle")
    calls = []
    original_oracle = adapter.oracle_action

    def oracle_action(state, goal_state):
        action = np.asarray(original_oracle(state, goal_state), dtype=np.float32)
        calls.append((np.asarray(state).copy(), np.asarray(goal_state).copy(), action.copy()))
        return action

    monkeypatch.setattr(adapter, "oracle_action", oracle_action)
    bounds = dict(
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed]),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed]),
    )
    result = run_control(adapter, contract=contract, dataset=dataset, window=window, **bounds)

    assert calls, "oracle selector must call the adapter's OraclePolicy"
    assert len(calls) == result.executed_action_length > 0
    np.testing.assert_array_equal(
        result.executed_actions[: result.executed_action_length],
        np.stack([call[2] for call in calls]),
    )
    assert np.isnan(result.executed_actions[result.executed_action_length :]).all()
    assert all(np.allclose(goal, result.goal_state) for _, goal, _ in calls)
    random_result = run_control(
        adapter,
        contract=_closed_loop_contract(mode="control", selector="random"),
        dataset=dataset,
        window=window,
        **bounds,
    )
    shared_length = min(result.executed_action_length, random_result.executed_action_length)
    assert shared_length > 0
    assert not np.array_equal(
        result.executed_actions[:shared_length], random_result.executed_actions[:shared_length]
    )


def test_oracle_control_requires_oracle_capability_before_stepping(_one_window) -> None:
    dataset, inner, window = _one_window
    contract = _closed_loop_contract(mode="control", selector="oracle")

    class NoOracleAdapter:
        def __init__(self):
            self.steps = 0

        def __getattr__(self, name):
            if name == "oracle_action":
                raise AttributeError(name)
            target = getattr(inner, name)
            if name == "step":

                def step(action):
                    self.steps += 1
                    return target(action)

                return step
            return target

    adapter = NoOracleAdapter()
    bounds = dict(
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed]),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed]),
    )
    with pytest.raises((TypeError, ValueError), match="OraclePolicy|oracle capability"):
        run_control(adapter, contract=contract, dataset=dataset, window=window, **bounds)
    assert adapter.steps == 0


def test_oracle_control_rejects_out_of_bounds_actions_before_step(_one_window, monkeypatch) -> None:
    dataset, adapter, window = _one_window
    contract = _closed_loop_contract(mode="control", selector="oracle")
    steps = []
    monkeypatch.setattr(adapter, "oracle_action", lambda *_: np.array([99.0, 0.0]))
    original_step = adapter.step

    def step(action):
        steps.append(np.asarray(action).copy())
        return original_step(action)

    monkeypatch.setattr(adapter, "step", step)
    bounds = dict(
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed]),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed]),
    )
    with pytest.raises(ValueError, match="oracle action.*bounds|outside.*bounds"):
        run_control(adapter, contract=contract, dataset=dataset, window=window, **bounds)
    assert steps == []


def test_control_records_adapter_truncation_and_stops_early(_one_window, monkeypatch) -> None:
    dataset, inner, window = _one_window
    adapter = _TruncatingAdapter(inner)
    contract = _closed_loop_contract(mode="control", selector="random")
    bounds = dict(
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed]),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed]),
    )
    result = run_control(adapter, contract=contract, dataset=dataset, window=window, **bounds)
    assert adapter.steps == 1
    assert result.terminated is False
    assert result.truncated is True
    assert result.budget_exhausted is False
    assert result.stop_reason == "truncation"


def test_control_records_adapter_termination_without_success(_one_window) -> None:
    dataset, inner, window = _one_window

    class TerminatingAdapter(_NonStoppingAdapter):
        def __getattr__(self, name):
            target = getattr(self.inner, name)
            if name == "step":

                def step(action):
                    self.steps += 1
                    observation, reward, _, _, info = target(action)
                    return observation, reward, True, False, info

                return step
            if name == "success":
                return lambda *_: False
            return target

    adapter = TerminatingAdapter(inner)
    contract = _closed_loop_contract(mode="control", selector="random")
    bounds = dict(
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed]),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed]),
    )
    result = run_control(adapter, contract=contract, dataset=dataset, window=window, **bounds)
    assert adapter.steps == 1
    assert result.official_success is False
    assert result.terminated is True
    assert result.truncated is False
    assert result.budget_exhausted is False
    assert result.stop_reason == "termination"


def test_control_records_budget_stop(_one_window, monkeypatch) -> None:
    dataset, inner, window = _one_window
    adapter = _NonStoppingAdapter(inner)
    contract = _closed_loop_contract(mode="control", selector="random", budget=1)
    bounds = dict(
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed]),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed]),
    )
    result = run_control(adapter, contract=contract, dataset=dataset, window=window, **bounds)
    assert adapter.steps == 1
    assert result.budget_exhausted is True
    assert result.stop_reason == "budget"


def test_control_producer_emits_shared_episode_outcome_trace(_one_window) -> None:
    from worldmodel_dx.core.artifacts.plans.execution import _window_states
    from worldmodel_dx.core.artifacts.plans.producer import _produce_control, output_schema

    dataset, inner, window = _one_window

    class TracedNonStoppingAdapter(_NonStoppingAdapter):
        def __init__(self, wrapped):
            super().__init__(wrapped)
            self.visited_states = []

        def __getattr__(self, name):
            target = getattr(self.inner, name)
            if name == "step":

                def step(action):
                    self.steps += 1
                    observation, reward, _, _, info = target(action)
                    self.visited_states.append(np.asarray(self.inner.get_state()).copy())
                    return observation, reward, False, False, info

                return step
            if name == "success":
                return lambda *_: False
            return target

    adapter = TracedNonStoppingAdapter(inner)
    contract = _closed_loop_contract(mode="control", selector="random", budget=3)
    bounds = dict(
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed]),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed]),
    )
    arrays, _meta = _produce_control(adapter, dataset, [window], contract=contract, **bounds)
    names = set(arrays)
    assert names == set(output_schema(mode="control", selector="random").names)
    assert {
        "episodes.best_states",
        "episodes.best_steps",
        "episodes.final_success",
        "episodes.first_success_steps",
    } <= names
    assert arrays["episodes.final_success"].tolist() == [False]
    assert np.isnan(arrays["episodes.first_success_steps"][0])
    assert arrays["episodes.best_steps"].dtype == np.int64
    start_state, goal_state = _window_states(dataset, window)
    assert arrays["episodes.best_states"].shape == (1, start_state.shape[0])
    assert arrays["episodes.stop_reasons"].tolist() == ["budget"]
    candidates = [start_state, *adapter.visited_states]
    distances = [inner.criterion_distance(state, goal_state) for state in candidates]
    expected_best_step = int(np.argmin(distances))
    np.testing.assert_array_equal(arrays["episodes.best_states"][0], candidates[expected_best_step])
    assert arrays["episodes.best_steps"].tolist() == [expected_best_step]


def test_control_producer_records_success_step_in_actual_trace(_one_window) -> None:
    from worldmodel_dx.core.artifacts.plans.producer import _produce_control

    dataset, inner, window = _one_window

    class SucceedsAfterOneAction(_NonStoppingAdapter):
        def __getattr__(self, name):
            target = getattr(self.inner, name)
            if name == "step":

                def step(action):
                    self.steps += 1
                    observation, reward, _, _, info = target(action)
                    return observation, reward, False, False, info

                return step
            if name == "success":
                return lambda *_: self.steps >= 1
            return target

    adapter = SucceedsAfterOneAction(inner)
    contract = _closed_loop_contract(mode="control", selector="random", budget=3)
    bounds = dict(
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed]),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed]),
    )
    arrays, _meta = _produce_control(adapter, dataset, [window], contract=contract, **bounds)
    assert arrays["episodes.official_success"].tolist() == [True]
    assert arrays["episodes.final_success"].tolist() == [True]
    assert arrays["episodes.first_success_steps"].tolist() == [1.0]


class _TruncatingAdapter:
    def __init__(self, inner):
        self.inner = inner
        self.steps = 0

    def __getattr__(self, name):
        target = getattr(self.inner, name)
        if name == "step":

            def step(action):
                self.steps += 1
                observation, reward, _, _, info = target(action)
                return observation, reward, False, True, info

            return step
        if name == "success":
            return lambda *_: False
        return target


class _NonStoppingAdapter(_TruncatingAdapter):
    def __getattr__(self, name):
        target = getattr(self.inner, name)
        if name == "step":

            def step(action):
                self.steps += 1
                observation, reward, _, _, info = target(action)
                return observation, reward, False, False, info

            return step
        if name == "success":
            return lambda *_: False
        return target


def test_closed_loop_records_observed_adapter_truncation(_one_window) -> None:
    dataset, inner, window = _one_window
    adapter = _TruncatingAdapter(inner)
    contract = _closed_loop_contract(mode="closed_loop", selector="latent_mse", budget=5)
    model = _perfect_model()
    cost = LatentMSECost(model, history=1, action_scaler=None)
    solver = _configured_solver(cost, contract=contract)
    evaluator = ClosedLoopEvaluator(
        adapter,
        _planner(solver, contract=contract),
        cost,
        SimulatorCost(adapter, action_scaler=None, action_block=1),
        contract=contract,
    )
    trace = evaluator.run(dataset, [window])
    assert adapter.steps == 1
    assert trace.terminated.tolist() == [False]
    assert trace.truncated.tolist() == [True]
    assert trace.budget_exhausted.tolist() == [False]
    assert trace.stop_reasons.tolist() == ["truncation"]


def test_success_has_priority_over_adapter_stop_flags(_one_window) -> None:
    dataset, inner, window = _one_window

    class SuccessAndStopAdapter(_NonStoppingAdapter):
        def __getattr__(self, name):
            target = getattr(self.inner, name)
            if name == "step":

                def step(action):
                    self.steps += 1
                    obs, reward, _, _, info = target(action)
                    return obs, reward, True, True, info

                return step
            if name == "success":
                return lambda *_: self.steps > 0
            return target

    adapter = SuccessAndStopAdapter(inner)
    contract = _closed_loop_contract(mode="control", selector="random")
    bounds = dict(
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed]),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed]),
    )
    result = run_control(adapter, contract=contract, dataset=dataset, window=window, **bounds)
    assert result.terminated is True
    assert result.truncated is True
    assert result.stop_reason == "success"


# ============================================================================================
# 4. History > 1: task 1.1's own red phase. `run_fixed_pool` builds a `history`-frame
#    `ModelContext` for each window with rendered (not stored) frames (design decision 1) and
#    threads it through the shared `policy.py::build_info_dict` (design decision 2), the same
#    code `Planner.plan` uses.
# ============================================================================================


def test_run_fixed_pool_history_one_selector_and_noise_hash_are_pinned(_one_window) -> None:
    """History-1 equivalence pin (task 1.1(a)): verifies `run_fixed_pool` with `history=1`
    through `ModelContext.from_rendered_window` and `build_info_dict` produces the bitwise-
    identical candidate pool, noise hash, and selector/real costs as the direct single-frame
    `info_dict` path (no `ACTION_HISTORY_KEY`) under the same seed (design decision 4:
    "history 1 identical"), portable across CPU SIMD backends (arm64 NEON and x86_64 AVX)."""
    dataset, adapter, window = _one_window
    model = _perfect_model()
    cost = LatentMSECost(model, history=1, action_scaler=None)
    oracle = SimulatorCost(adapter, action_scaler=None, action_block=1)
    contract = _closed_loop_contract(mode="fixed_pool", selector="latent_mse")
    solver = _configured_solver(cost, contract=contract, n_steps=1)

    result = run_fixed_pool(
        adapter, solver, oracle, contract=contract, dataset=dataset, window=window
    )

    # Build the pre-history>1 single-frame `info_dict` directly (without `ModelContext` or
    # `build_info_dict`) and solve with a fresh identically-seeded solver to pin bitwise parity.
    row_starts = np.concatenate([[0], np.cumsum(list(dataset.lengths))]).astype(int)
    states = np.asarray(dataset.get_col_data("state"), dtype=np.float64)
    row0 = row_starts[window.episode]
    start_state = states[row0 + window.start]
    goal_state = states[row0 + window.start + window.offset]
    start_frame = adapter.render_from_state(start_state, goal_state)
    goal_frame = adapter.render_from_state(goal_state, goal_state)
    direct_info = {
        "pixels": torch.from_numpy(np.ascontiguousarray(start_frame[np.newaxis, ...]))
        .permute(0, 3, 1, 2)
        .unsqueeze(0),
        "goal": torch.from_numpy(np.ascontiguousarray(goal_frame[np.newaxis, ...]))
        .permute(0, 3, 1, 2)
        .unsqueeze(0),
    }

    ref_solver = _configured_solver(cost, contract=contract, n_steps=1)
    capture = CandidateCapture()
    ref_solver.callbacks.append(capture)
    try:
        ref_solver.solve(direct_info)
    finally:
        ref_solver.callbacks.remove(capture)

    captured = capture.history[-1][-1]
    expected_candidates = captured["candidates"]
    expected_selector_costs = captured["costs"][0].detach().cpu()
    expected_noise_hash = hashlib.sha256(
        expected_candidates.detach().cpu().numpy().tobytes()
    ).hexdigest()

    assert result.noise_hash == expected_noise_hash
    assert torch.equal(result.actions, expected_candidates[0].detach().cpu())
    torch.testing.assert_close(result.selector_costs, expected_selector_costs)
    torch.testing.assert_close(result.real_costs, expected_selector_costs)
    assert result.oracle_costs.shape == (_NUM_SAMPLES,)
    assert torch.isfinite(result.oracle_costs).all()


def _history_three_fixture(synthetic_dataset: SyntheticDataset):
    """One screened window plus a `history=3` (`SyntheticConfig()`'s own default) `perfect`
    model, cost and configured solver -- task 1.1(b)/(c)/(d)'s shared setup."""
    dataset, manifest = _composition(synthetic_dataset)
    adapter = _adapter()
    contract = _closed_loop_contract(mode="fixed_pool", selector="latent_mse")
    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split="train",
        stride=_STRIDE,
        rng=np.random.default_rng(_SEED),
    )
    assert windows
    window = windows[0]

    history_config = SyntheticConfig()  # history=3, this fixture's own default
    assert history_config.history == 3
    model = SyntheticModelAdapter(SyntheticModel.from_preset("perfect", history_config, seed=0))
    cost = LatentMSECost(model, history=model.history, action_scaler=None)
    oracle = SimulatorCost(adapter, action_scaler=None, action_block=1)
    return dataset, adapter, window, cost, oracle, contract


def test_run_fixed_pool_history_three_threads_a_three_frame_context_and_action_history(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """Task 1.1(b): a `SyntheticConfig(history=3)` synthetic fixed-pool run returns finite
    selector/oracle/real costs for every candidate, and the solver actually receives a
    three-frame `pixels` context plus the blocked action history under `ACTION_HISTORY_KEY`
    (design decision 2, `cost.py::LatentMSECost._rollout_latents`'s own multi-frame
    requirement) -- a solver spy wraps `solve` to capture what `run_fixed_pool` built."""
    dataset, adapter, window, cost, oracle, contract = _history_three_fixture(synthetic_dataset)
    solver = _configured_solver(cost, contract=contract, n_steps=1)

    captured: dict = {}
    real_solve = solver.solve

    def spy_solve(info_dict, **kwargs):
        captured["pixels_shape"] = tuple(info_dict["pixels"].shape)
        captured["action_history"] = info_dict.get(ACTION_HISTORY_KEY)
        return real_solve(info_dict, **kwargs)

    solver.solve = spy_solve

    result = run_fixed_pool(
        adapter, solver, oracle, contract=contract, dataset=dataset, window=window
    )

    assert captured["pixels_shape"][:2] == (1, 3)  # (B=1, T=history_size=3, ...)
    action_history = captured["action_history"]
    assert action_history is not None
    assert tuple(action_history.shape[:2]) == (1, 2)  # (B=1, history_size-1=2, ...)

    n = _NUM_SAMPLES
    for field in ("selector_costs", "oracle_costs", "real_costs"):
        values = getattr(result, field)
        assert values.shape == (n,), field
        assert torch.isfinite(values).all(), field
    assert result.actions.shape[0] == n
    assert result.official_success.shape == (n,)
    assert result.final_success.shape == (n,)


def test_run_fixed_pool_history_three_early_start_context_matches_model_context_from_episode(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """Task 1.1(c): the context built for an early-in-episode window start -- where
    `episodes.py::context_indices` clamps some indices to frame 0 -- carries the same
    indices and blocked action history `ModelContext.from_episode` would compute from the
    same rows (design decision 1: "context indices and action history follow
    `ModelContext.from_episode`"). Only the frames differ: rendered fresh through
    `adapter.render_from_state`, never read from stored pixels (the one deliberate
    difference, recorded in progress.md)."""
    dataset, manifest = _composition(synthetic_dataset)
    adapter = _adapter()
    row_starts = np.concatenate([[0], np.cumsum(list(dataset.lengths))]).astype(int)
    episode = 0
    row0, row1 = row_starts[episode], row_starts[episode + 1]
    states = np.asarray(dataset.get_col_data("state"), dtype=np.float64)[row0:row1]
    actions = np.asarray(dataset.get_col_data("action"), dtype=np.float32)[row0:row1]
    history_size, action_block, start = 3, 1, 1  # start < history_size - 1: forces clamping
    goal_state = states[-1]

    rendered = ModelContext.from_rendered_window(
        adapter,
        episode_states=states,
        episode_actions=actions,
        start=start,
        goal_state=goal_state,
        history_size=history_size,
        action_block=action_block,
    )

    dummy_pixels = np.zeros((len(states), 3, 4, 4), dtype=np.uint8)
    origin = ModelContext.from_episode(
        {"pixels": dummy_pixels, "action": actions},
        start=start,
        history_size=history_size,
        action_block=action_block,
    )

    assert len(rendered.frames) == history_size == len(origin.frames)
    assert len(rendered.actions) == len(origin.actions) == history_size - 1
    for got, expected in zip(rendered.actions, origin.actions, strict=True):
        np.testing.assert_array_equal(got, expected)


def test_run_fixed_pool_history_three_is_bitwise_reproducible_under_the_same_seed(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """Task 1.1(d): the same CRN property the history-1 test above pins
    (`test_fixed_pool_is_bitwise_reproducible_under_the_same_seed`), now for a `history=3`
    model -- the context-building work must not disturb the solver's own seeded sampling."""
    dataset, adapter, window, cost, oracle, contract = _history_three_fixture(synthetic_dataset)
    first_solver = _configured_solver(cost, contract=contract, n_steps=1)
    second_solver = _configured_solver(cost, contract=contract, n_steps=1)

    first = run_fixed_pool(
        adapter, first_solver, oracle, contract=contract, dataset=dataset, window=window
    )
    second = run_fixed_pool(
        adapter, second_solver, oracle, contract=contract, dataset=dataset, window=window
    )

    assert torch.equal(first.actions, second.actions)
    assert first.noise_hash == second.noise_hash
    torch.testing.assert_close(first.selector_costs, second.selector_costs)
    torch.testing.assert_close(first.oracle_costs, second.oracle_costs)


def test_trace_truth_uses_absorbing_terminal_state_for_requested_horizon() -> None:
    class EarlyStopAdapter:
        @staticmethod
        def simulate(state: np.ndarray, actions: np.ndarray) -> np.ndarray:
            return np.asarray([[1.0, 0.0]])

        @staticmethod
        def criterion_distance(state: np.ndarray, goal: np.ndarray) -> float:
            return float(np.linalg.norm(state - goal))

        @staticmethod
        def success(state: np.ndarray, goal: np.ndarray) -> bool:
            return bool(np.linalg.norm(state - goal) < 0.5)

    truth = _trace_truth(
        EarlyStopAdapter(),
        np.zeros(2),
        np.array([1.0, 0.0]),
        np.ones((4, 2)),
        requested_action_steps=4,
    )

    assert truth["realized_action_length"] == 1
    assert truth["evaluated_action_length"] == 4
    assert truth["final_cost"] == pytest.approx(0.0)
    assert truth["best_cost"] == pytest.approx(0.0)
