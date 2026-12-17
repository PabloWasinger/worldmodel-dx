"""Tests for the receding-horizon planner (design "Contracts": policy.py; proposal "What
Changes": "episodes.py, execution.py, policy.py: ... the receding-horizon loop with warm start
and action blocks ... one audited replan per episode"). New tests (task 4.1): this design's
`Planner(solver, *, horizon, receding_horizon, warm_start, action_block)` replaces the origin's
`mpc/policy.py::build_policy` factory (`stable_worldmodel.policy.WorldModelPolicy`) with a small
class this repository owns directly. There is no `open_loop` parameter here (design decision 8:
`open_loop` only ever applies to `mode="control"`, which runs `execution.py::run_control`'s own
random policy, never `Planner` -- the origin's `build_policy(..., open_loop=True)` forcing
`receding_horizon = horizon` accordingly has no counterpart on `Planner` itself; a caller that
wants an open-loop *cell* passes `receding_horizon == horizon` to `Planner` directly).

Where legacy `tests/test_mpc_policy.py` coverage now lives, none of it ported here:

- `pixel_transform`/`make_pixel_preprocessor` matching, `action_scaler_for_run`: no trained-run
  pixel-preprocessing pipeline exists in this design (`cost.py`/`solver.py`, task 3.2, already
  take pixels/an `action_scaler` as plain arguments) -- dropped, not ported.
- `WorldSpec`/`build_world`/`world_spec_from_dataset`: `worlds.py`, already ported and tested by
  `test_worlds.py` (task 2.1/2.2).
- `PlanConfig.plan_len` action-block arithmetic, elite-solver `topk > num_samples` rejection,
  physical-bound enforcement, seeded candidate-pool reproducibility: all properties of
  `stable_worldmodel.solver.CEMSolver`/`BoundedCEMSolver` itself, already exercised by
  `test_solver.py` (task 3.1/3.2) -- that file's own module docstring says so explicitly
  ("pixel preprocessing and action-block plumbing belong to `policy.py` (task 4.2), not this
  solver").

What is left, genuinely `Planner`'s own, and tested below: folding `context`'s raw frames and
the given `goal` frame into the batch-free `info_dict` shape `solver.solve` expects (the sample-
axis expansion is the *solver's* job, per `test_cost.py`'s own module docstring: the `(B, T, C,
H, W)` shapes it hand-builds for a *direct* `get_cost` call are exactly what a caller like
`Planner` is expected to hand `solver.solve`); receding-horizon commitment (only the first
`receding_horizon` planned steps are returned/executed before the next replan); warm start (the
next replan's initial mean is the previous plan's own tail, shifted and padded, not resampled
from scratch); and candidate capture (design "Contracts": `plan(context, goal) -> actions` "and
`candidates` capture" -- the raw population CEM sampled on its last iteration, the pool
`execution.py`'s audited replan scores with the oracle, spec.md "Closed loop with audited
candidates").

`Planner` is tested here against a minimal solver double, `_FakeSolver` (in the spirit of the
origin's own `tests/test_mpc_policy.py::_Solver`/`_RecordingCost`), not the real
`BoundedCEMSolver`: this file is about `Planner`'s own bookkeeping between replans, not about CEM
itself. `_FakeSolver.solve` reproduces the real `BoundedCEMSolver.solve`'s own callback lifecycle
step for step (confirmed by reading `solver.py`, task 3.2, in full): `callback.reset()` once
before the batch loop, `callback.start_batch()` once per batch, `callback(step=..., candidates=
..., costs=..., topk_vals=..., topk_inds=..., topk_candidates=..., mean=..., var=..., prev_mean=
..., prev_var=...)` per CEM iteration with the same ten keywords, then `callback.end_solve()`
and `outputs["callbacks"][callback.output_key] = callback.history` once the batch loop is done --
every step the real `solve()` takes around a registered callback object, not only its `__call__`
signature. Whatever object `Planner` registers as its candidate-capture callback must therefore
itself implement `.reset()`/`.start_batch()`/`.end_solve()`/`.output_key`/`.history` (the shape
`stable_worldmodel.solver.callbacks.Callback` already provides) to pass here at all -- a bare
closure, or any object missing one of those, raises `AttributeError` on the very first
`callback.reset()` call below, in this file, not only once wired into the real solver. The
fixture-backed, real-solver-and-real-model version of the same property is exercised end to end
by `test_execution.py`'s closed-loop known-answer test.

Task 4.1's red phase: `policy.py` is still the docstring-only stub task 1.2 wrote, so the import
below fails with `ImportError`. Task 4.2 implements `policy.py` against these tests.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from gymnasium.spaces import Box
from stable_worldmodel.policy import PlanConfig

from worldmodel_dx.core.artifacts.plans.cost import LatentMSECost
from worldmodel_dx.core.artifacts.plans.episodes import ModelContext
from worldmodel_dx.core.artifacts.plans.policy import Planner
from worldmodel_dx.core.artifacts.plans.solver import BoundedCEMSolver
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.model import SyntheticModel
from worldmodel_dx.synthetic.world import PushWorld

_HORIZON = 3
_ACTION_DIM = 2


class _FakeSolver:
    """A minimal `BoundedCEMSolver` double (module docstring): records every call (its
    `info_dict`, its `init_action`) and always returns the same `_HORIZON`-step plan, one batch,
    one CEM iteration -- but drives any registered `callbacks` through the exact lifecycle the
    real `BoundedCEMSolver.solve` enforces (module docstring): `reset()`, `start_batch()`, the
    full ten-keyword `__call__`, `end_solve()`, then `output_key`/`history`, so `Planner`'s own
    candidate-capture object is genuinely pinned against that object contract here, not only
    against a `(step, candidates)` calling convention."""

    def __init__(self, plan: torch.Tensor) -> None:
        self.callbacks: list = []
        self.calls: list[dict] = []
        self._plan = plan  # (horizon, action_dim)

    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        self.calls.append({"info_dict": info_dict, "init_action": init_action})
        candidates = self._plan.unsqueeze(0).unsqueeze(0)  # (batch=1, samples=1, horizon, A)
        mean = self._plan.unsqueeze(0)  # (batch=1, horizon, A): the "solved" plan
        var = torch.ones_like(mean)
        costs = torch.zeros(1, 1)
        topk_vals = torch.zeros(1, 1)
        topk_inds = torch.zeros(1, 1, dtype=torch.long)
        topk_candidates = candidates

        for callback in self.callbacks:
            callback.reset()
        for callback in self.callbacks:
            callback.start_batch()
        for callback in self.callbacks:
            callback(
                step=0,
                candidates=candidates,
                costs=costs,
                topk_vals=topk_vals,
                topk_inds=topk_inds,
                topk_candidates=topk_candidates,
                mean=mean,
                var=var,
                prev_mean=mean,
                prev_var=var,
            )

        outputs: dict = {"actions": mean, "mean": [mean]}
        if self.callbacks:
            outputs["callbacks"] = {}
            for callback in self.callbacks:
                callback.end_solve()
                outputs["callbacks"][callback.output_key] = callback.history
        return outputs


def _context() -> ModelContext:
    """A two-frame context (module docstring's own HWC convention for `frames`), built directly
    rather than through `from_episode` -- `Planner` only ever reads `.info()`, so how the context
    was constructed does not matter here (`test_episodes.py` covers `from_episode` itself).
    `history_size=2` (not 1) so `actions` is a genuinely non-empty deque, sidestepping whatever
    `ModelContext.info()` does with a `history_size=1` context's necessarily-empty `actions`
    deque -- an edge case this file is not about."""
    return ModelContext(
        history_size=2,
        action_block=1,
        frames=deque([np.full((2, 2, 3), 9.0), np.full((2, 2, 3), 9.0)], maxlen=2),
        actions=deque([np.zeros(2)], maxlen=1),
    )


def _goal() -> np.ndarray:
    """One HWC goal frame (module docstring), distinct in value from `_context`'s own frames so
    a `Planner` that mixed the two up would fail the value check in the info-dict test below."""
    return np.full((2, 2, 3), 5.0)


def test_plan_returns_only_the_committed_receding_horizon_steps() -> None:
    """design "Contracts": `Planner(..., receding_horizon, ...)` -- with `receding_horizon=1` of
    a `horizon=3` plan, only the first planned step is returned (and, by `execution.py`, the only
    one executed before the next replan); the rest stays internal, feeding warm start below."""
    plan = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    solver = _FakeSolver(plan)
    planner = Planner(solver, horizon=_HORIZON, receding_horizon=1, warm_start=True, action_block=1)

    actions = planner.plan(_context(), _goal())

    assert tuple(actions.shape) == (1, _ACTION_DIM)
    torch.testing.assert_close(actions[0], plan[0])


def test_plan_calls_the_solver_once_with_a_batch_free_info_dict_built_from_context_and_goal() -> (
    None
):
    """`Planner` builds one `info_dict` per replan from `context`/`goal` and calls
    `solver.solve` exactly once -- no sample-axis expansion (module docstring): a `(B=1, T, C, H,
    W)` `"pixels"` from `context`'s own two frames, and a `(B=1, 1, C, H, W)` `"goal"` from the
    single goal frame given, values (not only shapes) traceable back to which input they came
    from (`_context`'s frames are all `9.0`, `_goal`'s frame is `5.0`)."""
    plan = torch.zeros(_HORIZON, _ACTION_DIM)
    solver = _FakeSolver(plan)
    planner = Planner(solver, horizon=_HORIZON, receding_horizon=1, warm_start=True, action_block=1)

    planner.plan(_context(), _goal())

    assert len(solver.calls) == 1
    info_dict = solver.calls[0]["info_dict"]
    assert tuple(info_dict["pixels"].shape) == (1, 2, 3, 2, 2)  # (B=1, T=2, C, H, W)
    assert tuple(info_dict["goal"].shape) == (1, 1, 3, 2, 2)  # (B=1, T=1, C, H, W)
    pixels_dtype = info_dict["pixels"].dtype
    goal_dtype = info_dict["goal"].dtype
    assert torch.equal(info_dict["pixels"], torch.full((1, 2, 3, 2, 2), 9.0, dtype=pixels_dtype))
    assert torch.equal(info_dict["goal"], torch.full((1, 1, 3, 2, 2), 5.0, dtype=goal_dtype))


def test_plan_captures_the_solvers_candidate_population() -> None:
    """design "Contracts": `plan(context, goal) -> actions` "and `candidates` capture" -- after
    `plan()`, `.candidates` holds exactly what the solver handed the callback protocol (module
    docstring), the pool `execution.py`'s audited replan scores with the oracle."""
    plan = torch.zeros(_HORIZON, _ACTION_DIM)
    solver = _FakeSolver(plan)
    planner = Planner(solver, horizon=_HORIZON, receding_horizon=1, warm_start=True, action_block=1)

    assert planner.candidates is None  # nothing planned yet

    planner.plan(_context(), _goal())

    assert planner.candidates is not None
    assert tuple(planner.candidates.shape) == (1, 1, _HORIZON, _ACTION_DIM)


def test_warm_start_carries_the_previous_plans_shifted_and_padded_tail() -> None:
    """design "Contracts": "warm-starting the next replan's mean from the previous plan's tail"
    (proposal.md "What Changes"). After a first `plan()` with `receding_horizon=1` commits the
    plan's first step, the *second* replan's `init_action` must be the first plan's own
    remaining `[[2, 2], [3, 3]]` steps, with the tail (`[3, 3]`) repeated once to refill the
    horizon back to 3 -- not a fresh, unconditioned mean; the very first replan has nothing to
    warm-start from, so its own `init_action` stays `None`."""
    first_plan = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    solver = _FakeSolver(first_plan)
    planner = Planner(solver, horizon=_HORIZON, receding_horizon=1, warm_start=True, action_block=1)

    planner.plan(_context(), _goal())
    planner.plan(_context(), _goal())

    assert len(solver.calls) == 2
    assert solver.calls[0]["init_action"] is None
    init_action = solver.calls[1]["init_action"]
    expected = torch.tensor([[2.0, 2.0], [3.0, 3.0], [3.0, 3.0]]).unsqueeze(0)
    torch.testing.assert_close(init_action, expected)


def test_without_warm_start_every_replan_starts_from_scratch() -> None:
    """`warm_start=False` (design "Contracts"): `init_action` stays `None` on every replan, even
    once a previous plan exists to warm-start from -- the CEM-population resampling
    `test_solver.py` already covers is exercised fresh each time."""
    plan = torch.zeros(_HORIZON, _ACTION_DIM)
    solver = _FakeSolver(plan)
    planner = Planner(
        solver, horizon=_HORIZON, receding_horizon=1, warm_start=False, action_block=1
    )

    planner.plan(_context(), _goal())
    planner.plan(_context(), _goal())

    assert solver.calls[0]["init_action"] is None
    assert solver.calls[1]["init_action"] is None


def test_reset_clears_warm_start_and_captured_candidates_between_episodes() -> None:
    """A new episode must not warm-start its first replan from the previous episode's plan, and
    must not carry over a stale candidate pool before its own first `plan()` call -- `reset()`
    is what `execution.py` calls between episodes (module docstring: `Planner`'s own bookkeeping
    is per-episode, `ClosedLoopEvaluator` runs episodes sequentially on one `Planner`)."""
    plan = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    solver = _FakeSolver(plan)
    planner = Planner(solver, horizon=_HORIZON, receding_horizon=1, warm_start=True, action_block=1)

    planner.plan(_context(), _goal())
    planner.reset()

    assert planner.candidates is None
    planner.plan(_context(), _goal())
    assert solver.calls[-1]["init_action"] is None


def test_plan_threads_a_real_multiframe_costs_action_history_end_to_end() -> None:
    """Round 2 blocking finding on this task's first round: `Planner.plan()` discarded
    `context.info()`'s historical action blocks (`frames, _ = context.info()`) and never put
    them into the `info_dict` handed to `solver.solve()`. `cost.py::LatentMSECost._rollout_
    latents` raises `ValueError('action_history is required for a multi-frame context')`
    whenever the cost model's declared `history > 1` -- `SyntheticConfig`'s own default
    (`history=3`), and the setting a trained `lewm` checkpoint's own
    `model_cfg['predictor']['num_frames']` reads, i.e. the deployed case, not an edge case.

    Unlike every other test in this file, this one wires the *real* `BoundedCEMSolver` and a
    real `LatentMSECost` (not `_FakeSolver`), and a context with a genuinely non-empty action
    history -- exactly what `execution.py::ClosedLoopEvaluator` builds at the start of every
    episode (`history_size` frames all equal to the start frame, `history_size - 1` zero
    action blocks): the same shape a real closed loop hands `Planner.plan` on its very first
    replan. Before the fix, this raises `ValueError` on the `solver.solve()` call inside
    `plan()`; the assertions below only run once that no longer happens."""
    config = SyntheticConfig()  # history=3: the fixture's own default, never overridden here
    assert config.history > 1, "this test is about the multi-frame case, not history == 1"

    adapter = SyntheticWorldAdapter(PushWorld(config))
    adapter.reset(seed=0)
    model = SyntheticModelAdapter(SyntheticModel.from_preset("perfect", config, seed=0))
    cost = LatentMSECost(model, history=model.history, action_scaler=None)

    solver = BoundedCEMSolver(
        cost,
        action_low=np.array([-config.max_speed, -config.max_speed], dtype=np.float32),
        action_high=np.array([config.max_speed, config.max_speed], dtype=np.float32),
        action_scaler=None,
        num_samples=8,
        n_steps=1,
        topk=2,
        var_scale=1.0,
        seed=0,
    )
    solver.configure(
        action_space=Box(-config.max_speed, config.max_speed, shape=(1, 2), dtype=np.float32),
        n_envs=1,
        config=PlanConfig(horizon=2, receding_horizon=1, action_block=1),
    )
    planner = Planner(solver, horizon=2, receding_horizon=1, warm_start=False, action_block=1)

    state = adapter.get_state()
    frame = adapter.render_from_state(state, state)
    history_size = model.history
    context = ModelContext(
        history_size=history_size,
        action_block=1,
        frames=deque([frame] * history_size, maxlen=history_size),
        actions=deque(
            [np.zeros(2, dtype=np.float32)] * (history_size - 1), maxlen=history_size - 1
        ),
    )

    actions = planner.plan(context, frame)  # must not raise ValueError

    assert tuple(actions.shape) == (1, _ACTION_DIM)
    assert torch.isfinite(actions).all()
