"""Closed-loop execution: `EpisodeRecord`, `EvaluationTrace`,
`ClosedLoopEvaluator(adapter, planner, cost, oracle, *, contract)`, `run_fixed_pool`,
`run_control` (design "Contracts": execution.py; decisions 2, 3, 8).

Ports `jepa_interp.mpc.execution` (`WMDX_LEGACY_REPO` at `2e5abcb`) over one `EnvAdapter`,
sequential episodes (decision 2): an episode replays exactly to its start
(`episodes.replay_to_start`), plans with a receding horizon and warm start
(`policy.Planner`), stops at success (`adapter.success`) or at the task's `eval_budget`, and
audits one replan's candidates with the oracle cost so every episode carries a true cost per
candidate for at least one pool (spec "Closed loop with audited candidates"). `run_fixed_pool`
and `run_control` are the other two ported modes of `mpc_eval_v3.yaml` (decision 8:
`closed_loop` and `fixed_pool` ported in full, `control` runs an explicitly selected analytic
oracle or seeded random policy, `goal_latent_only` not ported -- its arrays are a subset of
`fixed_pool`); random controls draw from `contract.seed` so a pool and the baseline are
common-random-number comparable across cells (decision 3, spec "Fixed pool and control under
common random numbers").

`EpisodeRecord`/`EvaluationTrace` port the origin verbatim (`tests/core/plans/
test_execution.py`'s own module docstring, task 4.1) except the `divergence`/
`divergence_arrays` fields, out of scope (proposal.md "Non-goals": "no divergence ...
diagnostics").

`ClosedLoopEvaluator`, `run_fixed_pool` and `run_control` are new (task 4.1's own module
docstring): every context frame a candidate or a replan is scored against is rendered fresh
through `adapter.render_from_state(state, goal_state)` for *this* window's own goal -- never a
dataset-recorded pixel frame, which was rendered under whatever goal marker collection used
(`synthetic/render.py`'s own encoder reads the goal-marker channel into the latent, so a
mismatched marker would silently bias every downstream cost). A goal window's own "goal" is a
future *state* row of the same episode (`goals.py::GoalWindow`), not the world's original
per-episode collection goal.

One audited replan per episode (spec "Closed loop with audited candidates"): the very first
replan, scored from the episode's own start state before any action is taken -- an audit-time
read of data the evaluator already produces (design decision 2: "the oracle scores candidates
with `adapter.simulate` from the current state"), never a second, independent solver run. The
audited pool's `true_costs` score the *full* `horizon`-length candidate plans (design decision
4's "true final ... costs"), not merely the one step the receding horizon actually commits.

Implemented by task 4.2, against a port of `tests/test_mpc_execution.py` plus the closed-loop
known-answer test and the fixed-pool/control CRN tests (task 4.1).

Design decision 10 (task 4.5): the audit capture simulates *every candidate and the refined
mean* to their final states through `adapter.simulate`/`adapter.criterion_distance`/
`adapter.success`, the origin's own `simstate.trace_truth` reduction (`WMDX_LEGACY_REPO` at
`2e5abcb`) -- `_raw_actions`/`_trace_truth` below, shared by `ClosedLoopEvaluator._audit_replan`
and `run_fixed_pool`, port it directly rather than through `cost.py::SimulatorCost.get_cost`
(which only ever returns a final cost, never the best/official/final-success split): both read
the *oracle's* own `action_block`/`action_scaler` (public attributes `cost.py::SimulatorCost`
already exposes), the convention every oracle in this repository already shares with its
solver. `_audit_replan`'s capture dict keeps its pre-existing `n_candidates`/`selector_costs`/
`true_costs` keys unchanged (`test_execution.py`'s own known-answer test still reads them)
and adds `actions`/`topk_indices`/`final_costs`/`best_costs`/`official_success`/
`final_success`/`refined_mean_final_cost`/`refined_mean_final_success` -- the origin's own
`_adaptive_payload` names (`mpc/evaluation.py` at `2e5abcb`) `producer.py::_produce_closed_loop`
stores under `adaptive.*`, never `true_costs` itself (an imported v3 bundle carries no such
array; design decision 10's "a native artifact and an imported one expose the same arrays").
`true_costs`/`oracle_costs` (here and in `run_fixed_pool`) are `truths[i]["final_cost"]` itself
(round 2, important finding), never a second `oracle.get_cost` call over the same candidates:
`SimulatorCost.get_cost`'s own per-candidate loop (`cost.py`) already simulates each candidate
and takes `criterion_distance` of its terminal state -- exactly what `_trace_truth`'s own
`"final_cost"` is -- so calling both would roll every candidate's physics twice for the
identical number, doubling `adapter.simulate` work per audited replan and per fixed-pool draw
for no downstream difference.
The refined mean's own audit reuses `planned` -- the `receding_horizon`-length committed plan
`Planner.plan` already returns, not the origin's full-`horizon` `executed_plan` (`policy.py`,
this task's Planner API, is not a protected surface this proposal opens): the origin's own
CEM mean and this repository's committed plan agree on every committed step, so the two only
differ if a candidate's cost changes materially past `receding_horizon` -- a difference the
producer-audit test (`test_producer_audit_arrays.py`) leaves structural rather than pinning a
reference value for exactly this reason.

`run_fixed_pool`'s own `real_costs` (the deployed selector's cost formula re-applied to each
candidate's *real* simulated terminal frame, origin `FixedPoolAuditor.audit_fixed_pool`
substituting `truth.terminal_latents` for the model-predicted ones) needs the deployed cost's
own encoder; this repository ships one selector (`latent_mse`, `cost.py::LatentMSECost`), so
`run_fixed_pool` reads it off `solver.model.model` (the `Encodes` adapter `LatentMSECost` wraps
publicly as `.model`) and raises `NotImplementedError` naming the type otherwise.
`calibration_gap/measure.py` reads `<selector>_real_costs` only structurally (finite,
non-negative, candidate-shaped) -- reproducing the origin's own formula bit-exactly would
duplicate this implementation rather than test it (`test_producer_audit_arrays.py`'s own
module docstring).

port-fixed-pool-history (ledger L21c3-D1): `run_fixed_pool` supports any `history` the
deployed cost declares, not only `history == 1`. It builds a `history`-frame `ModelContext`
for the window (`episodes.py::ModelContext.from_rendered_window`), with context indices and
blocked action history exactly as the origin's `ModelContext.from_episode` (design decision
1), but with frames rendered fresh through `adapter.render_from_state` from the dataset's own
state rows -- never read from stored pixels, the module docstring's own rendering rule and the
one deliberate difference from the origin (recorded in progress.md). The context's `info_dict`
is built by `policy.py::build_info_dict`, the same function `Planner.plan` uses (design
decision 2), so the solver receives the historical action blocks under
`cost.ACTION_HISTORY_KEY` exactly as the closed loop's first replan does. `action_block`
comes from `oracle.action_block` (design decision 3: the plans contract/world spec already
available to the producer, never inferred from the model -- `run_fixed_pool` has no
`Planner`).
"""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from worldmodel_dx.core.artifacts.plans.episodes import ModelContext, replay_to_start
from worldmodel_dx.core.artifacts.plans.policy import CandidateCapture, build_info_dict
from worldmodel_dx.core.env.protocol import OraclePolicy

if TYPE_CHECKING:
    from worldmodel_dx.core.artifacts.plans.contracts import EvaluationContract
    from worldmodel_dx.core.artifacts.plans.goals import GoalWindow
    from worldmodel_dx.core.artifacts.plans.policy import Planner
    from worldmodel_dx.core.data.composition import CombinedDataset
    from worldmodel_dx.core.env.protocol import EnvAdapter


def _criterion_distance(adapter: EnvAdapter, state: np.ndarray, goal: np.ndarray) -> float:
    """Return an observed finite, nonnegative distance in adapter threshold units."""
    distance = float(adapter.criterion_distance(state, goal))
    if not np.isfinite(distance) or distance < 0:
        raise ValueError(f"criterion_distance must be finite and nonnegative, got {distance!r}")
    return distance


# ================================================================================================
# EpisodeRecord / EvaluationTrace: ported verbatim from the origin (module docstring), minus
# the divergence fields (out of scope).
# ================================================================================================


@dataclass(frozen=True)
class EpisodeRecord:
    """One episode's raw outcome (origin: `jepa_interp.mpc.execution.EpisodeRecord`)."""

    episode_id: int
    initial_state: np.ndarray
    goal_state: np.ndarray
    final_state: np.ndarray
    best_state: np.ndarray
    initial_criterion_distance: float
    best_criterion_distance: float
    final_criterion_distance: float
    official_success: bool
    final_success: bool
    first_success_step: int | None
    best_step: int
    executed_actions: np.ndarray
    terminated: bool
    truncated: bool
    budget_exhausted: bool
    stop_reason: str
    adaptive_captures: tuple[Any, ...] = ()


@dataclass(frozen=True)
class EvaluationTrace:
    """One cell's aggregated episode records (origin: `jepa_interp.mpc.execution.
    EvaluationTrace`)."""

    episode_ids: np.ndarray
    initial_states: np.ndarray
    goal_states: np.ndarray
    final_states: np.ndarray
    best_states: np.ndarray
    initial_criterion_distances: np.ndarray
    best_criterion_distances: np.ndarray
    final_criterion_distances: np.ndarray
    official_success: np.ndarray
    final_success: np.ndarray
    first_success_steps: np.ndarray
    best_steps: np.ndarray
    executed_actions: np.ndarray
    executed_action_lengths: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    budget_exhausted: np.ndarray
    stop_reasons: np.ndarray
    adaptive_captures: tuple[Any, ...]

    @classmethod
    def from_episode_records(cls, records: Sequence[EpisodeRecord]) -> EvaluationTrace:
        if not records:
            raise ValueError("EvaluationTrace requires at least one episode record")
        episode_ids = np.asarray([record.episode_id for record in records], dtype=np.int64)
        if len(np.unique(episode_ids)) != len(episode_ids):
            raise ValueError("EvaluationTrace episode IDs must be unique")
        action_widths = {np.asarray(record.executed_actions).shape[-1] for record in records}
        if len(action_widths) != 1:
            raise ValueError("Executed actions must share one action width")
        max_steps = max(len(record.executed_actions) for record in records)
        action_width = action_widths.pop()
        actions = np.full((len(records), max_steps, action_width), np.nan, dtype=np.float32)
        lengths = np.empty(len(records), dtype=np.int64)
        for index, record in enumerate(records):
            values = np.asarray(record.executed_actions, dtype=np.float32)
            actions[index, : len(values)] = values
            lengths[index] = len(values)
        return cls(
            episode_ids=episode_ids,
            initial_states=np.stack([record.initial_state for record in records]),
            goal_states=np.stack([record.goal_state for record in records]),
            final_states=np.stack([record.final_state for record in records]),
            best_states=np.stack([record.best_state for record in records]),
            initial_criterion_distances=np.asarray(
                [r.initial_criterion_distance for r in records], dtype=np.float64
            ),
            best_criterion_distances=np.asarray(
                [r.best_criterion_distance for r in records], dtype=np.float64
            ),
            final_criterion_distances=np.asarray(
                [r.final_criterion_distance for r in records], dtype=np.float64
            ),
            official_success=np.asarray(
                [record.official_success for record in records], dtype=bool
            ),
            final_success=np.asarray([record.final_success for record in records], dtype=bool),
            first_success_steps=np.asarray(
                [
                    np.nan if record.first_success_step is None else record.first_success_step
                    for record in records
                ],
                dtype=np.float64,
            ),
            best_steps=np.asarray([record.best_step for record in records], dtype=np.int64),
            executed_actions=actions,
            executed_action_lengths=lengths,
            terminated=np.asarray([record.terminated for record in records], dtype=bool),
            truncated=np.asarray([record.truncated for record in records], dtype=bool),
            budget_exhausted=np.asarray(
                [record.budget_exhausted for record in records], dtype=bool
            ),
            stop_reasons=np.asarray([record.stop_reason for record in records], dtype="U16"),
            adaptive_captures=tuple(
                capture for record in records for capture in record.adaptive_captures
            ),
        )


# ================================================================================================
# Shared helpers: episode/window state lookup, common to the closed loop, the fixed pool and
# the control policy.
# ================================================================================================


def _row_starts(dataset: CombinedDataset) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(list(dataset.lengths))]).astype(int)


def _window_states(dataset: CombinedDataset, window: GoalWindow) -> tuple[np.ndarray, np.ndarray]:
    """`(start_state, goal_state)` for one window: the start row of `window.episode`, and the
    row `window.offset` steps ahead -- a *state* the episode itself later reaches, not the
    world's own original collection-time goal (module docstring)."""
    states = np.asarray(dataset.get_col_data("state"), dtype=np.float64)
    row0 = _row_starts(dataset)[window.episode]
    start_state = states[row0 + window.start]
    goal_state = states[row0 + window.start + window.offset]
    return start_state, goal_state


def _raw_actions(
    adapter: EnvAdapter,
    action_block: int,
    action_scaler: Any,
    candidate: torch.Tensor | np.ndarray,
) -> np.ndarray:
    """One candidate's blocked, possibly-normalized actions -> raw per-step physical actions,
    `EnvAdapter.simulate`'s own contract (design decision 10; module docstring): the same
    unblock-then-unscale convention `cost.py::SimulatorCost._raw_actions` uses, replicated
    here (rather than reached into across the module boundary) so the audit needs only the
    oracle's own public `action_block`/`action_scaler` attributes."""
    blocked = (
        candidate.detach().cpu().numpy().astype(np.float64)
        if torch.is_tensor(candidate)
        else np.asarray(candidate, dtype=np.float64)
    )
    unblocked = adapter.unblock_actions(blocked, action_block)
    per_step = unblocked.reshape(-1, unblocked.shape[-1])
    if action_scaler is None:
        return per_step
    mean, std = action_scaler
    mean = mean.detach().cpu().numpy() if torch.is_tensor(mean) else np.asarray(mean)
    std = std.detach().cpu().numpy() if torch.is_tensor(std) else np.asarray(std)
    return per_step * std.astype(np.float64) + mean.astype(np.float64)


def _trace_truth(
    adapter: EnvAdapter,
    start_state: np.ndarray,
    goal_state: np.ndarray,
    raw_actions: np.ndarray,
    *,
    requested_action_steps: int | None = None,
) -> dict[str, Any]:
    """Score the pre-action state and trajectory, optionally padding early stops absorbingly.

    The same requested action count is used for a full refined mean and every candidate. If a
    simulator returns fewer states, its last state is repeated through the requested horizon;
    the realized action length remains separately observable.
    """
    initial = np.asarray(start_state, dtype=np.float64)
    actions = np.asarray(raw_actions)
    trajectory = np.asarray(adapter.simulate(initial, actions), dtype=np.float64)
    if trajectory.ndim != 2 or trajectory.shape[1:] != initial.shape:
        raise ValueError("adapter.simulate must return a two-dimensional state trajectory")
    if len(trajectory) > len(actions) or not np.all(np.isfinite(trajectory)):
        raise ValueError("adapter.simulate returned an invalid or non-finite trajectory")
    realized_action_length = len(trajectory)
    if requested_action_steps is not None:
        if requested_action_steps != len(actions):
            raise ValueError("requested action horizon must match the simulated action sequence")
        if realized_action_length < requested_action_steps:
            terminal_state = trajectory[-1] if realized_action_length else initial
            absorbing = np.repeat(
                terminal_state[np.newaxis], requested_action_steps - realized_action_length, axis=0
            )
            trajectory = np.concatenate([trajectory, absorbing], axis=0)
    visited = np.concatenate([initial[np.newaxis], trajectory], axis=0)
    costs = np.asarray([adapter.criterion_distance(s, goal_state) for s in visited])
    successes = np.asarray([adapter.success(s, goal_state) for s in visited], dtype=bool)
    return {
        "final_cost": float(costs[-1]),
        "best_cost": float(costs.min()),
        "official_success": bool(successes.any()),
        "final_success": bool(successes[-1]),
        "final_state": visited[-1],
        "realized_action_length": realized_action_length,
        "evaluated_action_length": len(trajectory),
    }


def _frame_tensor(frame: np.ndarray) -> torch.Tensor:
    """`(H,W,C)` uint8 pixels -> `(1,1,C,H,W)`, the batch-of-one/history-of-one shape
    `Encodes.encode` documents (`core/model/protocol.py`) -- the same idiom `run_fixed_pool`
    already used inline for `info_dict['pixels']`/`['goal']`, factored out so its own
    real-cost audit (design decision 10) can reuse it."""
    return (
        torch.from_numpy(np.ascontiguousarray(frame)[np.newaxis]).permute(0, 3, 1, 2).unsqueeze(0)
    )


# ================================================================================================
# ClosedLoopEvaluator: decision 2 (one EnvAdapter, sequential episodes), decision 9 (the
# fixture is the integration test).
# ================================================================================================


class ClosedLoopEvaluator:
    """Run screened goal windows closed loop on one `EnvAdapter` (module docstring; design
    decision 2).

    Args:
        adapter: the one `EnvAdapter` every episode runs on, sequentially.
        planner: the receding-horizon `policy.Planner`, wired to a solver over `cost`.
        cost: the deployed model cost (`cost.py::LatentMSECost`, typically) the planner's own
            solver was configured with -- read here only for its `history` attribute, to size
            each episode's `ModelContext`.
        oracle: `cost.py::SimulatorCost`, the true simulator cost that scores the first
            replan's candidate pool (spec "Closed loop with audited candidates").
        contract: the validated `EvaluationContract` this run is under (`task.eval_budget`).
    """

    def __init__(
        self,
        adapter: EnvAdapter,
        planner: Planner,
        cost: Any,
        oracle: Any,
        *,
        contract: EvaluationContract,
    ) -> None:
        self.adapter = adapter
        self.planner = planner
        self.cost = cost
        self.oracle = oracle
        self.contract = contract

    def run(self, dataset: CombinedDataset, windows: Sequence[GoalWindow]) -> EvaluationTrace:
        states = np.asarray(dataset.get_col_data("state"), dtype=np.float64)
        row_starts = _row_starts(dataset)
        records = [self._run_episode(states, row_starts, window) for window in windows]
        return EvaluationTrace.from_episode_records(records)

    def _run_episode(
        self, states: np.ndarray, row_starts: np.ndarray, window: GoalWindow
    ) -> EpisodeRecord:
        row0, row1 = row_starts[window.episode], row_starts[window.episode + 1]
        episode_states = states[row0:row1]
        goal_state = episode_states[window.start + window.offset]
        episode = {"state": episode_states}

        initial_state = np.asarray(
            replay_to_start(self.adapter, episode, window.start), dtype=np.float64
        )
        goal_frame = self.adapter.render_from_state(goal_state, goal_state)

        history_size = int(getattr(self.cost, "history", 1))
        action_block = int(self.planner.action_block)
        action_dim = int(self.adapter.action_dim)
        frame0 = self.adapter.render_from_state(initial_state, goal_state)
        context = ModelContext(
            history_size=history_size,
            action_block=action_block,
            frames=deque([frame0] * history_size, maxlen=history_size),
            actions=deque(
                [np.zeros(action_block * action_dim, dtype=np.float32)] * max(0, history_size - 1),
                maxlen=max(0, history_size - 1),
            ),
        )

        self.planner.reset()
        budget = int(self.contract.task.eval_budget)
        state = initial_state
        best_state, best_step = initial_state, 0
        initial_distance = _criterion_distance(self.adapter, initial_state, goal_state)
        best_distance = initial_distance
        official_success = bool(self.adapter.success(initial_state, goal_state))
        terminated = False
        truncated = False
        first_success_step: int | None = 0 if official_success else None
        executed: list[np.ndarray] = []
        captures: list[dict[str, Any]] = []
        replan_index = 0

        while len(executed) < budget and not official_success and not terminated and not truncated:
            planned = self.planner.plan(context, goal_frame)

            if replan_index == 0 and self.planner.candidates is not None:
                refined_mean = self.planner.refined_mean
                if refined_mean is None:
                    raise RuntimeError("planner did not retain its full refined mean")
                captures.append(self._audit_replan(state, goal_state, refined_mean, planned))

            for step in range(planned.shape[0]):
                if len(executed) >= budget or official_success:
                    break
                block = planned[step].detach().cpu().numpy().astype(np.float64).reshape(1, -1)
                raw_actions = self.adapter.unblock_actions(block, action_block)[0]
                for raw_action in raw_actions:
                    if len(executed) >= budget:
                        break
                    raw_action = np.asarray(raw_action, dtype=np.float32)
                    _, _, step_terminated, step_truncated, _ = self.adapter.step(raw_action)
                    terminated = terminated or bool(step_terminated)
                    truncated = truncated or bool(step_truncated)
                    state = np.asarray(self.adapter.get_state(), dtype=np.float64)
                    executed.append(raw_action)

                    distance = _criterion_distance(self.adapter, state, goal_state)
                    if distance < best_distance:
                        best_distance, best_state, best_step = distance, state, len(executed)
                    if not official_success and self.adapter.success(state, goal_state):
                        official_success = True
                        first_success_step = len(executed)

                    context.append_step(
                        self.adapter.render_from_state(state, goal_state), raw_action
                    )
                    if official_success or terminated or truncated:
                        break
                if official_success or terminated or truncated:
                    break
            replan_index += 1

        final_state = state
        final_distance = _criterion_distance(self.adapter, final_state, goal_state)
        final_success = bool(self.adapter.success(final_state, goal_state))
        executed_actions = (
            np.stack(executed) if executed else np.zeros((0, action_dim), dtype=np.float32)
        )
        budget_exhausted = len(executed) >= budget

        return EpisodeRecord(
            episode_id=int(window.episode),
            initial_state=initial_state,
            goal_state=goal_state,
            final_state=final_state,
            best_state=best_state,
            initial_criterion_distance=initial_distance,
            best_criterion_distance=best_distance,
            final_criterion_distance=final_distance,
            official_success=official_success,
            final_success=final_success,
            first_success_step=first_success_step,
            best_step=int(best_step),
            executed_actions=executed_actions,
            terminated=terminated,
            truncated=truncated,
            budget_exhausted=budget_exhausted,
            stop_reason=_stop_reason(official_success, terminated, truncated, budget_exhausted),
            adaptive_captures=tuple(captures),
        )

    def _audit_replan(
        self,
        state: np.ndarray,
        goal_state: np.ndarray,
        refined_mean: torch.Tensor,
        receding_prefix: torch.Tensor,
    ) -> dict[str, Any]:
        """Score the just-planned candidate pool -- and the refined mean about to be executed
        -- with the oracle, from the current (pre-step) state (design §5): the full horizon of
        every candidate and the retained full refined mean, independent of the shorter receding
        prefix passed to live execution.

        Keeps `n_candidates`/`selector_costs`/`true_costs` exactly as before (`test_execution.
        py`'s own known-answer test reads them unchanged) and adds the origin's own
        `_adaptive_payload` fields (module docstring): `actions` (each candidate's raw,
        `adapter.simulate`-ready actions), `topk_indices` (the selector's own topk-lowest-cost
        candidates), `final_costs`/`best_costs`/`official_success`/`final_success` (one
        `_trace_truth` per candidate) and `refined_mean_final_cost`/`refined_mean_final_success`
        (one `_trace_truth` for `planned`). `true_costs` is `final_costs` itself (module
        docstring, round 2 finding): `_trace_truth`'s own simulated rollout already is what
        `oracle.get_cost` would compute for the same candidates, so there is only ever one
        `adapter.simulate` call per candidate here, not two.
        """
        candidates = self.planner.candidates
        selector_costs = self.planner.candidate_costs
        samples = int(candidates.shape[1])

        raw_action_sets = [
            _raw_actions(
                self.adapter, self.oracle.action_block, self.oracle.action_scaler, candidates[0, c]
            )
            for c in range(samples)
        ]
        requested_horizon = int(self.planner.horizon)
        if candidates.shape[2] != requested_horizon or refined_mean.shape[0] != requested_horizon:
            raise ValueError(
                "candidate plans and refined mean must match the requested audit horizon"
            )
        action_steps = requested_horizon * int(self.oracle.action_block)
        truths = [
            _trace_truth(self.adapter, state, goal_state, raw, requested_action_steps=action_steps)
            for raw in raw_action_sets
        ]
        final_costs = np.asarray([truth["final_cost"] for truth in truths])
        best_costs = np.asarray([truth["best_cost"] for truth in truths])
        official_success = np.asarray([truth["official_success"] for truth in truths], dtype=bool)
        final_success = np.asarray([truth["final_success"] for truth in truths], dtype=bool)

        selector_costs_np = selector_costs[0].detach().cpu().numpy()
        topk = int(self.contract.planner.topk)
        topk_indices = np.argsort(selector_costs_np, kind="mergesort")[:topk]

        refined_raw = _raw_actions(
            self.adapter, self.oracle.action_block, self.oracle.action_scaler, refined_mean
        )
        refined_truth = _trace_truth(
            self.adapter, state, goal_state, refined_raw, requested_action_steps=action_steps
        )

        return {
            "n_candidates": samples,
            "selector_costs": selector_costs_np,
            # `true_costs` (this key's pre-4.5 name) is `final_costs` cast to the dtype
            # `oracle.get_cost` used to return, a copy so `final_costs`/`best_costs` below keep
            # full float64 precision for their own exact-equality comparisons
            # (`test_producer_audit_arrays.py::...best_costs_never_exceeds_final_costs`).
            "true_costs": final_costs.astype(np.float32),
            "actions": np.stack(raw_action_sets),
            "topk_indices": topk_indices,
            "final_costs": final_costs,
            "best_costs": best_costs,
            "official_success": official_success,
            "final_success": final_success,
            "refined_mean_final_cost": refined_truth["final_cost"],
            "refined_mean_final_success": refined_truth["final_success"],
            "refined_mean_actions": refined_raw,
            "requested_horizon": requested_horizon,
            "action_block_size": int(self.oracle.action_block),
            "refined_mean_evaluated_horizon": requested_horizon,
            "candidate_evaluated_horizons": np.full(samples, requested_horizon, dtype=np.int64),
            "receding_prefix_horizon": int(receding_prefix.shape[0]),
            "audit_reducer": "terminal_distance",
            "refined_mean_realized_action_length": refined_truth["realized_action_length"],
            "candidate_realized_action_lengths": np.asarray(
                [truth["realized_action_length"] for truth in truths], dtype=np.int64
            ),
        }


# ================================================================================================
# run_fixed_pool / run_control: the other two ported modes (decision 8), both drawing from
# `contract.seed` for common-random-number comparability (decision 3).
# ================================================================================================


@dataclass(frozen=True)
class FixedPoolResult:
    """One fixed-pool draw: the sampled population and its costings (design "Contracts":
    `run_fixed_pool(...) -> FixedPoolResult`; design decision 10 adds `real_costs`/
    `official_success`/`final_success`, the origin's own `_fixed_payload` fields
    `producer.py::_produce_fixed_pool` stores under `fixed_pool.*`)."""

    actions: torch.Tensor
    selector_costs: torch.Tensor
    oracle_costs: torch.Tensor
    real_costs: torch.Tensor
    official_success: np.ndarray
    final_success: np.ndarray
    noise_hash: str


def run_fixed_pool(
    adapter: EnvAdapter,
    solver: Any,
    oracle: Any,
    *,
    contract: EvaluationContract,
    dataset: CombinedDataset,
    window: GoalWindow,
) -> FixedPoolResult:
    """Draw one un-refined candidate population (`solver` configured with `n_steps=1`: one
    sampling pass, no CEM refinement -- the "fixed pool" the name promises, module docstring)
    and score it with both `solver`'s own deployed cost and `oracle`.

    Touches no adapter state: every value needed is either read straight from `dataset` or
    computed purely (`render_from_state`, `simulate`), so two calls sharing `contract.seed`
    draw bitwise-identical candidates regardless of call order (spec "Same seed, same pool").

    Builds a `history`-frame `ModelContext` for the window (`episodes.py::ModelContext.
    from_rendered_window`), `history` being `solver.model`'s own declared context length
    (port-fixed-pool-history module docstring; ledger L21c3-D1): context indices and blocked
    action history follow the origin's `ModelContext.from_episode` exactly (design decision
    1), but every frame is rendered fresh through `adapter.render_from_state` from the
    dataset's own state rows, never read from stored pixels -- the one deliberate difference
    from the origin, recorded in progress.md. The context's `info_dict` is built by
    `policy.py::build_info_dict`, the same function `Planner.plan` uses (design decision 2),
    so a `history > 1` selector receives the historical action blocks under
    `cost.ACTION_HISTORY_KEY` exactly as the closed loop's first replan does.
    `action_block` comes from `oracle.action_block` (design decision 3: the plans
    contract/world spec already available to the producer, never inferred from the model --
    `run_fixed_pool` has no `Planner`). For `history == 1` this produces the identical single-
    frame context the previous implementation built directly (design decision 4).

    Design decision 10: also simulates every candidate independently (`_trace_truth`, the same
    helper `ClosedLoopEvaluator._audit_replan` uses) for `oracle_costs`/`official_success`/
    `final_success` -- `oracle_costs` is `truths[i]["final_cost"]` itself (module docstring,
    round 2 finding), never a second `oracle.get_cost` call over the same candidates, since
    `SimulatorCost.get_cost` already simulates and scores each candidate the same way -- and
    re-scores each candidate's *real* simulated terminal frame with the deployed cost's own
    latent-MSE formula for `real_costs` (module docstring) -- needs `solver.model.model`, the
    `Encodes` adapter `cost.py::LatentMSECost` wraps publicly as `.model`.
    """
    history = int(getattr(solver.model, "history", 1))
    encoder = getattr(solver.model, "model", None)
    if encoder is None:
        raise NotImplementedError(
            "run_fixed_pool's real-cost audit (design decision 10) needs solver.model to "
            "expose the underlying Encodes adapter as .model (cost.py::LatentMSECost's own "
            f"shape); got {type(solver.model).__name__}"
        )

    start_state, goal_state = _window_states(dataset, window)
    action_block = int(oracle.action_block)
    row0, row1 = _row_starts(dataset)[window.episode], _row_starts(dataset)[window.episode + 1]
    episode_states = np.asarray(dataset.get_col_data("state"), dtype=np.float64)[row0:row1]
    episode_actions = np.asarray(dataset.get_col_data("action"), dtype=np.float32)[row0:row1]
    context = ModelContext.from_rendered_window(
        adapter,
        episode_states=episode_states,
        episode_actions=episode_actions,
        start=window.start,
        goal_state=goal_state,
        history_size=history,
        action_block=action_block,
    )
    goal_frame = adapter.render_from_state(goal_state, goal_state)
    info_dict = build_info_dict(context, goal_frame)

    capture = CandidateCapture()
    solver.callbacks.append(capture)
    try:
        solver.solve(info_dict)
    finally:
        solver.callbacks.remove(capture)

    captured = capture.history[-1][-1]
    candidates = captured["candidates"]
    selector_costs = captured["costs"][0]
    samples = int(candidates.shape[1])

    raw_action_sets = [
        _raw_actions(adapter, oracle.action_block, oracle.action_scaler, candidates[0, c])
        for c in range(samples)
    ]
    truths = [_trace_truth(adapter, start_state, goal_state, raw) for raw in raw_action_sets]
    oracle_costs = torch.tensor([truth["final_cost"] for truth in truths], dtype=torch.float32)
    official_success = np.asarray([truth["official_success"] for truth in truths], dtype=bool)
    final_success = np.asarray([truth["final_success"] for truth in truths], dtype=bool)

    with torch.no_grad():
        goal_latent = encoder.encode(_frame_tensor(goal_frame))[:, -1]
        real_costs = torch.tensor(
            [
                float(
                    (
                        encoder.encode(
                            _frame_tensor(
                                adapter.render_from_state(truth["final_state"], goal_state)
                            )
                        )[:, -1]
                        - goal_latent
                    )
                    .square()
                    .sum()
                )
                for truth in truths
            ],
            dtype=torch.float32,
        )

    noise_hash = hashlib.sha256(candidates.detach().cpu().numpy().tobytes()).hexdigest()

    return FixedPoolResult(
        actions=candidates[0].detach().cpu(),
        selector_costs=selector_costs.detach().cpu(),
        oracle_costs=oracle_costs.detach().cpu(),
        real_costs=real_costs,
        official_success=official_success,
        final_success=final_success,
        noise_hash=noise_hash,
    )


@dataclass(frozen=True)
class ControlResult:
    """One control-policy draw and its padded executed trace with observed stop evidence."""

    episode_id: int
    initial_state: np.ndarray
    goal_state: np.ndarray
    final_state: np.ndarray
    official_success: bool
    final_success: bool
    best_state: np.ndarray
    initial_criterion_distance: float
    best_criterion_distance: float
    final_criterion_distance: float
    best_step: int
    first_success_step: int | None
    actions: np.ndarray
    noise_hash: str
    executed_actions: np.ndarray
    executed_action_length: int
    terminated: bool
    truncated: bool
    budget_exhausted: bool
    stop_reason: str


class UnsupportedCapabilityError(TypeError):
    """A requested policy capability is absent from the selected environment adapter."""


def _stop_reason(success: bool, terminated: bool, truncated: bool, budget_exhausted: bool) -> str:
    """Apply ADR-0030's deterministic stop priority to the observed episode flags."""
    if success:
        return "success"
    if terminated:
        return "termination"
    if truncated:
        return "truncation"
    if budget_exhausted:
        return "budget"
    raise ValueError("an episode must have a success, adapter stop, or exhausted budget")


def run_control(
    adapter: EnvAdapter,
    *,
    contract: EvaluationContract,
    dataset: CombinedDataset,
    window: GoalWindow,
    action_low: np.ndarray,
    action_high: np.ndarray,
) -> ControlResult:
    """Run the declared adapter oracle or seeded random policy within physical action bounds."""
    if contract.selector == "oracle" and not isinstance(adapter, OraclePolicy):
        raise UnsupportedCapabilityError(
            "OraclePolicy capability is required for the oracle control selector"
        )
    if contract.selector not in ("oracle", "random", "latent_mse"):
        raise ValueError(f"unsupported control selector: {contract.selector!r}")

    low = np.asarray(action_low, dtype=np.float64)
    high = np.asarray(action_high, dtype=np.float64)
    expected_shape = (int(adapter.action_dim),)
    if low.shape != expected_shape or high.shape != expected_shape:
        raise ValueError(f"physical action bounds must both have shape {expected_shape}")
    if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)) or np.any(low >= high):
        raise ValueError("physical action bounds must be finite and strictly ordered")

    start_state, goal_state = _window_states(dataset, window)
    adapter.set_state(start_state)
    initial_state = np.asarray(adapter.get_state(), dtype=np.float64)

    rng = np.random.default_rng(int(contract.seed))
    budget = int(contract.task.eval_budget)
    random_actions = rng.uniform(low, high, size=(budget, low.shape[0]))
    executed = np.full((budget, low.shape[0]), np.nan, dtype=np.float32)

    state = initial_state
    official_success = bool(adapter.success(state, goal_state))
    final_success = official_success
    best_state = initial_state
    best_step = 0
    initial_distance = _criterion_distance(adapter, initial_state, goal_state)
    best_distance = initial_distance
    first_success_step: int | None = 0 if official_success else None
    terminated = False
    truncated = False
    executed_length = 0
    for index in range(budget):
        if official_success or terminated or truncated:
            break
        if contract.selector == "oracle":
            action = np.asarray(
                adapter.oracle_action(np.asarray(state), np.asarray(goal_state)), dtype=np.float64
            )
            if action.shape != expected_shape or not np.all(np.isfinite(action)):
                raise ValueError(
                    "oracle action must have the adapter's finite physical action shape"
                )
            if np.any(action < low) or np.any(action > high):
                raise ValueError("oracle action is outside the declared physical action bounds")
        else:
            action = random_actions[index]
        executed[index] = np.asarray(action, dtype=np.float32)
        _, _, step_terminated, step_truncated, _ = adapter.step(executed[index])
        executed_length += 1
        terminated = terminated or bool(step_terminated)
        truncated = truncated or bool(step_truncated)
        state = np.asarray(adapter.get_state(), dtype=np.float64)
        distance = _criterion_distance(adapter, state, goal_state)
        if distance < best_distance:
            best_distance, best_state, best_step = distance, state, executed_length
        final_success = bool(adapter.success(state, goal_state))
        if not official_success and final_success:
            official_success = True
            first_success_step = executed_length
        elif final_success:
            official_success = True

    final_distance = _criterion_distance(adapter, state, goal_state)
    budget_exhausted = executed_length >= budget
    actions = random_actions if contract.selector != "oracle" else executed.copy()
    hash_actions = random_actions if contract.selector != "oracle" else executed[:executed_length]
    noise_hash = hashlib.sha256(np.ascontiguousarray(hash_actions).tobytes()).hexdigest()

    return ControlResult(
        episode_id=int(window.episode),
        initial_state=initial_state,
        goal_state=goal_state,
        final_state=state,
        official_success=official_success,
        final_success=final_success,
        best_state=best_state,
        initial_criterion_distance=initial_distance,
        best_criterion_distance=best_distance,
        final_criterion_distance=final_distance,
        best_step=int(best_step),
        first_success_step=first_success_step,
        actions=actions,
        noise_hash=noise_hash,
        executed_actions=executed,
        executed_action_length=executed_length,
        terminated=terminated,
        truncated=truncated,
        budget_exhausted=budget_exhausted,
        stop_reason=_stop_reason(official_success, terminated, truncated, budget_exhausted),
    )
