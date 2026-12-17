"""`Planner(solver, *, horizon, receding_horizon, warm_start, action_block)` with
`plan(context, goal) -> actions` and `candidates` capture (design "Contracts": policy.py).

Ports `jepa_interp.mpc.policy` (`WMDX_LEGACY_REPO` at `2e5abcb`): action blocking by
`action_block` (so the solver plans in blocks matching the frameskip the model was trained
at) and warm-starting the next replan's mean from the previous plan's tail, as the origin's
`assemble_policy` derived both from a run's own config snapshot rather than hardcoding
either. `candidates` is what `execution.py`'s audited replan reads to score a pool with the
oracle (spec "Closed loop with audited candidates").

`Planner` replaces the origin's `build_policy`/`build_solver` factory
(`stable_worldmodel.policy.WorldModelPolicy`, `pixel_transform`, `action_scaler_for_run`) with
a small class this repository owns directly (`tests/core/plans/test_policy.py`'s own module
docstring, task 4.1): there is no trained-run pixel-preprocessing pipeline here (`cost.py`/
`solver.py` already take pixels/an `action_scaler` as plain arguments), and no `open_loop`
parameter (`open_loop` only ever applies to `mode="control"`, which runs `execution.py::
run_control`'s own random policy, never `Planner` -- a caller wanting an open-loop *cell*
passes `receding_horizon == horizon` to `Planner` directly).

`Planner` folds `context`'s raw frames and a `goal` frame into the batch-free `info_dict`
shape `solver.solve` expects (`pixels`: `(B=1, T, C, H, W)`, `goal`: `(B=1, 1, C, H, W)`),
with no sample-axis expansion -- that is the solver's own job. When `context.info()`'s second
element (the historical action blocks) is non-empty, `plan()` also sets
`info_dict[cost.ACTION_HISTORY_KEY]` from it, `(B=1, T-1, A)` (round 2, blocking finding on
this task's first round): `cost.py::LatentMSECost._rollout_latents` raises `ValueError` on any
multi-frame context (`history > 1`, `SyntheticConfig`'s own default, and what a trained `lewm`
checkpoint's `model_cfg['predictor']['num_frames']` reads) without it -- a real deployment, not
an edge case, and one the fixture's own `history=1` cost tests never exercised.
`CandidateCapture` is a
`stable_worldmodel.solver.callbacks.Callback` that records the raw candidate population and
its deployed cost from the last CEM iteration of a `solve()` call; `Planner` registers one on
its solver once and reads `.history[-1][-1]` after every `plan()` call, since `solve()` itself
calls `callback.reset()` at the start of each call, so the capture never grows stale across
replans. `execution.py::run_fixed_pool` reuses the same class directly on a bare solver, with
no `Planner` wrapping it.

`build_info_dict(context, goal)` is that `context`-plus-`goal`-frame-to-`info_dict` mapping,
factored out to module level so `execution.py::run_fixed_pool` builds a `history`-frame
context's `info_dict` the identical way `Planner.plan` does (port-fixed-pool-history design
decision 2: "the mapping from a `ModelContext` plus goal frame to the solver's `info_dict`
lives in one function used by both `Planner.plan` and `run_fixed_pool`"), rather than
duplicating the pixel-batching/`ACTION_HISTORY_KEY` logic in `execution.py`.

Implemented by task 4.2, against `tests/core/plans/test_policy.py` (task 4.1).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from stable_worldmodel.solver.callbacks import Callback

from worldmodel_dx.core.artifacts.plans.cost import ACTION_HISTORY_KEY

if TYPE_CHECKING:
    from worldmodel_dx.core.artifacts.plans.episodes import ModelContext


class CandidateCapture(Callback):
    """Captures the raw candidate population and its deployed cost from the CEM iteration's
    own callback protocol (design "Contracts": `Planner.plan(context, goal) -> actions` "and
    `candidates` capture"; module docstring). Reused directly by
    `execution.py::run_fixed_pool`, which needs the same capture off a bare solver."""

    name = "candidates"

    def compute(self, **state: Any) -> dict[str, torch.Tensor]:
        return {"candidates": state["candidates"], "costs": state["costs"]}


def _as_batched_chw(frames: np.ndarray) -> torch.Tensor:
    """`(T, H, W, C)` -> `(1, T, C, H, W)`: one batch-free `info_dict` entry, dtype preserved
    (uint8 pixels stay uint8, per `Encodes.encode`'s own contract; the solver's own `expand`
    only casts floating-point tensors)."""
    array = np.ascontiguousarray(frames)
    return torch.from_numpy(array).permute(0, 3, 1, 2).unsqueeze(0)


def build_info_dict(context: ModelContext, goal: np.ndarray) -> dict[str, Any]:
    """Fold `context`'s raw frames and a `goal` frame into the batch-free `info_dict` shape
    `solver.solve` expects (module docstring): `pixels` `(B=1, T, C, H, W)`, `goal`
    `(B=1, 1, C, H, W)`, and `info_dict[ACTION_HISTORY_KEY]` `(B=1, T-1, A)` whenever
    `context.info()`'s historical action blocks are non-empty. Shared by `Planner.plan` and
    `execution.py::run_fixed_pool` (module docstring; port-fixed-pool-history design
    decision 2)."""
    frames, action_history = context.info()
    pixels = _as_batched_chw(frames)
    goal_frame = np.asarray(goal)[np.newaxis, ...]
    goal_tensor = _as_batched_chw(goal_frame)
    info_dict = {"pixels": pixels, "goal": goal_tensor}
    if action_history.size:
        # `(T-1, A)` -> `(B=1, T-1, A)` (module docstring, round 2): the historical action
        # blocks preceding this context's own start, for `cost.py::LatentMSECost` (or any cost
        # model honoring the same public contract) to roll a multi-frame context from.
        info_dict[ACTION_HISTORY_KEY] = torch.from_numpy(
            np.ascontiguousarray(action_history, dtype=np.float32)
        ).unsqueeze(0)
    return info_dict


class Planner:
    """Receding-horizon MPC over one `BoundedCEMSolver` (module docstring; design "Contracts").

    Args:
        solver: a configured `solver.py::BoundedCEMSolver` (or a compatible double).
        horizon: the full plan length the solver solves for, in model steps.
        receding_horizon: how many of those steps are committed (and, by `execution.py`,
            executed) before the next replan.
        warm_start: whether the next replan's initial mean is the previous plan's own tail
            (shifted and padded), rather than resampled from scratch.
        action_block: raw env steps folded into one planned action (`execution.py`'s own
            concern to unroll back into raw actions before stepping the environment).
    """

    def __init__(
        self,
        solver: Any,
        *,
        horizon: int,
        receding_horizon: int,
        warm_start: bool,
        action_block: int,
    ) -> None:
        if receding_horizon > horizon:
            raise ValueError("receding_horizon must be <= horizon")
        self.solver = solver
        self.horizon = int(horizon)
        self.receding_horizon = int(receding_horizon)
        self.warm_start = bool(warm_start)
        self.action_block = int(action_block)
        self._capture = CandidateCapture()
        self.solver.callbacks.append(self._capture)
        self.candidates: torch.Tensor | None = None
        self.candidate_costs: torch.Tensor | None = None
        self.refined_mean: torch.Tensor | None = None
        self._warm_tail: torch.Tensor | None = None

    def reset(self) -> None:
        """Clear warm start and captured candidates between episodes (module docstring):
        `execution.py`'s `ClosedLoopEvaluator` runs episodes sequentially on one `Planner`, and
        a new episode must not warm-start its first replan from the previous episode's plan."""
        self.candidates = None
        self.candidate_costs = None
        self.refined_mean = None
        self._warm_tail = None

    def plan(self, context: ModelContext, goal: np.ndarray) -> torch.Tensor:
        """One replan: build `info_dict` from `context`/`goal`, solve, capture the candidate
        population, and return the `receding_horizon` committed steps (module docstring)."""
        info_dict = build_info_dict(context, goal)

        init_action = self._warm_tail if self.warm_start else None
        outputs = self.solver.solve(info_dict, init_action=init_action)

        captured = self._capture.history[-1][-1]
        self.candidates = captured["candidates"]
        self.candidate_costs = captured["costs"]

        plan = outputs["actions"][0]  # Full `(horizon, action_dim)` optimized mean.
        self.refined_mean = plan
        committed = plan[: self.receding_horizon]

        if self.warm_start:
            tail = plan[self.receding_horizon :]
            pad_count = self.horizon - tail.shape[0]
            last_row = tail[-1:] if tail.shape[0] else plan[-1:]
            pad = last_row.expand(pad_count, -1) if pad_count > 0 else last_row[:0]
            self._warm_tail = torch.cat([tail, pad], dim=0).unsqueeze(0)

        return committed
