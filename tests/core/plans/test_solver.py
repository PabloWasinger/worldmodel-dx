"""Tests for the bounded CEM solver (design "Contracts": solver.py; proposal "What Changes":
"solver.py: `BoundedCEMSolver` over swm's `CEMSolver` with the action bounds normalized
through the action scaler, ported"; spec.md "Bounded CEM over the latent cost").

Ports `jepa_interp.mpc.solver::BoundedCEMSolver` (`WMDX_LEGACY_REPO` at `2e5abcb`) at task
3.1's own reduced scope ("bounds hold for candidates and mean; seeded determinism"), not the
origin's own wider `tests/test_mpc_policy.py` coverage -- pixel preprocessing and action-block
plumbing belong to `policy.py` (task 4.2), not this solver.

`action_scaler` here follows this repository's own `(mean, std)` convention
(`core/data/windows.py::action_stats`'s return shape, `core/model/families/lewm/adapter.py::
LewmModel._scale_actions`'s `(actions - mean) / std`), not the origin's sklearn-style
`.transform`/`.inverse_transform` scaler: `normalized = (raw - mean) / std`. `action_low` and
`action_high` are the *raw* physical bounds the solver's own docstring calls out ("physical
action bounds ... expressed in the solver's own normalized coordinates"); `BoundedCEMSolver`
normalizes them once through `action_scaler` and clamps every sampled candidate and the
returned mean to that normalized box -- spec.md "Bounds and cost": "all candidates are within
bounds". With `action_scaler = (mean=0, std=0.5)`, raw bounds `[-1, 1]` become normalized
`[-2, 2]`; `var_scale=10.0` (used as the CEM population's initial standard deviation, not
variance -- both the installed `stable_worldmodel.solver.CEMSolver` and the legacy port scale
`torch.randn(...) * var + mean` directly) makes an *unclamped* sample from `N(0, sqrt(10))`
land outside `[-2, 2]` with high probability, so a solver that forgot to clamp fails this
deterministically over several iterations of many candidates, rather than only by chance.

A plain duck-typed `Costable` (`_RecordingCost` below, no `nn.Module`, no `.parameters()`)
stands in for the model: `CEMSolver.__init__` reads `next(model.parameters()).dtype` only
inside a `try/except (AttributeError, StopIteration)` (confirmed by reading the installed
`stable_worldmodel` source), so a model with no `.parameters()` still configures, falling back
to `torch.float32` -- the same pattern the origin's own `tests/test_mpc_policy.py::
_RecordingCost` uses, and simpler than building a full model-protocol adapter for a test that
is about the solver's bookkeeping, not about any model.

Task 3.1's red phase: `solver.py` is still the docstring-only stub task 1.2 wrote, so the
import below fails with `ImportError`. Task 3.2 implements `solver.py` against these tests.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from stable_worldmodel.policy import PlanConfig

from worldmodel_dx.core.artifacts.plans.solver import BoundedCEMSolver

# (mean, std): normalized = (raw - mean) / std. Raw bounds [-1, 1] -> normalized [-2, 2].
_ACTION_SCALER = (torch.zeros(2), torch.full((2,), 0.5))
_RAW_LOW = np.array([-1.0, -1.0], dtype=np.float32)
_RAW_HIGH = np.array([1.0, 1.0], dtype=np.float32)
_NORMALIZED_LOW = -2.0
_NORMALIZED_HIGH = 2.0


class _RecordingCost:
    """A `Costable` that records every candidate batch it scores and ranks candidates by
    proximity to the origin, so CEM's top-k step has something to converge toward without
    needing a real model (the origin's own `tests/test_mpc_policy.py::_RecordingCost`
    pattern). No `.parameters()`: module docstring."""

    def __init__(self) -> None:
        self.candidates: list[torch.Tensor] = []

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        self.candidates.append(action_candidates.detach().clone())
        return action_candidates.square().mean(dim=(-1, -2))


def _configure(solver: BoundedCEMSolver, *, horizon: int) -> None:
    solver.configure(
        action_space=Box(-1.0, 1.0, shape=(1, 2), dtype=np.float32),
        n_envs=1,
        config=PlanConfig(horizon=horizon, receding_horizon=1, action_block=1),
    )


def _solver(
    *,
    seed: int,
    num_samples: int = 32,
    n_steps: int = 3,
    topk: int = 6,
    var_scale: float = 10.0,
) -> tuple[BoundedCEMSolver, _RecordingCost]:
    model = _RecordingCost()
    solver = BoundedCEMSolver(
        model,
        action_low=_RAW_LOW,
        action_high=_RAW_HIGH,
        action_scaler=_ACTION_SCALER,
        num_samples=num_samples,
        n_steps=n_steps,
        topk=topk,
        var_scale=var_scale,
        seed=seed,
    )
    _configure(solver, horizon=2)
    return solver, model


def test_candidates_and_the_returned_mean_stay_within_the_normalized_bounds() -> None:
    """spec.md "Bounds and cost": "all candidates are within bounds" -- both every sampled
    candidate the model was asked to score (`_RecordingCost.candidates`, every `n_steps`
    iteration) and the solver's own returned plan (`outputs["actions"]`, `outputs["mean"]`'s
    last entry), in the solver's normalized coordinates (module docstring). Un-normalizing the
    returned plan back to raw units must also land inside the physical box -- the whole point
    of expressing bounds in the solver's own coordinates."""
    solver, model = _solver(seed=1)

    outputs = solver.solve({"state": torch.zeros(1, 1)})

    assert model.candidates, "the model was never scored"
    all_candidates = torch.cat([batch.flatten() for batch in model.candidates])
    assert float(all_candidates.min()) >= _NORMALIZED_LOW
    assert float(all_candidates.max()) <= _NORMALIZED_HIGH

    mean = outputs["mean"][-1]
    assert float(mean.min()) >= _NORMALIZED_LOW
    assert float(mean.max()) <= _NORMALIZED_HIGH

    actions = outputs["actions"]
    assert float(actions.min()) >= _NORMALIZED_LOW
    assert float(actions.max()) <= _NORMALIZED_HIGH

    mean_t, std_t = _ACTION_SCALER
    raw = actions * std_t + mean_t
    assert float(raw.min()) >= float(_RAW_LOW.min()) - 1e-5
    assert float(raw.max()) <= float(_RAW_HIGH.max()) + 1e-5


def test_solver_rejects_a_singleton_elite_before_optimization() -> None:
    """The CEM solver's sample-standard-deviation update requires at least two elites."""
    with pytest.raises(ValueError, match="topk.*at least 2"):
        _solver(seed=0, num_samples=8, n_steps=2, topk=1)


def test_same_seed_reproduces_every_candidate_and_the_returned_plan_bitwise() -> None:
    """Common random numbers need this at the solver level (design decision 3: "the candidate
    noise of the solver is seeded from `contract.seed`"): two solvers built with the same
    seed, same configuration, and a fresh model each must sample bitwise identical candidate
    populations at every iteration and return the same plan."""
    first_solver, first_model = _solver(seed=7)
    second_solver, second_model = _solver(seed=7)

    first_outputs = first_solver.solve({"state": torch.zeros(1, 1)})
    second_outputs = second_solver.solve({"state": torch.zeros(1, 1)})

    assert torch.equal(first_outputs["actions"], second_outputs["actions"])
    assert torch.equal(first_outputs["mean"][-1], second_outputs["mean"][-1])
    assert len(first_model.candidates) == len(second_model.candidates)
    for first_batch, second_batch in zip(
        first_model.candidates, second_model.candidates, strict=True
    ):
        assert torch.equal(first_batch, second_batch)


def test_a_different_seed_samples_a_different_first_iteration_population() -> None:
    """Guards the determinism test above against a solver that ignores `seed` entirely, which
    would make same-seed equality vacuous: two different seeds must not agree on the very
    first candidate population sampled."""
    first_solver, first_model = _solver(seed=1)
    second_solver, second_model = _solver(seed=2)

    first_solver.solve({"state": torch.zeros(1, 1)})
    second_solver.solve({"state": torch.zeros(1, 1)})

    assert not torch.equal(first_model.candidates[0], second_model.candidates[0])
