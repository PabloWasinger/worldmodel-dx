"""Tests for the planning cost models (design "Contracts": cost.py; decision 1; spec.md
"Bounded CEM over the latent cost", "Closed loop with audited candidates").

`LatentMSECost` (the origin's `JepaCostModel`, ported per design decision 1: "`LatentMSECost`
uses `encode` and `predict`") is checked against a hand-computed rollout through the *same*
`encode`/`predict` calls a caller could make directly -- exactly what spec.md "Bounds and
cost" asks ("the cost equals the latent distance computed by hand through `encode` and
`predict`") -- on the `SyntheticModelAdapter` fixture's `perfect` preset, with
`SyntheticConfig(history=1)`: design "Risks" notes "the origin's `EnvPool` emitted one frame
per step (`history_len: 1`)", so no multi-frame `action_history` plumbing is exercised here
(that path belongs to `episodes.py::ModelContext`, task 4.x).

The cost formula is the origin's own, not literally a mean despite the class's name: the
legacy `mpc/selectors.py::LatentMSESelector` (`name = "latent_mse"`, the very name
`contracts.py::SELECTOR_NAMES` already carries into this repository, task 2.2) computes
`(predicted - goal).square().sum(dim=-1)`; design decision 1 is explicit that "the published
planning numbers came from" the origin's formula, so the hand-computed reference below sums
across the latent dimension, it does not average.

`info_dict`'s shapes below follow what `stable_worldmodel.solver.CEMSolver.solve` itself
builds before ever calling `model.get_cost` (confirmed by reading the installed
`stable_worldmodel` source: its inline `expanded_infos` construction): every field carries a
sample axis, `(B, S, T, C, H, W)` for `pixels`/`goal`, `(B, S, H, A)` for the action
candidates -- never a bare `(B, T, C, H, W)`.

`action_scaler=None` throughout this file (this repository's identity convention --
`core/model/families/lewm/adapter.py::LewmModel._scale_actions`, `core/data/windows.py::
action_stats`'s `(mean, std)` return -- `None` means "no scaling", a tuple z-scores): the
fixture's own `SyntheticModel.predict` consumes raw actions directly, so no non-identity
scaler is exercised here; `test_solver.py` exercises a real `(mean, std)` pair instead.

`SimulatorCost` is checked against `adapter.simulate(state, actions)`'s own final row, scored
by `adapter.criterion_distance` -- task 3.1's own wording, "`SimulatorCost` equals
`criterion_distance` of `simulate` endpoints" (singular: the trajectory's last state, not the
origin `SimCostModel`'s "best state reached over the whole rollout" -- a deliberately narrower
scope than the legacy oracle audit, left for the closed-loop tests of task 4.1 if that nuance
turns out to matter there). A second test exercises `action_block > 1` (design "Contracts":
`SimulatorCost(adapter, *, action_scaler, action_block)`): candidates arrive already blocked,
so `SimulatorCost` must unblock them (`EnvAdapter.unblock_actions`) into raw per-step actions
before calling `adapter.simulate`, which only ever takes those.

Every candidate pair below is chosen so the two candidates provably diverge (one pushes the
synthetic object toward the goal, the other drives the agent away and never touches it) --
not merely "close enough to pass", but different enough that a `get_cost` which silently
returned the same answer for every candidate, or mixed up which row belongs to which
candidate, would fail loudly.

Task 3.1's red phase: `cost.py` is still the docstring-only stub task 1.2 wrote, so every
import below fails with `ImportError`. Task 3.2 implements `cost.py` against these tests.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.plans.cost import LatentMSECost, SimulatorCost, rollout_latents
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.model import SyntheticModel
from worldmodel_dx.synthetic.render import render_state
from worldmodel_dx.synthetic.world import PushWorld

_MODEL_CONFIG = SyntheticConfig(canvas_size=32, history=1)

# Agent well clear of the object; three steps of +x at max_speed close the gap and push the
# object toward the goal, three steps of -x drive the agent away and never touch it (dry-run
# confirmed distinct outcomes: latent cost ~0.060 vs ~0.133, criterion distance 3.44 vs 5.0).
_START_STATE = np.array([-0.2, 0.0, 0.0, 0.0])
_GOAL_STATE = np.array([-0.2, 0.0, 0.3, 0.0])
_CANDIDATE_ACTIONS = torch.tensor(
    [
        [[0.05, 0.0], [0.05, 0.0], [0.05, 0.0]],  # pushes the object toward the goal
        [[-0.05, 0.0], [-0.05, 0.0], [-0.05, 0.0]],  # drives away, never touches the object
    ],
    dtype=torch.float32,
)  # (S=2, H=3, A=2)


def _model_adapter(preset: str = "perfect") -> SyntheticModelAdapter:
    return SyntheticModelAdapter(SyntheticModel.from_preset(preset, _MODEL_CONFIG, seed=0))


def _to_chw(pixels_hwc: np.ndarray) -> np.ndarray:
    return np.transpose(pixels_hwc, (2, 0, 1)).copy()


def _frame(state: np.ndarray, goal_object: np.ndarray) -> torch.Tensor:
    """One rendered frame, `(3, canvas, canvas)` uint8 -- `Encodes.encode`'s per-frame shape.

    Mirrors `synthetic/world.py`'s own convention (`pixels = render_state(self._state,
    goal_object_position, ...)`, `goal_pixels = render_state(self._goal_state,
    goal_object_position, ...)`): both frames mark the *same* goal-marker position, and the
    "goal" frame is a full rendered state whose own object channel sits at that position, so
    `SyntheticModel`'s decode (object channel centroid) reads the goal latent correctly.
    """
    return torch.from_numpy(_to_chw(render_state(state, goal_object, _MODEL_CONFIG)))


def _expand(frame: torch.Tensor, *, batch: int, samples: int) -> torch.Tensor:
    """`(C, H, W)` -> `(B, S, 1, C, H, W)`, the sample-expanded shape `CEMSolver.solve` itself
    builds (module docstring): every one of the `S` candidates starts from the same observed
    frame, repeated along a fresh sample axis."""
    return (
        frame.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(batch, samples, 1, *frame.shape).clone()
    )


def _hand_computed_latent_cost(
    model: SyntheticModelAdapter,
    start_frame: torch.Tensor,
    goal_frame: torch.Tensor,
    actions: torch.Tensor,
) -> float:
    """The reference: `encode` the start and the goal frame, then free-run `predict` one step
    per row of `actions` (`(H, A)`), feeding each new latent back as the length-1 history
    (module docstring: `history=1`) -- literally the calls a caller could make directly,
    nothing `LatentMSECost` computes internally that is not reproduced here bit for bit."""
    latent = model.encode(start_frame.unsqueeze(0).unsqueeze(0))  # (1, 1, D)
    for step in range(actions.shape[0]):
        action = actions[step].reshape(1, 1, -1)
        latent = model.predict(latent[:, -1:], action)  # (1, 1, D)
    final = latent[:, -1]
    goal_latent = model.encode(goal_frame.unsqueeze(0).unsqueeze(0))[:, -1]
    return float((final - goal_latent).square().sum(dim=-1))


class _CountingEncodes:
    """Wraps a model-protocol adapter, counting `encode` calls (spy pattern).

    Duck-typed `Encodes`/`Predicts` (both methods delegate unchanged), so `LatentMSECost`
    cannot tell this apart from the real adapter -- the cache-reuse test below checks
    *behavior* (how many times `encode` actually ran across two `get_cost` calls), not a
    private cache-key implementation detail.
    """

    def __init__(self, model: SyntheticModelAdapter) -> None:
        self._model = model
        self.encode_calls = 0

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        self.encode_calls += 1
        return self._model.encode(pixels)

    def predict(self, latent_history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self._model.predict(latent_history, actions)


def test_latent_mse_cost_matches_a_hand_computed_rollout_through_encode_and_predict() -> None:
    """spec.md "Bounds and cost": "the cost equals the latent distance computed by hand
    through `encode` and `predict`" (module docstring: the origin's sum, not a mean)."""
    model = _model_adapter("perfect")
    start_frame = _frame(_START_STATE, _GOAL_STATE[2:4])
    goal_frame = _frame(_GOAL_STATE, _GOAL_STATE[2:4])

    expected = [
        _hand_computed_latent_cost(model, start_frame, goal_frame, _CANDIDATE_ACTIONS[s])
        for s in range(_CANDIDATE_ACTIONS.shape[0])
    ]

    cost = LatentMSECost(model, history=1, action_scaler=None)
    info_dict = {
        "pixels": _expand(start_frame, batch=1, samples=2),
        "goal": _expand(goal_frame, batch=1, samples=2),
    }

    got = cost.get_cost(info_dict, _CANDIDATE_ACTIONS.unsqueeze(0))

    assert got.shape == (1, 2)
    torch.testing.assert_close(
        got[0], torch.tensor(expected, dtype=got.dtype), rtol=1e-4, atol=1e-4
    )


def test_latent_mse_cost_reuses_cached_latents_across_calls() -> None:
    """`LatentMSECost` must cache the start/goal encodes across repeated calls on the *same*
    `info_dict` object (design decision 1: "cached start and goal latents"; a `CEMSolver`
    calls `get_cost` once per iteration on one shared dict, `n_steps` times over one replan).
    Checked behaviourally with the counting spy above, not by asserting a private cache key."""
    counting = _CountingEncodes(_model_adapter("perfect"))
    start_frame = _frame(_START_STATE, _GOAL_STATE[2:4])
    goal_frame = _frame(_GOAL_STATE, _GOAL_STATE[2:4])
    info_dict = {
        "pixels": _expand(start_frame, batch=1, samples=2),
        "goal": _expand(goal_frame, batch=1, samples=2),
    }
    cost = LatentMSECost(counting, history=1, action_scaler=None)

    first = cost.get_cost(info_dict, _CANDIDATE_ACTIONS.unsqueeze(0))
    calls_after_first = counting.encode_calls
    assert calls_after_first > 0, "encode was never called"

    second = cost.get_cost(info_dict, _CANDIDATE_ACTIONS.unsqueeze(0))

    assert counting.encode_calls == calls_after_first, "get_cost re-encoded on a cache hit"
    torch.testing.assert_close(first, second)


def _synthetic_adapter() -> SyntheticWorldAdapter:
    return SyntheticWorldAdapter(PushWorld(SyntheticConfig()))


def test_simulator_cost_matches_criterion_distance_of_the_simulated_endpoint() -> None:
    """task 3.1: "`SimulatorCost` equals `criterion_distance` of `simulate` endpoints" -- the
    final row of `adapter.simulate(state, actions)`, scored by `adapter.criterion_distance`
    (module docstring: narrower than the origin's "best state reached over the rollout")."""
    adapter = _synthetic_adapter()
    expected = []
    for candidate in range(_CANDIDATE_ACTIONS.shape[0]):
        raw_actions = _CANDIDATE_ACTIONS[candidate].numpy().astype(np.float64)
        trajectory = adapter.simulate(_START_STATE, raw_actions)
        expected.append(adapter.criterion_distance(trajectory[-1], _GOAL_STATE))

    cost = SimulatorCost(adapter, action_scaler=None, action_block=1)
    info_dict = {
        "state": torch.as_tensor(_START_STATE, dtype=torch.float64)
        .reshape(1, 1, 4)
        .expand(1, 2, 4),
        "goal_state": torch.as_tensor(_GOAL_STATE, dtype=torch.float64)
        .reshape(1, 1, 4)
        .expand(1, 2, 4),
    }

    got = cost.get_cost(info_dict, _CANDIDATE_ACTIONS.unsqueeze(0))

    assert got.shape == (1, 2)
    torch.testing.assert_close(
        got[0], torch.tensor(expected, dtype=got.dtype), rtol=1e-5, atol=1e-5
    )


def test_simulator_cost_unblocks_candidate_actions_before_simulating() -> None:
    """design "Contracts": `SimulatorCost(adapter, *, action_scaler, action_block)` -- with
    `action_block=2`, each of a candidate's `H_planned` rows is `EnvAdapter.block_actions`'s
    own reshape of 2 raw env steps; `SimulatorCost` must invert that
    (`EnvAdapter.unblock_actions`) before calling `adapter.simulate`, which only ever takes
    raw per-step actions -- checked against the same push-vs-away divergence as above, run
    for 4 raw steps (2 planned steps x block 2) instead of 3."""
    adapter = _synthetic_adapter()
    raw_per_candidate = torch.tensor(
        [
            [[0.05, 0.0]] * 4,
            [[-0.05, 0.0]] * 4,
        ],
        dtype=torch.float32,
    )  # (S=2, H_raw=4, A=2)
    expected = []
    blocked_rows = []
    for candidate in range(raw_per_candidate.shape[0]):
        raw_actions = raw_per_candidate[candidate].numpy().astype(np.float64)
        trajectory = adapter.simulate(_START_STATE, raw_actions)
        expected.append(adapter.criterion_distance(trajectory[-1], _GOAL_STATE))
        blocked_rows.append(
            torch.as_tensor(
                adapter.block_actions(raw_actions.reshape(2, 2, 2), 2), dtype=torch.float32
            )
        )
    blocked = torch.stack(blocked_rows)  # (S=2, H_planned=2, A * block=4)

    cost = SimulatorCost(adapter, action_scaler=None, action_block=2)
    info_dict = {
        "state": torch.as_tensor(_START_STATE, dtype=torch.float64)
        .reshape(1, 1, 4)
        .expand(1, 2, 4),
        "goal_state": torch.as_tensor(_GOAL_STATE, dtype=torch.float64)
        .reshape(1, 1, 4)
        .expand(1, 2, 4),
    }

    got = cost.get_cost(info_dict, blocked.unsqueeze(0))

    assert got.shape == (1, 2)
    torch.testing.assert_close(
        got[0], torch.tensor(expected, dtype=got.dtype), rtol=1e-5, atol=1e-5
    )


def _non_cpu_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    pytest.skip("no non-CPU device available")


class _CpuOnlyPredictModel:
    """A minimal `Encodes`/`Predicts` double whose `predict` always returns on CPU, regardless
    of what device its own inputs arrive on -- the failure mode `rollout_latents`' own review
    fix (`add-lens-goals`, 2026-09-27) restores: a model that does not itself normalize its
    return device is a caller bug, not something this shared helper should paper over."""

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return pixels

    def predict(self, latent_history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return latent_history[:, -1:].cpu()


def test_rollout_latents_raises_when_predict_returns_a_different_device() -> None:
    """Review fix (`add-lens-goals`, 2026-09-27): `plans/cost.py::rollout_latents` must fail
    fast at its own `torch.stack` when `model.predict` returns a latent on a device other than
    `context`'s -- restoring `LatentMSECost`'s pre-`add-lens-goals` behavior (design.md decision
    2's own "pure code motion"), not silently coerce it back as a task 3.1 change to this shared
    helper did. Skipped when no non-CPU device is available to construct the mismatch with."""
    device = _non_cpu_device()
    model = _CpuOnlyPredictModel()
    context = torch.randn(1, 1, 4, device=device)  # n_ctx == 1: no action_history needed
    actions = torch.randn(1, 2, 3, device=device)  # horizon == 2: a second step forces the stack

    with pytest.raises(RuntimeError):
        rollout_latents(model, context, actions, history=2, action_history=None)
