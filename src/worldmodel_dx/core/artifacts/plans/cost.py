"""Planning cost models: `LatentMSECost(model, *, history, action_scaler)` and
`SimulatorCost(adapter, *, action_scaler, action_block)` (design "Contracts": cost.py;
decision 1).

`LatentMSECost` implements swm's `Costable` (`get_cost(info_dict, action_candidates) -> (B,
S)`) from this repository's own `Encodes`/`Predicts` protocols, porting the origin's
`JepaCostModel` (`jepa_interp.mpc.cost`, `WMDX_LEGACY_REPO` at `2e5abcb`): cached start and
goal latents, a batched free-running rollout through `predict`, latent distance at the
horizon -- not the vendored `JEPA.get_cost`, which is correct at batch one only and is not
where the origin's published planning numbers came from (decision 1, "Alternative rejected:
planning through `get_cost`, which would make the reference unreachable"). `history` mirrors
the origin's `history_size`, supplied by `episodes.py::ModelContext` (risk: "the origin's
`EnvPool` emitted one frame per step (`history_len: 1`)").

`SimulatorCost` is the oracle: it rolls candidates forward in the real simulator via
`adapter.simulate` from an exact snapshot and scores them with `adapter.criterion_distance`,
porting the origin's `SimCostModel` (spec "Bounded CEM over the latent cost", "Closed loop
with audited candidates").

Implemented by task 3.2, against `tests/core/plans/test_cost.py` (task 3.1): `LatentMSECost`
equals a hand-computed latent distance through `encode`/`predict` on the fixture, with cache
reuse across calls; `SimulatorCost` equals `criterion_distance` of `simulate`'s endpoints.

Both `action_scaler` arguments follow this repository's own `(mean, std)` convention
(`core/data/windows.py::action_stats`, `core/model/families/lewm/adapter.py::
LewmModel._scale_actions`): `None` means the action candidates a cost model sees already carry
raw physical units; a `(mean, std)` tuple means they arrive in `solver.py::BoundedCEMSolver`'s
own normalized coordinates and must be un-normalized (`raw = normalized * std + mean`, the
origin's `SimCostModel.action_scaler.inverse_transform`) before either the model's `predict`
or the environment's `simulate` -- both of which, by this repository's own convention, take
actions in raw units (`LewmModel.predict` re-scales internally via `_scale_actions`;
`EnvAdapter.simulate` steps the physical simulator directly).

`ACTION_HISTORY_KEY` (round 2, blocking finding on task 4.2's first round) is a public
`info_dict` contract field, not a private cache slot: `episodes.py::ModelContext.info()`
returns `(frames, historical_action_blocks)`, and whenever `history > 1` -- `SyntheticConfig`'s
own default, and what a trained `lewm` checkpoint's `model_cfg['predictor']['num_frames']`
reads, i.e. the deployed case, not an edge case -- `policy.py::Planner.plan` must carry those
historical blocks into `info_dict[ACTION_HISTORY_KEY]` for `LatentMSECost.get_cost` to find,
or `rollout_latents` raises `ValueError` on the very first replan. `policy.py` imports this
name rather than duplicating the string, so the two modules cannot drift apart on it; see
design.md's "Contracts" section for the one-line note recording this coupling explicitly.

`encode_and_rollout` and `rollout_latents` (`add-lens-goals` design.md decision 2, 2026-09-27)
are `LatentMSECost.get_cost`'s own encode-and-rollout body, lifted to module level with no
behavior change: `LatentMSECost` still owns only the final squared-distance reduction. A later
horizon producer (`core/artifacts/activations.py`, `jacobian_lens.py`) calls `encode_and_rollout`
directly, so its stored cost is the planner's cost for the same demonstrated actions, not a
second implementation of it (`tests/core/test_lens_goals.py`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from worldmodel_dx.core.env.protocol import EnvAdapter
    from worldmodel_dx.core.model.protocol import Encodes, Predicts

#: This repository's `(mean, std)` action-scaler convention (module docstring). `None` means
#: "no scaling".
ActionScaler = tuple[Any, Any] | None

# Cache slots written into the solver's own info dict. `BoundedCEMSolver.solve` builds that
# dict once per batch and reuses the same object across its `n_steps` iterations, which is
# what makes an in-dict cache correct: a new replan builds a new dict, so the cache
# invalidates itself (the origin's `jepa_interp.mpc.cost` pattern, `_EMB_CACHE`/`_GOAL_CACHE`).
# Private names so they cannot collide with any key a producer or another cost model writes.
_START_LATENT_CACHE = "_plans_latent_mse_emb0"
_GOAL_LATENT_CACHE = "_plans_latent_mse_goal_emb"

#: Public `info_dict` contract field (module docstring, round 2): the historical action blocks
#: preceding the model's own start context, shaped `(B, T-1, A)` or `(B, S, T-1, A)`. A caller
#: whose context carries `history > 1` (`episodes.py::ModelContext.info()`'s second element)
#: must set this key before calling `solve`/`get_cost`; `policy.py::Planner.plan` imports this
#: name rather than a private one so the two modules share one contract, not a coincidence.
ACTION_HISTORY_KEY = "action_history"


def _as_tensor_pair(scaler: ActionScaler, *, dtype: torch.dtype, device: torch.device):
    mean, std = scaler
    mean = torch.as_tensor(mean, dtype=dtype, device=device)
    std = torch.as_tensor(std, dtype=dtype, device=device)
    return mean, std


def _unscale_action_candidates(actions: torch.Tensor, action_scaler: ActionScaler) -> torch.Tensor:
    """Module-level so `encode_and_rollout` needs no `LatentMSECost` instance (design.md
    decision 2, "add-lens-goals": "lifted into a module-level function"): invert
    `solver.py::BoundedCEMSolver`'s normalization -- `None` means `actions` already carry raw
    units (module docstring)."""
    if action_scaler is None:
        return actions
    mean, std = _as_tensor_pair(action_scaler, dtype=actions.dtype, device=actions.device)
    return actions * std + mean


def rollout_latents(
    model: Encodes | Predicts,
    context: torch.Tensor,
    actions: torch.Tensor,
    *,
    history: int,
    action_history: torch.Tensor | None,
) -> torch.Tensor:
    """Free-run `model.predict` one step per row of `actions`, `(N, H, A)`, from an `(N, T, D)`
    starting context -- module-level (design.md decision 2, "add-lens-goals"), mirroring the
    origin's `JepaCostModel.rollout_latents` step for step, over `Predicts.predict` instead of a
    vendored model's own predictor.

    Returns `(N, T + H, D)`: the context followed by one latent per predictor call.

    Deliberately does *not* move a new latent back onto `context`'s own device (review fix,
    `add-lens-goals`, 2026-09-27, reverting a task 3.1 change to this shared helper): a model
    whose `predict` returns a latent on a device other than the one its caller placed `context`
    on is a caller bug, and this helper's own `torch.stack` below is exactly where
    `LatentMSECost.get_cost` has always failed fast on it (design.md decision 2's own "pure
    code motion" -- silently coercing the device here would be a new, second behavior change
    beyond the lift). A task-window producer instead moves everything it hands this function --
    the start context, the action history and the demonstrated actions -- onto `model`'s own
    device before calling it (`core/model/protocol.py::model_device`), so every one of
    `model.predict`'s own returned latents already lands on `context`'s device, exactly as
    every other model family this repository resolves already does with no help from this
    function."""
    n_ctx = context.shape[1]
    horizon = actions.shape[1]
    if n_ctx > 1:
        if action_history is None:
            raise ValueError("action_history is required for a multi-frame context")
        expected = (context.shape[0], n_ctx - 1, actions.shape[-1])
        if tuple(action_history.shape) != expected:
            raise ValueError(
                f"Expected action_history shaped {expected}, got {tuple(action_history.shape)}"
            )
    else:
        action_history = actions[:, :0]

    latents = list(context.unbind(dim=1))
    action_buffer = torch.cat([action_history, actions], dim=1)
    for step in range(horizon):
        end = n_ctx + step
        lo = max(0, end - history)
        latent_ctx = torch.stack(latents[lo:end], dim=1)
        action_ctx = action_buffer[:, lo:end]
        latents.append(model.predict(latent_ctx, action_ctx)[:, -1])
    return torch.stack(latents, dim=1)


def encode_and_rollout(
    model: Encodes | Predicts,
    info_dict: dict[str, Any],
    action_candidates: torch.Tensor,
    *,
    history: int,
    action_scaler: ActionScaler,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The encode-and-rollout body `LatentMSECost.get_cost` used before `add-lens-goals`
    design.md decision 2's lift: encode the start and goal frames from `info_dict` (cached
    under `_START_LATENT_CACHE`/`_GOAL_LATENT_CACHE`, so a solver's own repeated `get_cost`
    calls within one `info_dict` reuse both), then free-run `model.predict` over every row of
    `action_candidates` from that shared start. `LatentMSECost.get_cost` calls this and only
    adds the final squared-distance reduction, so this lift is pure code motion -- the plans
    tests and a pinned plans artifact id/`get_cost` value stay green
    (`tests/core/test_lens_goals.py`). A later horizon producer (`add-lens-goals` design.md
    decisions 2/3) calls this directly for the same numbers, so its stored cost matches the
    planner's exactly.

    `validate_predict_inputs` is deliberately not called here (design.md decision 2's own
    "only if it does not change `LatentMSECost`'s own behavior"): its own shape contract
    (`actions.shape[1] == latent_history.shape[1]`) does not hold for a rollout's *demonstrated*
    action sequence, whose length is the horizon, not the starting context's length, so calling
    it here would newly reject inputs `LatentMSECost.get_cost` accepted before this lift. A
    horizon producer that wants that check runs it itself, on the sequence it actually validates.

    Returns:
        `(final, goal_emb)`: `final` is `(B*S, D)`, the latent after rolling each of
        `action_candidates`' `H` action steps forward from the shared start context;
        `goal_emb` is `(B, D)`, the goal latent.
    """
    if "goal" not in info_dict:
        raise KeyError("info_dict has no 'goal'; the world must be goal-conditioned")
    batch, samples = action_candidates.shape[0], action_candidates.shape[1]

    emb0 = info_dict.get(_START_LATENT_CACHE)
    if emb0 is None:
        # Every sample carries the same starting frame(s), so encode one copy per env.
        emb0 = model.encode(info_dict["pixels"][:, 0])
        info_dict[_START_LATENT_CACHE] = emb0

    goal_emb = info_dict.get(_GOAL_LATENT_CACHE)
    if goal_emb is None:
        goal_emb = model.encode(info_dict["goal"][:, 0])[:, -1]
        info_dict[_GOAL_LATENT_CACHE] = goal_emb

    context = emb0.unsqueeze(1).expand(batch, samples, *emb0.shape[1:])
    context = context.reshape(batch * samples, *emb0.shape[1:])
    actions = _unscale_action_candidates(action_candidates, action_scaler)
    actions = actions.reshape(batch * samples, actions.shape[2], actions.shape[3])

    action_history = info_dict.get(ACTION_HISTORY_KEY)
    if action_history is not None:
        if action_history.ndim == 4:  # (B, S, T-1, A)
            action_history = action_history[:, 0]
        action_history = action_history.unsqueeze(1).expand(
            batch, samples, *action_history.shape[1:]
        )
        action_history = action_history.reshape(batch * samples, *action_history.shape[2:])

    final = rollout_latents(
        model, context, actions, history=history, action_history=action_history
    )[:, -1]
    return final, goal_emb


class LatentMSECost:
    """Rank action candidates by predicted-latent distance to the goal latent (module
    docstring; the origin's `JepaCostModel`, over this repository's `Encodes`/`Predicts`
    protocols instead of a vendored model directly).

    Args:
        model: an `Encodes` and `Predicts` adapter (frozen, eval-mode).
        history: the predictor's own context length -- how many trailing latents/actions
            `model.predict` is called with at each rollout step (the origin's
            `history_size`).
        action_scaler: this repository's `(mean, std)` convention, or `None` (module
            docstring): un-normalizes `action_candidates` before every `predict` call.
    """

    def __init__(
        self, model: Encodes | Predicts, *, history: int, action_scaler: ActionScaler
    ) -> None:
        self.model = model
        self.history = int(history)
        self.action_scaler = action_scaler

    def get_cost(self, info_dict: dict[str, Any], action_candidates: torch.Tensor) -> torch.Tensor:
        """`(B, S)` squared latent distance to the goal (module docstring: the origin's sum,
        not a mean, despite the class's name -- `contracts.py::SELECTOR_NAMES`'s
        `"latent_mse"`). Delegates the encode-and-rollout body to the module-level
        `encode_and_rollout` (`add-lens-goals` design.md decision 2), added only the final
        squared-distance reduction that is this cost's own."""
        batch, samples = action_candidates.shape[0], action_candidates.shape[1]
        final, goal_emb = encode_and_rollout(
            self.model,
            info_dict,
            action_candidates,
            history=self.history,
            action_scaler=self.action_scaler,
        )
        final = final.reshape(batch, samples, -1)
        return (final - goal_emb.unsqueeze(1)).square().sum(dim=-1)


class SimulatorCost:
    """The oracle: score action candidates by rolling them forward in the real simulator
    (module docstring; the origin's `SimCostModel`, over `EnvAdapter` instead of a vendored
    scratch env).

    `adapter.simulate` is already a pure function of `(state, actions)` (`EnvAdapter.simulate`:
    "Leaves the environment's own current state untouched, and is deterministic"), so unlike
    the origin's `SimCostModel` this needs no snapshot/restore bookkeeping around a shared
    scratch environment -- every candidate simply gets its own `simulate` call from the
    episode's own starting state.

    Args:
        adapter: the `EnvAdapter` to roll candidates in.
        action_scaler: this repository's `(mean, std)` convention, or `None` (module
            docstring): un-normalizes candidates before `simulate`.
        action_block: candidates arrive already blocked by this many raw env steps
            (`EnvAdapter.block_actions`); `unblock_actions` inverts it before `simulate`,
            which only ever takes raw per-step actions.
    """

    def __init__(
        self, adapter: EnvAdapter, *, action_scaler: ActionScaler, action_block: int
    ) -> None:
        self.adapter = adapter
        self.action_scaler = action_scaler
        self.action_block = int(action_block)

    def _unscale_actions(self, actions: np.ndarray) -> np.ndarray:
        """Invert `solver.py::BoundedCEMSolver`'s normalization, in `numpy`/float64 (module
        docstring): `None` means `actions` already carry raw units."""
        if self.action_scaler is None:
            return actions
        mean, std = self.action_scaler
        mean = mean.detach().cpu().numpy() if torch.is_tensor(mean) else np.asarray(mean)
        std = std.detach().cpu().numpy() if torch.is_tensor(std) else np.asarray(std)
        return actions * std.astype(np.float64) + mean.astype(np.float64)

    def _raw_actions(self, candidate: torch.Tensor) -> np.ndarray:
        """One candidate's planned, blocked actions -> `(H * action_block, action_dim)` raw
        per-step actions in physical units (`EnvAdapter.unblock_actions` then un-scaling,
        module docstring)."""
        blocked = candidate.detach().cpu().numpy().astype(np.float64)  # (H, action_dim * block)
        unblocked = self.adapter.unblock_actions(blocked, self.action_block)  # (H, block, A)
        per_step = unblocked.reshape(-1, unblocked.shape[-1])  # (H * block, A)
        return self._unscale_actions(per_step)

    @staticmethod
    def _leading_state(value: torch.Tensor | np.ndarray) -> np.ndarray:
        """`(B, S, state_dim)` -> `(B, state_dim)`: every sample column carries the same
        starting/goal state (`BoundedCEMSolver.solve`'s own `.expand` over the sample axis), so
        take sample 0 -- this repository's `state`/`goal_state` info-dict entries carry no time
        axis (unlike `pixels`/`goal`), simpler than the origin `SimCostModel._leading_state`'s
        extra `(B, S, T, 7)` reduction."""
        array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
        if array.ndim == 3:
            array = array[:, 0]
        return np.asarray(array, dtype=np.float64)

    def get_cost(self, info_dict: dict[str, Any], action_candidates: torch.Tensor) -> torch.Tensor:
        """`(B, S)` criterion distance of each candidate's simulated final state to the goal."""
        if "state" not in info_dict:
            raise KeyError("info_dict has no 'state'; SimulatorCost needs it to roll from")
        if "goal_state" not in info_dict:
            raise KeyError("info_dict has no 'goal_state'; the world must be goal-conditioned")

        batch, samples = action_candidates.shape[0], action_candidates.shape[1]
        starts = self._leading_state(info_dict["state"])
        goals = self._leading_state(info_dict["goal_state"])

        costs = np.empty((batch, samples), dtype=np.float32)
        for b in range(batch):
            start = starts[b]
            goal = goals[b]
            for s in range(samples):
                raw_actions = self._raw_actions(action_candidates[b, s])
                trajectory = self.adapter.simulate(start, raw_actions)
                costs[b, s] = self.adapter.criterion_distance(trajectory[-1], goal)
        return torch.from_numpy(costs)
