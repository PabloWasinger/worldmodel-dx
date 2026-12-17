"""The environment adapter protocol (design "Contracts", decision 1; proposal "What Changes").

`EnvAdapter` (runtime-checkable Protocol) is the core every registered world implements:
`env_id`, `state_layout` (named state dimensions), `state_kinds` (one kind per `state_layout`
dimension, `"linear"` or `"angle"`), `action_dim`, `state_columns` (the dataset columns whose
concatenation in order is the state), `reset(seed=None, options=None) -> (obs, info)`,
`step(action) -> (obs, reward, terminated, truncated, info)`, `get_state() -> state` and
`set_state(state) -> None`. Everything else is an optional capability, declared simply by
implementing it (duck-typed, never a flag that can drift from the code -- design decision 1,
mirroring `core/model/protocol.py`, ADR-0019/ADR-0022):

- `GoalCriterion`: `success`, `criterion_distance` (threshold units: below one if and only if
  `success` holds) and `task_displacement(start_states, goal_states) -> np.ndarray` (batched
  over leading axes), replacing `task_position_names` (design decision 3).
- `Simulates`: `simulate`, `block_actions`/`unblock_actions` for a frameskip, and the
  class-level `exact_continuation: bool` (design decision 1: true only when a simulated
  trajectory from the live world's public state equals that world's own continuation bitwise).
- `RendersState`: `render_from_state(state, goal_state) -> pixels (H, W, C)` uint8.
- `Symmetric`: the quarter-turn group actions `transform_state`, `transform_action`,
  `transform_obs`.
- `OraclePolicy`: `oracle_action(state, goal_state) -> action`, an analytic oracle for the
  adapter's own world.

`capabilities_of(adapter)` reports every one of these an adapter satisfies. Populated by the
change `add-env-adapter`; shrunk to the core plus these capability protocols, and
`task_position_names` removed, by `add-env-capabilities` task 2.1 (design decision 1).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class EnvAdapter(Protocol):
    """The core every registered world implements (design "Contracts", decision 1).

    Named state layout, state columns, gymnasium-style stepping and an exact public-state
    round trip -- implemented per concrete world by `adapters/pusht.py` and
    `adapters/synthetic.py`. Success and distance, simulation, rendering and quarter-turn
    symmetry are optional capabilities below, not part of this core. `runtime_checkable`, so
    `isinstance(adapter, EnvAdapter)` checks that every member below is present, without
    requiring inheritance.
    """

    env_id: str
    state_layout: tuple[str, ...]
    #: One kind per dimension of `state_layout`, in order: `"linear"` (a plain scalar
    #: difference) or `"angle"` (wraps at `2*pi`, compared on the circle). Graded outcomes are
    #: `criterion_distance` in threshold units plus a per-dimension final error keyed by
    #: `state_layout` names, never a pose- or angle-specific field named in an instrument.
    state_kinds: tuple[str, ...]
    action_dim: int
    #: The dataset columns whose concatenation in order is `get_state()` (design decision 4):
    #: PushT and the synthetic world declare `("state",)`, since swm's PushT env already emits
    #: a `state` column; a world whose env does not (the DMControl family) names its own
    #: columns here instead, and collection assembles `state` from them.
    state_columns: tuple[str, ...]

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Reset the environment; return `(obs, info)`, gymnasium-style."""
        ...

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Step the environment; return `(obs, reward, terminated, truncated, info)`."""
        ...

    def get_state(self) -> np.ndarray:
        """The current state, a vector of length `len(state_layout)`."""
        ...

    def set_state(self, state: np.ndarray) -> None:
        """Set the current public state: `get_state()` afterward returns it bitwise.

        A public vector is not automatically a complete physical checkpoint; an adapter must
        document any continuation fidelity beyond this round trip.
        """
        ...


@runtime_checkable
class GoalCriterion(Protocol):
    """Optional capability: success, a graded distance and how far a task requires moving."""

    def success(self, state: np.ndarray, goal_state: np.ndarray) -> bool:
        """The environment's own success criterion for `state` given `goal_state`."""
        ...

    def criterion_distance(self, state: np.ndarray, goal_state: np.ndarray) -> float:
        """Distance in success-threshold units: below one if and only if `success` holds."""
        ...

    def task_displacement(self, start_states: np.ndarray, goal_states: np.ndarray) -> np.ndarray:
        """How far the task requires the world to move, batched over leading axes.

        A non-negative scalar (or array of them, one per leading batch element) that is zero
        for identical `start_states`/`goal_states`. Goal screening (`plans/goals.py`) calls
        this instead of a hardcoded position-name pair (design decision 3).
        """
        ...


@runtime_checkable
class Simulates(Protocol):
    """Optional capability: canonical public-state rollout and action blocking."""

    #: True only when a simulated trajectory from the live world's public state equals that
    #: world's own continuation bitwise (spec "Declared continuation fidelity"). A class-level
    #: boolean, readable without constructing an adapter instance.
    exact_continuation: bool

    def simulate(self, state: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Roll `actions` from the documented canonical initialization of `state`.

        Leaves the environment's own current state untouched, and is deterministic: calling
        it twice with the same `state` and `actions` returns the same trajectory bitwise. Unless
        an adapter separately documents complete dynamic state, this is not a guaranteed exact
        continuation of an already-running physical world with the same public vector.
        """
        ...

    def block_actions(self, actions: np.ndarray, frameskip: int) -> np.ndarray:
        """Group `frameskip` raw actions into one planned action (design decision 5)."""
        ...

    def unblock_actions(self, blocked: np.ndarray, frameskip: int) -> np.ndarray:
        """Invert `block_actions`."""
        ...


@runtime_checkable
class RendersState(Protocol):
    """Optional capability: pure rendering from an arbitrary public state."""

    def render_from_state(self, state: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
        """Render `state` (with `goal_state` marked) as uint8 pixels `(H, W, C)`, purely.

        Leaves the environment's own current state, and its next step, unchanged.
        """
        ...


@runtime_checkable
class Symmetric(Protocol):
    """Optional capability: the world's quarter-turn symmetry group."""

    def transform_state(self, state: np.ndarray, k: int) -> np.ndarray:
        """Rotate a state by `k` quarter turns of the world's symmetry group."""
        ...

    def transform_action(self, action: np.ndarray, k: int) -> np.ndarray:
        """Rotate an action by `k` quarter turns, matching `transform_state`."""
        ...

    def transform_obs(self, obs: np.ndarray, k: int) -> np.ndarray:
        """Rotate rendered pixels by `k` quarter turns, matching `transform_state`."""
        ...


@runtime_checkable
class OraclePolicy(Protocol):
    """Optional capability: an adapter with an analytic oracle for its own world."""

    def oracle_action(self, state: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
        """The oracle's commanded action for `state` given `goal_state`."""
        ...


#: Optional capability protocols `capabilities_of` checks for, name -> protocol. A tuple of
#: `(name, protocol)` pairs, not a dict keyed by the protocol itself, since a `Protocol` class
#: is unhashable in a way that would matter here only if we needed to look it up by identity;
#: iterating pairs is simpler and just as clear here too (design decision 1).
_CAPABILITIES: tuple[tuple[str, type], ...] = (
    ("GoalCriterion", GoalCriterion),
    ("Simulates", Simulates),
    ("RendersState", RendersState),
    ("Symmetric", Symmetric),
    ("OraclePolicy", OraclePolicy),
)


def capabilities_of(adapter: object) -> frozenset[str]:
    """Names of the optional capability protocols `adapter` satisfies (design "Contracts").

    Duck-typed: an adapter declares `OraclePolicy` simply by implementing `oracle_action`,
    checked via `isinstance` against the `runtime_checkable` protocol above.
    """
    return frozenset(name for name, protocol in _CAPABILITIES if isinstance(adapter, protocol))


def block_actions(actions: np.ndarray, frameskip: int) -> np.ndarray:
    """Group `frameskip` raw actions into one planned action (design decision 5).

    A pure reshape from `(H, frameskip, action_dim)` to `(H, frameskip * action_dim)`: the
    origin's `mpc/policy.py` folds `data.frameskip` raw env actions into one model step this
    way (`PlanConfig.action_block`), so the solver plans in blocks and the policy unrolls each
    block back into raw actions (`unblock_actions`). Row-major reshape only -- no arithmetic
    on the values -- so the round trip is exact bitwise. Shared by every adapter so the same
    math backs `EnvAdapter.block_actions` everywhere.
    """
    actions = np.asarray(actions)
    if actions.ndim != 3:
        raise ValueError(f"actions must be (H, frameskip, action_dim), got shape {actions.shape}")
    horizon, actual_frameskip, action_dim = actions.shape
    if actual_frameskip != frameskip:
        raise ValueError(
            f"actions carries frameskip {actual_frameskip} along axis 1, expected {frameskip}"
        )
    return actions.reshape(horizon, frameskip * action_dim)


def unblock_actions(blocked: np.ndarray, frameskip: int, action_dim: int) -> np.ndarray:
    """Invert `block_actions`: `(H, frameskip * action_dim)` back to `(H, frameskip, action_dim)`.

    `action_dim` is not part of `EnvAdapter.unblock_actions`'s own signature (design
    "Contracts": `unblock_actions(blocked, frameskip)`) because an adapter method already
    knows its own `action_dim` and supplies it here; this free function takes it explicitly
    so it needs no adapter instance to be exact and testable on its own.
    """
    blocked = np.asarray(blocked)
    if blocked.ndim != 2:
        raise ValueError(f"blocked must be (H, frameskip * action_dim), got shape {blocked.shape}")
    horizon, blocked_dim = blocked.shape
    expected_dim = frameskip * action_dim
    if blocked_dim != expected_dim:
        raise ValueError(
            f"blocked carries width {blocked_dim}, expected frameskip * action_dim = "
            f"{frameskip} * {action_dim} = {expected_dim}"
        )
    return blocked.reshape(horizon, frameskip, action_dim)
