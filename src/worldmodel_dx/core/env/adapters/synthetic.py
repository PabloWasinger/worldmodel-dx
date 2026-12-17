"""`EnvAdapter` over the synthetic fixture (design "Contracts"/"Context", decision 3).

Implements `SyntheticWorldAdapter(world: PushWorld)` over
`worldmodel_dx.synthetic.world.PushWorld`, delegating to the fixture's own `get_state`,
`set_state`, `render_from_state`, `transform_state`, `transform_action`, `transform_obs` and
success on the object alone; declares `OraclePolicy` through the fixture's `oracle_action`,
the analytic oracle PushT does not have (decision 3). Populated by the change
`add-env-adapter`; `task_position_names`/`state_kinds` and the `env_kwargs`-only construction
path added by `port-planning-instruments` task 4.0 (design.md decision 7).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from worldmodel_dx.core.env.protocol import block_actions as _block_actions
from worldmodel_dx.core.env.protocol import unblock_actions as _unblock_actions
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.dynamics import snap_to_arena, step_state
from worldmodel_dx.synthetic.oracle import oracle_action as _oracle_action
from worldmodel_dx.synthetic.world import PushWorld

_OBJECT = slice(2, 4)


class SyntheticWorldAdapter:
    """`EnvAdapter` over the synthetic fixture's `PushWorld` (design decision 3).

    `PushWorld` already speaks most of the adapter's language directly (`get_state`,
    `set_state`, `transform_state`, `transform_action`, `transform_obs` are its own methods,
    ported unchanged in `world.py`); this adapter adds the pieces the fixture does not itself
    expose: `success`/`criterion_distance` (design decision 4), `simulate` from the fixture's
    pure dynamics (decision 3), a `render_from_state` that honors an explicit `goal_state`
    argument (`PushWorld.render_from_state` only takes `state`, always drawing its own current
    goal marker), the pure action-blocking reshape (decision 5), and `oracle_action`
    (`OraclePolicy`, decision 3), which this world -- unlike PushT -- has one for.
    """

    env_id = "synthetic/PushWorld-v1"
    state_layout = ("agent_x", "agent_y", "object_x", "object_y")
    action_dim = 2
    #: One kind per `state_layout` dimension (design.md decision 7): the fixture has no
    #: angular dimension.
    state_kinds = ("linear", "linear", "linear", "linear")
    #: The fixture already emits a `state` column (design decision 4 of
    #: `add-env-capabilities`).
    state_columns = ("state",)
    #: `simulate` uses the fixture's own pure dynamics, the exact function `PushWorld.step`
    #: itself calls, so a simulated trajectory from the live world's public state is a bitwise
    #: exact continuation (design "Declared continuation fidelity").
    exact_continuation = True

    def __init__(
        self, world: PushWorld | None = None, *, env_kwargs: dict[str, Any] | None = None
    ) -> None:
        """`world` is how every existing caller builds this adapter directly. `env_kwargs`
        (keyword-only, `SyntheticConfig`'s own field names) is the path
        `plans/worlds.py::build_adapter` uses instead, when `world` is omitted: it builds
        `PushWorld(SyntheticConfig(**env_kwargs))` itself. `build_adapter` matches its common
        arguments (`env_id`, `render_size`, `frameskip`, `env_kwargs`) against whichever names
        an adapter's own constructor declares -- the same by-name matching
        `core/runner/resolve.py::_producer_kwargs` already uses for a producer's signature
        (`docs/extending.md` "Common arguments") -- so this adapter accepting only
        `env_kwargs` here, unlike `PushTAdapter`'s `render_size`/`frameskip`, needs no special
        case in `build_adapter` itself: `render_size`/`frameskip` govern a rendered image
        resolution and a physics-step grouping neither of which the fixture's own
        `SyntheticConfig` is parameterized by the same way.
        """
        if world is None:
            world = PushWorld(SyntheticConfig(**(env_kwargs or {})))
        self.world = world

    # -- gymnasium-style stepping: PushWorld already implements the adapter's own shapes ----

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        return self.world.reset(seed=seed, options=options)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        return self.world.step(action)

    # -- state -----------------------------------------------------------------------------

    def get_state(self) -> np.ndarray:
        return self.world.get_state()

    def set_state(self, state: np.ndarray) -> None:
        self.world.set_state(state)

    # -- success and criterion distance (design decision 4) --------------------------------

    def criterion_distance(self, state: np.ndarray, goal_state: np.ndarray) -> float:
        """Object distance over `success_tolerance` (design decision 4).

        `success` is defined from this value (below), rather than the other way around, so
        the two can never disagree at the boundary: the spec's "below one if and only if
        success holds" then holds by construction, not merely by matching thresholds.
        """
        state = np.asarray(state, dtype=np.float64)
        goal_state = np.asarray(goal_state, dtype=np.float64)
        distance = float(np.linalg.norm(state[_OBJECT] - goal_state[_OBJECT]))
        return distance / self.world.config.success_tolerance

    def success(self, state: np.ndarray, goal_state: np.ndarray) -> bool:
        return self.criterion_distance(state, goal_state) < 1.0

    def task_displacement(self, start_states: np.ndarray, goal_states: np.ndarray) -> np.ndarray:
        """Euclidean distance between the two states' `object_x`, `object_y` pairs, batched
        over leading axes (design decision 3 of `add-env-capabilities`)."""
        start_states = np.asarray(start_states, dtype=np.float64)
        goal_states = np.asarray(goal_states, dtype=np.float64)
        return np.linalg.norm(goal_states[..., _OBJECT] - start_states[..., _OBJECT], axis=-1)

    # -- simulation from a snapshot (design decision 3) -------------------------------------

    def simulate(self, state: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Roll `actions` forward from `state` using the fixture's own pure dynamics.

        Never touches `self.world`'s live state: `dynamics.step_state` and the shared bounded
        lattice projection are pure functions of their arguments (the same sequence
        `PushWorld.step` itself calls), so this is automatically both side-effect-free on the
        environment and bitwise reproducible.
        """
        state = np.asarray(state, dtype=np.float64)
        actions = np.asarray(actions, dtype=np.float64)
        config = self.world.config
        trajectory = np.empty((len(actions), state.shape[0]), dtype=np.float64)
        current = state
        for index, action in enumerate(actions):
            current = snap_to_arena(
                step_state(current, action, config),
                config,
                radii=(config.agent_radius, config.object_radius),
            )
            trajectory[index] = current
        return trajectory

    # -- rendering from state (design decision 7's pattern, generalized to the goal) --------

    def render_from_state(self, state: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
        """Render `state` with `goal_state`'s object position marked as the goal, purely.

        `PushWorld.render_from_state(state)` always marks its own current goal (it takes no
        goal argument); to honor an explicit `goal_state` here, this temporarily swaps the
        world's internal goal state, renders, and restores it -- the same "set, render,
        restore" shape design decision 7 uses for PushT's snapshot, applied to the one piece
        of hidden state the fixture's own rendering depends on. The world's `_state` is never
        touched, so this cannot affect a subsequent `step`.
        """
        world = self.world
        previous_goal_state = world._goal_state.copy()
        world._goal_state = np.asarray(goal_state, dtype=np.float64)
        try:
            return world.render_from_state(state)
        finally:
            world._goal_state = previous_goal_state

    # -- action blocking (design decision 5) ------------------------------------------------

    def block_actions(self, actions: np.ndarray, frameskip: int) -> np.ndarray:
        return _block_actions(actions, frameskip)

    def unblock_actions(self, blocked: np.ndarray, frameskip: int) -> np.ndarray:
        return _unblock_actions(blocked, frameskip, self.action_dim)

    # -- quarter-turn group actions: the fixture's own exact symmetry --------------------

    def transform_state(self, state: np.ndarray, k: int) -> np.ndarray:
        return self.world.transform_state(state, k)

    def transform_action(self, action: np.ndarray, k: int) -> np.ndarray:
        return self.world.transform_action(action, k)

    def transform_obs(self, obs: np.ndarray, k: int) -> np.ndarray:
        return self.world.transform_obs(obs, k)

    # -- oracle policy (design decision 3): the fixture has one, PushT does not ------------

    def oracle_action(self, state: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
        return _oracle_action(state, goal_state, self.world.config)
