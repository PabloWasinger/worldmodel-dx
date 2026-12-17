"""The push-world environment: a `gymnasium.Env` fixture with a known oracle.

Agent, one pushable object, goal, circular arena, first-order kinematics on a half-pixel
lattice (design decisions 2-3). Exposes the info keys swm's wrappers read (`pixels`, `state`,
`goal`, `goal_state`) and the extra methods the future `EnvAdapter` requires on `unwrapped`:
`get_state`, `set_state`, `render_from_state`, `transform_state`, `transform_action`,
`transform_obs`, `oracle_action`. It is the fixture adapter of `add-env-adapter`. Implements
task 3.2 of the change `add-synthetic-fixture`: `PushWorld(gymnasium.Env)`, matching the
contract pinned by `tests/synthetic/test_world.py`.

Observation is pixels only (the owner's decision recorded in design.md): `reset`/`step` return
the same array as `info["pixels"]`, bitwise. The world's internal state is always kept on the
half-pixel lattice (design decision 3): `reset` projects whatever state and goal state it is
given (or samples), and `step` projects the result of the continuous dynamics function
(`dynamics.step_state`) onto an arena-valid lattice before reporting it. `get_state`/`set_state`
themselves do not snap -- they round-trip the internal float64 state bitwise, exactly as the world
stores it.

`oracle_action` is task 3.4's contract (`tests/synthetic/test_oracle.py`), not populated here.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.dynamics import rotate_action, rotate_state, snap_to_arena, step_state
from worldmodel_dx.synthetic.render import render_state, rotate_pixels

_AGENT = slice(0, 2)
_OBJECT = slice(2, 4)


class PushWorld(gym.Env):
    """A 2D push task: move the agent to push the object onto the goal (design decision 2)."""

    metadata: dict = {"render_modes": []}

    def __init__(self, config: SyntheticConfig | None = None) -> None:
        super().__init__()
        self.config = config or SyntheticConfig()

        canvas = self.config.canvas_size
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(canvas, canvas, 3), dtype=np.uint8
        )
        self.action_space = gym.spaces.Box(
            low=-self.config.max_speed,
            high=self.config.max_speed,
            shape=(2,),
            dtype=np.float32,
        )

        self._state = np.zeros(4, dtype=np.float64)
        self._goal_state = np.zeros(4, dtype=np.float64)
        self._elapsed_steps = 0

    # -- gymnasium interface --------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        options = options or {}

        if "state" in options and "goal_state" in options:
            state = self._snap_reported_state(np.asarray(options["state"], dtype=np.float64))
            goal_state = self._snap_reported_goal_state(
                np.asarray(options["goal_state"], dtype=np.float64)
            )
        else:
            state, goal_state = self._sample_initial_configuration()

        self._state = state
        self._goal_state = goal_state
        self._elapsed_steps = 0

        pixels, info = self._observe()
        return pixels, info

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float64)
        next_state = step_state(self._state, action, self.config)
        self._state = self._snap_reported_state(next_state)
        self._elapsed_steps += 1

        object_position = self._state[_OBJECT]
        goal_object_position = self._goal_state[_OBJECT]
        distance = np.linalg.norm(object_position - goal_object_position)
        terminated = bool(distance < self.config.success_tolerance)
        truncated = bool(not terminated and self._elapsed_steps >= self.config.max_steps)

        pixels, info = self._observe()
        reward = float(terminated)
        return pixels, reward, terminated, truncated, info

    # -- extra surface for the future EnvAdapter (design.md, "Contracts implemented") -----

    def get_state(self) -> np.ndarray:
        """Return the internal state (float64), unsnapped by this call itself."""
        return self._state.copy()

    def set_state(self, state) -> None:
        """Set the internal state (float64), unsnapped by this call itself."""
        self._state = np.asarray(state, dtype=np.float64).copy()

    def render_from_state(self, state) -> np.ndarray:
        """Render any given state with the world's own current goal marker, purely."""
        goal_object_position = self._goal_state[_OBJECT]
        return render_state(state, goal_object_position, self.config)

    def transform_state(self, state, k: int) -> np.ndarray:
        """Rotate a state by `k` quarter turns; delegates to `dynamics.rotate_state`."""
        return rotate_state(state, k)

    def transform_action(self, action, k: int) -> np.ndarray:
        """Rotate an action by `k` quarter turns; delegates to `dynamics.rotate_action`."""
        return rotate_action(action, k)

    def transform_obs(self, obs, k: int) -> np.ndarray:
        """Rotate rendered pixels by `k` quarter turns; delegates to `render.rotate_pixels`."""
        return rotate_pixels(obs, k)

    # -- internals --------------------------------------------------------------------

    def _sample_initial_configuration(self) -> tuple[np.ndarray, np.ndarray]:
        """Sample a random state and goal state within the arena, snapped to the lattice.

        The goal state's agent component is set to the sampled agent position (design
        decision 4: "the agent at its reset position"), since no explicit goal state was
        given.
        """
        agent = self._sample_disc_position(self.config.agent_radius)
        obj = self._sample_disc_position(self.config.object_radius)
        goal_object = self._sample_disc_position(self.config.goal_radius)

        state = self._snap_reported_state(np.concatenate([agent, obj]))
        goal_state = self._snap_reported_goal_state(np.concatenate([agent, goal_object]))
        return state, goal_state

    def _snap_reported_state(self, state: np.ndarray) -> np.ndarray:
        """Project an agent/object state onto its radius-adjusted arena lattice."""
        return snap_to_arena(
            state,
            self.config,
            radii=(self.config.agent_radius, self.config.object_radius),
        )

    def _snap_reported_goal_state(self, goal_state: np.ndarray) -> np.ndarray:
        """Project an agent/goal state onto its applicable arena lattice bounds."""
        return snap_to_arena(
            goal_state,
            self.config,
            radii=(self.config.agent_radius, self.config.goal_radius),
        )

    def _sample_disc_position(self, radius: float) -> np.ndarray:
        """Sample a position uniformly within the arena, leaving room for a disc of `radius`."""
        allowed = self.config.arena_radius - radius
        while True:
            candidate = self.np_random.uniform(-allowed, allowed, size=2)
            if np.linalg.norm(candidate) <= allowed:
                return candidate

    def _observe(self) -> tuple[np.ndarray, dict]:
        goal_object_position = self._goal_state[_OBJECT]
        pixels = render_state(self._state, goal_object_position, self.config)
        goal_pixels = render_state(self._goal_state, goal_object_position, self.config)

        info = {
            "pixels": pixels,
            "state": self._state.astype(np.float32),
            "goal": goal_pixels,
            "goal_state": self._goal_state.astype(np.float32),
        }
        return pixels, info
