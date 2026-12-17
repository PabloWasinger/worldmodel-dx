"""`EnvAdapter` over stable-worldmodel's PushT (design "Contracts", decisions 2, 4, 5, 6, 7).

Implements `PushTAdapter(env_id="swm/PushT-v1", render_size=..., frameskip=...)` with
ported body-field `snapshot(env)`/`restore(env, snap)` for rendering (position, angle, linear
and angular velocity, no physics step -- decision 2, `simstate.py`); this is not a full Pymunk
or wrapper checkpoint. `simulate` uses a fresh zero-damping sibling as a canonical public-state
rollout instead; it is not an exact continuation checkpoint,
`success`/`criterion_distance` at `POS_THRESHOLD = 20.0`/`ANGLE_THRESHOLD = pi / 9` ported
from `simstate.py` unchanged (decision 4), action blocking by frameskip ported from
`policy.py` (decision 5), quarter-turn group actions about the canvas center (decision 6),
and `render_from_state` from a restored snapshot (decision 7). No `OraclePolicy`: PushT has
no analytic oracle, so `simulate` is its planning primitive instead (decision 3). Populated
by the change `add-env-adapter`; `task_position_names = ("block_x", "block_y")` and
`state_kinds` (only `block_angle` is `"angle"`, the rest `"linear"`) added by
`port-planning-instruments` task 4.0 (design.md decision 7).

Registration id (design "Risks / Trade-offs": "the implementer reads it from swm's registry
in task 2.2 and records it in progress.md"): `swm/PushT-v1`, confirmed against
`stable_worldmodel.envs`'s own `gymnasium.envs.registration.register` call
(`entry_point='stable_worldmodel.envs.pusht.env:PushT'`) -- matching this module's own
default and the design's assumption; see `progress.md`.
"""

from __future__ import annotations

import copy
from typing import Any

import gymnasium as gym
import numpy as np
import stable_worldmodel  # noqa: F401  (registers swm's gymnasium envs, incl. "swm/PushT-v1")

from worldmodel_dx.core.env.protocol import block_actions as _block_actions
from worldmodel_dx.core.env.protocol import unblock_actions as _unblock_actions

# PushT's own 7-dim state layout (`stable_worldmodel.envs.pusht.env.PushT._get_obs`):
#   [agent_x, agent_y, block_x, block_y, block_angle, agent_vx, agent_vy]
_AGENT_XY = slice(0, 2)
_BLOCK_XY = slice(2, 4)
_AGENT_VXY = slice(5, 7)
_ANGLE = 4
_POSE_DIMS = slice(0, 4)

# Success thresholds, ported unchanged from the origin's `mpc/simstate.py` (design decision
# 4), which copied them from PushT's own `eval_state`. Named here because both `is_success`
# and `threshold_units` need them and a silent drift between the two would be invisible.
POS_THRESHOLD = 20.0
ANGLE_THRESHOLD = float(np.pi / 9.0)

_BODIES = ("agent", "block")

# PushT's fixed physics canvas (`stable_worldmodel.envs.pusht.env.PushT.window_size`): state
# coordinates live in [0, window_size] regardless of `render_size`, so the quarter-turn group
# (design decision 6) rotates about this canvas's own center, not the rendered image's.
_WINDOW_SIZE = 512.0
_CANVAS_CENTER = np.array([_WINDOW_SIZE / 2.0, _WINDOW_SIZE / 2.0], dtype=np.float64)

# Exact integer swap-and-negate matrices for a k-quarter-turn CCW rotation, k = 0..3 -- the
# same construction as the synthetic fixture's `dynamics._QUARTER_TURN_MATRICES` (no
# sine/cosine), so a position rotation is exact to floating-point rounding rather than merely
# within tolerance. `_rotate_about_canvas_center` is the fixture's `rotate_state` with an
# added translate-to-origin-and-back, since PushT's canvas is not centered at zero.
_QUARTER_TURN_MATRICES = (
    np.array([[1.0, 0.0], [0.0, 1.0]]),
    np.array([[0.0, -1.0], [1.0, 0.0]]),
    np.array([[-1.0, 0.0], [0.0, -1.0]]),
    np.array([[0.0, 1.0], [-1.0, 0.0]]),
)


def unwrap(env: Any) -> Any:
    """The raw `PushT` env behind any stack of gym wrappers (ported from `simstate.unwrap`)."""
    return getattr(env, "unwrapped", env)


def snapshot(env: Any) -> dict[str, dict[str, Any]]:
    """Body fields needed to restore a pose for rendering.

    This is not a complete Pymunk-space checkpoint: contact caches and wrapper state are not
    represented here. It is therefore only used by rendering, which does not advance physics;
    simulation creates an isolated environment instead of restoring these fields in the live one.
    """
    base = unwrap(env)
    snap: dict[str, dict[str, Any]] = {}
    for name in _BODIES:
        body = getattr(base, name)
        snap[name] = {
            "position": tuple(body.position),
            "angle": float(body.angle),
            "velocity": tuple(body.velocity),
            "angular_velocity": float(body.angular_velocity),
        }
    return snap


def restore(env: Any, snap: dict[str, dict[str, Any]]) -> None:
    """Restore the body fields captured by `snapshot` without advancing physics.

    Deliberately does not step the space: an implicit physics tick here is exactly the bug
    that makes `PushT._set_state` unusable as a checkpoint. Sets `angle` before `position`,
    unlike the origin's `simstate.restore` (whose own PushT gave every body a
    `center_of_gravity` of zero, making the two assignments commute): swm's block is a
    compound body with a non-zero `center_of_gravity` (`(0, 45)`, off the shape origin), and
    Chipmunk's `cpBodySetPosition` bakes in the body's *current* angle to place that
    off-center mass, so setting position while the angle is still stale and only then
    correcting the angle silently moves the position again. Angle-then-position keeps the
    math identical (still a direct assignment of each field, no stepping, no interpolation)
    while keeping the body assignment correct for a body whose center of gravity is not at its
    local origin. This does not claim to restore hidden Pymunk-space or wrapper state.

    After the assignment, every shape's cached geometry is refreshed (`shape.cache_bb()`,
    change `fix-pusht-render-from-state`): Chipmunk computes a shape's world-space vertices
    only during a physics step or this call, and pygame draws from that cache, so without it
    a render after `restore` shows the previous pose. `cache_bb` recomputes geometry from the
    body transform; it does not step, integrate or touch velocities."""
    base = unwrap(env)
    for name in _BODIES:
        body = getattr(base, name)
        saved = snap[name]
        body.angle = saved["angle"]
        body.position = saved["position"]
        body.velocity = saved["velocity"]
        body.angular_velocity = saved["angular_velocity"]
    for shape in base.space.shapes:
        shape.cache_bb()


def _angle_error(a: float, b: float) -> float:
    """Wrapped absolute angular difference (ported unchanged from `simstate.angle_error`)."""
    diff = abs(float(a) - float(b))
    return float(min(diff, 2.0 * np.pi - diff))


def _pose_error(state: np.ndarray, goal: np.ndarray) -> float:
    """L2 over agent XY + block XY (ported unchanged from `simstate.pose_error`)."""
    return float(np.linalg.norm(np.asarray(state)[_POSE_DIMS] - np.asarray(goal)[_POSE_DIMS]))


def is_success(state: np.ndarray, goal: np.ndarray) -> bool:
    """The env's own success criterion (ported unchanged from `simstate.is_success`):
    positional L2 over the four pose dims under `POS_THRESHOLD` *and* wrapped angular error
    under `ANGLE_THRESHOLD`."""
    return (
        _pose_error(state, goal) < POS_THRESHOLD
        and _angle_error(np.asarray(state)[_ANGLE], np.asarray(goal)[_ANGLE]) < ANGLE_THRESHOLD
    )


def threshold_units(state: np.ndarray, goal: np.ndarray) -> float:
    """Criterion-aligned distance in success-threshold units (ported unchanged from
    `simstate.threshold_units`): the maximum of the two normalized components, so this value
    is below one if and only if `is_success` is true. A sum would not have that property."""
    pose_component = _pose_error(state, goal) / POS_THRESHOLD
    angle_component = (
        _angle_error(np.asarray(state)[_ANGLE], np.asarray(goal)[_ANGLE]) / ANGLE_THRESHOLD
    )
    return float(max(pose_component, angle_component))


def _state_snapshot(state: np.ndarray) -> dict[str, dict[str, Any]]:
    """Build a `snapshot`-shaped dict from the adapter's public 7-dim state.

    The public state does not carry the block's velocity/angular velocity or the agent's
    angle/angular velocity (`state_layout` names only 7 dimensions); these unobserved fields are
    initialized to zero for a supported zero-damping canonical rollout. This is not a general
    physical checkpoint or a promised continuation of a contact-warmed live world: zero damping
    is necessary for this convention but does not make the seven fields dynamically complete.
    `simulate` rejects non-zero damping before calling this helper because block velocity then
    affects future dynamics but has no public representation. The agent's angle/angular velocity
    are not observed by PushT's task state and are initialized to zero too.
    """
    state = np.asarray(state, dtype=np.float64).reshape(-1)
    return {
        "agent": {
            "position": (float(state[0]), float(state[1])),
            "angle": 0.0,
            "velocity": (float(state[5]), float(state[6])),
            "angular_velocity": 0.0,
        },
        "block": {
            "position": (float(state[2]), float(state[3])),
            "angle": float(state[4]),
            "velocity": (0.0, 0.0),
            "angular_velocity": 0.0,
        },
    }


def _rotate_about_canvas_center(xy: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Rotate a position by `matrix` about the canvas center (design decision 6)."""
    return matrix @ (xy - _CANVAS_CENTER) + _CANVAS_CENTER


class PushTAdapter:
    """`EnvAdapter` over stable-worldmodel's PushT (design decisions 2, 4, 5, 6, 7).

    Constructs its own `gymnasium` instance of `env_id` via `gym.make`, at `render_size`
    pixels; `frameskip` is recorded (design decision 5: "so plans and datasets agree") but
    does not itself change how many physics steps one `step` call runs -- `block_actions` and
    `unblock_actions` take `frameskip` explicitly, so a caller is free to reshape at any
    frameskip regardless of what this instance was constructed with.

    `env_kwargs` is forwarded to `gym.make` unchanged, in addition to `resolution` (change
    `add-artifacts-plans`, task 1.2: "the adapter accepts those keyword arguments" of spec
    "World from the manifest"). `worlds.py::build_adapter` (task 2.2) is what derives this
    mapping from a dataset manifest's `collection_config` -- this constructor only forwards
    it, so PushT's own constructor kwargs (`block_cog`, `damping`, `init_value`, ...) reach
    the underlying environment however they are supplied.
    """

    #: Class-level default, matching `__init__`'s own `env_id` default: lets `ADAPTERS`
    #: (`core/env/adapters/__init__.py`, design.md decision 7 of
    #: `port-planning-instruments`) key off `PushTAdapter.env_id` without an instance,
    #: mirroring `SyntheticWorldAdapter.env_id`.
    env_id = "swm/PushT-v1"
    state_layout = (
        "agent_x",
        "agent_y",
        "block_x",
        "block_y",
        "block_angle",
        "agent_vx",
        "agent_vy",
    )
    action_dim = 2
    #: One kind per `state_layout` dimension (design.md decision 7): only `block_angle`
    #: wraps.
    state_kinds = ("linear", "linear", "linear", "linear", "angle", "linear", "linear")
    #: swm's PushT env already emits a `state` column (design decision 4 of
    #: `add-env-capabilities`).
    state_columns = ("state",)
    #: A simulated trajectory is not a guaranteed exact continuation of the live world's own
    #: contact-warmed dynamics (see `simulate`'s docstring and
    #: `test_pusht_canonical_simulation_is_not_a_live_contact_continuation`); PushT therefore
    #: fails closed (design "Declared continuation fidelity").
    exact_continuation = False

    #: The `(x, y)` state indices `task_displacement` measures Euclidean distance over
    #: (design decision 3 of `add-env-capabilities`), written exactly as `goals.py` computed
    #: it before this change.
    _TASK_POSITION_INDICES = (2, 3)

    def __init__(
        self,
        *,
        env_id: str = "swm/PushT-v1",
        render_size: int = 224,
        frameskip: int = 1,
        env_kwargs: dict | None = None,
    ) -> None:
        self.env_id = env_id
        self.render_size = int(render_size)
        self.frameskip = int(frameskip)
        self.env_kwargs = dict(env_kwargs) if env_kwargs is not None else {}
        self._env = gym.make(env_id, resolution=self.render_size, **self.env_kwargs)
        self._base = unwrap(self._env)

    # -- gymnasium-style stepping -----------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._env.reset(seed=seed, options=options)
        state = self.get_state()
        goal_state = self._goal_state()
        pixels = self._base.render()
        return pixels, {"state": state, "goal_state": goal_state}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        _obs, _raw_reward, _raw_terminated, truncated, _raw_info = self._env.step(
            np.asarray(action, dtype=np.float32)
        )
        state = self.get_state()
        goal_state = self._goal_state()
        pixels = self._base.render()
        terminated = self.success(state, goal_state)
        reward = float(terminated)
        return (
            pixels,
            reward,
            terminated,
            bool(truncated),
            {"state": state, "goal_state": goal_state},
        )

    def _goal_state(self) -> np.ndarray:
        return np.asarray(self._base.goal_state, dtype=np.float64)

    # -- state (design decision 2) -----------------------------------------------------------

    def get_state(self) -> np.ndarray:
        """PushT's own 7-dim observation (ported unchanged from `simstate.state_vector`,
        i.e. `PushT._get_obs`'s own math): agent position, block position, wrapped block
        angle, agent velocity."""
        base = self._base
        obs = (
            tuple(base.agent.position)
            + tuple(base.block.position)
            + (base.block.angle % (2.0 * np.pi),)
            + tuple(base.agent.velocity)
        )
        return np.array(obs, dtype=np.float64)

    def set_state(self, state: np.ndarray) -> None:
        """Set the public body pose without calling `PushT._set_state` or stepping physics.

        `get_state()` round-trips this public vector. It is not a promise that the vector fully
        reconstructs every hidden dynamical field for arbitrary PushT configuration.
        """
        restore(self._env, _state_snapshot(state))

    # -- success and criterion distance (design decision 4) ----------------------------------

    def success(self, state: np.ndarray, goal_state: np.ndarray) -> bool:
        return is_success(
            np.asarray(state, dtype=np.float64), np.asarray(goal_state, dtype=np.float64)
        )

    def criterion_distance(self, state: np.ndarray, goal_state: np.ndarray) -> float:
        return threshold_units(
            np.asarray(state, dtype=np.float64), np.asarray(goal_state, dtype=np.float64)
        )

    def task_displacement(self, start_states: np.ndarray, goal_states: np.ndarray) -> np.ndarray:
        """Euclidean distance between the two states' `block_x`, `block_y` pairs, batched over
        leading axes (design decision 3 of `add-env-capabilities`): the same formula
        `goals.py` computed inline before this change, so selected windows are unchanged."""
        start_states = np.asarray(start_states, dtype=np.float64)
        goal_states = np.asarray(goal_states, dtype=np.float64)
        block_x, block_y = self._TASK_POSITION_INDICES
        block_indices = [block_x, block_y]
        return np.linalg.norm(
            goal_states[..., block_indices] - start_states[..., block_indices], axis=-1
        )

    # -- simulation from a snapshot (design decision 3) --------------------------------------

    def simulate(self, state: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Roll supported actions forward in an isolated PushT simulator.

        PushT has no analytic oracle, so this is its canonical public-state planning primitive.
        The sibling receives the live world's variation values, goal, constructor configuration,
        and requested public state, then is discarded. It cannot mutate the live Pymunk contact
        cache or Gymnasium wrappers. Its hidden fields are canonicalized by `_state_snapshot`,
        so it is not a full checkpoint or a guaranteed continuation of a contact-warmed live
        world. A seven-dimensional public state omits block velocity, so non-zero-damping worlds
        are rejected rather than simulated under silently different dynamics.
        """
        if float(self._base.space.damping) != 0.0:
            raise ValueError(
                "PushT simulate requires zero damping because public state omits block velocity"
            )

        actions = np.asarray(actions, dtype=np.float32)
        variation_values = copy.deepcopy(self._base.variation_space.value)
        goal_state = np.array(self._base.goal_state, dtype=np.float64, copy=True)
        simulation_env = gym.make(
            self.env_id,
            resolution=self.render_size,
            **self.env_kwargs,
        )
        try:
            simulation_env.reset(
                options={
                    "variation": (),
                    "variation_values": variation_values,
                    "state": np.asarray(state, dtype=np.float64),
                    "goal_state": goal_state,
                }
            )
            restore(simulation_env, _state_snapshot(state))
            simulation_base = unwrap(simulation_env)
            trajectory = np.empty((len(actions), len(self.state_layout)), dtype=np.float64)
            for index, action in enumerate(actions):
                simulation_env.step(action)
                base = simulation_base
                trajectory[index] = np.array(
                    tuple(base.agent.position)
                    + tuple(base.block.position)
                    + (base.block.angle % (2.0 * np.pi),)
                    + tuple(base.agent.velocity),
                    dtype=np.float64,
                )
        finally:
            simulation_env.close()
        return trajectory

    # -- rendering from state (design decision 7) --------------------------------------------

    def render_from_state(self, state: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
        """Set the state, render, restore the previous snapshot (design decision 7).

        The rendered goal marker is PushT's own `goal_pose` (block x, y, angle), drawn from
        `goal_state`'s block pose here rather than from whatever the environment was last
        configured with, so a rotated `(state, goal_state)` pair renders the goal rotated too
        (needed for "Rendering commutes with rotation", design decision 6). Both the body
        snapshot and `goal_pose` are restored afterward, so this cannot affect the
        environment's own state or its next step.
        """
        base = self._base
        checkpoint = snapshot(self._env)
        previous_goal_pose = np.array(base.goal_pose, dtype=np.float64, copy=True)
        goal_state = np.asarray(goal_state, dtype=np.float64)
        try:
            self.set_state(state)
            base.goal_pose = np.array(
                [goal_state[2], goal_state[3], goal_state[4]], dtype=np.float64
            )
            return base.render()
        finally:
            base.goal_pose = previous_goal_pose
            restore(self._env, checkpoint)

    # -- action blocking (design decision 5) -------------------------------------------------

    def block_actions(self, actions: np.ndarray, frameskip: int) -> np.ndarray:
        return _block_actions(actions, frameskip)

    def unblock_actions(self, blocked: np.ndarray, frameskip: int) -> np.ndarray:
        return _unblock_actions(blocked, frameskip, self.action_dim)

    # -- quarter-turn group actions about the canvas center (design decision 6) -------------

    def transform_state(self, state: np.ndarray, k: int) -> np.ndarray:
        state = np.asarray(state, dtype=np.float64).copy()
        turns = k % 4
        matrix = _QUARTER_TURN_MATRICES[turns]
        state[_AGENT_XY] = _rotate_about_canvas_center(state[_AGENT_XY], matrix)
        state[_BLOCK_XY] = _rotate_about_canvas_center(state[_BLOCK_XY], matrix)
        state[_ANGLE] = (state[_ANGLE] + turns * (np.pi / 2.0)) % (2.0 * np.pi)
        state[_AGENT_VXY] = matrix @ state[_AGENT_VXY]
        return state

    def transform_action(self, action: np.ndarray, k: int) -> np.ndarray:
        matrix = _QUARTER_TURN_MATRICES[k % 4]
        return matrix @ np.asarray(action, dtype=np.float64)

    def transform_obs(self, obs: np.ndarray, k: int) -> np.ndarray:
        """Turn rendered pixels by `k` quarter turns in the direction `transform_state` turns
        the state. PushT draws state `(x, y)` at image `(row=y, col=x)`, so the image's y axis
        points down and the state's counterclockwise turn appears clockwise on screen: the
        pixels turn by `-k` in `np.rot90`'s on-screen convention (change
        `fix-pusht-rotation-direction`)."""
        return np.ascontiguousarray(np.rot90(np.asarray(obs), k=(-k) % 4, axes=(0, 1)))
