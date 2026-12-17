"""`EnvAdapter` base for stable-worldmodel's `DMControlWrapper` family (design "Contracts",
decision 6; `specs/dmcontrol-worlds/spec.md`).

`DMControlAdapter` implements the core plus `GoalCriterion`, `Simulates` and `RendersState`
generically over any of swm's twelve `DMControlWrapper` subclasses, so a concrete world (task
4.2's `ReacherAdapter` is the first) only names its `env_id`, forces its task kwarg and reads
its own success threshold:

- **State** is `qpos` followed by `qvel` (`state_columns = ("qpos", "qvel")`), named from
  `physics.model`'s joint names and types: an unlimited hinge is `"angle"`, a limited hinge or
  a slide joint is `"linear"`, and a free or ball joint is refused at construction (design
  "State derived from MuJoCo joints"). Velocity dimensions are always `"linear"`.
- **Simulation and rendering** run on one lazily built, persistent sibling world that mirrors
  the live world's constructor arguments and variation values. Every `simulate` or
  `render_from_state` call fully resets the sibling's physics data before installing the given
  `qpos`/`qvel`, so both are deterministic and independent of the live world's own history
  (design "Canonical simulation and rendering on a sibling"). `exact_continuation = False`:
  the public state omits `qacc_warmstart`, `time` and constraint warm-starts.
- **Criterion** is joint-pose match: `criterion_distance` is the largest absolute position
  difference divided by `threshold` (an instance attribute a subclass sets, e.g. from swm's own
  task module), `success` holds below one, `task_displacement` is the same largest absolute
  difference. Velocities never enter the criterion (design "Joint-pose criterion").

This module and `adapters/reacher.py` do not import `dm_control` or `mujoco` at module level
(design decision 5): swm's own registration is a gymnasium entry-point string, so building an
instance -- not importing this module -- is what first loads them, via `gym.make`.
"""

from __future__ import annotations

import copy
from typing import Any

import gymnasium as gym
import numpy as np

from worldmodel_dx.core.env.protocol import block_actions as _block_actions
from worldmodel_dx.core.env.protocol import unblock_actions as _unblock_actions

# `mujoco.mjtJoint` values, hardcoded so this module does not import `mujoco` merely to name
# them (design decision 5): `mjJNT_FREE = 0`, `mjJNT_BALL = 1`, `mjJNT_SLIDE = 2`,
# `mjJNT_HINGE = 3`, confirmed against a live model in task 4.1's own tests.
_JNT_FREE = 0
_JNT_BALL = 1
_JNT_SLIDE = 2
_JNT_HINGE = 3

_UNSUPPORTED_JOINT_NAMES = {_JNT_FREE: "free", _JNT_BALL: "ball"}


def unwrap(env: Any) -> Any:
    """The raw wrapper behind any stack of gym wrappers, mirroring `adapters/pusht.unwrap`."""
    return getattr(env, "unwrapped", env)


def _joint_layout(model: Any) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    """`state_layout`, `state_kinds` and the position count from a MuJoCo `model`.

    Raises `ValueError` naming the joint when `model` contains a free or ball joint (spec
    "State derived from MuJoCo joints": "Unsupported joint"). A slide joint or a limited hinge
    is `"linear"`; an unlimited hinge is `"angle"` (spec "Reacher layout").
    """
    position_names: list[str] = []
    position_kinds: list[str] = []
    for index in range(model.njnt):
        joint_type = int(model.jnt_type[index])
        name = model.joint(index).name
        if joint_type in _UNSUPPORTED_JOINT_NAMES:
            raise ValueError(
                f"DMControlAdapter does not support a {_UNSUPPORTED_JOINT_NAMES[joint_type]} "
                f"joint (joint {name!r})"
            )
        if joint_type == _JNT_HINGE and not bool(model.jnt_limited[index]):
            position_kinds.append("angle")
        else:
            position_kinds.append("linear")
        position_names.append(name)

    velocity_names = tuple(f"{name}_vel" for name in position_names)
    state_layout = tuple(position_names) + velocity_names
    state_kinds = tuple(position_kinds) + tuple("linear" for _ in position_names)
    return state_layout, state_kinds, len(position_names)


class DMControlAdapter:
    """`EnvAdapter` base over one swm `DMControlWrapper` instance (design decision 6).

    Constructed as `DMControlAdapter(env_id, *, render_size=..., frameskip=..., **env_kwargs)`,
    matching `PushTAdapter`'s signature as `build_adapter` (`plans/worlds.py`) calls it.
    `env_kwargs` reaches `gym.make` unchanged (e.g. Reacher's `task`).

    `_build_env` is the seam a test overrides to construct a world without the gymnasium
    registry (`tests/core/test_dmcontrol_adapter.py`'s "Unsupported joint" builds a
    `DMControlAdapter` subclass directly over `dm_control.mjcf.Physics.from_mjcf_model`); every
    other method reaches the live world only through `self._base` and `self._physics()`.
    """

    #: swm's DMControl worlds emit `qpos`/`qvel` as their own dataset columns already (spike
    #: findings, task 1.1), not a `state` column: collection assembles `state` from these
    #: (design decision 4).
    state_columns = ("qpos", "qvel")
    #: The public state omits `qacc_warmstart`, `time` and constraint warm-starts, so this
    #: base fails closed the way PushT does (design "Declared continuation fidelity").
    exact_continuation = False
    #: Threshold for the joint-pose criterion, in the same units as `qpos` (radians for a
    #: hinge). No default: a subclass sets it, typically read from the wrapped world's own
    #: task at construction (design decision 7), so the value cannot silently drift from swm's.
    threshold: float

    def __init__(
        self, env_id: str, *, render_size: int = 64, frameskip: int = 1, **env_kwargs: Any
    ) -> None:
        self.env_id = env_id
        self.render_size = int(render_size)
        self.frameskip = int(frameskip)
        self.env_kwargs = dict(env_kwargs)
        self._env, self._base = self._build_env()
        state_layout, state_kinds, n_qpos = _joint_layout(self._physics().model)
        self.state_layout = state_layout
        self.state_kinds = state_kinds
        self._n_qpos = n_qpos
        self.action_dim = int(np.asarray(self._base.action_space.shape).prod())
        self._sibling_env: Any | None = None
        self._sibling_base: Any | None = None

    # -- construction seam -------------------------------------------------------------------

    def _build_env(self) -> tuple[Any, Any]:
        """`(outer, base)`: `gym.make(env_id, **env_kwargs)` and its unwrapped world.

        Overridden by a test that builds a world directly from a MuJoCo model instead (module
        docstring). Nothing else in this class calls `gym.make` directly, so an override is
        enough to redirect construction everywhere.
        """
        env = gym.make(self.env_id, **self.env_kwargs)
        return env, unwrap(env)

    def _physics(self) -> Any:
        """The live world's `dm_control` `Physics`: `self._base.env.physics`, matching
        `DMControlWrapper`'s own attribute names."""
        return self._base.env.physics

    def _split_state(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        return state[: self._n_qpos], state[self._n_qpos :]

    # -- gymnasium-style stepping -------------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._env.reset(seed=seed, options=options)
        state = self.get_state()
        pixels = self._base.render(width=self.render_size, height=self.render_size)
        return pixels, {"state": state}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        _obs, reward, terminated, truncated, _info = self._env.step(
            np.asarray(action, dtype=np.float64)
        )
        state = self.get_state()
        pixels = self._base.render(width=self.render_size, height=self.render_size)
        return pixels, float(reward), bool(terminated), bool(truncated), {"state": state}

    # -- state (design "State derived from MuJoCo joints") -----------------------------------

    def get_state(self) -> np.ndarray:
        physics = self._physics()
        return np.concatenate(
            [
                np.asarray(physics.data.qpos, dtype=np.float64),
                np.asarray(physics.data.qvel, dtype=np.float64),
            ]
        )

    def set_state(self, state: np.ndarray) -> None:
        """Install `qpos`/`qvel` on the live world through the wrapper's own `set_state`
        (which calls `physics.forward()`, per `DMControlWrapper.set_state`)."""
        qpos, qvel = self._split_state(state)
        self._base.set_state(qpos, qvel)

    # -- success and criterion distance (design "Joint-pose criterion") ----------------------

    def success(self, state: np.ndarray, goal_state: np.ndarray) -> bool:
        return self.criterion_distance(state, goal_state) < 1.0

    def criterion_distance(self, state: np.ndarray, goal_state: np.ndarray) -> float:
        state = np.asarray(state, dtype=np.float64)
        goal_state = np.asarray(goal_state, dtype=np.float64)
        diff = np.abs(state[..., : self._n_qpos] - goal_state[..., : self._n_qpos])
        return float(np.max(diff) / self.threshold)

    def task_displacement(self, start_states: np.ndarray, goal_states: np.ndarray) -> np.ndarray:
        start_states = np.asarray(start_states, dtype=np.float64)
        goal_states = np.asarray(goal_states, dtype=np.float64)
        diff = np.abs(goal_states[..., : self._n_qpos] - start_states[..., : self._n_qpos])
        return np.max(diff, axis=-1)

    # -- canonical simulation and rendering on a sibling (design decision 6) -----------------

    def _ensure_sibling(self) -> Any:
        """The persistent sibling, built lazily once, then fully reset before every call
        (design "Canonical simulation and rendering on a sibling").

        Building (`gym.make` plus swm's own MJCF compile) happens only the first time: the
        sibling wrapper object itself is kept, so repeated calls do not pay that cost. Every
        call, though, replays the wrapper's own `reset(options={"variation_values": ...})`
        with the live world's current variation values -- the same call the live world's own
        `reset` makes, so it recompiles the MJCF exactly when swm's `modify_mjcf_model` says a
        value actually changed, and otherwise stays cheap. This also keeps the underlying
        `dm_control` `control.Environment`'s own reset contract satisfied: its first `step`
        after construction (or after a recompile rebuilds it) unconditionally calls its own
        `reset` instead of stepping, which would silently discard whatever `qpos`/`qvel` this
        class is about to install; replaying `reset` here every time sidesteps that per-call.
        """
        if self._sibling_env is None:
            self._sibling_env, self._sibling_base = self._build_env()
        live_variation = getattr(self._base, "variation_space", None)
        options: dict[str, Any] = {"variation": ()}
        if live_variation is not None:
            options["variation_values"] = copy.deepcopy(live_variation.value)
        self._sibling_env.reset(options=options)
        return self._sibling_base

    def simulate(self, state: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Roll `actions` from `state` on the sibling, fully reset first (design "Canonical
        simulation and rendering on a sibling"). Deterministic and leaves the live world's own
        state and next step unchanged."""
        actions = np.asarray(actions, dtype=np.float64)
        sibling = self._ensure_sibling()
        physics = sibling.env.physics
        qpos, qvel = self._split_state(state)
        sibling.set_state(qpos, qvel)
        trajectory = np.empty((len(actions), len(self.state_layout)), dtype=np.float64)
        for index, action in enumerate(actions):
            sibling.step(np.asarray(action, dtype=np.float64))
            trajectory[index] = np.concatenate(
                [
                    np.asarray(physics.data.qpos, dtype=np.float64),
                    np.asarray(physics.data.qvel, dtype=np.float64),
                ]
            )
        return trajectory

    def render_from_state(self, state: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
        """Render `state` on the sibling, fully reset first (design "Canonical simulation and
        rendering on a sibling"). Leaves the live world's own state and its next step
        unchanged. `goal_state` is unused at this generic level: no DMControl world this base
        ships renders a goal marker of its own."""
        sibling = self._ensure_sibling()
        qpos, qvel = self._split_state(state)
        sibling.set_state(qpos, qvel)
        return sibling.render(width=self.render_size, height=self.render_size)

    # -- action blocking ----------------------------------------------------------------------

    def block_actions(self, actions: np.ndarray, frameskip: int) -> np.ndarray:
        return _block_actions(actions, frameskip)

    def unblock_actions(self, blocked: np.ndarray, frameskip: int) -> np.ndarray:
        return _unblock_actions(blocked, frameskip, self.action_dim)
