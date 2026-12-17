"""`DMControlAdapter` over swm's Reacher (design "Contracts", decision 7;
`specs/dmcontrol-worlds/spec.md` "Reacher reuses the swm criterion" and "Reacher analytic
oracle").

Task 4.1 added `env_id`, the forced `task` constructor kwarg and the `threshold` read from
swm's own task module. Task 4.2 adds this adapter's agreement with swm's own `qpos_match`
termination (already implemented generically by `DMControlAdapter.success`, since both compute
the same per-joint threshold comparison -- proven, not assumed, by
`tests/core/test_dmcontrol_adapter.py::test_agreement_with_swm`), the refusal of a visible
target, the `OraclePolicy` capability, and this adapter's registration in
`core/env/adapters/__init__.py::ADAPTERS`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from worldmodel_dx.core.env.adapters.dmcontrol import DMControlAdapter

#: Reacher's other tasks (`"easy"`, `"hard"`) have no success criterion this adapter can read;
#: `"qpos_match"` is the only one `ReacherQPosMatchTask.get_termination` defines (design
#: decision 7).
_TASK = "qpos_match"

#: swm's own dotted variation path (`ReacherDMControlWrapper.variation_space.names()`)
#: controlling the target's visibility. Its init value `0` keeps the target material
#: transparent (`modify_mjcf_model`), so a rendered frame is a pure function of `qpos`/`qvel`
#: (design decision 7: "the target stays invisible"). Reset options that would move it away
#: from that default are refused below.
_RENDER_TARGET_KEY = "rendering.render_target"

#: Fixed joint-space PD gains for `oracle_action` (design decision 7), tuned against this
#: task's own dynamics (a 0.02s physics timestep at `action_repeat = 2`, so a 0.04s effective
#: control step) in `tests/core/test_dmcontrol_adapter.py::test_oracle_solves_seeded_tasks`,
#: not derived analytically from the model.
_KP = 1.0
_KD = 0.1


def _reject_visible_target(options: dict[str, Any] | None) -> None:
    """Raises when a `reset()` `options` mapping would resample or set
    `rendering.render_target` away from swm's own hidden default (design decision 7)."""
    if not options:
        return
    variation = options.get("variation") or ()
    if _RENDER_TARGET_KEY in variation:
        raise ValueError(
            f"ReacherAdapter refuses to resample {_RENDER_TARGET_KEY!r}: the target must stay "
            "hidden from the rendered pixels"
        )
    variation_values = options.get("variation_values") or {}
    if variation_values.get(_RENDER_TARGET_KEY, 0):
        raise ValueError(
            f"ReacherAdapter refuses {_RENDER_TARGET_KEY!r} = "
            f"{variation_values[_RENDER_TARGET_KEY]!r}: the target must stay hidden from the "
            "rendered pixels"
        )


class ReacherAdapter(DMControlAdapter):
    """`swm/ReacherDMControl-v0` with task `"qpos_match"` forced (design decision 7).

    `threshold` is read from `stable_worldmodel.envs.dmcontrol.custom_tasks.reacher`'s own
    `_DEFAULT_QPOS_THRESHOLD` at construction, not copied as a literal, so a change to swm's
    constant is never silently stale here. `oracle_action` is a clipped joint-space PD
    controller (design decision 7): `u = clip(Kp * (q_goal - q) - Kd * q̇, -1, 1)`.
    """

    env_id = "swm/ReacherDMControl-v0"

    def __init__(self, *, render_size: int = 64, frameskip: int = 1, **env_kwargs: Any) -> None:
        env_kwargs = dict(env_kwargs)
        env_kwargs["task"] = _TASK
        super().__init__(self.env_id, render_size=render_size, frameskip=frameskip, **env_kwargs)

        from stable_worldmodel.envs.dmcontrol.custom_tasks.reacher import (
            _DEFAULT_QPOS_THRESHOLD,
        )

        self.threshold = float(_DEFAULT_QPOS_THRESHOLD)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        _reject_visible_target(options)
        return super().reset(seed=seed, options=options)

    def oracle_action(self, state: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
        """Clipped joint-space PD toward `goal_state`'s positions (design decision 7)."""
        state = np.asarray(state, dtype=np.float64)
        goal_state = np.asarray(goal_state, dtype=np.float64)
        n = self._n_qpos
        qpos, qvel = state[:n], state[n : 2 * n]
        goal_qpos = goal_state[:n]
        action = _KP * (goal_qpos - qpos) - _KD * qvel
        return np.clip(action, -1.0, 1.0)
