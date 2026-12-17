"""Contract tests for `DMControlAdapter` and its first instance, `ReacherAdapter`. Task 4.1 scope:
the base adapter's layout, joint validation, canonical
simulation/rendering and joint-pose criterion, and that neither module imports `dm_control` or
`mujoco` eagerly. Task 4.2 scope: `ReacherAdapter`'s agreement with swm's own `qpos_match`
termination, its hidden target and its analytic PD oracle, plus its `ADAPTERS` registration
(exercised here through `build_adapter`, matching how the runner reaches every other world).
"""

from __future__ import annotations

import subprocess
import sys

import gymnasium as gym
import numpy as np
import pytest

from worldmodel_dx.core.env.adapters.dmcontrol import DMControlAdapter
from worldmodel_dx.core.env.adapters.reacher import ReacherAdapter

RENDER_SIZE = 64


# ---------------------------------------------------------------------------
# State derived from MuJoCo joints
# ---------------------------------------------------------------------------


def test_reacher_layout() -> None:
    """The Reacher adapter's layout names its two joints and their velocities, with kinds
    `angle` (the unlimited shoulder) and `linear` (the limited wrist and both velocities), and
    `get_state` returns four values (spec "State derived from MuJoCo joints": "Reacher
    layout")."""
    adapter = ReacherAdapter(render_size=RENDER_SIZE, frameskip=1)

    assert adapter.state_layout == ("shoulder", "wrist", "shoulder_vel", "wrist_vel")
    assert adapter.state_kinds == ("angle", "linear", "linear", "linear")

    adapter.reset(seed=0)
    assert len(adapter.get_state()) == 4


def test_unsupported_joint_is_refused_at_construction() -> None:
    """A `DMControlAdapter` subclass over an MJCF model with a free joint (built through
    `dm_control.mjcf`, bypassing the gymnasium registry via `_build_env`) fails construction,
    naming the joint (spec "State derived from MuJoCo joints": "Unsupported joint")."""
    from dm_control import mjcf

    root = mjcf.RootElement()
    body = root.worldbody.add("body", name="floater")
    body.add("freejoint", name="free")
    body.add("geom", type="sphere", size=[0.1])
    physics = mjcf.Physics.from_mjcf_model(root)

    class _FakeDMEnv:
        def __init__(self, physics: object) -> None:
            self.physics = physics

    class _FakeBase:
        def __init__(self, physics: object) -> None:
            self.env = _FakeDMEnv(physics)
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,))
            self.variation_space = None

    class _FreeJointAdapter(DMControlAdapter):
        def __init__(self, physics: object) -> None:
            self._physics_for_test = physics
            super().__init__("test/FreeJoint-v0")

        def _build_env(self):  # noqa: ANN202 - overriding a private test seam
            base = _FakeBase(self._physics_for_test)
            return base, base

    with pytest.raises(ValueError, match="free joint"):
        _FreeJointAdapter(physics)


# ---------------------------------------------------------------------------
# Canonical simulation and rendering on a sibling
# ---------------------------------------------------------------------------


def test_deterministic_simulation() -> None:
    """`simulate` rolls a snapshot forward on a sibling without touching the live world, is
    bitwise reproducible, and a second, unrelated live world that never simulates ends up in
    the same state after the same live steps (spec "Canonical simulation and rendering on a
    sibling": "Deterministic simulation")."""
    rng = np.random.default_rng(0)
    adapter = ReacherAdapter(render_size=RENDER_SIZE, frameskip=1)
    control = ReacherAdapter(render_size=RENDER_SIZE, frameskip=1)

    adapter.reset(seed=0)
    control.reset(seed=0)
    for _ in range(2):
        action = rng.uniform(-1.0, 1.0, size=adapter.action_dim)
        adapter.step(action)
        control.step(action)
    environment_state = adapter.get_state()
    np.testing.assert_array_equal(environment_state, control.get_state())

    # A hand-built state distinct from the live one, for `simulate` to start from instead.
    start_state = np.array([0.3, -0.5, 0.1, -0.2], dtype=np.float64)
    actions = rng.uniform(-1.0, 1.0, size=(5, adapter.action_dim))

    trajectory_1 = np.asarray(adapter.simulate(start_state, actions))
    state_after_1 = adapter.get_state()
    trajectory_2 = np.asarray(adapter.simulate(start_state, actions))
    state_after_2 = adapter.get_state()

    assert trajectory_1.shape == (len(actions), len(adapter.state_layout))
    np.testing.assert_array_equal(state_after_1, environment_state)
    np.testing.assert_array_equal(state_after_2, environment_state)
    np.testing.assert_array_equal(trajectory_1, trajectory_2)

    live_action = rng.uniform(-1.0, 1.0, size=adapter.action_dim)
    adapter.step(live_action)
    control.step(live_action)
    np.testing.assert_array_equal(adapter.get_state(), control.get_state())


def test_rendering_matches_the_live_world() -> None:
    """A state rendered with `render_from_state` equals the live world set to that same state
    and rendered at the same size, both before and after the live world is reset with a
    variation (spec "Canonical simulation and rendering on a sibling": "Rendering matches the
    live world"): the sibling picks up the live world's variation values too."""
    adapter = ReacherAdapter(render_size=RENDER_SIZE, frameskip=1)
    adapter.reset(seed=0)

    state = np.array([0.4, -0.9, 0.0, 0.0], dtype=np.float64)
    live_state_before = adapter.get_state()

    rendered = adapter.render_from_state(state, state)

    np.testing.assert_array_equal(adapter.get_state(), live_state_before)
    adapter.set_state(state)
    live_pixels = adapter._base.render(width=RENDER_SIZE, height=RENDER_SIZE)
    np.testing.assert_array_equal(rendered, live_pixels)

    adapter.reset(seed=1, options={"variation": ["floor.color"]})
    other_state = np.array([-0.2, 1.0, 0.0, 0.0], dtype=np.float64)

    rendered_after_variation = adapter.render_from_state(other_state, other_state)

    adapter.set_state(other_state)
    live_pixels_after_variation = adapter._base.render(width=RENDER_SIZE, height=RENDER_SIZE)
    np.testing.assert_array_equal(rendered_after_variation, live_pixels_after_variation)


# ---------------------------------------------------------------------------
# Joint-pose criterion
# ---------------------------------------------------------------------------


def test_boundary() -> None:
    """Goal and state differing in one joint by 0.049 and by 0.051 under Reacher's 0.05
    threshold, with arbitrary velocities, are a success at distance 0.98 and a failure at
    distance 1.02 (spec "Joint-pose criterion": "Boundary")."""
    adapter = ReacherAdapter(render_size=RENDER_SIZE, frameskip=1)
    assert adapter.threshold == pytest.approx(0.05)

    goal = np.array([0.0, 0.0, 3.0, -7.0], dtype=np.float64)
    success_state = np.array([0.0, 0.049, -2.0, 5.0], dtype=np.float64)
    failure_state = np.array([0.0, 0.051, -2.0, 5.0], dtype=np.float64)

    assert adapter.success(success_state, goal)
    assert adapter.criterion_distance(success_state, goal) == pytest.approx(0.98)
    assert not adapter.success(failure_state, goal)
    assert adapter.criterion_distance(failure_state, goal) == pytest.approx(1.02)


# ---------------------------------------------------------------------------
# Reacher reuses the swm criterion (task 4.2)
# ---------------------------------------------------------------------------


def test_agreement_with_swm() -> None:
    """The adapter's `success` agrees with swm's own `qpos_match` termination on 200 seeded
    state/goal pairs, the goal installed through the wrapper's `set_target_qpos` and the state
    through `set_state` (spec "Reacher reuses the swm criterion": "Agreement with swm")."""
    adapter = ReacherAdapter(render_size=RENDER_SIZE, frameskip=1)
    adapter.reset(seed=0)
    base = adapter._base
    physics = adapter._physics()

    rng = np.random.default_rng(0)
    agreements = 0
    successes_seen = 0
    for _ in range(200):
        goal_qpos = rng.uniform(-np.pi, np.pi, size=2)
        # Half the pairs are drawn close to the goal so both a success and a failure verdict
        # actually get exercised, not only near-certain failures from a fully random draw.
        if rng.uniform() < 0.5:
            qpos = goal_qpos + rng.uniform(-0.2, 0.2, size=2)
        else:
            qpos = rng.uniform(-np.pi, np.pi, size=2)
        qvel = rng.uniform(-5.0, 5.0, size=2)

        base.set_target_qpos(goal_qpos)
        adapter.set_state(np.concatenate([qpos, qvel]))
        state = adapter.get_state()
        goal_state = np.concatenate([goal_qpos, np.zeros(2)])

        expected = base.env.task.get_termination(physics) is not None
        actual = adapter.success(state, goal_state)
        successes_seen += int(expected)
        agreements += int(actual == expected)

    assert successes_seen > 0, "the sampling never produced a success case to agree on"
    assert agreements == 200


def test_hidden_target_does_not_reach_pixels() -> None:
    """The same state, rendered in two Reacher worlds reset with different seeds, produces
    bitwise-equal frames: the target's position differs between seeds but its default
    `rendering.render_target = 0` keeps it out of the pixels (spec "Reacher reuses the swm
    criterion": "Hidden target does not reach the pixels")."""
    state = np.array([0.4, -0.5, 0.0, 0.0], dtype=np.float64)
    frames = []
    for seed in (0, 1):
        adapter = ReacherAdapter(render_size=RENDER_SIZE, frameskip=1)
        adapter.reset(seed=seed)
        frames.append(adapter.render_from_state(state, state))
    np.testing.assert_array_equal(frames[0], frames[1])


def test_refuses_a_visible_target() -> None:
    """`reset` refuses options that would resample or set `rendering.render_target` away from
    swm's hidden default (design decision 7; spec "Reacher reuses the swm criterion")."""
    adapter = ReacherAdapter(render_size=RENDER_SIZE, frameskip=1)

    with pytest.raises(ValueError, match="render_target"):
        adapter.reset(
            seed=0,
            options={
                "variation": ["rendering.render_target"],
                "variation_values": {"rendering.render_target": 1},
            },
        )

    with pytest.raises(ValueError, match="render_target"):
        adapter.reset(seed=0, options={"variation_values": {"rendering.render_target": 1}})


# ---------------------------------------------------------------------------
# Reacher analytic oracle (task 4.2)
# ---------------------------------------------------------------------------


def test_oracle_solves_seeded_tasks() -> None:
    """The joint-space PD oracle drives 50 seeded start/goal pairs to success, goals drawn
    inside the joint limits, in at most 200 steps each, with at least 45 successes (spec
    "Reacher analytic oracle": "Oracle solves seeded tasks")."""
    rng = np.random.default_rng(0)
    successes = 0
    n_pairs = 50
    for _ in range(n_pairs):
        adapter = ReacherAdapter(render_size=RENDER_SIZE, frameskip=1)
        adapter.reset(seed=int(rng.integers(0, 1_000_000)))
        goal_qpos = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-2.7925268, 2.7925268)])
        goal_state = np.concatenate([goal_qpos, np.zeros(2)])

        solved = False
        for _step in range(200):
            state = adapter.get_state()
            if adapter.success(state, goal_state):
                solved = True
                break
            action = adapter.oracle_action(state, goal_state)
            assert np.all(action >= -1.0) and np.all(action <= 1.0)
            adapter.step(action)
        successes += int(solved)

    print(f"oracle successes: {successes}/{n_pairs}")
    assert successes >= 45


# ---------------------------------------------------------------------------
# Registration (task 4.2)
# ---------------------------------------------------------------------------


def test_reacher_is_registered() -> None:
    """`ReacherAdapter` is registered under its own `env_id` and does not claim exact
    continuation (spec "Reacher planning end to end")."""
    from worldmodel_dx.core.env.adapters import ADAPTERS

    assert ADAPTERS[ReacherAdapter.env_id] is ReacherAdapter
    assert ADAPTERS[ReacherAdapter.env_id].exact_continuation is False


# ---------------------------------------------------------------------------
# Import cost (design decision 5)
# ---------------------------------------------------------------------------


def test_adapters_do_not_import_dm_control_at_module_import() -> None:
    """Importing `dmcontrol.py`/`reacher.py` does not load `dm_control` or `mujoco` into
    `sys.modules` (spec "State derived from MuJoCo joints": "`dm_control` imported at module
    import" is a listed failure mode; design decision 5)."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import worldmodel_dx.core.env.adapters.dmcontrol\n"
            "import worldmodel_dx.core.env.adapters.reacher\n"
            "assert 'dm_control' not in sys.modules, sorted(sys.modules)\n"
            "assert 'mujoco' not in sys.modules, sorted(sys.modules)\n"
            "print('ok')\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout
