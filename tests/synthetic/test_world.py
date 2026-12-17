"""Tests for `worldmodel_dx.synthetic.world` (task 3.1 of `add-synthetic-fixture`).

These tests pin the contract of `world.py`, which does not exist yet (task 3.2):

    class PushWorld(gymnasium.Env):
        def __init__(self, config: SyntheticConfig | None = None): ...

        # Standard gymnasium surface.
        observation_space: gym.spaces.Box   # uint8, shape (canvas_size, canvas_size, 3), [0, 255]
        action_space: gym.spaces.Box        # float32, shape (2,), [-max_speed, max_speed]

        def reset(self, *, seed=None, options=None) -> tuple[np.ndarray, dict]: ...
        def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict]: ...

        # Extra methods the future `EnvAdapter` requires on `unwrapped` (design.md, "Contracts
        # implemented"), not defined by any Protocol here (ADR-0019 non-goal).
        def get_state(self) -> np.ndarray: ...
        def set_state(self, state: np.ndarray) -> None: ...
        def render_from_state(self, state: np.ndarray) -> np.ndarray: ...
        def transform_state(self, state: np.ndarray, k: int) -> np.ndarray: ...
        def transform_action(self, action: np.ndarray, k: int) -> np.ndarray: ...
        def transform_obs(self, obs: np.ndarray, k: int) -> np.ndarray: ...
        # oracle_action is task 3.4's contract (tests/synthetic/test_oracle.py), not this file's.

Observation is pixels only (the owner's decision recorded in design.md): `reset`/`step` return
the same array as `info["pixels"]`, bitwise. Both information dictionaries — the one `reset`
returns and the one every `step` returns — carry, per the spec's "Environment interface and
information keys" requirement:

    pixels     uint8,   shape (canvas_size, canvas_size, 3) -- the current rendering.
    state      float32, shape (4,)                          -- dynamics.py's [agent_x, agent_y,
                                                                 object_x, object_y], lattice-
                                                                 snapped.
    goal       uint8,   shape (canvas_size, canvas_size, 3)  -- the rendering of `goal_state`
                                                                 with the goal marker at the
                                                                 goal object's position (design
                                                                 decision 4: "the object at the
                                                                 goal position and the agent at
                                                                 its reset position, as swm's
                                                                 PushT does").
    goal_state float32, shape (4,)                          -- same layout as `state`, lattice-
                                                                 snapped.

`reset` accepts `options={"state": ..., "goal_state": ...}` (both dynamics 4-vectors, swm's own
key names); when given, the returned `state`/`goal_state` equal the radius-aware
`dynamics.snap_to_arena` projection of the given arrays (spec scenario "Reset to a given
configuration"). Success is the object (not the agent)
within `config.success_tolerance` of the goal object position; it terminates the episode. Not
succeeding by `config.max_steps` steps truncates the last one, with `terminated` still `False`.

`get_state`/`set_state` round-trip an internal state bitwise (float64, dynamics.py's layout);
they do not snap it themselves -- callers that need the lattice invariant apply `dynamics.snap`
first, exactly as `reset` and `step` already do internally. `render_from_state` renders any given
state using the world's own current goal marker, without touching the world's own current state
(spec requirement "Render from state"). `transform_state`/`transform_action`/`transform_obs` are
pure functions of their arguments plus a quarter-turn count `k` (0..3, taken mod 4), independent
of the world's current state, and delegate to exactly the rotation `dynamics.rotate_state`/
`dynamics.rotate_action` and `render.rotate_pixels` already implement and that
`tests/synthetic/test_dynamics.py` and `tests/synthetic/test_render.py` pin -- this file checks
agreement with those functions, not the rotation math itself.
"""

import gymnasium as gym
import numpy as np
import pytest

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.dynamics import (
    rotate_action,
    rotate_state,
    snap,
    snap_to_arena,
    step_state,
)
from worldmodel_dx.synthetic.render import render_state, rotate_pixels
from worldmodel_dx.synthetic.world import PushWorld

STATE_SHAPE = (4,)
PIXEL_CHANNELS = 3


@pytest.fixture
def config() -> SyntheticConfig:
    return SyntheticConfig()


@pytest.fixture
def world(config: SyntheticConfig) -> PushWorld:
    return PushWorld(config)


def make_state(agent_xy, object_xy) -> np.ndarray:
    return np.array([*agent_xy, *object_xy], dtype=np.float64)


def _assert_info_shape_and_dtype(info: dict, config: SyntheticConfig) -> None:
    for key in ("pixels", "state", "goal", "goal_state"):
        assert key in info, f"info dict is missing key {key!r}"

    pixel_shape = (config.canvas_size, config.canvas_size, PIXEL_CHANNELS)
    assert info["pixels"].shape == pixel_shape
    assert info["pixels"].dtype == np.uint8
    assert info["goal"].shape == pixel_shape
    assert info["goal"].dtype == np.uint8

    assert info["state"].shape == STATE_SHAPE
    assert info["state"].dtype == np.float32
    assert info["goal_state"].shape == STATE_SHAPE
    assert info["goal_state"].dtype == np.float32


def _assert_reported_arena_bounds(
    state: np.ndarray, goal_state: np.ndarray, config: SyntheticConfig
) -> None:
    """Check the public lattice/bound contract independently of world internals."""
    spacing = 1.0 / config.canvas_size
    state = np.asarray(state, dtype=np.float64)
    goal_state = np.asarray(goal_state, dtype=np.float64)
    np.testing.assert_allclose(
        (state + 1.0) / spacing, np.round((state + 1.0) / spacing), atol=1e-6
    )
    np.testing.assert_allclose(
        (goal_state + 1.0) / spacing,
        np.round((goal_state + 1.0) / spacing),
        atol=1e-6,
    )
    assert np.linalg.norm(state[:2]) <= config.arena_radius - config.agent_radius + 1e-6
    assert np.linalg.norm(state[2:]) <= config.arena_radius - config.object_radius + 1e-6
    assert np.linalg.norm(goal_state[:2]) <= config.arena_radius - config.agent_radius + 1e-6
    assert np.linalg.norm(goal_state[2:]) <= config.arena_radius - config.goal_radius + 1e-6


# ---------------------------------------------------------------------------
# Gymnasium API: reset, step, spaces
# ---------------------------------------------------------------------------


def test_observation_and_action_spaces(config: SyntheticConfig, world: PushWorld) -> None:
    pixel_shape = (config.canvas_size, config.canvas_size, PIXEL_CHANNELS)

    assert isinstance(world.observation_space, gym.spaces.Box)
    assert world.observation_space.shape == pixel_shape
    assert world.observation_space.dtype == np.uint8
    assert np.all(world.observation_space.low == 0)
    assert np.all(world.observation_space.high == 255)

    assert isinstance(world.action_space, gym.spaces.Box)
    assert world.action_space.shape == (2,)
    assert world.action_space.dtype == np.float32
    np.testing.assert_allclose(world.action_space.low, -config.max_speed)
    np.testing.assert_allclose(world.action_space.high, config.max_speed)


def test_reset_and_step_follow_the_gymnasium_interface(
    config: SyntheticConfig, world: PushWorld
) -> None:
    obs, info = world.reset(seed=0)
    assert world.observation_space.contains(obs)
    assert isinstance(info, dict)

    action = world.action_space.sample()
    obs, reward, terminated, truncated, info = world.step(action)

    assert world.observation_space.contains(obs)
    assert isinstance(reward, (float, np.floating))
    assert isinstance(terminated, bool), f"terminated must be a native bool, got {type(terminated)}"
    assert isinstance(truncated, bool), f"truncated must be a native bool, got {type(truncated)}"
    assert isinstance(info, dict)


# ---------------------------------------------------------------------------
# Info keys and dtypes
# ---------------------------------------------------------------------------


def test_info_keys_and_dtypes_after_reset_and_step(
    config: SyntheticConfig, world: PushWorld
) -> None:
    obs, info = world.reset(seed=0)
    _assert_info_shape_and_dtype(info, config)
    assert np.array_equal(obs, info["pixels"]), "observation must be the pixels info key, bitwise"

    action = world.action_space.sample()
    obs, _reward, _terminated, _truncated, info = world.step(action)
    _assert_info_shape_and_dtype(info, config)
    assert np.array_equal(obs, info["pixels"])


# ---------------------------------------------------------------------------
# Reset with an explicit state and goal
# ---------------------------------------------------------------------------


def test_reset_with_explicit_state_and_goal(config: SyntheticConfig, world: PushWorld) -> None:
    given_state = make_state((0.12, -0.34), (0.20, 0.10))
    given_goal_state = make_state((0.12, -0.34), (-0.25, 0.40))

    obs, info = world.reset(options={"state": given_state, "goal_state": given_goal_state})

    expected_state = snap_to_arena(
        given_state,
        config,
        radii=(config.agent_radius, config.object_radius),
    )
    expected_goal_state = snap_to_arena(
        given_goal_state,
        config,
        radii=(config.agent_radius, config.goal_radius),
    )

    np.testing.assert_allclose(info["state"].astype(np.float64), expected_state, atol=1e-6)
    np.testing.assert_allclose(
        info["goal_state"].astype(np.float64), expected_goal_state, atol=1e-6
    )
    assert np.array_equal(world.get_state(), expected_state)

    # info["pixels"] renders the current (reset) state with the goal marker at the goal
    # object's position; info["goal"] renders goal_state itself (design decision 4).
    expected_pixels = render_state(expected_state, expected_goal_state[2:4], config)
    expected_goal_pixels = render_state(expected_goal_state, expected_goal_state[2:4], config)

    assert np.array_equal(info["pixels"], expected_pixels)
    assert np.array_equal(obs, expected_pixels)
    assert np.array_equal(info["goal"], expected_goal_pixels)

    # The same rendering relationship holds after stepping, against whatever state results.
    obs, _reward, _terminated, _truncated, info = world.step(np.zeros(2, dtype=np.float32))
    expected_pixels_after_step = render_state(world.get_state(), expected_goal_state[2:4], config)
    assert np.array_equal(info["pixels"], expected_pixels_after_step)
    assert np.array_equal(obs, expected_pixels_after_step)


def test_reset_and_step_keep_lattice_bodies_inside_their_arena_bounds() -> None:
    """Reported reset and step positions survive the post-snap circular-boundary edge case."""
    config = SyntheticConfig()
    world = PushWorld(config)
    agent_direction = np.array(
        [np.cos(0.11184069846779662), np.sin(0.11184069846779662)], dtype=np.float64
    )
    goal_direction = np.array(
        [np.cos(0.08801171819031804), np.sin(0.08801171819031804)], dtype=np.float64
    )
    agent_allowed = config.arena_radius - config.agent_radius
    object_allowed = config.arena_radius - config.object_radius
    goal_allowed = config.arena_radius - config.goal_radius
    raw_state = make_state(agent_allowed * agent_direction, object_allowed * agent_direction)
    raw_goal_state = make_state(agent_allowed * agent_direction, goal_allowed * goal_direction)

    assert np.linalg.norm(snap(raw_state, config)[:2]) > agent_allowed
    assert np.linalg.norm(snap(raw_state, config)[2:]) > object_allowed
    assert np.linalg.norm(snap(raw_goal_state, config)[2:]) > goal_allowed

    _obs, info = world.reset(options={"state": raw_state, "goal_state": raw_goal_state})
    _assert_reported_arena_bounds(info["state"], info["goal_state"], config)

    # `set_state` deliberately preserves its direct-assignment contract; a subsequent step must
    # still constrain the continuous result before it reports it.
    world.set_state(raw_state)
    action = np.zeros(2, dtype=np.float64)
    continuous_next = step_state(world.get_state(), action, config)
    assert np.linalg.norm(snap(continuous_next, config)[:2]) > agent_allowed

    _obs, _reward, _terminated, _truncated, stepped_info = world.step(action)
    _assert_reported_arena_bounds(stepped_info["state"], stepped_info["goal_state"], config)


def test_world_edge_projection_commutes_with_quarter_turns() -> None:
    """Reset and step use a C4-equivariant constrained lattice projection at the arena edge."""
    config = SyntheticConfig()
    agent_direction = np.array(
        [np.cos(0.11184069846779662), np.sin(0.11184069846779662)], dtype=np.float64
    )
    goal_direction = np.array(
        [np.cos(0.08801171819031804), np.sin(0.08801171819031804)], dtype=np.float64
    )
    state = make_state(
        (config.arena_radius - config.agent_radius) * agent_direction,
        -(config.arena_radius - config.object_radius) * agent_direction,
    )
    goal_state = make_state(
        (config.arena_radius - config.agent_radius) * agent_direction,
        (config.arena_radius - config.goal_radius) * goal_direction,
    )
    action = agent_direction * config.max_speed

    reference = PushWorld(config)
    reference.reset(options={"state": state, "goal_state": goal_state})
    _obs, _reward, _terminated, _truncated, reference_info = reference.step(action)

    for k in range(4):
        rotated = PushWorld(config)
        rotated.reset(
            options={
                "state": rotate_state(state, k),
                "goal_state": rotate_state(goal_state, k),
            }
        )
        _obs, _reward, _terminated, _truncated, rotated_info = rotated.step(
            rotate_action(action, k)
        )
        assert np.array_equal(rotated_info["state"], rotate_state(reference_info["state"], k))
        assert np.array_equal(
            rotated_info["goal_state"], rotate_state(reference_info["goal_state"], k)
        )


# ---------------------------------------------------------------------------
# Success terminates
# ---------------------------------------------------------------------------


def test_success_terminates(world: PushWorld) -> None:
    goal_object_position = (0.20, 0.30)
    given_state = make_state((0.0, 0.0), goal_object_position)
    # A different agent position: success must depend on the object alone (spec requirement
    # "Success and termination": "Success SHALL be the object within a configured tolerance
    # of the goal"), not on the whole state vector matching.
    given_goal_state = make_state((0.5, -0.4), goal_object_position)

    world.reset(options={"state": given_state, "goal_state": given_goal_state})
    _obs, _reward, terminated, truncated, _info = world.step(np.zeros(2, dtype=np.float32))

    assert terminated is True
    assert truncated is False


def test_reachable_lattice_success_boundary_does_not_terminate() -> None:
    """The equality boundary is reachable and must not satisfy the strict success contract."""
    config = SyntheticConfig(canvas_size=16, success_tolerance=0.125, max_steps=2)
    world = PushWorld(config)
    state = make_state((0.5, 0.5), (0.0, 0.0))
    goal_state = make_state((0.5, 0.5), (0.125, 0.0))

    world.reset(options={"state": state, "goal_state": goal_state})
    _obs, reward, terminated, truncated, info = world.step(np.zeros(2, dtype=np.float64))

    assert np.linalg.norm(info["state"][2:] - info["goal_state"][2:]) == pytest.approx(0.125)
    assert reward == 0.0
    assert terminated is False
    assert truncated is False


# ---------------------------------------------------------------------------
# Timeout truncates
# ---------------------------------------------------------------------------


def test_timeout_truncates(config: SyntheticConfig, world: PushWorld) -> None:
    given_state = make_state((0.0, 0.0), (0.5, 0.5))
    given_goal_state = make_state((0.0, 0.0), (-0.5, -0.5))  # far past success_tolerance
    world.reset(options={"state": given_state, "goal_state": given_goal_state})

    zero_action = np.zeros(2, dtype=np.float32)
    for step_index in range(config.max_steps):
        _obs, _reward, terminated, truncated, _info = world.step(zero_action)
        if step_index < config.max_steps - 1:
            assert truncated is False, f"truncated too early, at step {step_index}"
            assert terminated is False
        else:
            assert truncated is True
            assert terminated is False, "the last step must truncate, not terminate"


def test_independent_worlds_match_their_full_same_seed_trajectory() -> None:
    """Two separately constructed worlds emit identical observations and outcomes each step."""
    config = SyntheticConfig(max_steps=8)
    first = PushWorld(config)
    second = PushWorld(config)
    actions = [
        np.array([0.05, 0.00]),
        np.array([0.00, -0.05]),
        np.array([-0.04, 0.03]),
        np.array([0.02, 0.04]),
        np.zeros(2),
        np.array([0.05, -0.05]),
        np.array([-0.05, 0.00]),
        np.zeros(2),
    ]

    first_obs, first_info = first.reset(seed=17)
    second_obs, second_info = second.reset(seed=17)
    _assert_world_outputs_equal((first_obs, first_info), (second_obs, second_info))

    for action in actions:
        first_step = first.step(action)
        second_step = second.step(action)
        _assert_world_outputs_equal(first_step, second_step)


def _assert_world_outputs_equal(first: tuple, second: tuple) -> None:
    """Compare every public result across independent worlds without sharing their internals."""
    if len(first) == 2:
        first_obs, first_info = first
        second_obs, second_info = second
        np.testing.assert_array_equal(first_obs, second_obs)
        for key in first_info:
            np.testing.assert_array_equal(first_info[key], second_info[key])
        return

    first_obs, first_reward, first_terminated, first_truncated, first_info = first
    second_obs, second_reward, second_terminated, second_truncated, second_info = second
    np.testing.assert_array_equal(first_obs, second_obs)
    assert first_reward == second_reward
    assert first_terminated is second_terminated
    assert first_truncated is second_truncated
    for key in first_info:
        np.testing.assert_array_equal(first_info[key], second_info[key])


# ---------------------------------------------------------------------------
# get_state / set_state round trip
# ---------------------------------------------------------------------------


def test_get_state_set_state_round_trip(config: SyntheticConfig, world: PushWorld) -> None:
    world.reset()
    rng = np.random.default_rng(7)

    for _ in range(10):
        # Snapped, as any state get_state ever hands back would already be (design decision 3);
        # this keeps the round trip meaningful regardless of whether set_state re-snaps.
        raw_state = make_state(rng.uniform(-0.4, 0.4, 2), rng.uniform(-0.4, 0.4, 2))
        snapped_state = snap(raw_state, config)

        world.set_state(snapped_state)
        result = world.get_state()

        assert result.dtype == np.float64
        assert np.array_equal(result, snapped_state)


# ---------------------------------------------------------------------------
# render_from_state is pure
# ---------------------------------------------------------------------------


def test_render_from_state_is_pure(config: SyntheticConfig, world: PushWorld) -> None:
    given_state = make_state((0.10, -0.20), (0.30, 0.15))
    given_goal_state = make_state((0.10, -0.20), (-0.30, 0.40))
    world.reset(options={"state": given_state, "goal_state": given_goal_state})

    state_before = world.get_state()
    goal_object_position = snap(given_goal_state, config)[2:4]

    other_state = make_state((-0.5, 0.5), (0.0, 0.0))
    pixels_for_other_state = world.render_from_state(other_state)

    expected = render_state(other_state, goal_object_position, config)
    assert np.array_equal(pixels_for_other_state, expected)

    # Querying a different state must not change the world's own current state.
    assert np.array_equal(world.get_state(), state_before)

    # It is a general renderer, not a one-shot cache: it also renders the world's own current
    # state correctly, matching what reset already reported.
    pixels_for_current_state = world.render_from_state(state_before)
    expected_current = render_state(state_before, goal_object_position, config)
    assert np.array_equal(pixels_for_current_state, expected_current)


# ---------------------------------------------------------------------------
# transform_state / transform_action / transform_obs agree with dynamics and render
# ---------------------------------------------------------------------------


def test_transform_state_agrees_with_dynamics_rotate_state(
    config: SyntheticConfig, world: PushWorld
) -> None:
    rng = np.random.default_rng(11)
    for k in range(4):
        state = make_state(rng.uniform(-0.4, 0.4, 2), rng.uniform(-0.4, 0.4, 2))
        assert np.array_equal(world.transform_state(state, k), rotate_state(state, k))


def test_transform_action_agrees_with_dynamics_rotate_action(
    config: SyntheticConfig, world: PushWorld
) -> None:
    rng = np.random.default_rng(12)
    for k in range(4):
        action = rng.uniform(-1.0, 1.0, size=2)
        assert np.array_equal(world.transform_action(action, k), rotate_action(action, k))


def test_transform_obs_agrees_with_render_rotate_pixels(
    config: SyntheticConfig, world: PushWorld
) -> None:
    rng = np.random.default_rng(13)
    state = make_state(rng.uniform(-0.3, 0.3, 2), rng.uniform(-0.3, 0.3, 2))
    goal_position = rng.uniform(-0.3, 0.3, size=2)
    obs = render_state(state, goal_position, config)

    for k in range(4):
        assert np.array_equal(world.transform_obs(obs, k), rotate_pixels(obs, k))
