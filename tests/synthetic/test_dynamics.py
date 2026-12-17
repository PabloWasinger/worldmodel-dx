"""Tests for `worldmodel_dx.synthetic.dynamics` (task 2.1 of `add-synthetic-fixture`).

These tests pin the state and action layout that `dynamics.py`, and every module built on
it (`render.py`, `world.py`, `oracle.py`, `model.py`), must follow:

    state  = np.array([agent_x, agent_y, object_x, object_y], dtype=float64), shape (4,).
             Positions are in canvas half-extent units, the arena centered at the origin.
    action = np.array([vx, vy], dtype=float64), shape (2,): a commanded agent velocity,
             clipped to `config.max_speed` before it moves the agent (design decision 2).

A quarter turn (`k=1`) rotates a 2D vector `(x, y)` to `(-y, x)`, counterclockwise, about
the origin; `rotate_state`/`rotate_action` apply that map with the exact integer
swap-and-negate matrix (design decision 5), never sine and cosine, so the composition is
exact to floating-point rounding rather than merely within tolerance. `k` counts quarter
turns and is taken mod 4; non-integer `k` (an arbitrary angle) is not exercised here.
"""

import numpy as np
import pytest

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.dynamics import (
    clip_to_arena,
    rotate_action,
    rotate_state,
    snap,
    snap_to_arena,
    step_state,
)

AGENT = slice(0, 2)
OBJECT = slice(2, 4)


@pytest.fixture
def config() -> SyntheticConfig:
    return SyntheticConfig()


def make_state(agent_xy, object_xy) -> np.ndarray:
    return np.array([*agent_xy, *object_xy], dtype=np.float64)


def _reference_rotate(vector: np.ndarray, k: int) -> np.ndarray:
    """Independent reference for a k-quarter-turn CCW rotation about the origin.

    Deliberately not implemented in terms of `dynamics.rotate_state`, so the test does not
    become a tautology.
    """
    x, y = float(vector[0]), float(vector[1])
    for _ in range(k % 4):
        x, y = -y, x
    return np.array([x, y], dtype=np.float64)


def _expected_push(
    agent_after_move: np.ndarray, object_before: np.ndarray, config: SyntheticConfig
) -> np.ndarray:
    """Independent reference for the kinematic push rule (design decision 2)."""
    contact_distance = config.agent_radius + config.object_radius
    delta = object_before - agent_after_move
    distance = np.linalg.norm(delta)
    if distance >= contact_distance:
        return object_before.copy()
    normal = delta / distance
    penetration = contact_distance - distance
    return object_before + penetration * normal


def _assert_step_state_equivariant(
    state: np.ndarray, action: np.ndarray, config: SyntheticConfig
) -> None:
    direct_next = step_state(state, action, config)
    for k in range(4):
        rotated_then_stepped = step_state(rotate_state(state, k), rotate_action(action, k), config)
        stepped_then_rotated = rotate_state(direct_next, k)
        np.testing.assert_allclose(rotated_then_stepped, stepped_then_rotated, atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_step_state_is_deterministic(config: SyntheticConfig) -> None:
    state = make_state((0.10, -0.20), (0.30, 0.15))
    action = np.array([0.02, -0.01], dtype=np.float64)

    first = step_state(state, action, config)
    second = step_state(state, action, config)

    assert np.array_equal(first, second)


def test_step_state_does_not_mutate_its_inputs(config: SyntheticConfig) -> None:
    state = make_state((0.10, -0.20), (0.30, 0.15))
    action = np.array([0.02, -0.01], dtype=np.float64)
    state_before = state.copy()
    action_before = action.copy()

    step_state(state, action, config)

    assert np.array_equal(state, state_before)
    assert np.array_equal(action, action_before)


# ---------------------------------------------------------------------------
# Quarter-turn equivariance
# ---------------------------------------------------------------------------


def test_rotate_state_matches_an_independent_reference(config: SyntheticConfig) -> None:
    rng = np.random.default_rng(0)
    for k in range(4):
        agent = rng.uniform(-0.5, 0.5, size=2)
        obj = rng.uniform(-0.5, 0.5, size=2)
        state = make_state(agent, obj)

        rotated = rotate_state(state, k)

        assert np.array_equal(rotated[AGENT], _reference_rotate(agent, k))
        assert np.array_equal(rotated[OBJECT], _reference_rotate(obj, k))


def test_rotate_action_matches_an_independent_reference(config: SyntheticConfig) -> None:
    rng = np.random.default_rng(1)
    action = rng.uniform(-1.0, 1.0, size=2)
    for k in range(4):
        assert np.array_equal(rotate_action(action, k), _reference_rotate(action, k))


def test_four_quarter_turns_is_the_identity(config: SyntheticConfig) -> None:
    rng = np.random.default_rng(2)
    state = make_state(rng.uniform(-0.5, 0.5, 2), rng.uniform(-0.5, 0.5, 2))
    action = rng.uniform(-1.0, 1.0, size=2)

    assert np.array_equal(rotate_state(state, 0), state)
    assert np.array_equal(rotate_state(state, 4), rotate_state(state, 0))
    assert np.array_equal(rotate_action(action, 4), rotate_action(action, 0))


def test_quarter_turn_equivariance_on_random_states(config: SyntheticConfig) -> None:
    rng = np.random.default_rng(12345)
    n_states = 100

    for _ in range(n_states):
        # A range wide enough that agent and object sometimes overlap (exercising the
        # push rule) while staying well inside the arena, so this test isolates rotation
        # exactness from the arena-clipping edge case covered separately below.
        agent = rng.uniform(-0.3, 0.3, size=2)
        obj = rng.uniform(-0.3, 0.3, size=2)
        state = make_state(agent, obj)
        action = rng.uniform(-2 * config.max_speed, 2 * config.max_speed, size=2)

        _assert_step_state_equivariant(state, action, config)


def test_quarter_turn_equivariance_holds_through_a_push(config: SyntheticConfig) -> None:
    agent = np.array([0.0, 0.0], dtype=np.float64)
    action = np.array([config.max_speed, 0.0], dtype=np.float64)
    obj = np.array([0.13, 0.0], dtype=np.float64)  # overlaps agent's next position

    _assert_step_state_equivariant(make_state(agent, obj), action, config)


def test_quarter_turn_equivariance_holds_through_arena_clipping(config: SyntheticConfig) -> None:
    direction = np.array([0.6, 0.8], dtype=np.float64)  # unit vector
    agent = direction * (config.arena_radius - config.agent_radius - 0.001)
    obj = -direction * (config.arena_radius - config.object_radius - 0.001)
    action = direction * config.max_speed * 5.0  # drives the agent past the boundary

    _assert_step_state_equivariant(make_state(agent, obj), action, config)


# ---------------------------------------------------------------------------
# Lattice snapping idempotence
# ---------------------------------------------------------------------------


def test_snap_is_idempotent(config: SyntheticConfig) -> None:
    rng = np.random.default_rng(5)
    for _ in range(30):
        raw_state = make_state(rng.uniform(-0.5, 0.5, 2), rng.uniform(-0.5, 0.5, 2))

        once = snap(raw_state, config)
        twice = snap(once, config)

        assert np.array_equal(once, twice)


def test_snap_lands_on_the_half_pixel_lattice(config: SyntheticConfig) -> None:
    # Design decision 3: the lattice of pixel centers and corners has spacing
    # 1 / canvas_size on a canvas spanning [-1, 1].
    spacing = 1.0 / config.canvas_size
    rng = np.random.default_rng(6)
    raw_state = make_state(rng.uniform(-0.5, 0.5, 2), rng.uniform(-0.5, 0.5, 2))

    snapped = snap(raw_state, config)

    grid_index = (snapped + 1.0) / spacing
    np.testing.assert_allclose(grid_index, np.round(grid_index), atol=1e-9)


def test_snap_to_arena_keeps_each_body_on_the_lattice_inside_its_radius_bound(
    config: SyntheticConfig,
) -> None:
    """A continuous edge point whose ordinary snap escapes is projected to a valid lattice site."""
    agent_allowed = config.arena_radius - config.agent_radius
    object_allowed = config.arena_radius - config.object_radius
    direction = np.array(
        [np.cos(0.11184069846779662), np.sin(0.11184069846779662)], dtype=np.float64
    )
    state = make_state(agent_allowed * direction, object_allowed * direction)

    ordinary = snap(state, config)
    assert np.linalg.norm(ordinary[AGENT]) > agent_allowed
    assert np.linalg.norm(ordinary[OBJECT]) > object_allowed

    constrained = snap_to_arena(
        state,
        config,
        radii=(config.agent_radius, config.object_radius),
    )

    spacing = 1.0 / config.canvas_size
    np.testing.assert_allclose(
        (constrained + 1.0) / spacing, np.round((constrained + 1.0) / spacing)
    )
    assert np.linalg.norm(constrained[AGENT]) <= agent_allowed
    assert np.linalg.norm(constrained[OBJECT]) <= object_allowed


def test_snap_to_arena_breaks_an_edge_tie_c4_equivariantly(config: SyntheticConfig) -> None:
    """A tie between valid edge lattice sites has the same selected orbit after every turn."""
    first_candidate = np.array([-0.765625, -0.078125], dtype=np.float64)
    second_candidate = np.array([-0.75, -0.09375], dtype=np.float64)
    midpoint = (first_candidate + second_candidate) / 2.0
    perpendicular = np.array(
        [-(second_candidate - first_candidate)[1], (second_candidate - first_candidate)[0]],
        dtype=np.float64,
    )
    perpendicular /= np.linalg.norm(perpendicular)
    allowed = config.arena_radius - config.agent_radius
    projection = np.dot(midpoint, perpendicular)
    tie_position = (
        midpoint
        + (-projection + np.sqrt(projection**2 + allowed**2 - np.dot(midpoint, midpoint)))
        * perpendicular
    )
    state = make_state(tie_position, tie_position)

    assert np.linalg.norm(snap(state, config)[AGENT]) > allowed
    assert np.linalg.norm(first_candidate) <= allowed
    assert np.linalg.norm(second_candidate) <= allowed
    np.testing.assert_allclose(
        np.sum((tie_position - first_candidate) ** 2),
        np.sum((tie_position - second_candidate) ** 2),
        atol=1e-15,
        rtol=0,
    )

    baseline = snap_to_arena(
        state,
        config,
        radii=(config.agent_radius, config.object_radius),
    )
    for k in range(4):
        rotated = snap_to_arena(
            rotate_state(state, k),
            config,
            radii=(config.agent_radius, config.object_radius),
        )
        assert np.array_equal(rotated, rotate_state(baseline, k))


@pytest.mark.parametrize("canvas_size", [3, 5, 7, 10])
def test_snap_to_arena_is_bitwise_c4_equivariant_on_nonbinary_lattices(canvas_size: int) -> None:
    """A centered lattice makes an edge projection commute bitwise for every C4 turn."""
    config = SyntheticConfig(canvas_size=canvas_size, agent_radius=0.0, object_radius=0.0)
    edge_state = make_state((config.arena_radius, 0.0), (config.arena_radius, 0.0))

    baseline = snap_to_arena(
        edge_state,
        config,
        radii=(config.agent_radius, config.object_radius),
    )
    for k in range(4):
        rotated = snap_to_arena(
            rotate_state(edge_state, k),
            config,
            radii=(config.agent_radius, config.object_radius),
        )
        assert np.array_equal(rotated, rotate_state(baseline, k))


def test_snap_to_arena_breaks_a_canvas_three_edge_tie_c4_equivariantly() -> None:
    """The non-binary canvas-three boundary tie keeps one exact C4 candidate orbit."""
    config = SyntheticConfig(canvas_size=3)
    allowed = config.arena_radius - config.agent_radius
    tie_position = -allowed * np.array([1.0, 1.0], dtype=np.float64) / np.sqrt(2.0)
    first_candidate = np.array([-2.0 / 3.0, -1.0 / 3.0], dtype=np.float64)
    second_candidate = np.array([-1.0 / 3.0, -2.0 / 3.0], dtype=np.float64)
    state = make_state(tie_position, tie_position)

    assert np.linalg.norm(snap(state, config)[AGENT]) > allowed
    np.testing.assert_allclose(
        np.sum((tie_position - first_candidate) ** 2),
        np.sum((tie_position - second_candidate) ** 2),
        atol=1e-15,
        rtol=0,
    )

    baseline = snap_to_arena(
        state,
        config,
        radii=(config.agent_radius, config.object_radius),
    )
    for k in range(4):
        rotated = snap_to_arena(
            rotate_state(state, k),
            config,
            radii=(config.agent_radius, config.object_radius),
        )
        assert np.array_equal(rotated, rotate_state(baseline, k))


@pytest.mark.parametrize("canvas_size", [3, 5, 7, 10, 16, 64])
def test_snap_to_arena_is_bitwise_c4_equivariant_across_valid_canvas_sizes(
    canvas_size: int,
) -> None:
    """Independent edge and interior samples cover binary and non-binary valid lattices."""
    config = SyntheticConfig(canvas_size=canvas_size)
    rng = np.random.default_rng(canvas_size)
    states = [
        make_state((config.arena_radius, 0.0), (0.0, config.arena_radius)),
        make_state((-config.arena_radius, 0.0), (0.0, -config.arena_radius)),
    ]
    states.extend(
        make_state(
            rng.uniform(-config.arena_radius, config.arena_radius, size=2),
            rng.uniform(-config.arena_radius, config.arena_radius, size=2),
        )
        for _ in range(25)
    )

    for state in states:
        baseline = snap_to_arena(
            state,
            config,
            radii=(config.agent_radius, config.object_radius),
        )
        for k in range(4):
            rotated = snap_to_arena(
                rotate_state(state, k),
                config,
                radii=(config.agent_radius, config.object_radius),
            )
            assert np.array_equal(rotated, rotate_state(baseline, k))


# ---------------------------------------------------------------------------
# Push rule: the object moves along the contact normal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "object_offset_from_agent_next",
    [
        pytest.param(np.array([0.13, 0.0]), id="overlap-along-the-direction-of-motion"),
        pytest.param(np.array([0.05, 0.10]), id="overlap-perpendicular-to-the-direction-of-motion"),
    ],
)
def test_push_moves_the_object_along_the_contact_normal(
    config: SyntheticConfig, object_offset_from_agent_next: np.ndarray
) -> None:
    agent = np.array([0.0, 0.0], dtype=np.float64)
    action = np.array([config.max_speed, 0.0], dtype=np.float64)
    agent_next = agent + action
    obj = agent_next + object_offset_from_agent_next

    contact_distance = config.agent_radius + config.object_radius
    assert np.linalg.norm(obj - agent_next) < contact_distance, "fixture must actually overlap"

    next_state = step_state(make_state(agent, obj), action, config)
    agent_result, object_result = next_state[AGENT], next_state[OBJECT]

    expected_object = _expected_push(agent_result, obj, config)
    np.testing.assert_allclose(object_result, expected_object, atol=1e-9)

    # The push resolves the overlap exactly (the discs become tangent, not merely closer).
    assert np.linalg.norm(object_result - agent_result) == pytest.approx(contact_distance, abs=1e-9)

    # The agent's own motion is unaffected by the push it causes.
    np.testing.assert_allclose(agent_result, agent_next, atol=1e-9)


def test_no_push_when_discs_do_not_overlap(config: SyntheticConfig) -> None:
    agent = np.array([0.0, 0.0], dtype=np.float64)
    action = np.array([config.max_speed, 0.0], dtype=np.float64)
    obj = np.array([0.5, 0.5], dtype=np.float64)  # far from the agent's path

    next_state = step_state(make_state(agent, obj), action, config)

    np.testing.assert_allclose(next_state[OBJECT], obj, atol=1e-12)


# ---------------------------------------------------------------------------
# Arena clipping keeps discs inside
# ---------------------------------------------------------------------------


def test_clip_to_arena_leaves_interior_positions_unchanged(config: SyntheticConfig) -> None:
    position = np.array([0.10, -0.20], dtype=np.float64)

    clipped = clip_to_arena(position, config.agent_radius, config)

    assert np.array_equal(clipped, position)


def test_clip_to_arena_projects_exterior_positions_onto_the_boundary(
    config: SyntheticConfig,
) -> None:
    rng = np.random.default_rng(3)
    radius = config.agent_radius
    allowed = config.arena_radius - radius

    for _ in range(20):
        direction = rng.normal(size=2)
        direction /= np.linalg.norm(direction)
        far_position = direction * (config.arena_radius + 5.0)

        clipped = clip_to_arena(far_position, radius, config)

        assert np.linalg.norm(clipped) == pytest.approx(allowed, abs=1e-9)
        np.testing.assert_allclose(clipped / np.linalg.norm(clipped), direction, atol=1e-9)


def test_step_state_keeps_both_discs_inside_the_arena(config: SyntheticConfig) -> None:
    rng = np.random.default_rng(4)
    agent_allowed = config.arena_radius - config.agent_radius
    object_allowed = config.arena_radius - config.object_radius

    for _ in range(50):
        direction = rng.normal(size=2)
        direction /= np.linalg.norm(direction)
        agent = direction * (config.arena_radius - config.agent_radius - 0.001)
        obj = -direction * (config.arena_radius - config.object_radius - 0.001)
        action = direction * config.max_speed * 5.0  # well beyond max_speed and the wall

        next_state = step_state(make_state(agent, obj), action, config)

        assert np.linalg.norm(next_state[AGENT]) <= agent_allowed + 1e-9
        assert np.linalg.norm(next_state[OBJECT]) <= object_allowed + 1e-9
