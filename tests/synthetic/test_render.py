"""Tests for `worldmodel_dx.synthetic.render` (task 2.3 of `add-synthetic-fixture`).

These tests pin the contract of `render.py`, which does not exist yet (task 2.4):

    render_state(state, goal_position, config) -> np.ndarray
        `state` is the dynamics 4-vector [agent_x, agent_y, object_x, object_y] (the same
        layout `tests/synthetic/test_dynamics.py` pins for `dynamics.py`). `goal_position`
        is a 2-vector, the canvas position of the blue goal marker (design decision 4);
        it is independent of `state` so a caller can render the `goal` info key by putting
        the object at the goal position and the agent at its reset position, with the
        marker at that same goal position (the marker and the object then coincide).
        Returns pixels of shape (config.canvas_size, config.canvas_size, 3), dtype uint8:
        channel 0 is the agent (red), channel 1 the object (green), channel 2 the goal
        marker (blue) — one entity per channel, no occlusion, additive (design decision 4).
        A pixel is "on" (nonzero) in a channel iff that pixel's center lies within the
        corresponding entity's disc radius, tested in canvas coordinates.

    rotate_pixels(pixels, k) -> np.ndarray
        The pixel-space transform matching a `k`-quarter-turn CCW rotation of `state` and
        `goal_position` about the arena center (`dynamics.rotate_state`/`rotate_action`).
        `render_state(rotate(state, k), rotate(goal, k), config)` must equal
        `rotate_pixels(render_state(state, goal, config), k)` bitwise, for every k; this
        test pins that relationship without prescribing which array axis carries which
        canvas axis or which `np.rot90` sign implements it — design decision 4 leaves that
        internal convention to whichever choice makes the two functions agree (design's
        risk note: "the implementer changes one sign until it passes").

    channel_centroids(pixels) -> np.ndarray
        Shape (3, 2): the canvas-coordinate (x, y) mass centroid of each channel's mask,
        in the same [agent, object, goal] channel order as `render_state`. Pure function
        of the pixel array (canvas_size is read from its shape); does not need `config`.

Design decision 3 (the half-pixel lattice) makes the centroid exact, rather than exact up
to rasterization, only when the entity's position is snapped onto that lattice first
(`dynamics.snap`); this file snaps before checking centroids, exactly as the spec's
"State recoverable from pixels" requirement expects, and checks the raw (unsnapped) case
only for the rotation-commutation and edge-clearance properties, which hold regardless.
"""

import numpy as np
import pytest

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.dynamics import rotate_action, rotate_state, snap
from worldmodel_dx.synthetic.render import channel_centroids, render_state, rotate_pixels

AGENT_CHANNEL = 0
OBJECT_CHANNEL = 1
GOAL_CHANNEL = 2

# Far enough from the canvas [-1, 1] x [-1, 1] that no disc centered here, of any radius
# used by these tests, rasterizes a single pixel — used to render one entity "alone" so
# its channel can be compared against the same entity rendered next to another one.
_FAR_AWAY = np.array([3.0, 3.0], dtype=np.float64)


@pytest.fixture
def config() -> SyntheticConfig:
    return SyntheticConfig()


def make_state(agent_xy, object_xy) -> np.ndarray:
    return np.array([*agent_xy, *object_xy], dtype=np.float64)


def render(state: np.ndarray, goal_position: np.ndarray, config: SyntheticConfig) -> np.ndarray:
    pixels = render_state(state, goal_position, config)
    assert pixels.shape == (config.canvas_size, config.canvas_size, 3)
    assert pixels.dtype == np.uint8
    return pixels


# ---------------------------------------------------------------------------
# Bitwise quarter-turn commutation
# ---------------------------------------------------------------------------


def test_pixels_commute_with_quarter_turn_rotation(config: SyntheticConfig) -> None:
    rng = np.random.default_rng(0)
    n_states = 20

    for _ in range(n_states):
        agent = rng.uniform(-0.3, 0.3, size=2)
        obj = rng.uniform(-0.3, 0.3, size=2)
        goal = rng.uniform(-0.3, 0.3, size=2)
        state = make_state(agent, obj)

        direct = render(state, goal, config)
        for k in range(4):
            rotated_then_rendered = render(rotate_state(state, k), rotate_action(goal, k), config)
            rendered_then_rotated = rotate_pixels(direct, k)
            assert np.array_equal(rotated_then_rendered, rendered_then_rotated), (
                f"render/rotate mismatch at k={k}"
            )


def test_four_quarter_turns_of_pixels_is_the_identity(config: SyntheticConfig) -> None:
    state = make_state((0.10, -0.20), (0.30, 0.15))
    pixels = render(state, np.array([-0.1, 0.4]), config)

    assert np.array_equal(rotate_pixels(pixels, 0), pixels)
    assert np.array_equal(rotate_pixels(pixels, 4), pixels)


# ---------------------------------------------------------------------------
# Channel separation under overlap (no occlusion)
# ---------------------------------------------------------------------------


def test_agent_channel_is_unaffected_by_an_overlapping_object(config: SyntheticConfig) -> None:
    shared_position = np.array([0.05, -0.05], dtype=np.float64)

    agent_alone = render(make_state(shared_position, _FAR_AWAY), _FAR_AWAY, config)
    overlapping = render(make_state(shared_position, shared_position), _FAR_AWAY, config)

    assert np.array_equal(overlapping[..., AGENT_CHANNEL], agent_alone[..., AGENT_CHANNEL])
    assert overlapping[..., AGENT_CHANNEL].any(), "fixture must actually draw the agent"


def test_object_channel_is_unaffected_by_an_overlapping_agent(config: SyntheticConfig) -> None:
    shared_position = np.array([0.05, -0.05], dtype=np.float64)

    object_alone = render(make_state(_FAR_AWAY, shared_position), _FAR_AWAY, config)
    overlapping = render(make_state(shared_position, shared_position), _FAR_AWAY, config)

    assert np.array_equal(overlapping[..., OBJECT_CHANNEL], object_alone[..., OBJECT_CHANNEL])
    assert overlapping[..., OBJECT_CHANNEL].any(), "fixture must actually draw the object"


def test_object_and_goal_channels_are_unaffected_by_coinciding(config: SyntheticConfig) -> None:
    # The "goal" info image renders the object at the goal position with the marker at the
    # same place (design decision 4): green and blue then coincide exactly.
    shared_position = np.array([0.2, 0.2], dtype=np.float64)

    object_alone = render(make_state(_FAR_AWAY, shared_position), _FAR_AWAY, config)
    goal_alone = render(make_state(_FAR_AWAY, _FAR_AWAY), shared_position, config)
    coinciding = render(make_state(_FAR_AWAY, shared_position), shared_position, config)

    assert np.array_equal(coinciding[..., OBJECT_CHANNEL], object_alone[..., OBJECT_CHANNEL])
    assert np.array_equal(coinciding[..., GOAL_CHANNEL], goal_alone[..., GOAL_CHANNEL])
    assert coinciding[..., OBJECT_CHANNEL].any()
    assert coinciding[..., GOAL_CHANNEL].any()


def test_agent_and_object_masks_are_pixel_identical_when_radii_match_and_positions_coincide(
    config: SyntheticConfig,
) -> None:
    # agent_radius == object_radius by default, so at a shared position their two channels
    # must light up exactly the same set of pixels — a direct, hard check of "no occlusion".
    assert config.agent_radius == config.object_radius
    shared_position = np.array([-0.1, 0.25], dtype=np.float64)

    pixels = render(make_state(shared_position, shared_position), _FAR_AWAY, config)

    assert np.array_equal(pixels[..., AGENT_CHANNEL], pixels[..., OBJECT_CHANNEL])


# ---------------------------------------------------------------------------
# Centroid equals position within 1e-6 on the lattice
# ---------------------------------------------------------------------------


def test_centroids_equal_positions_on_the_lattice(config: SyntheticConfig) -> None:
    rng = np.random.default_rng(1)
    agent = snap(rng.uniform(-0.4, 0.4, size=2), config)
    obj = snap(rng.uniform(-0.4, 0.4, size=2), config)
    goal = snap(rng.uniform(-0.4, 0.4, size=2), config)

    pixels = render(make_state(agent, obj), goal, config)
    centroids = channel_centroids(pixels)

    assert centroids.shape == (3, 2)
    np.testing.assert_allclose(centroids[AGENT_CHANNEL], agent, atol=1e-6)
    np.testing.assert_allclose(centroids[OBJECT_CHANNEL], obj, atol=1e-6)
    np.testing.assert_allclose(centroids[GOAL_CHANNEL], goal, atol=1e-6)


def test_centroids_equal_positions_on_the_lattice_under_overlap(config: SyntheticConfig) -> None:
    # Spec scenario "Centroids equal positions": a state with overlapping agent and object.
    rng = np.random.default_rng(2)
    shared = snap(rng.uniform(-0.4, 0.4, size=2), config)
    goal = snap(rng.uniform(-0.4, 0.4, size=2), config)

    pixels = render(make_state(shared, shared), goal, config)
    centroids = channel_centroids(pixels)

    np.testing.assert_allclose(centroids[AGENT_CHANNEL], shared, atol=1e-6)
    np.testing.assert_allclose(centroids[OBJECT_CHANNEL], shared, atol=1e-6)
    np.testing.assert_allclose(centroids[GOAL_CHANNEL], goal, atol=1e-6)


# ---------------------------------------------------------------------------
# Discs never touch the canvas edge
# ---------------------------------------------------------------------------


def _outer_ring_is_empty(pixels: np.ndarray, channel: int) -> bool:
    mask = pixels[..., channel]
    return not (mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())


@pytest.mark.parametrize(
    "direction",
    [
        pytest.param(np.array([1.0, 0.0]), id="+x"),
        pytest.param(np.array([-1.0, 0.0]), id="-x"),
        pytest.param(np.array([0.0, 1.0]), id="+y"),
        pytest.param(np.array([0.0, -1.0]), id="-y"),
        pytest.param(np.array([0.6, 0.8]), id="diagonal"),
    ],
)
def test_discs_never_touch_the_canvas_edge(config: SyntheticConfig, direction: np.ndarray) -> None:
    # Design decision 5: arena_radius + disc_radius < 1, so a disc whose center sits at the
    # farthest position `set_state`/`step_state` ever allow (arena_radius - radius from the
    # origin) still has margin before the canvas boundary at +-1.
    unit = direction / np.linalg.norm(direction)

    agent_far = unit * (config.arena_radius - config.agent_radius)
    object_far = -unit * (config.arena_radius - config.object_radius)
    goal_far = unit * (config.arena_radius - config.goal_radius)

    pixels = render(make_state(agent_far, object_far), goal_far, config)

    assert _outer_ring_is_empty(pixels, AGENT_CHANNEL)
    assert _outer_ring_is_empty(pixels, OBJECT_CHANNEL)
    assert _outer_ring_is_empty(pixels, GOAL_CHANNEL)
    # Each disc is still actually drawn somewhere, so an empty ring is not a vacuous pass.
    assert pixels[..., AGENT_CHANNEL].any()
    assert pixels[..., OBJECT_CHANNEL].any()
    assert pixels[..., GOAL_CHANNEL].any()
