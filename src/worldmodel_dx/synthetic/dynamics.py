"""Pure state-transition functions for the push world.

Shared by `world.py` (the environment step) and `model.py` (the `perfect`/`exact` predictor),
so the physics used to score plans and the physics used to generate them can never drift apart
(design decision 7). Populated by task 2.2 of the change `add-synthetic-fixture`: `step_state`,
`snap` (half-pixel lattice), `rotate_state` and `rotate_action` (integer matrices for quarter
turns, float matrices for arbitrary angles), `clip_to_arena`.

State and action layout (pinned by `tests/synthetic/test_dynamics.py`):

    state  = [agent_x, agent_y, object_x, object_y], float64, shape (4,).
             Positions are in canvas half-extent units, the arena centered at the origin.
    action = [vx, vy], float64, shape (2,): a commanded agent velocity, clipped to
             `config.max_speed` before it moves the agent (design decision 2).

A quarter turn (`k=1`) rotates a 2D vector `(x, y)` to `(-y, x)`, counterclockwise, about the
origin, using the exact integer swap-and-negate matrix (design decision 5), never sine and
cosine, so quarter-turn composition is exact to floating-point rounding rather than merely
within tolerance. `k` counts quarter turns and is taken mod 4 for `rotate_state`/`rotate_action`;
an arbitrary (non-quarter-turn) angle uses the float rotation matrix instead.
"""

import numpy as np

_AGENT = slice(0, 2)
_OBJECT = slice(2, 4)

# Integer swap-and-negate matrices for a k-quarter-turn CCW rotation about the origin,
# k = 0, 1, 2, 3. Exact: no sine/cosine, so composition holds to floating-point rounding.
_QUARTER_TURN_MATRICES = (
    np.array([[1, 0], [0, 1]], dtype=np.float64),
    np.array([[0, -1], [1, 0]], dtype=np.float64),
    np.array([[-1, 0], [0, -1]], dtype=np.float64),
    np.array([[0, 1], [-1, 0]], dtype=np.float64),
)


def rotation_matrix(angle_radians: float) -> np.ndarray:
    """Return the 2x2 CCW rotation matrix for an arbitrary angle, in radians.

    Used for state-level rotation tests at any angle (design decision 3); not exact on
    pixels the way `rotate_state`/`rotate_action` (quarter turns only) are.
    """
    cos_a = np.cos(angle_radians)
    sin_a = np.sin(angle_radians)
    return np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)


def rotate_state(state: np.ndarray, k: int) -> np.ndarray:
    """Rotate agent and object positions by `k` quarter turns about the arena center.

    `k` is taken mod 4 and uses the exact integer rotation matrix, so four applications
    return the identity bitwise.
    """
    matrix = _QUARTER_TURN_MATRICES[k % 4]
    rotated = np.asarray(state, dtype=np.float64).copy()
    rotated[_AGENT] = matrix @ rotated[_AGENT]
    rotated[_OBJECT] = matrix @ rotated[_OBJECT]
    return rotated


def rotate_action(action: np.ndarray, k: int) -> np.ndarray:
    """Rotate a velocity action by `k` quarter turns, with the same exact matrix as state."""
    matrix = _QUARTER_TURN_MATRICES[k % 4]
    return matrix @ np.asarray(action, dtype=np.float64)


def snap(state: np.ndarray, config) -> np.ndarray:
    """Snap a state onto the half-pixel lattice of pixel centers and corners.

    The canvas spans [-1, 1] on each axis with `config.canvas_size` pixels per side, so the
    lattice spacing is `1 / canvas_size` (design decision 3). Snapping is idempotent and
    invariant under quarter turns about the arena center, since the lattice itself is.
    """
    spacing = 1.0 / config.canvas_size
    snapped = np.round((np.asarray(state, dtype=np.float64) + 1.0) / spacing) * spacing - 1.0
    return snapped


def _nearest_lattice_position_in_arena(position: np.ndarray, radius: float, config) -> np.ndarray:
    """Return the nearest valid lattice point to a clipped disc center.

    `snap` intentionally remains an unconstrained lattice operation. This helper is the
    reported-state projection used after continuous dynamics: it first preserves the continuous
    arena semantics with `clip_to_arena`, then changes only an edge position whose ordinary snap
    would leave the disc outside the arena. It represents that ordinary snap and every candidate
    as a centered integer index divided by the canvas size, so opposite coordinates are exact
    IEEE negations even when the spacing is not binary. Ties are resolved by distance, then the
    candidate's dot product and oriented cross product with the clipped position. Those quantities
    are invariant under a common quarter turn, so the selected tie orbit commutes with C4.
    """
    clipped = clip_to_arena(position, radius, config)
    canvas_size = config.canvas_size
    ordinary_indices = np.rint((clipped + 1.0) * canvas_size).astype(np.int64) - canvas_size
    ordinary = ordinary_indices.astype(np.float64) / canvas_size
    allowed = config.arena_radius - radius
    if np.linalg.norm(ordinary) <= allowed:
        return ordinary

    indices = np.arange(-canvas_size, canvas_size + 1, dtype=np.int64)
    x_indices, y_indices = np.meshgrid(indices, indices, indexing="ij")
    x_coordinates = x_indices.astype(np.float64) / canvas_size
    y_coordinates = y_indices.astype(np.float64) / canvas_size
    candidates = np.column_stack((x_coordinates.ravel(), y_coordinates.ravel()))
    candidates = candidates[np.linalg.norm(candidates, axis=1) <= allowed]

    deltas = candidates - clipped
    distances_squared = np.einsum("ij,ij->i", deltas, deltas)
    dot_products = candidates @ clipped
    cross_products = clipped[0] * candidates[:, 1] - clipped[1] * candidates[:, 0]
    index = np.lexsort((cross_products, -dot_products, distances_squared))[0]
    return candidates[index].copy()


def snap_to_arena(state: np.ndarray, config, *, radii: tuple[float, float]) -> np.ndarray:
    """Snap positions to their nearest radius-valid lattice sites.

    This reported-state projection is separate from `snap` and continuous `step_state`, so
    callers that need their unconstrained semantics retain them. `radii` supplies the agent and
    second-position disc radii, letting world state and goal state use their distinct bounds.
    """
    state = np.asarray(state, dtype=np.float64)
    constrained = np.empty_like(state)
    constrained[_AGENT] = _nearest_lattice_position_in_arena(state[_AGENT], radii[0], config)
    constrained[_OBJECT] = _nearest_lattice_position_in_arena(state[_OBJECT], radii[1], config)
    return constrained


def clip_to_arena(position: np.ndarray, radius: float, config) -> np.ndarray:
    """Project a disc's center back inside the circular arena if it would poke out.

    Keeps `position` within `config.arena_radius - radius` of the origin, along the same
    direction from the origin, leaving interior positions unchanged.
    """
    position = np.asarray(position, dtype=np.float64)
    allowed = config.arena_radius - radius
    distance = np.linalg.norm(position)
    if distance <= allowed:
        return position.copy()
    return position * (allowed / distance)


def _push_object(agent_next: np.ndarray, object_position: np.ndarray, config) -> np.ndarray:
    """Kinematic push: move the object along the contact normal to resolve overlap.

    When the agent disc (at its new position) overlaps the object disc, the object is
    pushed away from the agent, along the line between their centers, by exactly the
    penetration depth, so the discs end up tangent (design decision 2).
    """
    contact_distance = config.agent_radius + config.object_radius
    delta = object_position - agent_next
    distance = np.linalg.norm(delta)
    if distance >= contact_distance:
        return object_position.copy()
    if distance == 0.0:
        # Degenerate: centers coincide, no well-defined normal. Push along the x axis.
        normal = np.array([1.0, 0.0], dtype=np.float64)
    else:
        normal = delta / distance
    penetration = contact_distance - distance
    return object_position + penetration * normal


def step_state(state: np.ndarray, action: np.ndarray, config) -> np.ndarray:
    """Advance the world one step: move the agent, clip it, push the object, clip it.

    Pure function: does not mutate `state` or `action`. The agent moves by `action`
    clipped to `config.max_speed`, then is clipped to stay inside the arena (it cannot
    push through the wall); if the agent's resulting position overlaps the object, the
    object is pushed along the contact normal by the penetration depth and is itself
    clipped to stay inside the arena.

    This is "the continuous dynamics function" of design decision 3: it does not snap
    onto the half-pixel lattice. Callers that need the lattice-snapped state (the world's
    reported `state`, per design decision 3) apply `snap` to the result themselves; a
    caller that wants continuous positions for state-level tests at any angle uses this
    function directly.
    """
    state = np.asarray(state, dtype=np.float64)
    action = np.asarray(action, dtype=np.float64)

    agent = state[_AGENT]
    obj = state[_OBJECT]

    speed = np.linalg.norm(action)
    if speed > config.max_speed:
        velocity = action * (config.max_speed / speed)
    else:
        velocity = action

    agent_next = clip_to_arena(agent + velocity, config.agent_radius, config)
    object_next = clip_to_arena(_push_object(agent_next, obj, config), config.object_radius, config)

    return np.concatenate([agent_next, object_next])
