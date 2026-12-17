"""The analytic oracle for the push world.

Moves the agent to the push point behind the object, then pushes it toward the goal, subject
to the configured speed limit. Succeeds in at least 190 of 200 seeded episodes (spec
requirement "Oracle solves the task"). Implements task 3.4 of the change
`add-synthetic-fixture`: `oracle_action(state, goal_state, config)`.

The oracle is a greedy controller, re-evaluated fresh on every call (it holds no state of its
own beyond `state`/`goal_state`/`config`), navigating around the object rather than through it:

1. The push point is the point on the object's far side from the goal, at exactly the contact
   distance (`config.agent_radius + config.object_radius`) from the object's center. Standing
   there and continuing straight through the object drives it toward the goal, by the same
   contact-normal kinematics as `dynamics._push_object`.
2. A straight line from the agent to the push point crosses the object whenever the agent
   starts on the wrong side (for instance, already between the object and the goal): the
   object then sits directly on the shortest path, and driving at the push point would first
   shove the object *away* from the goal. The oracle instead treats a small disc of radius
   `config.agent_radius + config.object_radius + config.max_speed / 2` around the object as an
   obstacle: while the agent is outside it, it computes the tangent line from the agent to that
   disc and aims along whichever tangent curls toward the push point, walking around the object
   without ever crossing it (a standard external-tangent detour around a circular obstacle).
   Once the object is no longer in the way, it aims straight at the push point.
3. Inside that disc, the agent is close enough to line up the final approach directly: while
   more than a half-step's worth of speed from the push point it closes the remaining gap; once
   within that, it pushes straight through the object toward the goal at `config.max_speed`.

The standoff distance (half a step) is a deliberate compromise: a bigger one wastes travel
going further around than necessary; a vanishing one (approaching the object's true contact
radius) shrinks the tangent's turning angle to nothing near the boundary, so the agent barely
turns per step and stalls circling the object instead of committing to the final approach.

When the object is already at the goal (within floating-point precision), the push direction
is the zero vector, so the oracle commands zero velocity rather than a spurious push. Every
branch below is bounded by construction to a vector of norm at most `config.max_speed`.
"""

import numpy as np

from worldmodel_dx.synthetic.config import SyntheticConfig

_AGENT = slice(0, 2)
_OBJECT = slice(2, 4)

_ZERO_TOLERANCE = 1e-9


def _rotate(vector: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a 2D vector counterclockwise by `angle` radians (arbitrary angle, not a quarter
    turn: this is the oracle's own tangent-following geometry, unrelated to the exact
    quarter-turn symmetry of `dynamics.rotate_state`)."""
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    return np.array(
        [cos_a * vector[0] - sin_a * vector[1], sin_a * vector[0] + cos_a * vector[1]],
        dtype=np.float64,
    )


def oracle_action(state: np.ndarray, goal_state: np.ndarray, config: SyntheticConfig) -> np.ndarray:
    """Return the oracle's commanded velocity for `state` given `goal_state`.

    `state` and `goal_state` are `dynamics.py`'s four-vector layout
    (`[agent_x, agent_y, object_x, object_y]`). The returned action has norm at most
    `config.max_speed`.
    """
    state = np.asarray(state, dtype=np.float64)
    goal_state = np.asarray(goal_state, dtype=np.float64)

    agent = state[_AGENT]
    obj = state[_OBJECT]
    goal_object = goal_state[_OBJECT]

    to_goal = goal_object - obj
    goal_distance = np.linalg.norm(to_goal)
    if goal_distance <= _ZERO_TOLERANCE:
        # Already at the goal: no push direction is defined, so command nothing rather than a
        # spurious push.
        return np.zeros(2, dtype=np.float64)
    push_direction = to_goal / goal_distance
    behind_direction = -push_direction

    contact_distance = config.agent_radius + config.object_radius
    standoff = config.max_speed / 2.0
    obstacle_radius = contact_distance + standoff

    agent_to_object = agent - obj
    distance_to_object = np.linalg.norm(agent_to_object)

    if distance_to_object <= obstacle_radius:
        # Inside the standoff disc: line up the final approach to the exact push point, then
        # push through the object once there.
        push_point = obj + behind_direction * contact_distance
        to_push_point = push_point - agent
        push_point_distance = np.linalg.norm(to_push_point)
        if push_point_distance <= standoff:
            return push_direction * config.max_speed
        if push_point_distance > config.max_speed:
            return (to_push_point / push_point_distance) * config.max_speed
        return to_push_point

    # Outside the standoff disc: aim at the push point directly when the object is not in the
    # way, otherwise follow the tangent to the standoff disc that curls toward it.
    bearing = agent_to_object / distance_to_object
    cross = bearing[0] * behind_direction[1] - bearing[1] * behind_direction[0]
    dot = np.clip(np.dot(bearing, behind_direction), -1.0, 1.0)
    bearing_offset = np.arctan2(cross, dot)  # signed angle from `bearing` to `behind_direction`

    visibility_half_angle = np.arccos(np.clip(obstacle_radius / distance_to_object, -1.0, 1.0))
    if abs(bearing_offset) <= visibility_half_angle:
        target = obj + behind_direction * contact_distance
    else:
        turn_sign = 1.0 if bearing_offset > 0.0 else -1.0
        tangent_bearing = _rotate(bearing, turn_sign * visibility_half_angle)
        target = obj + tangent_bearing * obstacle_radius

    to_target = target - agent
    target_distance = np.linalg.norm(to_target)
    if target_distance > config.max_speed:
        return (to_target / target_distance) * config.max_speed
    return to_target
