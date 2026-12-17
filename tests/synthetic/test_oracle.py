"""Tests for `worldmodel_dx.synthetic.oracle` (task 3.3 of `add-synthetic-fixture`).

Pins the not-yet-implemented contract of `oracle.py` (task 3.4):

    def oracle_action(
        state: np.ndarray, goal_state: np.ndarray, config: SyntheticConfig
    ) -> np.ndarray: ...

`state` and `goal_state` are `dynamics.py`'s four-vector layout
(`[agent_x, agent_y, object_x, object_y]`); the oracle moves the agent to the push point behind
the object (the point on the object's far side from the goal, at contact distance), then pushes
the object toward the goal object position, always subject to `config.max_speed` (design.md task
3.4: "move to the push point behind the object, then push toward the goal").

Covers both clauses of the spec's "Oracle solves the task" requirement and this task's own
"respects the speed limit" clause:

- Driving `PushWorld` with `oracle_action` for up to `config.max_steps` steps per episode,
  seeds 0 to 199, succeeds (terminates) in at least 190 of the 200 episodes.
- `oracle_action` never returns a velocity whose norm exceeds `config.max_speed`, checked along
  every step of every seeded episode above, on a battery of hand-picked edge-case state/goal
  pairs (agent already at the push point, object already at the goal, agent and object
  coincident), and on random state/goal pairs independent of any episode rollout.
"""

import numpy as np
import pytest

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.oracle import oracle_action
from worldmodel_dx.synthetic.world import PushWorld

N_EPISODES = 200
MIN_SUCCESSES = 190
SPEED_TOLERANCE = 1e-9


def make_state(agent_xy, object_xy) -> np.ndarray:
    return np.array([*agent_xy, *object_xy], dtype=np.float64)


def _run_episode(
    world: PushWorld, config: SyntheticConfig, seed: int
) -> tuple[bool, list[np.ndarray]]:
    """Drive one episode with the oracle from a fresh reset; return (succeeded, actions taken)."""
    _obs, info = world.reset(seed=seed)
    actions: list[np.ndarray] = []
    for _ in range(config.max_steps):
        state = info["state"].astype(np.float64)
        goal_state = info["goal_state"].astype(np.float64)
        action = np.asarray(oracle_action(state, goal_state, config), dtype=np.float64)
        actions.append(action)

        _obs, _reward, terminated, truncated, info = world.step(action)
        if terminated:
            return True, actions
        if truncated:
            return False, actions
    return False, actions


@pytest.fixture
def config() -> SyntheticConfig:
    return SyntheticConfig()


# ---------------------------------------------------------------------------
# Oracle success rate
# ---------------------------------------------------------------------------


def test_oracle_succeeds_in_at_least_190_of_200_seeded_episodes(config: SyntheticConfig) -> None:
    world = PushWorld(config)
    successes = 0
    for seed in range(N_EPISODES):
        succeeded, _actions = _run_episode(world, config, seed)
        successes += int(succeeded)

    assert successes >= MIN_SUCCESSES, (
        f"oracle succeeded in only {successes}/{N_EPISODES} seeded episodes, "
        f"need at least {MIN_SUCCESSES}"
    )


# ---------------------------------------------------------------------------
# Speed limit: along seeded episode rollouts
# ---------------------------------------------------------------------------


def test_oracle_action_respects_the_speed_limit_across_seeded_episodes(
    config: SyntheticConfig,
) -> None:
    world = PushWorld(config)
    for seed in range(N_EPISODES):
        _succeeded, actions = _run_episode(world, config, seed)
        for step_index, action in enumerate(actions):
            speed = np.linalg.norm(action)
            assert speed <= config.max_speed + SPEED_TOLERANCE, (
                f"seed {seed}, step {step_index}: oracle action speed {speed} "
                f"exceeds max_speed {config.max_speed}"
            )


# ---------------------------------------------------------------------------
# Speed limit: hand-picked edge-case configurations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "state, goal_state",
    [
        # Agent far from the push point behind the object: the oracle must clip toward the
        # push point, not overshoot it in one step.
        (make_state((0.5, 0.5), (0.0, 0.0)), make_state((0.5, 0.5), (-0.4, -0.4))),
        # Agent already at the push point (behind the object, opposite the goal): the oracle
        # pushes, still clipped to max_speed.
        (make_state((0.08, 0.0), (0.0, 0.0)), make_state((0.08, 0.0), (0.4, 0.0))),
        # Object already at the goal: any residual command must still respect the limit.
        (make_state((0.1, 0.1), (0.3, 0.3)), make_state((0.1, 0.1), (0.3, 0.3))),
        # Agent and object at (numerically) the same position: a degenerate push direction
        # must not blow up the commanded speed.
        (make_state((0.0, 0.0), (0.0, 0.0)), make_state((0.0, 0.0), (0.5, 0.5))),
    ],
)
def test_oracle_action_respects_the_speed_limit_on_edge_case_configurations(
    config: SyntheticConfig, state: np.ndarray, goal_state: np.ndarray
) -> None:
    action = np.asarray(oracle_action(state, goal_state, config), dtype=np.float64)
    speed = np.linalg.norm(action)
    assert speed <= config.max_speed + SPEED_TOLERANCE


# ---------------------------------------------------------------------------
# Speed limit: random configurations, independent of any episode rollout
# ---------------------------------------------------------------------------


def test_oracle_action_respects_the_speed_limit_on_random_configurations(
    config: SyntheticConfig,
) -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        agent = rng.uniform(-0.6, 0.6, size=2)
        obj = rng.uniform(-0.6, 0.6, size=2)
        goal_object = rng.uniform(-0.6, 0.6, size=2)
        state = make_state(agent, obj)
        goal_state = make_state(agent, goal_object)

        action = np.asarray(oracle_action(state, goal_state, config), dtype=np.float64)
        speed = np.linalg.norm(action)
        assert speed <= config.max_speed + SPEED_TOLERANCE
