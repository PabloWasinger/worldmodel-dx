"""Contract tests for the environment adapter.

Parametrized over the adapters the change and `add-env-capabilities` ship (`env_case`, below):

    "synthetic": `SyntheticWorldAdapter` wrapping the `synthetic_world` fixture's `PushWorld`
                 (`tests/conftest.py`) -- exact quarter-turn symmetries (`rotate_state`,
                 `rotate_action`, `rotate_pixels` all use the integer swap-and-negate matrix,
                 `dynamics.py`) and an analytic oracle (`oracle.py`).
    "pusht":     `PushTAdapter` over stable-worldmodel's `PushT` (registered as `swm/PushT-v1`),
                 rendered at 64 px. Pygame rasterization is not exactly rotation-equivariant to
                 the pixel (design decision 6), so its rendering-commutes-with-rotation test
                 uses a mean absolute pixel error bound instead of bitwise equality, and it has
                 no analytic oracle: `simulate` is its planning primitive instead (decision 3).
    "reacher":   `ReacherAdapter` over swm's `swm/ReacherDMControl-v0`, rendered at 64 px
                 (`add-env-capabilities` task 4.1). Declares no `Symmetric`, so the quarter-turn
                 tests skip it via `requires_capability`. It does declare `OraclePolicy` (an
                 analytic PD oracle, task 4.2), exercised in
                 `tests/core/test_dmcontrol_adapter.py::test_oracle_solves_seeded_tasks` rather
                 than by the synthetic/PushT-only oracle tests below.

`EnvCase` carries what differs between the two adapters (the action range to sample from, the
expected `state_layout` where the spec pins it, the rotation tolerance, the hand-built
boundary states) so the shared test bodies stay adapter-agnostic. The boundary states and the
oracle test are the two places that stay adapter-specific: PushT's threshold is pinned exactly
(`POS_THRESHOLD`/`ANGLE_THRESHOLD`, ported unchanged from the origin's `simstate.is_success`,
design decision 4), while the fixture's `success_tolerance` is not pinned to a strict or
non-strict comparison. The fixture and Reacher both declare `OraclePolicy`; PushT does not.

Each test names the spec requirement it pins.
"""

from __future__ import annotations

import copy
import dataclasses

import gymnasium as gym
import numpy as np
import pytest

from worldmodel_dx.core.env.adapters.pusht import (
    ANGLE_THRESHOLD,
    POS_THRESHOLD,
    PushTAdapter,
    _state_snapshot,
    restore,
    unwrap,
)
from worldmodel_dx.core.env.adapters.reacher import ReacherAdapter
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.env.protocol import (
    EnvAdapter,
    GoalCriterion,
    OraclePolicy,
    RendersState,
    Simulates,
    Symmetric,
    capabilities_of,
)
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.world import PushWorld

RENDER_SIZE = 64
REPLAY_STEPS = 25
BLOCK_FRAMESKIP = 4
BLOCK_HORIZON = 6
N_ORACLE_EPISODES = 200
MIN_ORACLE_SUCCESSES = 190

#: Pygame's rasterization of a rotated shape is not bitwise identical to a turned rasterization.
#: Measured with the corrected renderer (change `fix-pusht-rotation-direction`, 30 states,
#: k = 1..3, 64 and 224 px): mean 0.22/255, at most 0.34, every differing pixel on a shape edge.
#: A quarter turn in the wrong direction gives 6.1, which the earlier bound of 12.0 let pass.
PUSHT_ROTATION_MAE_BOUND = 1.0

#: Render size of the PushT edge-location check: large enough that shapes have interior pixels.
EDGE_CHECK_RENDER_SIZE = 224


@dataclasses.dataclass
class EnvCase:
    """One adapter under test: its own action range, expected layout and rotation tolerance."""

    label: str
    adapter: EnvAdapter
    action_low: np.ndarray
    action_high: np.ndarray
    expected_state_layout: tuple[str, ...] | None
    rotation_mae_bound: float | None
    # `boundary_pairs[0]` is always the identical-state pair (unambiguous success), doubling as
    # a sanity check that success/criterion_distance are not both trivially always-false.
    boundary_pairs: list[tuple[np.ndarray, np.ndarray]]

    def sample_action(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.action_low, self.action_high).astype(np.float32)


def _pusht_boundary_pairs() -> list[tuple[np.ndarray, np.ndarray]]:
    """Hand-built (state, goal_state) pairs straddling `POS_THRESHOLD`/`ANGLE_THRESHOLD`.

    The origin's `is_success` (ported unchanged, design decision 4) uses a strict `<` on both
    components: landing exactly on a threshold is a failure, one epsilon below it a success.
    Agent velocities (the last two state dimensions) are irrelevant to both functions (the pose
    error is agent XY + block XY only) and are left at zero throughout.
    """

    def state(
        agent_xy: tuple[float, float], block_xy: tuple[float, float], angle: float
    ) -> np.ndarray:
        return np.array([*agent_xy, *block_xy, angle, 0.0, 0.0], dtype=np.float64)

    zero_goal = state((0.0, 0.0), (0.0, 0.0), 0.0)
    eps = 1e-6
    return [
        (zero_goal.copy(), zero_goal.copy()),
        (state((0.0, 0.0), (POS_THRESHOLD, 0.0), 0.0), zero_goal),
        (state((0.0, 0.0), (POS_THRESHOLD - eps, 0.0), 0.0), zero_goal),
        (state((0.0, 0.0), (0.0, 0.0), ANGLE_THRESHOLD), zero_goal),
        (state((0.0, 0.0), (0.0, 0.0), ANGLE_THRESHOLD - eps), zero_goal),
        (state((0.0, 0.0), (5.0 * POS_THRESHOLD, 0.0), 0.0), zero_goal),
    ]


def _synthetic_boundary_pairs(config: SyntheticConfig) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hand-built (state, goal_state) pairs straddling `config.success_tolerance`.

    Only the object's position enters the fixture's criterion (design decision 4: "object
    distance over success_tolerance"); the agent position is irrelevant and left at zero. Unlike
    PushT's ported `is_success`, the exact comparison (`<` vs `<=`) is not pinned here, so the
    probe points sit strictly inside/outside the tolerance rather than exactly on it.
    """

    def state(agent_xy: tuple[float, float], object_xy: tuple[float, float]) -> np.ndarray:
        return np.array([*agent_xy, *object_xy], dtype=np.float64)

    tolerance = config.success_tolerance
    margin = tolerance * 0.1
    goal = state((0.0, 0.0), (0.0, 0.0))
    return [
        (goal.copy(), goal.copy()),
        (state((0.0, 0.0), (0.0, tolerance - margin)), goal),
        (state((0.0, 0.0), (0.0, tolerance + margin)), goal),
        (state((0.0, 0.0), (0.0, 5.0 * tolerance)), goal),
    ]


def _reacher_boundary_pairs(threshold: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hand-built (state, goal_state) pairs straddling the joint-pose threshold.

    Only the two position dims (`shoulder`, `wrist`) enter `DMControlAdapter`'s criterion
    (design "Joint-pose criterion": "Velocities SHALL NOT enter the criterion"); the two
    velocity dims are left at arbitrary nonzero values throughout.
    """

    def state(shoulder: float, wrist: float) -> np.ndarray:
        return np.array([shoulder, wrist, 1.0, -1.0], dtype=np.float64)

    zero_goal = state(0.0, 0.0)
    eps = 1e-6
    return [
        (zero_goal.copy(), zero_goal.copy()),
        (state(0.0, threshold - eps), zero_goal),
        (state(0.0, threshold + eps), zero_goal),
        (state(0.0, 5.0 * threshold), zero_goal),
    ]


@pytest.fixture(params=["synthetic", "pusht", "reacher"])
def env_case(request: pytest.FixtureRequest) -> EnvCase:
    """One `EnvCase` per adapter (module docstring)."""
    if request.param == "synthetic":
        world: PushWorld = request.getfixturevalue("synthetic_world")
        return EnvCase(
            label="synthetic",
            adapter=SyntheticWorldAdapter(world),
            action_low=np.full(2, -world.config.max_speed),
            action_high=np.full(2, world.config.max_speed),
            expected_state_layout=None,
            rotation_mae_bound=None,
            boundary_pairs=_synthetic_boundary_pairs(world.config),
        )
    if request.param == "pusht":
        return EnvCase(
            label="pusht",
            adapter=PushTAdapter(render_size=RENDER_SIZE, frameskip=1),
            action_low=np.full(2, -1.0),
            action_high=np.full(2, 1.0),
            expected_state_layout=(
                "agent_x",
                "agent_y",
                "block_x",
                "block_y",
                "block_angle",
                "agent_vx",
                "agent_vy",
            ),
            rotation_mae_bound=PUSHT_ROTATION_MAE_BOUND,
            boundary_pairs=_pusht_boundary_pairs(),
        )
    reacher = ReacherAdapter(render_size=RENDER_SIZE, frameskip=1)
    return EnvCase(
        label="reacher",
        adapter=reacher,
        action_low=np.full(reacher.action_dim, -1.0),
        action_high=np.full(reacher.action_dim, 1.0),
        expected_state_layout=("shoulder", "wrist", "shoulder_vel", "wrist_vel"),
        rotation_mae_bound=None,
        boundary_pairs=_reacher_boundary_pairs(reacher.threshold),
    )


def requires_capability(case: EnvCase, name: str) -> None:
    """Skip a shared capability test when `case`'s adapter does not declare `name` (spec
    "Conformance per declared capability": "Undeclared capability is not tested")."""
    if name not in capabilities_of(case.adapter):
        pytest.skip(f"{case.label} does not declare {name}")


# ---------------------------------------------------------------------------
# Core adapter and optional capabilities
# ---------------------------------------------------------------------------


def test_a_world_without_symmetry_is_a_valid_adapter() -> None:
    """A minimal adapter implementing the core, `GoalCriterion`, `Simulates` and `RendersState`
    but no `Symmetric` is a registrable `EnvAdapter`, and `capabilities_of` lists exactly what
    it implements (spec "Core adapter and optional capabilities": "A world without symmetry is
    a valid adapter")."""

    class _MinimalAdapter:
        env_id = "test/Minimal-v0"
        state_layout = ("x", "y")
        state_kinds = ("linear", "linear")
        action_dim = 2
        state_columns = ("state",)
        exact_continuation = False

        def reset(self, *, seed=None, options=None):
            self._state = np.zeros(2, dtype=np.float64)
            return self._state, {}

        def step(self, action):
            self._state = self._state + np.asarray(action, dtype=np.float64)
            return self._state, 0.0, False, False, {}

        def get_state(self):
            return self._state

        def set_state(self, state):
            self._state = np.asarray(state, dtype=np.float64)

        def success(self, state, goal_state):
            return bool(np.linalg.norm(state - goal_state) < 1.0)

        def criterion_distance(self, state, goal_state):
            return float(np.linalg.norm(state - goal_state))

        def task_displacement(self, start_states, goal_states):
            return np.linalg.norm(np.asarray(goal_states) - np.asarray(start_states), axis=-1)

        def simulate(self, state, actions):
            return np.cumsum(np.asarray(actions), axis=0) + np.asarray(state)

        def block_actions(self, actions, frameskip):
            actions = np.asarray(actions)
            horizon, actual_frameskip, action_dim = actions.shape
            return actions.reshape(horizon, actual_frameskip * action_dim)

        def unblock_actions(self, blocked, frameskip):
            blocked = np.asarray(blocked)
            horizon, blocked_dim = blocked.shape
            return blocked.reshape(horizon, frameskip, blocked_dim // frameskip)

        def render_from_state(self, state, goal_state):
            return np.zeros((4, 4, 3), dtype=np.uint8)

    adapter = _MinimalAdapter()

    assert isinstance(adapter, EnvAdapter)
    assert isinstance(adapter, GoalCriterion)
    assert isinstance(adapter, Simulates)
    assert isinstance(adapter, RendersState)
    assert not isinstance(adapter, Symmetric)
    reported = capabilities_of(adapter)
    assert reported == {"GoalCriterion", "Simulates", "RendersState"}
    assert "Symmetric" not in reported


def test_existing_worlds_keep_every_capability() -> None:
    """PushT and the synthetic adapter both report `GoalCriterion`, `Simulates` and
    `RendersState`, `Symmetric`; only the synthetic adapter also reports `OraclePolicy` (spec
    "Core adapter and optional capabilities": "Existing worlds keep every capability")."""
    pusht = PushTAdapter(render_size=RENDER_SIZE, frameskip=1)
    world: PushWorld = PushWorld(SyntheticConfig())
    synthetic = SyntheticWorldAdapter(world)

    common = {"GoalCriterion", "Simulates", "RendersState", "Symmetric"}
    assert capabilities_of(pusht) == common
    assert capabilities_of(synthetic) == common | {"OraclePolicy"}


def test_declarations_of_the_existing_worlds() -> None:
    """`exact_continuation` is readable off the registered adapter classes without constructing
    an environment: the synthetic world declares `True`, PushT declares `False` (spec "Declared
    continuation fidelity": "Declarations of the existing worlds")."""
    assert PushTAdapter.exact_continuation is False
    assert SyntheticWorldAdapter.exact_continuation is True


def test_state_columns_of_the_existing_worlds() -> None:
    """PushT and the synthetic world both declare `state_columns == ("state",)` (spec "Named
    state layout": "State columns")."""
    assert PushTAdapter.state_columns == ("state",)
    assert SyntheticWorldAdapter.state_columns == ("state",)


def test_pusht_displacement_is_block_displacement() -> None:
    """`task_displacement` on PushT states equals the Euclidean distance between the two
    states' `block_x`, `block_y` pairs (spec "Task displacement": "PushT displacement is block
    displacement")."""
    adapter = PushTAdapter(render_size=RENDER_SIZE, frameskip=1)
    start = np.array([10.0, 20.0, 30.0, 40.0, 0.1, 0.0, 0.0], dtype=np.float64)
    goal = np.array([50.0, 60.0, 70.0, 100.0, 0.2, 0.0, 0.0], dtype=np.float64)
    identical = start.copy()

    displacement = adapter.task_displacement(start, goal)

    expected = np.linalg.norm(goal[[2, 3]] - start[[2, 3]])
    assert np.isclose(displacement, expected)
    assert np.isclose(adapter.task_displacement(identical, identical), 0.0)


def test_declared_capabilities_are_complete(env_case: EnvCase) -> None:
    """Every capability name `capabilities_of` reports has its members present on the adapter,
    and `exact_continuation` (when declared) is a `bool` (design decision 1: "`isinstance`
    checks only for its presence"; spec "Conformance per declared capability")."""
    adapter = env_case.adapter
    reported = capabilities_of(adapter)

    members_by_capability = {
        "GoalCriterion": ("success", "criterion_distance", "task_displacement"),
        "Simulates": ("simulate", "block_actions", "unblock_actions", "exact_continuation"),
        "RendersState": ("render_from_state",),
        "Symmetric": ("transform_state", "transform_action", "transform_obs"),
        "OraclePolicy": ("oracle_action",),
    }
    for name in reported:
        for member in members_by_capability[name]:
            assert hasattr(adapter, member), f"{env_case.label} declares {name} but lacks {member}"
    if "Simulates" in reported:
        assert isinstance(adapter.exact_continuation, bool)


# ---------------------------------------------------------------------------
# Named state layout
# ---------------------------------------------------------------------------


def test_state_layout_matches_get_state_length(env_case: EnvCase) -> None:
    """`state_layout` names every dimension of `get_state()`, and PushT's names are pinned
    (spec "Named state layout": "Layout and state agree")."""
    adapter = env_case.adapter
    adapter.reset(seed=0)

    state = adapter.get_state()

    assert len(adapter.state_layout) == len(state)
    if env_case.expected_state_layout is not None:
        assert adapter.state_layout == env_case.expected_state_layout


# ---------------------------------------------------------------------------
# Exact state round trip
# ---------------------------------------------------------------------------


def test_set_state_then_get_state_round_trips_bitwise(env_case: EnvCase) -> None:
    """`set_state` followed by `get_state` returns the same state bitwise (spec "Exact state
    round trip")."""
    adapter = env_case.adapter
    rng = np.random.default_rng(1)

    adapter.reset(seed=0)
    for _ in range(3):
        adapter.step(env_case.sample_action(rng))
    target_state = adapter.get_state()

    # Move the environment to a different internal state before restoring, so the round trip
    # is not a no-op.
    adapter.reset(seed=1)
    for _ in range(5):
        adapter.step(env_case.sample_action(rng))

    adapter.set_state(target_state)
    result = adapter.get_state()

    assert np.array_equal(result, target_state)


def test_replay_from_a_restored_snapshot_is_bitwise_equal(env_case: EnvCase) -> None:
    """A benign 25-step fixture trajectory replays bitwise after restoring its initial state.

    This characterization does not claim every public state is a complete physical checkpoint.
    """
    adapter = env_case.adapter
    rng = np.random.default_rng(2)

    adapter.reset(seed=0)
    initial_state = adapter.get_state()
    actions = [env_case.sample_action(rng) for _ in range(REPLAY_STEPS)]

    recorded_states = []
    for action in actions:
        adapter.step(action)
        recorded_states.append(adapter.get_state())

    adapter.set_state(initial_state)
    replayed_states = []
    for action in actions:
        adapter.step(action)
        replayed_states.append(adapter.get_state())

    for step_index, (recorded, replayed) in enumerate(
        zip(recorded_states, replayed_states, strict=True)
    ):
        assert np.array_equal(recorded, replayed), f"step {step_index} diverged on replay"


# ---------------------------------------------------------------------------
# Success and criterion distance
# ---------------------------------------------------------------------------


def test_success_and_criterion_distance_agree_at_the_boundary(env_case: EnvCase) -> None:
    """`criterion_distance < 1` equals `success` on hand-built states straddling the boundary
    (spec "Success and criterion distance": "Boundary agreement")."""
    requires_capability(env_case, "GoalCriterion")
    adapter = env_case.adapter
    adapter.reset(seed=0)

    identical_state, identical_goal = env_case.boundary_pairs[0]
    assert bool(adapter.success(identical_state, identical_goal)), (
        f"{env_case.label}: an identical state/goal pair must be an unambiguous success"
    )
    assert adapter.criterion_distance(identical_state, identical_goal) < 1.0

    seen_success = False
    seen_failure = False
    for state, goal_state in env_case.boundary_pairs:
        success = bool(adapter.success(state, goal_state))
        distance = float(adapter.criterion_distance(state, goal_state))
        assert (distance < 1.0) == success, (
            f"{env_case.label}: criterion_distance={distance} disagrees with success={success}"
        )
        seen_success = seen_success or success
        seen_failure = seen_failure or not success

    assert seen_success and seen_failure, (
        f"{env_case.label}: boundary_pairs must exercise both a success and a failure"
    )


# ---------------------------------------------------------------------------
# Canonical public-state simulation
# ---------------------------------------------------------------------------


def test_simulate_leaves_the_environment_untouched_and_repeats_bitwise(env_case: EnvCase) -> None:
    """`simulate` rolls a snapshot forward without touching the environment's own state, and a
    second call with the same inputs is bitwise reproducible (spec "Simulation from a
    snapshot")."""
    requires_capability(env_case, "Simulates")
    requires_capability(env_case, "Symmetric")
    adapter = env_case.adapter
    rng = np.random.default_rng(3)

    adapter.reset(seed=0)
    for _ in range(2):
        adapter.step(env_case.sample_action(rng))
    environment_state = adapter.get_state()
    # A quarter turn of the environment's own state is a cheap, guaranteed-valid state distinct
    # from it, for `simulate` to start from instead.
    start_state = adapter.transform_state(environment_state, 1)
    actions = np.stack([env_case.sample_action(rng) for _ in range(5)])

    adapter.set_state(environment_state)
    trajectory_1 = np.asarray(adapter.simulate(start_state, actions))
    environment_state_after_1 = adapter.get_state()

    trajectory_2 = np.asarray(adapter.simulate(start_state, actions))
    environment_state_after_2 = adapter.get_state()

    assert trajectory_1.shape == (len(actions), len(start_state))
    assert np.array_equal(environment_state_after_1, environment_state)
    assert np.array_equal(environment_state_after_2, environment_state)
    assert np.array_equal(trajectory_1, trajectory_2)


def test_synthetic_simulate_matches_live_multi_action_near_the_arena_boundary() -> None:
    """Synthetic simulation shares the live world's bounded lattice projection at the edge."""
    config = SyntheticConfig()
    direction = np.array(
        [np.cos(0.11184069846779662), np.sin(0.11184069846779662)], dtype=np.float64
    )
    state = np.array(
        [
            *(config.arena_radius - config.agent_radius) * direction,
            -0.4,
            0.0,
        ],
        dtype=np.float64,
    )
    goal_state = np.array([0.0, 0.0, -0.5, 0.0], dtype=np.float64)
    actions = np.array([[-0.005, 0.01], [-0.005, 0.01], [0.01, -0.005]], dtype=np.float64)
    live = SyntheticWorldAdapter(PushWorld(config))
    simulated = SyntheticWorldAdapter(PushWorld(config))

    live.reset(options={"state": state, "goal_state": goal_state})
    simulated.reset(options={"state": state, "goal_state": goal_state})
    start_state = live.get_state()
    np.testing.assert_array_equal(start_state, simulated.get_state())

    expected = []
    for action in actions:
        live.step(action)
        expected.append(live.get_state())

    actual = simulated.simulate(start_state, actions)

    np.testing.assert_array_equal(actual, np.asarray(expected))


def _pusht_contact_rollout() -> tuple[np.ndarray, np.ndarray]:
    """A fixed public state and commands that drive the agent through the block."""
    state = np.array([256.0, 256.0, 300.0, 256.0, 0.0, 0.0, 0.0], dtype=np.float64)
    actions = np.tile(np.array([1.0, 0.0], dtype=np.float32), (20, 1))
    return state, actions


def test_pusht_contact_simulation_is_order_independent_and_leaves_next_step_unchanged() -> None:
    """A contact-heavy candidate evaluation cannot mutate later candidates or the live world."""
    adapter = PushTAdapter(render_size=RENDER_SIZE, frameskip=1)
    control = PushTAdapter(render_size=RENDER_SIZE, frameskip=1)
    start_state, actions = _pusht_contact_rollout()
    alternate_actions = np.tile(np.array([0.0, 1.0], dtype=np.float32), (20, 1))

    adapter.reset(seed=0)
    control.reset(seed=0)
    adapter.set_state(start_state)
    control.set_state(start_state)

    # Establish a real contact before taking the public planning state. The adapter's public
    # vector records the resulting pose and agent velocity but not Pymunk's contact internals.
    contact_action = np.array([1.0, 0.0], dtype=np.float32)
    adapter.step(contact_action)
    control.step(contact_action)
    start_state = adapter.get_state()
    np.testing.assert_array_equal(start_state, control.get_state())

    first = adapter.simulate(start_state, actions)
    _ = adapter.simulate(start_state, alternate_actions)
    repeated = adapter.simulate(start_state, actions)

    np.testing.assert_array_equal(repeated, first)

    live_action = np.array([0.25, -0.5], dtype=np.float32)
    _pixels, _reward, _terminated, _truncated, _info = adapter.step(live_action)
    _pixels, _reward, _terminated, _truncated, _info = control.step(live_action)

    np.testing.assert_array_equal(adapter.get_state(), control.get_state())


def test_pusht_simulate_copies_supported_nondefault_geometry() -> None:
    """An independently built sibling receives the live geometry and variation values."""
    kwargs = {"block_cog": (10.0, -15.0)}
    adapter = PushTAdapter(render_size=RENDER_SIZE, frameskip=1, env_kwargs=kwargs)
    start_state, actions = _pusht_contact_rollout()
    variation_options = {"agent.shape": 3, "block.shape": 5, "block.scale": 50.0}

    adapter.reset(
        seed=0,
        options={"variation": (), "variation_values": variation_options},
    )
    variation_values = copy.deepcopy(adapter._base.variation_space.value)
    goal_state = adapter._goal_state()
    actual = adapter.simulate(start_state, actions)

    sibling = gym.make(adapter.env_id, resolution=RENDER_SIZE, **kwargs)
    try:
        sibling.reset(
            options={
                "variation": (),
                "variation_values": variation_values,
                "state": start_state,
                "goal_state": goal_state,
            }
        )
        sibling_base = unwrap(sibling)
        assert tuple(sibling_base.block.center_of_gravity) == kwargs["block_cog"]
        assert sibling_base.variation_space.value == variation_values

        restore(sibling, _state_snapshot(start_state))
        expected = np.empty_like(actual)
        for index, action in enumerate(actions):
            sibling.step(action)
            expected[index] = np.array(
                tuple(sibling_base.agent.position)
                + tuple(sibling_base.block.position)
                + (sibling_base.block.angle % (2.0 * np.pi),)
                + tuple(sibling_base.agent.velocity),
                dtype=np.float64,
            )
    finally:
        sibling.close()

    np.testing.assert_array_equal(actual, expected)


def test_pusht_canonical_simulation_is_not_a_live_contact_continuation() -> None:
    """A public contact state can have a distinct live future from its canonical sibling."""
    adapter = PushTAdapter(render_size=RENDER_SIZE, frameskip=1)
    start_state, _actions = _pusht_contact_rollout()
    contact_action = np.array([1.0, 0.0], dtype=np.float32)

    adapter.reset(seed=0)
    adapter.set_state(start_state)
    adapter.step(contact_action)
    public_contact_state = adapter.get_state()

    canonical = adapter.simulate(public_contact_state, contact_action[None, :])
    repeated = adapter.simulate(public_contact_state, contact_action[None, :])
    adapter.step(contact_action)
    live_continuation = adapter.get_state()

    np.testing.assert_array_equal(repeated, canonical)
    assert not np.array_equal(live_continuation, canonical[0])


def test_pusht_simulate_preserves_time_limit_and_step_forwards_truncation() -> None:
    """Simulation cannot spend live TimeLimit budget, and adapter callers see truncation."""
    kwargs = {"max_episode_steps": 1}
    adapter = PushTAdapter(render_size=RENDER_SIZE, frameskip=1, env_kwargs=kwargs)
    control = PushTAdapter(render_size=RENDER_SIZE, frameskip=1, env_kwargs=kwargs)
    start_state, actions = _pusht_contact_rollout()

    adapter.reset(seed=0)
    control.reset(seed=0)
    elapsed_before = adapter._env._elapsed_steps
    _ = adapter.simulate(start_state, actions[:2])

    assert adapter._env._elapsed_steps == elapsed_before

    live = adapter.step(np.zeros(2, dtype=np.float32))
    expected = control.step(np.zeros(2, dtype=np.float32))

    assert live[3] is True
    assert live[3] == expected[3]


def test_pusht_simulate_refuses_nonzero_damping_without_side_effects() -> None:
    """A seven-dimensional public state cannot initialize a damped world's block velocity."""
    adapter = PushTAdapter(render_size=RENDER_SIZE, frameskip=1, env_kwargs={"damping": 0.9})
    start_state, actions = _pusht_contact_rollout()
    adapter.reset(seed=0)
    before = adapter.get_state()

    with pytest.raises(ValueError, match="block velocity"):
        adapter.simulate(start_state, actions)

    np.testing.assert_array_equal(adapter.get_state(), before)


# ---------------------------------------------------------------------------
# Rendering from state
# ---------------------------------------------------------------------------


def test_render_from_state_is_uint8_and_pure(env_case: EnvCase) -> None:
    """`render_from_state` returns uint8 `(H, W, C)` pixels and leaves the environment's state
    and its next step unchanged (spec "Rendering from state": "Render is pure")."""
    requires_capability(env_case, "RendersState")
    requires_capability(env_case, "Symmetric")
    adapter = env_case.adapter
    rng = np.random.default_rng(4)

    adapter.reset(seed=0)
    environment_state = adapter.get_state()
    other_state = adapter.transform_state(environment_state, 1)

    pixels = adapter.render_from_state(other_state, environment_state)

    assert pixels.dtype == np.uint8
    assert pixels.shape == (RENDER_SIZE, RENDER_SIZE, 3)
    assert np.array_equal(adapter.get_state(), environment_state)

    action = env_case.sample_action(rng)
    adapter.set_state(environment_state)
    obs_control, _reward, _terminated, _truncated, _info = adapter.step(action)

    adapter.set_state(environment_state)
    adapter.render_from_state(other_state, environment_state)
    obs_after_render, _reward, _terminated, _truncated, _info = adapter.step(action)

    assert np.array_equal(np.asarray(obs_after_render), np.asarray(obs_control))


# ---------------------------------------------------------------------------
# Action blocking
# ---------------------------------------------------------------------------


def test_block_actions_and_unblock_actions_round_trip(env_case: EnvCase) -> None:
    """Blocking and unblocking `frameskip` raw actions round-trips bitwise, and the blocked
    shape is `(H, frameskip * action_dim)` (spec "Action blocking": "Round trip of blocks")."""
    requires_capability(env_case, "Simulates")
    adapter = env_case.adapter
    action_dim = adapter.action_dim
    rng = np.random.default_rng(5)

    raw_actions = rng.uniform(
        env_case.action_low,
        env_case.action_high,
        size=(BLOCK_HORIZON, BLOCK_FRAMESKIP, action_dim),
    ).astype(np.float32)

    blocked = np.asarray(adapter.block_actions(raw_actions, BLOCK_FRAMESKIP))
    assert blocked.shape == (BLOCK_HORIZON, BLOCK_FRAMESKIP * action_dim)

    unblocked = np.asarray(adapter.unblock_actions(blocked, BLOCK_FRAMESKIP))
    assert np.array_equal(unblocked, raw_actions)


# ---------------------------------------------------------------------------
# Quarter-turn group actions
# ---------------------------------------------------------------------------


def test_four_quarter_turns_are_the_identity(env_case: EnvCase) -> None:
    """Four quarter turns return the identity: bitwise on the fixture and on rendered pixels,
    within 1e-9 on PushT's continuous state and action, where four applications of
    `angle + pi/2` modulo `2 pi` or of `512 - y` need not round-trip in IEEE-754 (spec
    "Quarter-turn group actions": "Four turns are the identity"; design decision 6)."""
    requires_capability(env_case, "Symmetric")
    requires_capability(env_case, "RendersState")
    adapter = env_case.adapter
    rng = np.random.default_rng(6)

    adapter.reset(seed=0)
    state = adapter.get_state()
    action = env_case.sample_action(rng)
    pixels = adapter.render_from_state(state, state)

    rotated_state = state
    for _ in range(4):
        rotated_state = adapter.transform_state(rotated_state, 1)
    rotated_action = action
    for _ in range(4):
        rotated_action = adapter.transform_action(rotated_action, 1)
    if env_case.label == "pusht":
        assert np.allclose(rotated_state, state, rtol=0.0, atol=1e-9)
        assert np.allclose(rotated_action, action, rtol=0.0, atol=1e-9)
    else:
        assert np.array_equal(rotated_state, state)
        assert np.array_equal(rotated_action, action)

    rotated_pixels = pixels
    for _ in range(4):
        rotated_pixels = adapter.transform_obs(rotated_pixels, 1)
    assert np.array_equal(rotated_pixels, pixels)


def test_render_from_state_draws_the_given_state(env_case: EnvCase) -> None:
    """Rendering a state does not depend on the state the environment currently holds
    (spec "Rendering from state": "Render shows the given state"). Change
    `fix-pusht-render-from-state`: PushT used to draw the live scene, because Chipmunk caches
    shape geometry until a physics step and `restore` never steps."""
    requires_capability(env_case, "RendersState")
    adapter = env_case.adapter
    rng = np.random.default_rng(7)

    # Reference: rendered right after the world itself reached the state (reset), so nothing
    # cached can be stale.
    adapter.reset(seed=0)
    target_state = adapter.get_state()
    goal_state = target_state.copy()
    reference = adapter.render_from_state(target_state, goal_state)

    # Move the world elsewhere, then render the same state again.
    adapter.reset(seed=1)
    for _ in range(5):
        adapter.step(env_case.sample_action(rng))
    assert not np.allclose(adapter.get_state(), target_state)
    from_elsewhere = adapter.render_from_state(target_state, goal_state)

    np.testing.assert_array_equal(from_elsewhere, reference)


def test_pusht_set_state_then_world_render_shows_the_restored_pose() -> None:
    """`set_state(s)` followed by the world's own render reproduces the frame the world drew
    when it was at `s` (change `fix-pusht-render-from-state`, task 1.1)."""
    adapter = PushTAdapter(render_size=RENDER_SIZE, frameskip=1)
    frame_at_seed_1, info = adapter.reset(seed=1)
    adapter.reset(seed=2)
    adapter.set_state(info["state"])
    np.testing.assert_array_equal(adapter._base.render(), frame_at_seed_1)


def _colour_boundary_band(image: np.ndarray) -> np.ndarray:
    """Pixels whose colour differs from a 4-neighbour, dilated by one pixel."""
    pixels = image.astype(np.int64)
    edge = np.zeros(pixels.shape[:2], dtype=bool)
    rows = np.any(np.diff(pixels, axis=0) != 0, axis=-1)
    cols = np.any(np.diff(pixels, axis=1) != 0, axis=-1)
    edge[1:] |= rows
    edge[:-1] |= rows
    edge[:, 1:] |= cols
    edge[:, :-1] |= cols
    band = edge.copy()
    band[1:] |= edge[:-1]
    band[:-1] |= edge[1:]
    band[:, 1:] |= edge[:, :-1]
    band[:, :-1] |= edge[:, 1:]
    return band


def test_pusht_rotation_residual_lies_on_shape_edges() -> None:
    """Rotating a PushT state and rendering differs from rendering and rotating only by
    rasterization: every differing pixel lies within one pixel of a colour boundary. A quarter
    turn in the wrong direction moves whole shapes and fails (change
    `fix-pusht-rotation-direction`). At 224 px the shapes have interiors; at 64 px nearly every
    shape pixel is an edge pixel and the check loses its power."""
    adapter = PushTAdapter(render_size=EDGE_CHECK_RENDER_SIZE, frameskip=1)
    for seed in range(30):
        _, info = adapter.reset(seed=seed)
        state = info["state"]
        rendering = adapter.render_from_state(state, state)
        for k in range(1, 4):
            turned = adapter.transform_state(state, k)
            rotate_then_render = adapter.render_from_state(turned, turned)
            render_then_rotate = adapter.transform_obs(rendering, k)
            differs = np.any(rotate_then_render != render_then_rotate, axis=-1)
            band = _colour_boundary_band(rotate_then_render) | _colour_boundary_band(
                render_then_rotate
            )
            off_edge = int(np.count_nonzero(differs & ~band))
            assert off_edge == 0, f"seed {seed}, k={k}: {off_edge} differing pixels off the edges"


def test_rendering_commutes_with_rotation(env_case: EnvCase) -> None:
    """Rotating a state and rendering agrees with rendering and rotating: bitwise on the
    fixture, within a mean absolute pixel error bound on PushT (spec "Quarter-turn group
    actions": "Rendering commutes with rotation")."""
    requires_capability(env_case, "Symmetric")
    requires_capability(env_case, "RendersState")
    adapter = env_case.adapter
    adapter.reset(seed=0)
    state = adapter.get_state()
    goal_state = state

    for k in range(1, 4):
        rotate_then_render = adapter.render_from_state(
            adapter.transform_state(state, k), adapter.transform_state(goal_state, k)
        )
        render_then_rotate = adapter.transform_obs(adapter.render_from_state(state, goal_state), k)

        if env_case.rotation_mae_bound is None:
            assert np.array_equal(rotate_then_render, render_then_rotate), f"k={k}"
        else:
            mae = float(
                np.mean(
                    np.abs(
                        rotate_then_render.astype(np.float64)
                        - render_then_rotate.astype(np.float64)
                    )
                )
            )
            assert mae < env_case.rotation_mae_bound, (
                f"{env_case.label}: rotation MAE {mae} at k={k} exceeds bound "
                f"{env_case.rotation_mae_bound}"
            )


# ---------------------------------------------------------------------------
# Oracle policy where one exists
# ---------------------------------------------------------------------------


def test_synthetic_adapter_oracle_solves_at_least_190_of_200_seeded_episodes(
    synthetic_world: PushWorld,
) -> None:
    """The fixture adapter declares `OraclePolicy`, and driving it through the adapter alone
    solves at least 190 of 200 seeded episodes (spec "Oracle policy where one exists": "Oracle
    through the adapter")."""
    adapter = SyntheticWorldAdapter(synthetic_world)
    assert isinstance(adapter, OraclePolicy)
    assert "OraclePolicy" in capabilities_of(adapter)

    max_steps = synthetic_world.config.max_steps
    successes = 0
    for seed in range(N_ORACLE_EPISODES):
        _obs, info = adapter.reset(seed=seed)
        succeeded = False
        for _ in range(max_steps):
            state = np.asarray(info["state"], dtype=np.float64)
            goal_state = np.asarray(info["goal_state"], dtype=np.float64)
            action = adapter.oracle_action(state, goal_state)
            _obs, _reward, terminated, truncated, info = adapter.step(action)
            if terminated:
                succeeded = True
                break
            if truncated:
                break
        successes += int(succeeded)

    assert successes >= MIN_ORACLE_SUCCESSES, (
        f"oracle solved only {successes}/{N_ORACLE_EPISODES} seeded episodes through the "
        f"adapter, need at least {MIN_ORACLE_SUCCESSES}"
    )


def test_pusht_adapter_declares_no_oracle_policy() -> None:
    """PushT has no analytic oracle (`simulate` is its planning primitive instead, design
    decision 3); its adapter declares no `OraclePolicy` (spec "Oracle policy where one exists":
    "Oracle through the adapter")."""
    adapter = PushTAdapter(render_size=RENDER_SIZE, frameskip=1)

    assert not isinstance(adapter, OraclePolicy)
    assert "OraclePolicy" not in capabilities_of(adapter)


# ---------------------------------------------------------------------------
# env_kwargs forwarded to gym.make (add-artifacts-plans, task 1.2)
# ---------------------------------------------------------------------------


def test_pusht_adapter_forwards_env_kwargs_to_gym_make() -> None:
    """`PushTAdapter(env_kwargs=...)` forwards the mapping to `gym.make`, so a constructor
    kwarg such as `block_cog` reaches the underlying PushT instance (spec "World from the
    manifest": "Derived world" -- "the adapter is built with them"; `worlds.py` will derive
    this mapping from a dataset manifest's `collection_config` in task 2.2, but the plumbing
    lives on the adapter itself)."""
    block_cog = (10.0, -15.0)
    default_adapter = PushTAdapter(render_size=RENDER_SIZE, frameskip=1)
    default_adapter.reset(seed=0)
    default_cog = tuple(default_adapter._base.block.center_of_gravity)
    assert default_cog != block_cog, (
        "test needs a block_cog distinct from PushT's own default to be conclusive"
    )

    adapter = PushTAdapter(
        render_size=RENDER_SIZE, frameskip=1, env_kwargs={"block_cog": block_cog}
    )
    adapter.reset(seed=0)

    assert tuple(adapter._base.block.center_of_gravity) == block_cog
