"""Tests for `worldmodel_dx.synthetic.data` (task 4.1 of `add-synthetic-fixture`).

Pins the not-yet-implemented contract of `data.py` (task 4.2), building on the module's own
skeleton docstring (task 1.2), design.md decisions 10-11 and the open question on action
alignment, and the spec's "Deterministic dataset with stable-worldmodel conventions"
requirement:

    def collect(
        config: SyntheticConfig, policy: str, n_episodes: int, seed: int
    ) -> SyntheticDataset: ...

`policy` is one of `"random"`, `"oracle"` (oracle actions with epsilon exploration) or `"mixed"`
(random or oracle per episode); `collect` is a pure, deterministic function of its four
arguments -- two calls with the same arguments are bitwise identical (design decision 8's
determinism requirement, applied to the dataset rather than the model).

`SyntheticDataset` (returned by `collect`) exposes flat, per-step columns (ADR-0021: own
stable-worldmodel's dataset conventions where they exist), one row per environment step, laid
out episode-major / step-minor (episode 0's `config.max_steps` rows, then episode 1's, ...).
Collection does not stop an episode early on success: design decision 11's "4608 frames (64
episodes of 72 steps)" (design decision 12) only adds up if every episode contributes exactly
`config.max_steps` rows regardless of when (or whether) the oracle succeeds.

    pixels:      (N, 3, canvas_size, canvas_size) uint8   -- channels-first (swm's Lance
                 loader convention: `world.py`'s own `info["pixels"]` is HWC; the dataset
                 column transposes to CHW). N = n_episodes * config.max_steps.
    state:       (N, 4) float32                            -- `dynamics.py`'s state layout.
    goal_state:  (N, 4) float32
    action:      (N, 2) float32                             -- the action taken to advance from
                 this row's state to the next row's state within the same episode. The last row
                 of each episode has no next row within the episode to advance to; its value is
                 left to task 4.2's implementation, since design.md's open question defers the
                 terminal-row convention to `add-data-layer` and pins only the alignment below,
                 not a fill value -- this task does not assert what that row holds.
                 Recorded as `metadata["action_alignment"] == "applied_after_observation"`
                 (design.md's open question, "is action[t] the action applied after observation
                 t?", resolved yes).
    episode_idx: (N,) int64                                 -- 0 .. n_episodes - 1,
                 non-decreasing, `config.max_steps` rows per episode.
    step_idx:    (N,) int64                                 -- 0 .. config.max_steps - 1 within
                 each episode, resetting to 0 at every episode start.
    metadata:    dict, at least `{"action_alignment": "applied_after_observation",
                 "policy": policy, "n_episodes": n_episodes, "seed": seed}`.

`SyntheticDataset.windows(history, frameskip)` builds sliding windows within each episode,
following stable-worldmodel's `Dataset` base class (`span = history * frameskip`; one window per
valid start position `0 .. config.max_steps - span`), so a window never crosses an episode
boundary and an episode shorter than `span` contributes none. Returns an object with:

    pixels:      (M, history, 3, canvas_size, canvas_size) uint8 -- `history` observations,
                 `frameskip` steps apart.
    state:       (M, history, 4) float32
    goal_state:  (M, history, 4) float32
    action:      (M, history, frameskip, 2) float32               -- action[m, i] is the block
                 of `frameskip` actions applied after observation i (same alignment as the flat
                 dataset's `action` column); the last group's actions reach `frameskip` steps
                 past the window's final observation, giving a model enough action information
                 to predict one frame beyond the window (mirrors swm's `span = num_steps *
                 frameskip`).
    episode_idx: (M,) int64          -- the one episode each window is drawn from.
    step_idx:    (M, history) int64  -- the flat dataset's `step_idx` of each observation.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import collect
from worldmodel_dx.synthetic.world import PushWorld

ACTION_ALIGNMENT = "applied_after_observation"
POLICIES = ("random", "oracle", "mixed")
HISTORY = 3
FRAMESKIP = 2


def make_config(max_steps: int, canvas_size: int = 16) -> SyntheticConfig:
    """A small, fast config for dataset structure tests.

    Canvas size and episode length are not pinned by the spec; tests use small values (a 16x16
    canvas, short episodes) so the suite stays well under the CI budget.
    """
    return replace(SyntheticConfig(), canvas_size=canvas_size, max_steps=max_steps)


# ---------------------------------------------------------------------------
# Determinism across two collections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", POLICIES)
def test_two_collections_are_bitwise_identical(policy: str) -> None:
    config = make_config(max_steps=9)
    first = collect(config, policy, n_episodes=3, seed=0)
    second = collect(config, policy, n_episodes=3, seed=0)

    np.testing.assert_array_equal(first.pixels, second.pixels)
    np.testing.assert_array_equal(first.state, second.state)
    np.testing.assert_array_equal(first.goal_state, second.goal_state)
    np.testing.assert_array_equal(first.action, second.action)
    np.testing.assert_array_equal(first.episode_idx, second.episode_idx)
    np.testing.assert_array_equal(first.step_idx, second.step_idx)


def test_different_seeds_produce_different_actions() -> None:
    """A sanity check that determinism above isn't achieved by ignoring the seed."""
    config = make_config(max_steps=9)
    first = collect(config, "random", n_episodes=3, seed=0)
    second = collect(config, "random", n_episodes=3, seed=1)

    assert not np.array_equal(first.action, second.action)


# ---------------------------------------------------------------------------
# Column names, shapes, dtypes
# ---------------------------------------------------------------------------


def test_column_shapes_and_dtypes() -> None:
    config = make_config(max_steps=9, canvas_size=16)
    n_episodes = 4
    dataset = collect(config, "random", n_episodes=n_episodes, seed=0)
    n_rows = n_episodes * config.max_steps

    assert dataset.pixels.shape == (n_rows, 3, config.canvas_size, config.canvas_size)
    assert dataset.pixels.dtype == np.uint8

    assert dataset.state.shape == (n_rows, 4)
    assert dataset.state.dtype == np.float32

    assert dataset.goal_state.shape == (n_rows, 4)
    assert dataset.goal_state.dtype == np.float32

    assert dataset.action.shape == (n_rows, 2)
    assert dataset.action.dtype == np.float32

    assert dataset.episode_idx.shape == (n_rows,)
    assert dataset.episode_idx.dtype == np.int64

    assert dataset.step_idx.shape == (n_rows,)
    assert dataset.step_idx.dtype == np.int64


# ---------------------------------------------------------------------------
# episode_idx / step_idx structure
# ---------------------------------------------------------------------------


def test_episode_idx_and_step_idx_structure() -> None:
    config = make_config(max_steps=7, canvas_size=16)
    n_episodes = 5
    dataset = collect(config, "random", n_episodes=n_episodes, seed=0)

    expected_episode_idx = np.repeat(np.arange(n_episodes), config.max_steps)
    expected_step_idx = np.tile(np.arange(config.max_steps), n_episodes)

    np.testing.assert_array_equal(dataset.episode_idx, expected_episode_idx)
    np.testing.assert_array_equal(dataset.step_idx, expected_step_idx)


# ---------------------------------------------------------------------------
# Windows: history 3, frameskip 2, never cross an episode
# ---------------------------------------------------------------------------


def test_windows_never_cross_an_episode_boundary() -> None:
    max_steps = 9  # span = HISTORY * FRAMESKIP = 6; valid starts 0..3 (4 per episode).
    n_episodes = 3
    config = make_config(max_steps=max_steps, canvas_size=16)
    dataset = collect(config, "random", n_episodes=n_episodes, seed=0)

    windows = dataset.windows(HISTORY, FRAMESKIP)

    span = HISTORY * FRAMESKIP
    windows_per_episode = max_steps - span + 1
    expected_count = n_episodes * windows_per_episode

    assert windows.pixels.shape == (
        expected_count,
        HISTORY,
        3,
        config.canvas_size,
        config.canvas_size,
    )
    assert windows.pixels.dtype == np.uint8
    assert windows.state.shape == (expected_count, HISTORY, 4)
    assert windows.goal_state.shape == (expected_count, HISTORY, 4)
    assert windows.action.shape == (expected_count, HISTORY, FRAMESKIP, 2)
    assert windows.episode_idx.shape == (expected_count,)
    assert windows.step_idx.shape == (expected_count, HISTORY)

    # Every window's observations lie within one episode, spaced FRAMESKIP apart, and the
    # window -- including its trailing action group -- fits inside that episode's max_steps rows.
    for m in range(expected_count):
        episode = int(windows.episode_idx[m])
        assert 0 <= episode < n_episodes

        steps = windows.step_idx[m]
        np.testing.assert_array_equal(steps, steps[0] + FRAMESKIP * np.arange(HISTORY))
        assert steps[0] >= 0
        assert steps[-1] + FRAMESKIP - 1 <= max_steps - 1

        # Content matches the flat dataset at the corresponding (episode, step) rows -- the
        # window is built from real collected data, not a separately generated array. This
        # includes `action`: window[m, i] is the block of FRAMESKIP flat-dataset actions
        # starting at this observation's row, so a boundary bug that reads an action from the
        # adjacent episode, or misindexes the frameskip block, shows up here even though it
        # would still produce the right shape.
        for i in range(HISTORY):
            row = episode * max_steps + int(steps[i])
            np.testing.assert_array_equal(windows.pixels[m, i], dataset.pixels[row])
            np.testing.assert_array_equal(windows.state[m, i], dataset.state[row])
            np.testing.assert_array_equal(windows.goal_state[m, i], dataset.goal_state[row])
            np.testing.assert_array_equal(
                windows.action[m, i], dataset.action[row : row + FRAMESKIP]
            )


def test_windows_are_deterministic() -> None:
    config = make_config(max_steps=9, canvas_size=16)
    dataset = collect(config, "random", n_episodes=3, seed=0)

    first = dataset.windows(HISTORY, FRAMESKIP)
    second = dataset.windows(HISTORY, FRAMESKIP)

    np.testing.assert_array_equal(first.pixels, second.pixels)
    np.testing.assert_array_equal(first.action, second.action)
    np.testing.assert_array_equal(first.episode_idx, second.episode_idx)
    np.testing.assert_array_equal(first.step_idx, second.step_idx)


def test_no_windows_when_an_episode_is_shorter_than_the_span() -> None:
    span = HISTORY * FRAMESKIP
    config = make_config(max_steps=span - 1, canvas_size=16)
    dataset = collect(config, "random", n_episodes=2, seed=0)

    windows = dataset.windows(HISTORY, FRAMESKIP)

    assert windows.pixels.shape[0] == 0
    assert windows.episode_idx.shape[0] == 0


# ---------------------------------------------------------------------------
# action_alignment recorded in metadata
# ---------------------------------------------------------------------------


def test_action_alignment_is_recorded_in_metadata() -> None:
    config = make_config(max_steps=6, canvas_size=16)
    dataset = collect(config, "random", n_episodes=2, seed=0)

    assert isinstance(dataset.metadata, dict)
    assert dataset.metadata["action_alignment"] == ACTION_ALIGNMENT


# ---------------------------------------------------------------------------
# Flat `action` column values tied to the declared alignment
# ---------------------------------------------------------------------------
#
# `metadata["action_alignment"] == "applied_after_observation"` claims `action[row]` is the
# action that advances `state[row]` to `state[row + 1]` within the same episode. The test below
# holds `collect` to that claim directly, replaying the dataset's own (state, action) pairs
# through a fresh `PushWorld` rather than re-deriving the action from any particular policy, so
# it exercises the claim regardless of which policy produced the action -- a boundary bug (an
# off-by-one, or an action recorded against the wrong observation) fails this even though it
# could still leave every shape/dtype assertion above green. The terminal row of each episode
# has no `state[row + 1]` within the episode to reproduce, so it is excluded here; this task
# does not assert what that row's action holds (see the module docstring).


@pytest.mark.parametrize("policy", POLICIES)
def test_action_advances_state_to_the_next_row_within_the_episode(policy: str) -> None:
    max_steps = 6
    n_episodes = 2
    config = make_config(max_steps=max_steps, canvas_size=16)
    dataset = collect(config, policy, n_episodes=n_episodes, seed=0)

    for episode in range(n_episodes):
        start = episode * max_steps
        world = PushWorld(config)
        world.reset(
            options={
                "state": dataset.state[start].astype(np.float64),
                "goal_state": dataset.goal_state[start].astype(np.float64),
            }
        )

        # Rows 0 .. max_steps - 2: replaying action[row] from state[row] must reproduce
        # state[row + 1] bitwise. The terminal row (max_steps - 1) is excluded: it has no
        # state[row + 1] within the episode to reproduce, and this task does not assert what
        # its action holds (see the module docstring).
        for t in range(max_steps - 1):
            row = start + t
            action = dataset.action[row].astype(np.float64)
            _pixels, _reward, _terminated, _truncated, info = world.step(action)
            np.testing.assert_array_equal(info["state"], dataset.state[row + 1])
