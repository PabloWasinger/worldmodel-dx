"""Deterministic in-memory dataset collection for the push world.

Columns and window construction follow stable-worldmodel's Lance loader conventions (ADR-0021):
`pixels` as (N, C, H, W) uint8, `episode_idx`, `step_idx`, windows of `history` observations
spaced by `frameskip` with the actions between them; no import of `stable_worldmodel`. No
binary is committed to git; collection is a deterministic function of configuration, policy,
episode count and seed (design decision 11). Implements task 4.2 of the change
`add-synthetic-fixture`: `collect(config, policy, n_episodes, seed) -> SyntheticDataset` with
`windows(history, frameskip)` and policies `random`, `oracle`, `mixed`, matching the contract
pinned by `tests/synthetic/test_data.py` (task 4.1).

Row layout, per episode: row 0 is the state produced by `PushWorld.reset()`; rows
`1 .. config.max_steps - 1` are the states produced by the following `config.max_steps - 1`
calls to `PushWorld.step()`, so each episode contributes exactly `config.max_steps` rows
regardless of when (or whether) its policy reaches the goal (design decision 11: collection
does not stop an episode early on success). `action[row]` is the action that advanced `state[row]`
to `state[row + 1]` within the episode (`action_alignment == "applied_after_observation"`); the
terminal row of each episode has no such transition and its action is left at zero.

An action is stored as the float32 value actually used to produce the next row: it is rounded to
float32 *before* being passed to `PushWorld.step()` (as float64, since gymnasium spaces speak
float64 internally), not only when written to the column. That round trip is what makes a
replay -- read `action[row]` back, cast to float64, step a fresh world from `state[row]` --
reproduce `state[row + 1]` bitwise, the way `tests/synthetic/test_data.py`
(`test_action_advances_state_to_the_next_row_within_the_episode`) exercises it: replaying the
raw float64 action that generated a row would not, in general, equal replaying its float32
rounding.

The oracle policy adds epsilon exploration (design decision 11); the mixed policy resolves to
either `random` or `oracle` once per episode. Every random choice (initial configuration, action
exploration, policy resolution) is drawn from a generator seeded deterministically from `seed`
and the episode index via `numpy.random.SeedSequence`, so two collections with the same
arguments are bitwise identical and different seeds diverge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.oracle import oracle_action
from worldmodel_dx.synthetic.world import PushWorld

POLICIES = ("random", "oracle", "mixed")

# Probability of a random action instead of the oracle's, on each step of an "oracle" episode
# (design decision 11: "oracle (with epsilon exploration)"). Not asserted by any test; chosen
# small enough that oracle episodes still resemble the oracle's own trajectory.
ORACLE_EPSILON = 0.1

# Probability that a "mixed" episode resolves to the oracle policy rather than random.
_MIXED_ORACLE_PROBABILITY = 0.5

_ACTION_ALIGNMENT = "applied_after_observation"


@dataclass
class SyntheticWindows:
    """Sliding windows of `history` observations, `frameskip` steps apart, within one episode.

    Returned by `SyntheticDataset.windows`. See that method's docstring for field shapes.
    """

    pixels: np.ndarray
    state: np.ndarray
    goal_state: np.ndarray
    action: np.ndarray
    episode_idx: np.ndarray
    step_idx: np.ndarray


@dataclass
class SyntheticDataset:
    """A deterministic, flat, per-step dataset produced by `collect`.

    One row per environment step, laid out episode-major / step-minor (episode 0's
    `config.max_steps` rows, then episode 1's, ...). See the module docstring for the row
    layout and `windows` for the sliding-window view.
    """

    pixels: np.ndarray
    state: np.ndarray
    goal_state: np.ndarray
    action: np.ndarray
    episode_idx: np.ndarray
    step_idx: np.ndarray
    metadata: dict
    config: SyntheticConfig

    def windows(self, history: int, frameskip: int) -> SyntheticWindows:
        """Build sliding windows of `history` observations spaced `frameskip` steps apart.

        One window per valid start position `0 .. config.max_steps - span` within each episode
        (`span = history * frameskip`); an episode shorter than `span` contributes none, and no
        window crosses an episode boundary. `action[m, i]` is the block of `frameskip` flat
        `action` rows starting at that observation's row (same alignment as the flat dataset),
        so the last group's actions reach `frameskip` steps past the window's final observation.
        """
        max_steps = self.config.max_steps
        n_rows = self.state.shape[0]
        n_episodes = n_rows // max_steps if max_steps else 0
        span = history * frameskip
        starts_per_episode = max(0, max_steps - span + 1)
        total = n_episodes * starts_per_episode

        canvas = self.pixels.shape[-1]
        pixels = np.empty((total, history, 3, canvas, canvas), dtype=self.pixels.dtype)
        state = np.empty((total, history, 4), dtype=self.state.dtype)
        goal_state = np.empty((total, history, 4), dtype=self.goal_state.dtype)
        action = np.empty((total, history, frameskip, 2), dtype=self.action.dtype)
        episode_idx = np.empty((total,), dtype=np.int64)
        step_idx = np.empty((total, history), dtype=np.int64)

        m = 0
        for episode in range(n_episodes):
            base = episode * max_steps
            for start in range(starts_per_episode):
                steps = start + frameskip * np.arange(history)
                rows = base + steps

                pixels[m] = self.pixels[rows]
                state[m] = self.state[rows]
                goal_state[m] = self.goal_state[rows]
                for i, row in enumerate(rows):
                    action[m, i] = self.action[row : row + frameskip]
                episode_idx[m] = episode
                step_idx[m] = steps
                m += 1

        return SyntheticWindows(pixels, state, goal_state, action, episode_idx, step_idx)


def _resolve_episode_policy(policy: str, episode_rng: np.random.Generator) -> str:
    """Return the concrete per-episode policy (`"random"` or `"oracle"`) for `policy`."""
    if policy != "mixed":
        return policy
    return "oracle" if episode_rng.random() < _MIXED_ORACLE_PROBABILITY else "random"


def _sample_random_action(episode_rng: np.random.Generator, config: SyntheticConfig) -> np.ndarray:
    return episode_rng.uniform(-config.max_speed, config.max_speed, size=2)


def _select_action(
    resolved_policy: str,
    state: np.ndarray,
    goal_state: np.ndarray,
    config: SyntheticConfig,
    episode_rng: np.random.Generator,
) -> np.ndarray:
    """Return the raw (float64) action for one step, given the episode's resolved policy."""
    if resolved_policy == "random":
        return _sample_random_action(episode_rng, config)
    # "oracle", with epsilon exploration.
    if episode_rng.random() < ORACLE_EPSILON:
        return _sample_random_action(episode_rng, config)
    return oracle_action(state, goal_state, config)


def _round_trip_action(action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Round an action to float32 (the stored dtype) and back to float64 (the dtype the world
    steps with), so stepping with the returned float64 value and later replaying the stored
    float32 value produce bitwise-identical results (see the module docstring)."""
    action_f32 = np.asarray(action, dtype=np.float32)
    return action_f32, action_f32.astype(np.float64)


def collect(config: SyntheticConfig, policy: str, n_episodes: int, seed: int) -> SyntheticDataset:
    """Collect `n_episodes` episodes of `config.max_steps` rows each, deterministically.

    `policy` is one of `"random"`, `"oracle"` (oracle actions with epsilon exploration) or
    `"mixed"` (random or oracle, resolved once per episode). Two calls with the same arguments
    are bitwise identical (design decision 8's determinism requirement, applied to the dataset).
    """
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")

    max_steps = config.max_steps
    n_rows = n_episodes * max_steps

    pixels = np.empty((n_rows, 3, config.canvas_size, config.canvas_size), dtype=np.uint8)
    state = np.empty((n_rows, 4), dtype=np.float32)
    goal_state = np.empty((n_rows, 4), dtype=np.float32)
    action = np.zeros((n_rows, 2), dtype=np.float32)
    episode_idx = np.repeat(np.arange(n_episodes, dtype=np.int64), max_steps)
    step_idx = np.tile(np.arange(max_steps, dtype=np.int64), n_episodes)

    world = PushWorld(config)
    episode_seeds = np.random.SeedSequence(seed).spawn(n_episodes)

    for episode in range(n_episodes):
        episode_rng = np.random.default_rng(episode_seeds[episode])
        world_seed = int(episode_rng.integers(0, 2**32 - 1))
        resolved_policy = _resolve_episode_policy(policy, episode_rng)

        row0 = episode * max_steps
        _pixels, info = world.reset(seed=world_seed)
        pixels[row0] = info["pixels"].transpose(2, 0, 1)
        state[row0] = info["state"]
        goal_state[row0] = info["goal_state"]

        for t in range(max_steps - 1):
            row = row0 + t
            raw_action = _select_action(
                resolved_policy, info["state"], info["goal_state"], config, episode_rng
            )
            action_f32, action_f64 = _round_trip_action(raw_action)
            _pixels, _reward, _terminated, _truncated, info = world.step(action_f64)

            action[row] = action_f32
            pixels[row + 1] = info["pixels"].transpose(2, 0, 1)
            state[row + 1] = info["state"]
            goal_state[row + 1] = info["goal_state"]

    metadata = {
        "action_alignment": _ACTION_ALIGNMENT,
        "policy": policy,
        "n_episodes": n_episodes,
        "seed": seed,
    }
    return SyntheticDataset(
        pixels, state, goal_state, action, episode_idx, step_idx, metadata, config
    )
