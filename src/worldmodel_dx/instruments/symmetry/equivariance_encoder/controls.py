"""Controls of `symmetry/equivariance_encoder` (design decision 5).

- `shuffled_pairs`: breaks every consecutive pair of each orbit by drawing each turned latent
  from a window of a different episode than its neighbours in the orbit, the closing 270° → 0°
  pair included. Rows are ordered by episode (random order within each episode) and turn `j`
  takes the row `j·m` positions further, `m` being the largest episode's window count, so two
  neighbours in the orbit are `m` apart and never share an episode. It needs at least `4·m`
  windows. The affine fit must collapse to the null floor.
- `gaussian_null`: every array replaced by independent standard Gaussians of the same shape;
  the finite-sample floor of every metric for that sample size and dimension.

Both return the replaced arrays as a dict (the runner merges them and re-runs `measure`).
"""

from __future__ import annotations

import numpy as np


def _generator(rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng(0)


def _cross_episode_turns(
    turns: np.ndarray, episodes: np.ndarray, generator: np.random.Generator, name: str
) -> np.ndarray:
    turns = np.asarray(turns)
    episodes = np.asarray(episodes)
    n = turns.shape[1]
    if len(episodes) != n:
        raise ValueError(f"{name}: {len(episodes)} episode labels for {n} windows")
    _, counts = np.unique(episodes, return_counts=True)
    step = int(counts.max())
    if n < 4 * step:
        raise ValueError(
            f"{name}: shuffled_pairs needs at least 4 x the largest episode's window count "
            f"({4 * step}) to cross episodes along the orbit, got {n} windows"
        )
    order = np.lexsort((generator.random(n), episodes))
    shuffled = np.empty_like(turns)
    for index in range(turns.shape[0]):
        source = order[(np.arange(n) + (index + 1) * step) % n]
        shuffled[index, order] = turns[index, source]
    return shuffled


def shuffled_pairs(
    train_z_turns: np.ndarray,
    test_z_turns: np.ndarray,
    train_window_episodes: np.ndarray,
    test_window_episodes: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    **_unused: np.ndarray,
) -> dict[str, np.ndarray]:
    """Turned latents drawn from other episodes along the orbit (module docstring)."""
    generator = _generator(rng)
    return {
        "train_z_turns": _cross_episode_turns(
            train_z_turns, train_window_episodes, generator, "train"
        ),
        "test_z_turns": _cross_episode_turns(test_z_turns, test_window_episodes, generator, "test"),
    }


def gaussian_null(
    train_z: np.ndarray,
    train_z_turns: np.ndarray,
    test_z: np.ndarray,
    test_z_turns: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    **_unused: np.ndarray,
) -> dict[str, np.ndarray]:
    """Independent standard Gaussians of every array's shape (module docstring)."""
    generator = _generator(rng)
    arrays = {
        "train_z": train_z,
        "train_z_turns": train_z_turns,
        "test_z": test_z,
        "test_z_turns": test_z_turns,
    }
    return {
        name: generator.standard_normal(np.asarray(value).shape) for name, value in arrays.items()
    }
