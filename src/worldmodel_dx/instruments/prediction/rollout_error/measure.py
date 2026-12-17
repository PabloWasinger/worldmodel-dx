"""`measure(predicted, real, copy_last, window_episodes=None, *, horizons=None, n_resamples,
confidence, seed) -> {"per_horizon": {h: {"mse_real", "mse_copy_last", "skill",
"skill_ci"}}}` (design "Contracts": instruments/prediction/rollout_error/measure.py,
port-prediction-instruments): a pure reduction of the `rollouts` artifact's `predicted`,
`real` and `copy_last` latents into a per-horizon mean squared error, its derived skill and
a clustered bootstrap interval by episode of `window_episodes` -- CPU numpy in float32
throughout, since the artifact is already float32 (design "Decisions" 6). Ported from
`evals/v1.py`'s rollout metrics loop and `analysis/checkpoint.py::compute_rollout_errors` at
`2e5abcb` (`WMDX_LEGACY_REPO`). Imports no model, no environment and no Hydra.

`window_episodes` defaults to `None` for legacy or external arrays. Its absence, or fewer
than two unique ids, preserves every point estimate but marks `skill_ci` unavailable; it never
falls back to an independent-row interval. The current rollout producer stores row-aligned
identities, so runner calls receive clustered intervals and source partitions through
`params["source_labels_by_alias"]`. `horizons` defaults to every stored horizon.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from worldmodel_dx.instruments.prediction._source import (
    clustered_skill,
    json_safe_number,
    source_labels,
    source_partitions,
    validate_episode_ids,
)


def _measure_block(
    predicted: np.ndarray,
    real: np.ndarray,
    copy_last: np.ndarray,
    episode_ids: np.ndarray | None,
    *,
    horizons: Sequence[int],
    n_resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    """The pooled or one-source rollout reduction, without nested source partitions."""
    per_horizon: dict[int, dict[str, Any]] = {}
    for h in horizons:
        idx = int(h) - 1
        error_real = ((predicted[:, idx, :] - real[:, idx, :]) ** 2).mean(axis=-1, dtype=np.float32)
        error_copy_last = ((copy_last - real[:, idx, :]) ** 2).mean(axis=-1, dtype=np.float32)

        skill, skill_ci, uncertainty = clustered_skill(
            error_real,
            error_copy_last,
            episode_ids,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        )
        per_horizon[int(h)] = {
            "mse_real": json_safe_number(error_real.mean()),
            "mse_copy_last": json_safe_number(error_copy_last.mean()),
            "skill": skill,
            "skill_ci": skill_ci,
            "uncertainty": uncertainty,
        }
    return {"per_horizon": per_horizon}


def measure(
    predicted: np.ndarray,
    real: np.ndarray,
    copy_last: np.ndarray,
    window_episodes: np.ndarray | None = None,
    *,
    horizons: Sequence[int] | None = None,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Per horizon in `horizons` (default: every horizon `predicted` carries, module
    docstring): `mse_real` (mean squared error of `predicted` against `real`),
    `mse_copy_last` (of `copy_last` against `real`), the derived
    `skill = 1 - mse_real / mse_copy_last`, and its clustered bootstrap `skill_ci` by episode
    of `window_episodes`; absent or insufficient episode identities keep point estimates but
    make uncertainty unavailable (design
    "Contracts": instruments/prediction/rollout_error/measure.py; ported from
    `evals/v1.py`'s rollout metrics loop)."""
    # CPU numpy in float32 throughout, since the rollouts artifact is already float32
    # (design "Decisions" 6).
    predicted = np.asarray(predicted, dtype=np.float32)
    real = np.asarray(real, dtype=np.float32)
    copy_last = np.asarray(copy_last, dtype=np.float32)
    if horizons is None:
        horizons = range(1, predicted.shape[1] + 1)
    episode_ids = validate_episode_ids(window_episodes, len(predicted))
    result = _measure_block(
        predicted,
        real,
        copy_last,
        episode_ids,
        horizons=horizons,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )
    labels = source_labels(
        params,
        alias="rollouts",
        episode_array="window_episodes",
        row_count=len(predicted),
    )
    result["per_source"] = {}
    if labels is not None:
        result["per_source"] = {
            source: _measure_block(
                predicted[indices],
                real[indices],
                copy_last[indices],
                None if episode_ids is None else episode_ids[indices],
                horizons=horizons,
                n_resamples=n_resamples,
                confidence=confidence,
                seed=seed,
            )
            for source, indices in source_partitions(labels).items()
        }
    return result
