"""`measure(real, copy_last, transition_episodes, *, n_resamples=1000, confidence=0.95,
seed=0) -> {"mse_pred", "mse_copy_last", "skill", "skill_ci", "n_transitions", "n_episodes"}`
(design "Contracts": instruments/prediction/one_step/measure.py, port-prediction-instruments):
a pure function over the `transitions` artifact's `real` and `copy_last` error vectors --
imports no model, no environment and no Hydra. `skill` is
derived as `1 - mse_pred / mse_copy_last`, never stored (design "Decisions" 4); `skill_ci`
resamples whole episodes of `transition_episodes` with a numpy generator seeded by `seed`
only when the full point skill and every complete sampled cluster are finite (design
"Decisions" 5). Ported from `evals/v1.py::_prediction_metrics` at `2e5abcb`
(`WMDX_LEGACY_REPO`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from worldmodel_dx.instruments.prediction._source import (
    clustered_skill,
    json_safe_number,
    source_labels,
    source_partitions,
    uncertainty_for,
    validate_episode_ids,
)


def _measure_block(
    real: np.ndarray,
    copy_last: np.ndarray,
    episode_ids: np.ndarray | None,
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    """The pooled or one-source reduction, without nested source partitions."""
    _available, _uncertainty, n_episodes = uncertainty_for(episode_ids)
    skill, skill_ci, uncertainty = clustered_skill(
        real,
        copy_last,
        episode_ids,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )
    return {
        "mse_pred": json_safe_number(real.mean()),
        "mse_copy_last": json_safe_number(copy_last.mean()),
        "skill": skill,
        "skill_ci": skill_ci,
        "uncertainty": uncertainty,
        "n_transitions": int(len(real)),
        "n_episodes": n_episodes,
    }


def measure(
    real: np.ndarray,
    copy_last: np.ndarray,
    transition_episodes: np.ndarray | None = None,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """`mse_pred` and `mse_copy_last` (the means of `real` and `copy_last`), the derived
    `skill = 1 - mse_pred / mse_copy_last`, its clustered bootstrap `skill_ci` resampling
    whole episodes of `transition_episodes`, and `n_transitions`/`n_episodes` (design
    "Contracts": instruments/prediction/one_step/measure.py; ported from
    `evals/v1.py::_prediction_metrics`)."""
    real = np.asarray(real)
    copy_last = np.asarray(copy_last)
    episode_ids = validate_episode_ids(transition_episodes, len(real))
    result = _measure_block(
        real,
        copy_last,
        episode_ids,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )
    labels = source_labels(
        params,
        alias="transitions",
        episode_array="transition_episodes",
        row_count=len(real),
    )
    result["per_source"] = {}
    if labels is not None:
        result["per_source"] = {
            source: _measure_block(
                real[indices],
                copy_last[indices],
                None if episode_ids is None else episode_ids[indices],
                n_resamples=n_resamples,
                confidence=confidence,
                seed=seed,
            )
            for source, indices in source_partitions(labels).items()
        }
    return result
