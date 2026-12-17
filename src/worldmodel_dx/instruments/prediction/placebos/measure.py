"""`measure(real, action_shuffle, target_shuffle, copy_last) -> {"<name>": {"mean", "median",
"std", "p90", "mean_ratio_vs_real", "median_ratio_vs_real", "auroc_impossible_higher"}}` for
`name` in `action_shuffle`, `target_shuffle`, `copy_last`, plus the unratioed `real` summary
(design "Contracts": instruments/prediction/placebos/measure.py, port-prediction-instruments):
a pure function over the `transitions` artifact's four error vectors -- imports no model, no
environment and no Hydra. Ported from `analysis/
checkpoint.py::error_summary` and `auroc_impossible_higher` at `2e5abcb`
(`WMDX_LEGACY_REPO`): mean, median, standard deviation and 90th percentile of every
distribution, plus each placebo's mean and median ratio to `real` and its AUROC against
`real` (`sklearn.metrics.roc_auc_score`; proposal "Dependency").
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from worldmodel_dx.instruments.prediction._source import source_labels, source_partitions


def auroc_impossible_higher(real: np.ndarray, impossible: np.ndarray) -> float:
    """The AUROC of a binary classifier that scores `real` as class 0 and `impossible`
    (a placebo) as class 1 by the error values themselves -- 0.5 when the two
    distributions are indistinguishable, 1.0 when `impossible` is fully separated above
    `real` -- ported verbatim from `analysis/checkpoint.py::auroc_impossible_higher`
    (`2e5abcb`, `WMDX_LEGACY_REPO`)."""
    labels = np.concatenate(
        [
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(impossible), dtype=np.int64),
        ]
    )
    scores = np.concatenate([real, impossible])
    return float(roc_auc_score(labels, scores))


def measure(
    real: np.ndarray,
    action_shuffle: np.ndarray,
    target_shuffle: np.ndarray,
    copy_last: np.ndarray,
    *,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The `error_summary` of `real` plus every placebo (`action_shuffle`, `target_shuffle`,
    `copy_last`) against it: mean, median, standard deviation, 90th percentile, and for each
    placebo its ratios to `real` and its `auroc_impossible_higher` (design "Contracts":
    instruments/prediction/placebos/measure.py; ported from
    `analysis/checkpoint.py::error_summary`)."""
    errors: dict[str, np.ndarray] = {
        "real": np.asarray(real),
        "action_shuffle": np.asarray(action_shuffle),
        "target_shuffle": np.asarray(target_shuffle),
        "copy_last": np.asarray(copy_last),
    }
    result = _measure_block(errors)
    labels = source_labels(
        params,
        alias="transitions",
        episode_array="transition_episodes",
        row_count=len(real),
    )
    result["per_source"] = {}
    if labels is not None:
        result["per_source"] = {
            source: _measure_block({name: values[indices] for name, values in errors.items()})
            for source, indices in source_partitions(labels).items()
        }
    return result


def _measure_block(errors: dict[str, np.ndarray]) -> dict[str, Any]:
    """The pooled or one-source placebo summary, without nested source partitions."""
    real_arr = np.asarray(errors["real"], dtype=np.float64)
    real_mean = float(real_arr.mean())
    real_median = float(np.median(real_arr))

    summary: dict[str, Any] = {}
    for name, values in errors.items():
        values = np.asarray(values, dtype=np.float64)
        item: dict[str, Any] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "std": float(values.std()),
            "p90": float(np.quantile(values, 0.9)),
        }
        if name != "real":
            ratio_status: dict[str, dict[str, str]] = {}
            mean_ratio = float(values.mean() / real_mean) if real_mean != 0.0 else None
            median_ratio = float(np.median(values) / real_median) if real_median != 0.0 else None
            if mean_ratio is None:
                ratio_status["mean_ratio_vs_real"] = {
                    "status": "unavailable",
                    "reason": "real mean is zero",
                }
            if median_ratio is None:
                ratio_status["median_ratio_vs_real"] = {
                    "status": "unavailable",
                    "reason": "real median is zero",
                }
            item["mean_ratio_vs_real"] = mean_ratio
            item["median_ratio_vs_real"] = median_ratio
            item["ratio_status"] = ratio_status
            item["auroc_impossible_higher"] = auroc_impossible_higher(real_arr, values)
        summary[name] = item
    return summary
