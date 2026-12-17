"""Validation and grouping for source-aware prediction instruments."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def validate_episode_ids(episode_ids: Any, row_count: int) -> np.ndarray | None:
    """Return valid integer episode ids, or ``None`` when identity is unavailable."""
    if episode_ids is None:
        return None
    ids = np.asarray(episode_ids)
    if ids.ndim != 1:
        raise ValueError("episode identities must be one-dimensional")
    if len(ids) != row_count:
        raise ValueError("episode identities must be row-aligned with metric rows")
    if not np.issubdtype(ids.dtype, np.number):
        raise ValueError("episode identities must be integer ids")
    if not np.all(np.isfinite(ids)):
        raise ValueError("episode identities must be finite")
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("episode identities must be integer ids")
    return ids


def uncertainty_for(episode_ids: np.ndarray | None) -> tuple[bool, dict[str, str], int | None]:
    """Whether a valid row-aligned id vector supports clustered uncertainty."""
    if episode_ids is None:
        return (
            False,
            {"status": "unavailable", "reason": "episode identities are unavailable"},
            None,
        )
    n_episodes = int(len(np.unique(episode_ids)))
    if n_episodes < 2:
        return (
            False,
            {"status": "unavailable", "reason": "fewer than two unique episode clusters"},
            n_episodes,
        )
    return True, {"status": "available"}, n_episodes


def json_safe_number(value: float) -> float | None:
    """A numeric metric value, or null when the supplied array cannot yield JSON safely."""
    value = float(value)
    return value if np.isfinite(value) else None


def clustered_skill(
    numerator_errors: np.ndarray,
    denominator_errors: np.ndarray,
    episode_ids: np.ndarray | None,
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> tuple[float | None, list[float] | None, dict[str, str]]:
    """A finite skill and clustered interval, failing closed on any invalid denominator.

    This prediction-local implementation deliberately does not alter the shared bootstrap
    helper: a confidence interval cannot discard an undefined complete-cluster replicate.
    """
    numerator_errors = np.asarray(numerator_errors)
    denominator_errors = np.asarray(denominator_errors)
    denominator = float(denominator_errors.mean())
    if not np.isfinite(denominator):
        return None, None, {"status": "unavailable", "reason": "copy-last MSE is non-finite"}
    if denominator == 0.0:
        return None, None, {"status": "unavailable", "reason": "copy-last MSE is zero"}

    point_skill = float(1.0 - numerator_errors.mean() / denominator)
    if not np.isfinite(point_skill):
        return None, None, {"status": "unavailable", "reason": "full-sample skill is non-finite"}

    available, uncertainty, _n_episodes = uncertainty_for(episode_ids)
    if not available:
        return point_skill, None, uncertainty

    assert episode_ids is not None
    unique = np.unique(episode_ids)
    members = {cluster: np.flatnonzero(episode_ids == cluster) for cluster in unique}
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([members[cluster] for cluster in sampled])
        sampled_denominator = float(denominator_errors[indices].mean())
        if not np.isfinite(sampled_denominator) or sampled_denominator == 0.0:
            return (
                point_skill,
                None,
                {
                    "status": "unavailable",
                    "reason": "a clustered bootstrap replicate has undefined copy-last MSE",
                },
            )
        sampled_skill = float(1.0 - numerator_errors[indices].mean() / sampled_denominator)
        if not np.isfinite(sampled_skill):
            return (
                point_skill,
                None,
                {
                    "status": "unavailable",
                    "reason": "a clustered bootstrap replicate has undefined copy-last MSE",
                },
            )
        samples.append(sampled_skill)
    tail = (1.0 - confidence) / 2.0
    return (
        point_skill,
        [float(np.quantile(samples, tail)), float(np.quantile(samples, 1.0 - tail))],
        {"status": "available"},
    )


def source_labels(
    params: Mapping[str, Any] | None,
    *,
    alias: str,
    episode_array: str,
    row_count: int,
) -> np.ndarray | None:
    """Read and validate runner-provided labels for one artifact alias's row array."""
    if params is None or "source_labels_by_alias" not in params:
        return None
    by_alias = params["source_labels_by_alias"]
    if not isinstance(by_alias, Mapping):
        raise ValueError("source_labels_by_alias must be a mapping")
    if alias not in by_alias:
        if by_alias:
            raise ValueError(f"source_labels_by_alias does not provide alias {alias!r}")
        return None
    by_array = by_alias[alias]
    if not isinstance(by_array, Mapping) or episode_array not in by_array:
        raise ValueError(f"source_labels_by_alias[{alias!r}] must provide {episode_array!r} labels")
    labels = np.asarray(by_array[episode_array], dtype=object)
    if labels.ndim != 1 or len(labels) != row_count:
        raise ValueError("source labels must be one-dimensional and row-aligned with metric rows")
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("source labels must be nonempty strings")
    return labels


def source_partitions(labels: np.ndarray) -> dict[str, np.ndarray]:
    """Stable source-name to row-index partitions, in first-observed source order."""
    return {label: np.flatnonzero(labels == label) for label in dict.fromkeys(labels.tolist())}
