"""Pure VoE measurement over a surprise artifact.

The current artifact protocol is read from ``params["meta"]["surprise"]["protocol"]``.
Global-v2 reports plain AUROC, conditional recipient-episode uncertainty, and the weighted
shared-history distance estimand. Legacy-batch-v1 retains its archived target-to-real scalar
as an explicitly named descriptive diagnostic.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from worldmodel_dx.instruments.surprise.voe.controls import (
    GLOBAL_PROTOCOL,
    LEGACY_PROTOCOL,
    _auroc,
    _positive_int,
    _vector,
    distance_matched,
    valid_action,
)

_DEFAULT_N_RESAMPLES = 200
_DEFAULT_CONFIDENCE = 0.95
_DEFAULT_SEED = 0
_DEFAULT_N_BINS = 10
_DEFAULT_MIN_PER_BIN = 30


def _validate_confidence(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int, np.floating, np.integer)):
        raise ValueError("confidence must be a finite number between 0 and 1")
    value = float(value)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("confidence must be a finite number between 0 and 1")
    return value


def _validate_seed(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"seed must be an integer; got {value!r}")
    return int(value)


def _episode_ids(value: np.ndarray | None, row_count: int) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError("window_episodes must be one-dimensional")
    if len(array) != row_count:
        raise ValueError("window_episodes must be row-aligned with metric rows")
    try:
        finite = np.isfinite(array)
    except TypeError as exc:
        raise ValueError("window_episodes must contain finite episode identities") from exc
    if not np.all(finite):
        raise ValueError("window_episodes must contain finite episode identities")
    return array


def _protocol(params: Mapping[str, Any] | None) -> str:
    """Read protocol identity, defaulting to the current global-v2 estimand."""
    if params is None:
        return GLOBAL_PROTOCOL
    metadata = params.get("meta", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("params['meta'] must be a mapping")
    surprise_metadata = metadata.get("surprise", {})
    if not isinstance(surprise_metadata, Mapping):
        raise ValueError("params['meta']['surprise'] must be a mapping")
    protocol = surprise_metadata.get("protocol", GLOBAL_PROTOCOL)
    if protocol not in {GLOBAL_PROTOCOL, LEGACY_PROTOCOL}:
        raise ValueError(f"Unknown VoE protocol {protocol!r}")
    return str(protocol)


def _clustered_bootstrap_ci(
    stat_fn: Callable[[np.ndarray], float],
    cluster_ids: np.ndarray | None,
    *,
    n_resamples: int,
    confidence: float,
    rng: np.random.Generator,
) -> tuple[list[float] | None, dict[str, str]]:
    """Resample complete realized recipient episodes and fail closed on invalid replicates."""
    if cluster_ids is None:
        return None, {
            "status": "unavailable",
            "reason": "recipient episode identities are unavailable",
        }
    unique = np.unique(cluster_ids)
    if len(unique) < 2:
        return None, {"status": "unavailable", "reason": "fewer than two recipient episodes"}
    members = {cluster: np.flatnonzero(cluster_ids == cluster) for cluster in unique}
    statistics: list[float] = []
    for _ in range(n_resamples):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([members[cluster] for cluster in sampled])
        statistic = float(stat_fn(indices))
        if not np.isfinite(statistic):
            return None, {
                "status": "unavailable",
                "reason": "a clustered bootstrap replicate is non-finite",
            }
        statistics.append(statistic)
    tail = (1.0 - confidence) / 2.0
    return [
        float(np.quantile(statistics, tail)),
        float(np.quantile(statistics, 1.0 - tail)),
    ], {"status": "available"}


def _legacy_diagnostics(value: float | None, *, n_bins: int, min_per_bin: int) -> dict[str, Any]:
    """Name the archived scalar and keep it distinct from global-v2 matching evidence."""
    return {
        "protocol": LEGACY_PROTOCOL,
        "status": "available" if value is not None else "unavailable",
        "reason": None if value is not None else "no legacy distance bin has declared support",
        "scalar": value,
        "legacy_distance_diagnostic": value,
        "n_bins": n_bins,
        "min_per_bin": min_per_bin,
        "estimator": "archived target-to-real distance diagnostic",
    }


def measure(
    surprise_real: np.ndarray,
    window_episodes: np.ndarray | None,
    *,
    n_resamples: int = _DEFAULT_N_RESAMPLES,
    confidence: float = _DEFAULT_CONFIDENCE,
    seed: int = _DEFAULT_SEED,
    n_bins: int = _DEFAULT_N_BINS,
    min_per_bin: int = _DEFAULT_MIN_PER_BIN,
    params: dict[str, Any] | None = None,
    **arrays: np.ndarray,
) -> dict[str, Any]:
    """Reduce one surprise artifact into per-violation point and control metrics."""
    n_resamples = _positive_int(n_resamples, "n_resamples")
    n_bins = _positive_int(n_bins, "n_bins")
    min_per_bin = _positive_int(min_per_bin, "min_per_bin")
    confidence = _validate_confidence(confidence)
    seed = _validate_seed(seed)
    protocol = _protocol(params)

    real = _vector(surprise_real, "surprise_real")
    if real.size == 0:
        raise ValueError("surprise_real must contain at least one row")
    episodes = _episode_ids(window_episodes, len(real))
    metadata = (params or {}).get("meta", {})
    surprise_metadata = metadata.get("surprise", {}) if isinstance(metadata, Mapping) else {}
    violation_names = list(surprise_metadata.get("violations", ()))
    if not violation_names:
        raise ValueError("VoE metadata must declare at least one violation")

    rng = np.random.default_rng(seed)
    result: dict[str, Any] = {}
    for name in violation_names:
        violated = _vector(arrays[f"surprise_{name}"], f"surprise_{name}")
        valid_action_surprise = _vector(arrays[f"valid_action_{name}"], f"valid_action_{name}")
        if len(violated) != len(real) or len(valid_action_surprise) != len(real):
            raise ValueError("VoE arrays must be row-aligned with surprise_real")
        for diagnostic_name in (
            f"target_distance_pixels_{name}",
            f"target_distance_latent_{name}",
        ):
            if diagnostic_name in arrays:
                diagnostic = _vector(arrays[diagnostic_name], diagnostic_name)
                if len(diagnostic) != len(real):
                    raise ValueError("VoE arrays must be row-aligned with surprise_real")

        point_auroc = _auroc(real, violated)
        if not np.isfinite(point_auroc):
            raise ValueError(f"AUROC for {name!r} is non-finite")
        auroc_ci, uncertainty = _clustered_bootstrap_ci(
            lambda indices, v=violated: _auroc(real[indices], v[indices]),
            episodes,
            n_resamples=n_resamples,
            confidence=confidence,
            rng=rng,
        )

        if protocol == GLOBAL_PROTOCOL:
            real_distance = arrays.get("transition_distance_latent_real")
            if real_distance is None:
                real_distance = arrays.get("history_distance_latent_real")
            violated_distance = arrays.get(f"transition_distance_latent_{name}")
            if violated_distance is None:
                violated_distance = arrays.get(f"history_distance_latent_{name}")
            matching = distance_matched(
                surprise_real=real,
                surprise=violated,
                transition_distance_real=real_distance,
                transition_distance=violated_distance,
                protocol=protocol,
                n_bins=n_bins,
                min_per_bin=min_per_bin,
            )
            assert isinstance(matching, dict)
            matched_scalar = matching["scalar"]
        else:
            target_distance = _vector(
                arrays[f"target_distance_latent_{name}"],
                f"target_distance_latent_{name}",
            )
            if len(target_distance) != len(real):
                raise ValueError("VoE arrays must be row-aligned with surprise_real")
            matched_scalar = distance_matched(
                surprise_real=real,
                surprise=violated,
                target_distance_latent=target_distance,
                protocol=protocol,
                n_bins=n_bins,
                min_per_bin=min_per_bin,
            )
            matching = _legacy_diagnostics(
                matched_scalar,
                n_bins=n_bins,
                min_per_bin=min_per_bin,
            )

        valid_action_value = valid_action(
            surprise=violated, valid_action_surprise=valid_action_surprise
        )
        assert isinstance(valid_action_value, float)
        result[name] = {
            "protocol": protocol,
            "auroc": point_auroc,
            "auroc_ci": auroc_ci,
            "uncertainty": uncertainty,
            "auroc_distance_matched": matched_scalar,
            "distance_matched": matching,
            "distance_matched_diagnostics": matching,
            "auroc_valid_action": valid_action_value,
            "n": int(violated.shape[0]),
        }
    return result
