"""Pure reductions for the VoE controls.

``global-v2`` matches every violated transition against the real transition magnitude from
the same shared history frame. ``legacy-batch-v1`` keeps the archived target-to-real
diagnostic as a named descriptive calculation so old reference values remain reproducible.
Neither reduction identifies a causal mechanism or establishes physical understanding.
"""

from __future__ import annotations

from typing import Any

import numpy as np

GLOBAL_PROTOCOL = "global-v2"
LEGACY_PROTOCOL = "legacy-batch-v1"

_DEFAULT_N_BINS = 10
_DEFAULT_MIN_PER_BIN = 30


def _positive_int(value: Any, name: str) -> int:
    """Validate a declared positive integer without accepting booleans or coercions."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return int(value)


def _vector(value: Any, name: str) -> np.ndarray:
    """Return a finite one-dimensional float vector."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite one-dimensional array") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _aligned(*named_arrays: tuple[str, np.ndarray]) -> None:
    """Reject arrays that cannot describe the same recipient rows."""
    lengths = {len(array) for _, array in named_arrays}
    if len(lengths) > 1:
        names = ", ".join(name for name, _ in named_arrays)
        raise ValueError(f"VoE arrays must be row-aligned ({names})")


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    """Return one-indexed average ranks, preserving the archived tie convention."""
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_values[j] == sorted_values[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def _auroc(real: np.ndarray, other: np.ndarray) -> float:
    """Return ``P(other > real) + 0.5 P(other == real)`` via Mann-Whitney ranks."""
    real_array = _vector(real, "real surprise")
    other_array = _vector(other, "other surprise")
    n_real, n_other = real_array.size, other_array.size
    if n_real == 0 or n_other == 0:
        return float("nan")
    ranks = _rankdata_average(np.concatenate([real_array, other_array]))
    rank_sum_other = float(ranks[n_real:].sum())
    u_statistic = rank_sum_other - n_other * (n_other + 1) / 2.0
    return float(u_statistic / (n_real * n_other))


def _legacy_distance_matched(
    surprise_real: np.ndarray,
    surprise: np.ndarray,
    target_distance_latent: np.ndarray,
    *,
    n_bins: int,
    min_per_bin: int,
) -> float | None:
    """Preserve the archived target-to-real distance diagnostic."""
    n_bins = _positive_int(n_bins, "n_bins")
    min_per_bin = _positive_int(min_per_bin, "min_per_bin")
    real_array = _vector(surprise_real, "surprise_real")
    other_array = _vector(surprise, "surprise")
    distance = _vector(target_distance_latent, "target_distance_latent")
    _aligned(
        ("surprise_real", real_array),
        ("surprise", other_array),
        ("target_distance_latent", distance),
    )
    edges = np.asarray(np.quantile(distance, np.linspace(0.0, 1.0, n_bins + 1)), dtype=np.float64)
    edges[-1] = np.inf
    aurocs: list[float] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (distance >= lo) & (distance < hi)
        if int(mask.sum()) < min_per_bin:
            continue
        aurocs.append(_auroc(real_array, other_array[mask]))
    return float(min(aurocs)) if aurocs else None


def _bin_masks(
    real_distance: np.ndarray, violated_distance: np.ndarray, edges: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, float, float | None]]:
    """Build real and violated masks, with an inclusive final upper edge."""
    if len(edges) == 1:
        equal = edges[0]
        return [(real_distance == equal, violated_distance == equal, float(equal), float(equal))]
    masks: list[tuple[np.ndarray, np.ndarray, float, float | None]] = []
    for index, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        final = index == len(edges) - 2
        real_mask = (real_distance >= lo) & (real_distance <= hi if final else real_distance < hi)
        violated_mask = (violated_distance >= lo) & (
            violated_distance <= hi if final else violated_distance < hi
        )
        masks.append((real_mask, violated_mask, float(lo), float(hi)))
    return masks


def _global_distance_matched(
    surprise_real: np.ndarray,
    surprise: np.ndarray,
    real_distance: np.ndarray,
    violated_distance: np.ndarray,
    *,
    n_bins: int,
    min_per_bin: int,
) -> dict[str, Any]:
    """Compute the global-v2 weighted mean over supported common strata."""
    n_bins = _positive_int(n_bins, "n_bins")
    min_per_bin = _positive_int(min_per_bin, "min_per_bin")
    real_array = _vector(surprise_real, "surprise_real")
    other_array = _vector(surprise, "surprise")
    real_distance_array = _vector(real_distance, "transition_distance_latent_real")
    violated_distance_array = _vector(violated_distance, "transition_distance_latent")
    _aligned(
        ("surprise_real", real_array),
        ("surprise", other_array),
        ("transition_distance_latent_real", real_distance_array),
        ("transition_distance_latent", violated_distance_array),
    )
    if real_array.size == 0:
        raise ValueError("VoE arrays must contain at least one row")

    raw_edges = np.asarray(
        np.quantile(real_distance_array, np.linspace(0.0, 1.0, n_bins + 1)), dtype=np.float64
    )
    edges = np.unique(raw_edges)
    masks = _bin_masks(real_distance_array, violated_distance_array, edges)
    real_support = np.zeros(real_array.size, dtype=bool)
    violated_support = np.zeros(other_array.size, dtype=bool)
    counts_real: list[int] = []
    counts_violated: list[int] = []
    retained_bins: list[dict[str, Any]] = []
    support: list[dict[str, Any]] = []

    for index, (real_mask, violated_mask, lo, hi) in enumerate(masks):
        n_real = int(real_mask.sum())
        n_violated = int(violated_mask.sum())
        counts_real.append(n_real)
        counts_violated.append(n_violated)
        real_support |= real_mask
        violated_support |= violated_mask
        retained = n_real >= min_per_bin and n_violated >= min_per_bin
        support.append(
            {
                "bin": index,
                "lower": lo,
                "upper": hi,
                "n_real": n_real,
                "n_violated": n_violated,
                "retained": retained,
            }
        )
        if not retained:
            continue
        value = _auroc(real_array[real_mask], other_array[violated_mask])
        if not np.isfinite(value):
            raise ValueError(f"distance-matched AUROC is non-finite in bin {index}")
        weight = min(n_real, n_violated)
        retained_bins.append(
            {
                "bin": index,
                "lower": lo,
                "upper": hi,
                "n_real": n_real,
                "n_violated": n_violated,
                "auroc": value,
                "weight": weight,
                "mean_distance_real": float(real_distance_array[real_mask].mean()),
                "mean_distance_violated": float(violated_distance_array[violated_mask].mean()),
            }
        )

    retained_real = int(sum(item["n_real"] for item in retained_bins))
    retained_violated = int(sum(item["n_violated"] for item in retained_bins))
    excluded_real = int(real_array.size - int(real_support.sum()))
    excluded_violated = int(other_array.size - int(violated_support.sum()))
    total_weight = sum(item["weight"] for item in retained_bins)
    scalar = (
        float(sum(item["auroc"] * item["weight"] for item in retained_bins) / total_weight)
        if total_weight
        else None
    )
    reason = None if scalar is not None else "no distance stratum has declared support"

    def _mean(values: np.ndarray, mask: np.ndarray) -> float | None:
        return float(values[mask].mean()) if int(mask.sum()) else None

    coverage = {
        "real": retained_real / real_array.size,
        "violated": retained_violated / other_array.size,
        "retained_real": retained_real,
        "retained_violated": retained_violated,
    }
    mean_distance = {
        "real": _mean(real_distance_array, real_support),
        "violated": _mean(violated_distance_array, violated_support),
    }
    return {
        "protocol": GLOBAL_PROTOCOL,
        "status": "available" if scalar is not None else "unavailable",
        "reason": reason,
        "scalar": scalar,
        "auroc_distance_matched": scalar,
        "n_bins": n_bins,
        "min_per_bin": min_per_bin,
        "edges": edges.tolist(),
        "counts": {
            # These two fields are distance-binned histograms before the declared
            # minimum-per-bin filter. Population totals live in the named stage
            # fields below so out-of-support violated rows cannot disappear from
            # the before-support accounting.
            "real": counts_real,
            "violated": counts_violated,
            "before_support": {
                "real": int(real_array.size),
                "violated": int(other_array.size),
            },
            "after_distance_support": {
                "real": int(real_support.sum()),
                "violated": int(violated_support.sum()),
            },
            "after_support": {
                "real": retained_real,
                "violated": retained_violated,
            },
        },
        "support": support,
        "excluded": {
            "real": excluded_real,
            "violated": excluded_violated,
            "violated_outside_real_support": excluded_violated,
        },
        "coverage": coverage,
        "mean_distance": mean_distance,
        "mean_distances": mean_distance,
        "retained_bins": retained_bins,
    }


def distance_matched(
    surprise_real: np.ndarray,
    surprise: np.ndarray,
    target_distance_latent: np.ndarray | None = None,
    transition_distance_real: np.ndarray | None = None,
    transition_distance: np.ndarray | None = None,
    *,
    protocol: str = GLOBAL_PROTOCOL,
    real_distance: np.ndarray | None = None,
    violated_distance: np.ndarray | None = None,
    n_bins: int = _DEFAULT_N_BINS,
    min_per_bin: int = _DEFAULT_MIN_PER_BIN,
) -> float | dict[str, Any] | None:
    """Return the global-v2 diagnostics or an explicitly requested legacy scalar."""
    if protocol == LEGACY_PROTOCOL:
        if target_distance_latent is None:
            return None
        return _legacy_distance_matched(
            surprise_real,
            surprise,
            target_distance_latent,
            n_bins=n_bins,
            min_per_bin=min_per_bin,
        )
    if protocol != GLOBAL_PROTOCOL:
        raise ValueError(f"Unknown VoE protocol {protocol!r}")
    real_values = (
        transition_distance_real if transition_distance_real is not None else real_distance
    )
    violated_values = transition_distance if transition_distance is not None else violated_distance
    if real_values is None or violated_values is None:
        raise ValueError(
            "global-v2 distance matching requires real and violated shared-history distances"
        )
    return _global_distance_matched(
        surprise_real,
        surprise,
        real_values,
        violated_values,
        n_bins=n_bins,
        min_per_bin=min_per_bin,
    )


def valid_action(
    surprise: np.ndarray,
    valid_action_surprise: np.ndarray,
) -> float | dict[str, Any]:
    """Return the AUROC of violation surprise above the other-window action control."""
    violated = _vector(surprise, "surprise")
    valid = _vector(valid_action_surprise, "valid_action_surprise")
    _aligned(("surprise", violated), ("valid_action_surprise", valid))
    return _auroc(valid, violated)
