"""Finite stable ranking helpers shared by the pure planning instruments."""

from __future__ import annotations

import numpy as np


def _cost_vector(values: np.ndarray, *, name: str) -> np.ndarray:
    """Normalize one defined cost vector after rejecting malformed inputs."""
    raw = np.asarray(values)
    if (
        raw.ndim != 1
        or raw.size == 0
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.bool_)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        raise ValueError(f"{name} must be a nonempty one-dimensional real cost vector")
    result = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite costs")
    return result


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks, so ties do not bias the correlation."""
    values = _cost_vector(values, name="values")
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if len(unique) != len(values):
        sums = np.zeros(len(unique), dtype=np.float64)
        np.add.at(sums, inverse, ranks)
        ranks = (sums / counts)[inverse]
    return ranks


def _aligned_cost_vectors(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left = _cost_vector(a, name="left costs")
    right = _cost_vector(b, name="right costs")
    if left.shape != right.shape:
        raise ValueError("cost vectors must be aligned and have equal lengths")
    return left, right


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation with average ties; NaN only for a mathematically undefined constant."""
    a, b = _aligned_cost_vectors(a, b)
    ra, rb = _rankdata(a), _rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def finite_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Return None for a valid constant-input correlation; reject malformed/nonfinite inputs."""
    value = spearman(a, b)
    return float(value) if np.isfinite(value) else None


def rank_order(costs: np.ndarray) -> np.ndarray:
    """Candidate indices from cheapest to most expensive, with stable finite ties."""
    return np.argsort(_cost_vector(costs, name="costs"), kind="mergesort")


def oracle_best_rank_percentile(order: np.ndarray, oracle_index: int) -> float:
    """Percentile position of an oracle index in a complete candidate permutation."""
    permutation = np.asarray(order)
    if (
        permutation.ndim != 1
        or not np.issubdtype(permutation.dtype, np.integer)
        or np.issubdtype(permutation.dtype, np.bool_)
        or permutation.size == 0
        or not np.array_equal(np.sort(permutation), np.arange(len(permutation)))
    ):
        raise ValueError("order must be a nonempty permutation of candidate indices")
    if (
        isinstance(oracle_index, (bool, np.bool_))
        or not isinstance(oracle_index, (int, np.integer))
        or not 0 <= int(oracle_index) < len(permutation)
    ):
        raise ValueError("oracle_index must be a valid candidate index")
    if len(permutation) == 1:
        return 0.0
    position = int(np.flatnonzero(permutation == int(oracle_index))[0])
    return 100.0 * position / (len(permutation) - 1)
