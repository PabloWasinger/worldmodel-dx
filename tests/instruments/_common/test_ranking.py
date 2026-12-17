from __future__ import annotations

import numpy as np
import pytest

from worldmodel_dx.instruments._common.ranking import (
    finite_spearman,
    oracle_best_rank_percentile,
    rank_order,
)


def test_rank_order_preserves_stable_finite_ties() -> None:
    np.testing.assert_array_equal(rank_order(np.array([2.0, 1.0, 1.0])), [1, 2, 0])


@pytest.mark.parametrize(
    "values",
    [np.array([0.0, np.nan]), np.array([0.0, np.inf]), np.array([[0.0, 1.0]])],
)
def test_rank_order_rejects_nonfinite_or_nonvector_costs(values: np.ndarray) -> None:
    with pytest.raises(ValueError, match="finite|one-dimensional"):
        rank_order(values)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (np.array([0.0, 1.0]), np.array([0.0])),
        (np.array([0.0, np.nan]), np.array([0.0, 1.0])),
        (np.array([[0.0, 1.0]]), np.array([0.0, 1.0])),
    ],
)
def test_finite_spearman_rejects_misaligned_or_nonfinite_cost_vectors(
    left: np.ndarray, right: np.ndarray
) -> None:
    with pytest.raises(ValueError, match="finite|one-dimensional|aligned"):
        finite_spearman(left, right)


def test_oracle_best_rank_percentile_validates_permutation_and_index() -> None:
    assert oracle_best_rank_percentile(np.array([2, 1, 0]), 2) == pytest.approx(0.0)
    for order, index in (
        (np.array([0, 0, 1]), 1),
        (np.array([0, 2]), 0),
        (np.array([0, 1]), -1),
        (np.array([0, 1]), 2),
    ):
        with pytest.raises(ValueError, match="permutation|index"):
            oracle_best_rank_percentile(order, index)
