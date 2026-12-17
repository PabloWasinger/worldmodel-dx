"""Known-answer tests for `dummy/latent_norm`.

`measure(latents, *, params) -> {"mean_norm": float, "per_source": {...}}` is a pure
function over an array of latent vectors: the mean of each row's L2 norm, plus the same
statistic broken down by the source label `params["source_labels"]` names for each row
(design decision 8: "measure receives arrays plus ... the source labels of the
composition, and returns per_source"; `measure.py`'s own docstring: "receiving the window
source labels through params so the result is reported per source"). `controls.
shuffled_dims` is the one control this instrument ships (decision 10): it permutes each
latent's own dimensions, an operation the L2 norm is invariant to, so the known answer
below survives it unchanged.

Both `measure` and `shuffled_dims` still `raise NotImplementedError` (task 1.1's
docstring-only skeleton); this file is task 3.1's red phase, made green by task 3.2.
"""

from __future__ import annotations

import numpy as np
import pytest

from worldmodel_dx.instruments.dummy.latent_norm.controls import shuffled_dims
from worldmodel_dx.instruments.dummy.latent_norm.measure import measure

#: Four unit vectors (L2 norm 1) in different directions, so a dimension permutation is not
#: trivially the identity on every row.
_UNIT_VECTORS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.6, 0.8, 0.0],
    ]
)


def _source_labels(n: int, label: str = "synthetic") -> list[str]:
    return [label] * n


def test_measure_reports_mean_norm_one_for_unit_vectors() -> None:
    """Every row of `_UNIT_VECTORS` has L2 norm 1, so the pooled `mean_norm` is 1.0."""
    params = {"source_labels": _source_labels(len(_UNIT_VECTORS))}

    result = measure(_UNIT_VECTORS, params=params)

    assert result["mean_norm"] == pytest.approx(1.0)


def test_shuffled_dims_control_reports_the_same_mean_norm() -> None:
    """project rules: "controls.py: at least one control (placebo,
    baseline, shuffle)" -- permuting a vector's own dimensions leaves its L2 norm
    unchanged, so `measure` on the shuffled latents gives the same known answer, 1.0."""
    params = {"source_labels": _source_labels(len(_UNIT_VECTORS))}

    shuffled = shuffled_dims(_UNIT_VECTORS)
    result = measure(shuffled, params=params)

    assert shuffled.shape == _UNIT_VECTORS.shape
    assert result["mean_norm"] == pytest.approx(1.0)


def test_measure_reports_zero_for_zero_latents() -> None:
    latents = np.zeros((4, 3))
    params = {"source_labels": _source_labels(len(latents))}

    result = measure(latents, params=params)

    assert result["mean_norm"] == pytest.approx(0.0)


def test_measure_reports_per_source_keyed_by_source_label() -> None:
    """Design decision 8: "returns per_source" -- one source of unit vectors and one of
    zero vectors, so each source's own mean_norm is distinguishable from the pooled one."""
    latents = np.concatenate([_UNIT_VECTORS[:2], np.zeros((2, 3))], axis=0)
    params = {"source_labels": ["trained", "trained", "random", "random"]}

    result = measure(latents, params=params)

    assert set(result["per_source"]) == {"trained", "random"}
    assert result["per_source"]["trained"] == pytest.approx(1.0)
    assert result["per_source"]["random"] == pytest.approx(0.0)
    # The pooled mean_norm still covers every row, not just one source.
    assert result["mean_norm"] == pytest.approx(0.5)
