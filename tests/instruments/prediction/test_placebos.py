"""Known-answer tests for `prediction/placebos`.

`measure(real, action_shuffle, target_shuffle, copy_last) -> {"<name>": {"mean", "median",
"std", "p90", "mean_ratio_vs_real", "median_ratio_vs_real", "auroc_impossible_higher"}}` is
`analysis/checkpoint.py::error_summary` and `auroc_impossible_higher` (`2e5abcb`,
`WMDX_LEGACY_REPO`) ported to this repo's four named error vectors: each placebo's ratio to
`real` and its AUROC against `real` (`sklearn.metrics.roc_auc_score` of labels `0` for `real`
and `1` for the placebo, scored by the error values themselves -- "impossible" scoring higher
is what a positive AUROC means).

Both known answers below are pure array facts (spec.md states them abstractly -- "a placebo
equals `real`", "a placebo larger everywhere" -- independent of any model or dataset) and are
exact properties of `roc_auc_score` itself: two identical distributions are all ties, which
`roc_auc_score` scores at exactly 0.5; one distribution strictly larger than the other on
every pairing (not merely elementwise) is fully separated, scored at exactly 1.0.

`measure` still raises `NotImplementedError` (task 1.2's skeleton); this file is task 3.1's
red phase, made green by task 3.2.
"""

from __future__ import annotations

import numpy as np
import pytest

from worldmodel_dx.instruments.prediction.placebos.measure import measure
from worldmodel_dx.instruments.prediction.placebos.report import report

#: An arbitrary distribution with some spread, so `mean`/`median`/`std`/`p90` are not all
#: degenerate -- the known answers below (ratios, AUROC) hold for any such `real`.
_REAL = np.array([0.1, 0.2, 0.3, 0.4, 0.5])


def test_measure_reports_ratio_one_and_auroc_half_for_an_identical_placebo() -> None:
    """spec.md "Placebos instrument", "Identical placebo": "a placebo equals `real`" gives
    "its ratios are 1 and its AUROC is 0.5" -- checked for all three placebos at once, since
    `measure` scores each of `action_shuffle`, `target_shuffle` and `copy_last` against
    `real` independently."""
    identical = _REAL.copy()

    result = measure(_REAL, identical, identical, identical)

    for name in ("action_shuffle", "target_shuffle", "copy_last"):
        assert result[name]["mean_ratio_vs_real"] == pytest.approx(1.0)
        assert result[name]["median_ratio_vs_real"] == pytest.approx(1.0)
        assert result[name]["auroc_impossible_higher"] == pytest.approx(0.5)


def test_measure_reports_auroc_one_for_a_placebo_larger_everywhere() -> None:
    """spec.md "Placebos instrument", "Identical placebo": "a placebo larger everywhere gives
    AUROC 1" -- `larger` exceeds every value of `real`, not merely its own corresponding row
    (module docstring: full separation, not elementwise dominance), giving `roc_auc_score`
    exactly 1.0. The other two placebos are left identical to `real`, still exactly 0.5 --
    pinning that each placebo is scored on its own, not pooled together."""
    larger = _REAL + 1000.0

    result = measure(_REAL, larger, _REAL, _REAL)

    assert result["action_shuffle"]["auroc_impossible_higher"] == pytest.approx(1.0)
    assert result["target_shuffle"]["auroc_impossible_higher"] == pytest.approx(0.5)
    assert result["copy_last"]["auroc_impossible_higher"] == pytest.approx(0.5)


def test_measure_partitions_placebos_by_source_without_replacing_pooled_results() -> None:
    real = np.array([1.0, 1.0, 2.0, 2.0])
    action = np.array([2.0, 2.0, 8.0, 8.0])
    source_labels = ["A", "A", "B", "B"]
    params = {"source_labels_by_alias": {"transitions": {"transition_episodes": source_labels}}}

    result = measure(real, action, real, real, params=params)

    assert result["action_shuffle"]["mean"] == pytest.approx(5.0)
    assert set(result["per_source"]) == {"A", "B"}
    assert result["per_source"]["A"]["action_shuffle"]["mean"] == pytest.approx(2.0)
    assert result["per_source"]["B"]["action_shuffle"]["mean"] == pytest.approx(8.0)
    rendered = report(result)
    assert "pooled" in rendered
    assert "A" in rendered


def test_measure_reports_null_ratio_and_reason_for_perfect_real_baseline() -> None:
    zeros = np.zeros(4)
    result = measure(zeros, np.ones(4), np.full(4, 2.0), np.full(4, 3.0))

    item = result["action_shuffle"]
    assert item["mean"] == pytest.approx(1.0)
    assert item["mean_ratio_vs_real"] is None
    assert item["median_ratio_vs_real"] is None
    assert item["ratio_status"] == {
        "mean_ratio_vs_real": {
            "status": "unavailable",
            "reason": "real mean is zero",
        },
        "median_ratio_vs_real": {
            "status": "unavailable",
            "reason": "real median is zero",
        },
    }
    assert "real mean is zero" in report(result)


def test_measure_rejects_misaligned_placebo_source_labels() -> None:
    params = {"source_labels_by_alias": {"transitions": {"transition_episodes": ["A"]}}}
    with pytest.raises(ValueError, match="row-aligned"):
        measure(np.ones(2), np.ones(2), np.ones(2), np.ones(2), params=params)
