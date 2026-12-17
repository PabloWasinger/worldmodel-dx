"""Known-answer test for the shared clustered bootstrap interval (design "Decisions" 5,
port-prediction-instruments; tasks.md 3.1: "port of the origin bootstrap test if present").

Ported from `tests/test_eval_v1.py::test_clustered_bootstrap_resamples_whole_episodes` at
`2e5abcb` (`WMDX_LEGACY_REPO`) -- the origin's only direct test of `clustered_bootstrap_ci`
itself (`probing/bootstrap.py`, re-exported by `evals/v1.py` for `_prediction_metrics` and
`_rollout_metrics`), so it is present and is ported rather than the task's fallback pair.

Two episodes of two identical values each (`{0: 1.0, 1: 3.0}`): resampling individual rows
could produce a mean anywhere in `{1.0, 1.5, 2.0, 2.5, 3.0}`, but resampling whole clusters
(episodes) with replacement can only ever combine one whole episode's value with another's --
the possible means collapse to exactly `{1.0, 2.0, 3.0}`. A passing interval of `(1.0, 3.0)`
containing `2.0` therefore demonstrates the resampling unit is the episode, not the row
(tasks.md 3.1: "resampling is by whole episodes"), the same design decision `one_step` and
`rollout_error` both depend on (design "Decisions" 5).

`clustered_bootstrap_ci` still raises `NotImplementedError` (task 1.2's skeleton); this file
is task 3.1's red phase, made green by task 3.2.
"""

from __future__ import annotations

import numpy as np
import pytest

from worldmodel_dx.instruments._common.bootstrap import clustered_bootstrap_ci


def test_clustered_bootstrap_ci_resamples_whole_episodes() -> None:
    """Ported verbatim from `tests/test_eval_v1.py::
    test_clustered_bootstrap_resamples_whole_episodes` at `2e5abcb`: the interval of the mean
    of `values` clustered by `clusters` is exactly `[1.0, 3.0]` -- the only means a
    whole-episode resample of two episodes valued `1.0` and `3.0` can ever produce are `1.0`,
    `2.0` and `3.0` (module docstring)."""
    values = np.array([1.0, 1.0, 3.0, 3.0])
    clusters = np.array([0, 0, 1, 1])

    low, high = clustered_bootstrap_ci(
        lambda indices: float(values[indices].mean()),
        clusters,
        n_resamples=200,
        confidence=0.95,
        rng=np.random.default_rng(0),
    )

    assert low == pytest.approx(1.0)
    assert high == pytest.approx(3.0)
    assert low <= 2.0 <= high
