"""`measure(sequence_score, sequence_rank, shuffled_score, shuffled_rank, random_score,
random_rank, *, rebound_tolerance=0.01, params=None) -> {site: {...}, ...}`: a pure function over
the three `inlp` aliases' own `score.<site>`/`rank.<site>`
arrays that imports no model, no environment and no Hydra.

Each requested site's own `sequence`/`shuffled`/`random` arrays reach this function already
grouped by site (`core/runner/run.py::_named_arrays`'s own dot-prefix grouping: `inlp`'s
`score.<site>` stores group under `f"{alias}_score"` as `{site: array}`, exactly the way
`activations.output_schema`'s own `act.<site>` groups under `act`), so `sequence_score[site]`
is that site's `(R + 1, n_metrics)` held-out score array and `sequence_rank[site]` its `(R,)`
per-round rank -- never re-derived from a flat name, since three aliases share the same
prefixes and the bare, unaliased names are ambiguous (`_named_arrays`'s own "bare when
unique" rule).

Each site's own stopping metric, task and per-round metric names live in the `sequence`
alias's own producer metadata (`params["meta"]["sequence"]["sites"][site]`,
`core/runner/run.py::_instrument_params`'s own `meta` mapping keyed by alias -- the same
boundary `heads/benchmark/measure.py`'s own module docstring documents for `head_meta`/
`control_meta`) -- never re-resolved here, since the stopping rule is a producer-level
parameter this instrument only reads, not one it recomputes.

The reported `curve` is the stopping metric's own column across every round `sequence_score`
recorded (spec.md: "the held-out score per round"). `n_rebounds` counts adjacent rounds whose
score moves the *wrong* way by more than `rebound_tolerance`: for a `below` stopping rule
(`r2`, `accuracy`, `auroc`) the score should fall each round, so a rebound is a rise; for the
`above` rule (`circular_mae_deg`) the score should rise, so a rebound is a fall (design decision
6: "for circular MAE a rebound is a drop").

`shuffled_k_star` reads straight off the `shuffled` alias's own metadata -- no recomputation,
since the shuffled sequence is its own complete run. `random_score_at_k_star` reads the
`random` alias's own stopping-metric curve at the round whose cumulative removed dimension is
the *largest* not exceeding the `sequence` alias's own `k_star` (design decision 5: "read at
the dimension equal to `K*` (the last round whose cumulative removed dimension does not exceed
`K*`)") -- `None` when `sequence`'s own `k_star` is `None` (design.md's own `reached=False`
case, spec.md "Not reached": "reports no `K*`", so no dimension to look the random curve up
at). `chance` is the stopping metric's own analytic chance (spec.md: "R² 0, AUROC 0.5, accuracy
the majority-class rate of test, circular MAE 90 degrees"), read from `test_majority_rate` in
the `sequence` alias's own metadata for `accuracy`, a fixed constant otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

#: Analytic chance for every stopping metric but `accuracy`, whose chance is the test split's
#: own majority-class rate (spec.md "The `probing/inlp` instrument").
_FIXED_CHANCE: dict[str, float] = {
    "r2": 0.0,
    "auroc": 0.5,
    "circular_mae_deg": 90.0,
}

#: Stopping metrics scored so that a lower value is better (design decision 6): a rebound is a
#: *rise* on these; on every other stopping metric (`circular_mae_deg`) a rebound is a *fall*.
_LOWER_IS_BETTER: frozenset[str] = frozenset({"r2", "accuracy", "auroc"})


def _cumulative_ranks(rank: np.ndarray) -> np.ndarray:
    """`(len(rank) + 1,)`: the cumulative directions removed *before* each row of the paired
    score array -- row 0 is 0 (nothing removed yet), row `i` is `sum(rank[:i])`."""
    rank = np.asarray(rank, dtype=np.int64).reshape(-1)
    return np.concatenate([[0], np.cumsum(rank)])


def _round_at_dimension(rank: np.ndarray, dimension: int) -> int:
    """The largest row index whose cumulative removed dimension does not exceed `dimension`
    (design decision 5's own read rule) -- `0` when even round 0's cumulative (always 0) would
    exceed it, which never happens since `dimension >= 0`."""
    cumulative = _cumulative_ranks(rank)
    eligible = np.nonzero(cumulative <= dimension)[0]
    return int(eligible[-1]) if len(eligible) else 0


def _n_rebounds(curve: np.ndarray, *, metric: str, tolerance: float) -> int:
    """Adjacent-round moves against the metric's own intended direction, beyond `tolerance`
    (module docstring)."""
    if len(curve) < 2:
        return 0
    deltas = np.diff(curve)
    wrong_direction = deltas > tolerance if metric in _LOWER_IS_BETTER else -deltas > tolerance
    return int(np.count_nonzero(wrong_direction))


def _chance(metric: str, site_meta: Mapping[str, Any]) -> float:
    if metric == "accuracy":
        rate = site_meta.get("test_majority_rate")
        return float(rate) if rate is not None else 0.5
    return _FIXED_CHANCE[metric]


def _site_result(
    site: str,
    *,
    sequence_score: np.ndarray,
    sequence_meta: Mapping[str, Any],
    shuffled_meta: Mapping[str, Any],
    random_score: np.ndarray,
    random_rank: np.ndarray,
    stop_metric: str,
    rebound_tolerance: float,
) -> dict[str, Any]:
    metric_names: list[str] = list(sequence_meta.get("metrics") or [])
    metric_index = metric_names.index(stop_metric)
    curve = np.asarray(sequence_score, dtype=np.float64)[:, metric_index]

    k_star = sequence_meta.get("k_star")
    random_score_at_k_star: float | None = None
    if k_star is not None:
        random_curve = np.asarray(random_score, dtype=np.float64)[:, metric_index]
        round_index = _round_at_dimension(random_rank, int(k_star))
        round_index = min(round_index, len(random_curve) - 1)
        random_score_at_k_star = float(random_curve[round_index])

    return {
        "task": sequence_meta.get("task"),
        "stop_metric": stop_metric,
        "metrics": metric_names,
        "curve": [float(v) for v in curve],
        "k_star": k_star,
        "reached": bool(sequence_meta.get("reached")),
        "n_rebounds": _n_rebounds(curve, metric=stop_metric, tolerance=rebound_tolerance),
        "shuffled_k_star": shuffled_meta.get("k_star"),
        "random_score_at_k_star": random_score_at_k_star,
        "chance": _chance(stop_metric, sequence_meta),
    }


def measure(
    sequence_score: Mapping[str, np.ndarray],
    sequence_rank: Mapping[str, np.ndarray],
    shuffled_score: Mapping[str, np.ndarray],
    shuffled_rank: Mapping[str, np.ndarray],
    random_score: Mapping[str, np.ndarray],
    random_rank: Mapping[str, np.ndarray],
    *,
    rebound_tolerance: float = 0.01,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One entry per requested site, in the `sequence` alias's own request order (module
    docstring)."""
    if not sequence_score:
        raise ValueError("probing/inlp needs at least one site")
    meta = (params or {}).get("meta") or {}
    sequence_sites = (meta.get("sequence") or {}).get("sites") or {}
    shuffled_sites = (meta.get("shuffled") or {}).get("sites") or {}
    stop_metric = ((meta.get("sequence") or {}).get("inputs") or {}).get("stop", {}).get("metric")
    if stop_metric is None:
        raise ValueError("probing/inlp needs the sequence alias's own resolved 'stop' metric")

    result: dict[str, Any] = {}
    for site in sequence_score:
        result[site] = _site_result(
            site,
            sequence_score=sequence_score[site],
            sequence_meta=sequence_sites.get(site) or {},
            shuffled_meta=shuffled_sites.get(site) or {},
            random_score=random_score[site],
            random_rank=random_rank[site],
            stop_metric=stop_metric,
            rebound_tolerance=rebound_tolerance,
        )
    return result
