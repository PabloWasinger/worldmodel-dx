"""`measure(episodes, *, protocol=None, goal_offset=None, params=None) -> {
"frac_within_2_thresholds", "frac_within_5_thresholds", "threshold_units_mean",
"threshold_units_median", "difficulty_bins"}` (design.md "Contracts"): a pure function over
the `episodes` array of a `plans` artifact, porting `summarize_difficulty_bins` (and the
threshold-fraction reductions of `summarize_outcomes`) from `mpc/metrics.py` at `2e5abcb`
(WMDX_LEGACY_REPO). Refuses arrays produced under a contract with another `protocol` or
`goal_offset` than its own parameters (design.md decision 1) and reads
finite, nonnegative best criterion distances when present through the shared accessor for
native plural and legacy singular keys. This module and
`certified_success/measure.py` reuse that accessor and the shared contract check.

Imports no model, no environment, no Hydra.

Design decision 6: "the graded resolution of the criterion... reports how close failed
episodes got: fractions within 2 and 5 threshold units, the threshold-unit distribution and
the difficulty bins of `summarize_difficulty_bins`."
"""

from __future__ import annotations

from typing import Any

import numpy as np

from worldmodel_dx.instruments._common.contracts import (
    check_contract,
    episode_distance,
    threshold_units,
)

# Ported verbatim from `mpc/metrics.py::DIFFICULTY_BINS`.
DIFFICULTY_BINS = ((1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, np.inf))


def _difficulty_bins(episodes: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Port of `mpc/metrics.py::summarize_difficulty_bins`: episodes bucketed by
    `initial_criterion_distance`, each bin reporting its size, success rates and cost
    medians -- empty bins stay in the list with `n=0` and `None` medians rather than being
    dropped, so a report always names all four bins.
    """
    initial = episode_distance(episodes, "initial_criterion_distance")
    if initial is None:
        return [
            {
                "lower": float(low),
                "upper": None if np.isinf(high) else float(high),
                "n": 0,
                "official_success_rate": None,
                "final_success_rate": None,
                "best_criterion_distance_median": None,
                "final_criterion_distance_median": None,
            }
            for low, high in DIFFICULTY_BINS
        ]

    n = len(initial)
    official = np.asarray(episodes.get("official_success", np.zeros(n, dtype=bool)), dtype=bool)
    final = np.asarray(episodes.get("final_success", np.zeros(n, dtype=bool)), dtype=bool)
    # Missing best/final distance arrays leave their corresponding bin medians unavailable.
    # `final_criterion_distance`, when present, no longer falls back to `best_cost` when that
    # is absent -- an unset `final_cost` degrades to `None` too rather than silently reusing a
    # different field's value.
    best_cost = threshold_units(episodes)
    final_cost = episode_distance(episodes, "final_criterion_distance")

    lengths = [len(initial), len(official), len(final)]
    if best_cost is not None:
        lengths.append(len(best_cost))
    if final_cost is not None:
        lengths.append(len(final_cost))
    if len(set(lengths)) != 1:
        raise ValueError("Difficulty-bin outcome arrays must align by episode")

    report: list[dict[str, Any]] = []
    for low, high in DIFFICULTY_BINS:
        selected = (initial >= low) & (initial < high)
        count = int(selected.sum())
        report.append(
            {
                "lower": float(low),
                "upper": None if np.isinf(high) else float(high),
                "n": count,
                "official_success_rate": float(official[selected].mean()) if count else None,
                "final_success_rate": float(final[selected].mean()) if count else None,
                "best_criterion_distance_median": (
                    float(np.median(best_cost[selected]))
                    if count and best_cost is not None
                    else None
                ),
                "final_criterion_distance_median": (
                    float(np.median(final_cost[selected]))
                    if count and final_cost is not None
                    else None
                ),
            }
        )
    return report


def measure(
    episodes: dict[str, np.ndarray],
    *,
    protocol: str | None = None,
    goal_offset: int | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The graded resolution of the success criterion: how close episodes got in threshold
    units, regardless of whether they crossed the binary success boundary -- a graded floor
    that stays informative when the strict criterion is never met (`mpc/metrics.py`'s own
    docstring for the same fractions, ported here as this instrument's headline).
    """
    check_contract(
        params, protocol=protocol, goal_offset=goal_offset, instrument_name="control_resolution"
    )

    threshold_units_arr = threshold_units(episodes)
    n = len(threshold_units_arr) if threshold_units_arr is not None else 0

    return {
        "frac_within_2_thresholds": float((threshold_units_arr < 2.0).mean()) if n else None,
        "frac_within_5_thresholds": float((threshold_units_arr < 5.0).mean()) if n else None,
        "threshold_units_mean": float(threshold_units_arr.mean()) if n else None,
        "threshold_units_median": float(np.median(threshold_units_arr)) if n else None,
        "difficulty_bins": _difficulty_bins(episodes),
    }
