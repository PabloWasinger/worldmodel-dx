"""The canonical table and figure `selection_availability` builds from its `metrics.json`
 -- availability, argmin and refined-mean success, Spearman,
regret medians, oracle-best-rank percentile and the derived selection-failure fraction
(design.md decision 4: the report prints both the derived fraction and the discrepancy with
the plan's cited figure).

Task 4.2 (tasks.md Section 4, "Runner integration"): `core/runner/registry.py::discover`
requires a callable `report` in every instrument directory that carries a `requires.yaml`
(`_import_named` raises otherwise), so this lands alongside the `requires.yaml` this task
fills rather than task 3.2 (that task's own scope, per tasks.md, was `measure.py` only).
"""

from __future__ import annotations

from typing import Any

#: proposal.md cites 91% for the square zero-shot cell; design.md decision 4 records that the
#: derived fraction from the stored block is 1.0, not that figure -- the report prints both so
#: the discrepancy stays visible rather than silently favoring one number.
_PLAN_CITED_SELECTION_FAILURE_FRACTION = 0.91


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report(metrics: dict[str, Any]) -> str:
    """Availability against selection success, the rank statistics, and the derived
    selection-failure fraction beside the plan's own cited figure (design.md decision 4)."""
    failure_fraction = metrics.get("selection_failure_fraction")
    lines = [
        "metric\tvalue",
        f"n_replans\t{_fmt(metrics.get('n_replans'))}",
        f"candidate_available_official_rate\t{_fmt(metrics.get('candidate_available_official_rate'))}",
        f"candidate_available_final_rate\t{_fmt(metrics.get('candidate_available_final_rate'))}",
        f"argmin_final_success_rate\t{_fmt(metrics.get('argmin_final_success_rate'))}",
        f"refined_mean_final_success_rate\t{_fmt(metrics.get('refined_mean_final_success_rate'))}",
        f"spearman_final_mean\t{_fmt(metrics.get('spearman_final_mean'))}",
        f"spearman_status\t{_fmt(metrics.get('spearman_status'))}",
        f"argmin_regret_median\t{_fmt(metrics.get('argmin_regret_median'))}",
        f"refined_mean_regret_status\t{_fmt(metrics.get('refined_mean_regret_status'))}",
        f"refined_mean_regret_median\t{_fmt(metrics.get('refined_mean_regret_median'))}",
        f"legacy_unmatched_status\t{_fmt(metrics.get('legacy_unmatched_status'))}",
        f"legacy_unmatched_refined_mean_regret_median\t{_fmt(metrics.get('legacy_unmatched_refined_mean_regret_median'))}",
        f"oracle_best_rank_percentile_median\t{_fmt(metrics.get('oracle_best_rank_percentile_median'))}",
        f"selection_failure_fraction\t{_fmt(failure_fraction)}"
        f" (plan cites {_PLAN_CITED_SELECTION_FAILURE_FRACTION:.2f})",
    ]

    controls = metrics.get("controls") or {}
    if controls:
        lines.append("controls:")
        for name, control_metrics in sorted(controls.items()):
            lines.append(
                f"  {name}.spearman_final_mean\t{_fmt(control_metrics.get('spearman_final_mean'))}"
            )

    return "\n".join(lines)
