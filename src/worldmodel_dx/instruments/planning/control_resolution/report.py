"""The canonical table and figure `control_resolution` builds from its `metrics.json`
 -- the fractions within 2 and 5 threshold units, the
threshold-unit distribution and the difficulty bins.

Task 4.2 (tasks.md Section 4, "Runner integration"): `core/runner/registry.py::discover`
requires a callable `report` in every instrument directory that carries a `requires.yaml`
(`_import_named` raises otherwise), so this lands alongside the `requires.yaml` this task
fills rather than task 2.2 (that task's own scope, per tasks.md, was `measure.py` only).
"""

from __future__ import annotations

from typing import Any


def _fmt(value: Any, digits: int = 3) -> str:
    """`None` prints as `"-"` (a native closed_loop artifact's threshold-derived fields
    degrade to `None`, a documented gap rather than a crash); a float rounds to `digits`."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report(metrics: dict[str, Any]) -> str:
    """The headline fractions and threshold statistics, one row per difficulty bin
    (`measure.py::DIFFICULTY_BINS`), plus one row per control's own headline fraction
    (design.md decision 6)."""
    lines = [
        "metric\tvalue",
        f"frac_within_2_thresholds\t{_fmt(metrics.get('frac_within_2_thresholds'))}",
        f"frac_within_5_thresholds\t{_fmt(metrics.get('frac_within_5_thresholds'))}",
        f"threshold_units_mean\t{_fmt(metrics.get('threshold_units_mean'))}",
        f"threshold_units_median\t{_fmt(metrics.get('threshold_units_median'))}",
    ]

    bins = metrics.get("difficulty_bins") or []
    if bins:
        lines.append("difficulty_bins:")
        lines.append("  lower\tupper\tn\tofficial_rate\tfinal_rate")
        for row in bins:
            lines.append(
                "  "
                f"{_fmt(row.get('lower'))}\t{_fmt(row.get('upper'))}\t{row.get('n', 0)}\t"
                f"{_fmt(row.get('official_success_rate'))}\t{_fmt(row.get('final_success_rate'))}"
            )

    controls = metrics.get("controls") or {}
    if controls:
        lines.append("controls:")
        for name, control_metrics in sorted(controls.items()):
            lines.append(
                f"  {name}.frac_within_2_thresholds\t"
                f"{_fmt(control_metrics.get('frac_within_2_thresholds'))}"
            )

    return "\n".join(lines)
