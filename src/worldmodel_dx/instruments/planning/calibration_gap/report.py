"""The canonical table and figure `calibration_gap` builds from its `metrics.json`
 -- per selector `rho_predicted`, `rho_real_latent`,
`calibration_gap` and the SCSA report.

Task 4.2 (tasks.md Section 4, "Runner integration"): `core/runner/registry.py::discover`
requires a callable `report` in every instrument directory that carries a `requires.yaml`
(`_import_named` raises otherwise), so this lands alongside the `requires.yaml` this task
fills rather than task 3.2 (that task's own scope, per tasks.md, was `measure.py` only).
"""

from __future__ import annotations

from typing import Any


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report(metrics: dict[str, Any]) -> str:
    """One row per selector's own calibration report (`measure.py`'s own per-selector dict);
    `"controls"` is not a selector and is reported separately, one row per control."""
    lines = [
        "selector\trho_predicted\trho_real_latent\tcalibration_gap\tspearman\t"
        "spearman_status\trho_real_latent_status\tcalibration_gap_status"
    ]
    for name, selector_report in sorted(metrics.items()):
        if name == "controls":
            continue
        lines.append(
            f"{name}\t{_fmt(selector_report.get('rho_predicted_mean'))}\t"
            f"{_fmt(selector_report.get('rho_real_latent_mean'))}\t"
            f"{_fmt(selector_report.get('calibration_gap_mean'))}\t"
            f"{_fmt(selector_report.get('spearman_mean'))}\t"
            f"{_fmt(selector_report.get('spearman_status'))}\t"
            f"{_fmt(selector_report.get('rho_real_latent_status'))}\t"
            f"{_fmt(selector_report.get('calibration_gap_status'))}"
        )

    controls = metrics.get("controls") or {}
    if controls:
        lines.append("controls:")
        for control_name, control_metrics in sorted(controls.items()):
            for selector_name, selector_report in sorted(control_metrics.items()):
                lines.append(
                    f"  {control_name}.{selector_name}.calibration_gap_mean\t"
                    f"{_fmt(selector_report.get('calibration_gap_mean'))}"
                )

    return "\n".join(lines)
