"""The canonical table and figure `certified_success` builds from its `metrics.json`

 -- success rate with its interval, graded outcomes, the oracle ceiling and
`model_over_oracle`, the screened-out and already-solved counts.

Task 4.2 (tasks.md Section 4, "Runner integration"): `core/runner/registry.py::discover`
requires a callable `report` in every instrument directory that carries a `requires.yaml`
(`_import_named` raises otherwise), so this lands alongside the `requires.yaml` this task
fills rather than task 2.2 (that task's own scope, per tasks.md, was `measure.py` only).
"""

from __future__ import annotations

from typing import Any


def _fmt(value: Any, digits: int = 3) -> str:
    """`None` prints as `"-"`; a float rounds to `digits`; anything else prints as-is."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report(metrics: dict[str, Any]) -> str:
    """One row per headline metric, the oracle ceiling and the screening counts, plus one row
    per control's own success rate (design.md decisions 2, 3)."""
    ci = metrics.get("success_rate_ci")
    ci_text = f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else "-"

    lines = [
        "metric\tvalue",
        f"success_rate\t{_fmt(metrics.get('success_rate'))}",
        f"success_rate_ci\t{ci_text}",
        f"official_success_rate\t{_fmt(metrics.get('official_success_rate'))}",
        f"threshold_units_median\t{_fmt(metrics.get('threshold_units_median'))}",
        f"per_dim_final_error_status\t{_fmt(metrics.get('per_dim_final_error_status'))}",
        f"n_episodes\t{_fmt(metrics.get('n_episodes'))}",
        f"oracle_success_rate\t{_fmt(metrics.get('oracle_success_rate'))}",
        f"model_over_oracle\t{_fmt(metrics.get('model_over_oracle'))}",
        f"eligibility\t{_fmt(metrics.get('eligibility'))}",
        f"eligibility_reason\t{_fmt(metrics.get('eligibility_reason'))}",
        f"comparison_id\t{_fmt(metrics.get('comparison_id'))}",
        f"screened_out\t{_fmt(metrics.get('screened_out'))}",
        f"already_solved\t{_fmt(metrics.get('already_solved'))}",
    ]

    per_dim = metrics.get("per_dim_final_error")
    if per_dim:
        lines.append("per_dim_final_error:")
        for name, error in sorted(per_dim.items()):
            lines.append(f"  {name}\t{_fmt(error)}")

    gate = metrics.get("gate") or {}
    if gate:
        lines.append(f"validity_gate\t{_fmt(gate.get('status'))}")
        lines.append(f"validity_gate_reason\t{_fmt(gate.get('reason'))}")
    if metrics.get("oracle_unavailable"):
        lines.append(f"oracle_unavailable\t{_fmt(metrics['oracle_unavailable'].get('reason'))}")

    controls = metrics.get("controls") or {}
    if controls:
        lines.append("controls:")
        for name, control_metrics in sorted(controls.items()):
            lines.append(f"  {name}.success_rate\t{_fmt(control_metrics.get('success_rate'))}")

    return "\n".join(lines)
