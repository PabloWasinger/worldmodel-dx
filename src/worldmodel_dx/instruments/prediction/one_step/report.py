"""The canonical table `one_step` builds from its `metrics.json`."""

from __future__ import annotations

from typing import Any


def report(metrics: dict[str, Any]) -> str:
    """One row: `mse_pred`, `mse_copy_last`, the derived `skill` and its `skill_ci` (design
    "Contracts": instruments/prediction/one_step/measure.py, port-prediction-instruments)."""
    lines = ["source\tmse_pred\tmse_copy_last\tskill\tskill_ci\tuncertainty"]

    def number(value: Any) -> str:
        return "" if value is None else f"{value:.6f}"

    def append_row(source: str, block: dict[str, Any]) -> None:
        skill_ci = block.get("skill_ci")
        block_ci = f"[{skill_ci[0]:.6f}, {skill_ci[1]:.6f}]" if skill_ci is not None else ""
        uncertainty = block.get("uncertainty", {})
        reason = uncertainty.get("reason", "") if isinstance(uncertainty, dict) else ""
        lines.append(
            f"{source}\t{number(block.get('mse_pred'))}\t"
            f"{number(block.get('mse_copy_last'))}\t{number(block.get('skill'))}\t{block_ci}\t{reason}"
        )

    append_row("pooled", metrics)
    for source, block in metrics.get("per_source", {}).items():
        append_row(str(source), block)
    return "\n".join(lines)
