"""The canonical table and skill-versus-horizon figure `rollout_error` builds from its
`metrics.json` (design "Contracts", port-prediction-instruments: "report.py of each: the
canonical table (and the skill-versus-horizon figure for `rollout_error`)").
"""

from __future__ import annotations

from typing import Any


def report(metrics: dict[str, Any]) -> str:
    """One row per horizon of `metrics["per_horizon"]` (`mse_real`, `mse_copy_last`,
    `skill`, `skill_ci`), plus the skill-versus-horizon figure (design "Contracts":
    instruments/prediction/rollout_error/measure.py)."""
    per_horizon: dict[Any, dict[str, Any]] = metrics.get("per_horizon", {})
    horizons = sorted(per_horizon, key=int)

    lines = ["source\thorizon\tmse_real\tmse_copy_last\tskill\tskill_ci\tuncertainty"]

    def number(value: Any) -> str:
        return "" if value is None else f"{value:.6f}"

    def append_block(source: str, block: dict[str, Any]) -> None:
        for h in sorted(block.get("per_horizon", {}), key=int):
            row = block["per_horizon"][h]
            skill_ci = row.get("skill_ci")
            ci = f"[{skill_ci[0]:.6f}, {skill_ci[1]:.6f}]" if skill_ci is not None else ""
            uncertainty = row.get("uncertainty", {})
            reason = uncertainty.get("reason", "") if isinstance(uncertainty, dict) else ""
            lines.append(
                f"{source}\t{h}\t{number(row.get('mse_real'))}\t"
                f"{number(row.get('mse_copy_last'))}\t{number(row.get('skill'))}\t{ci}\t{reason}"
            )

    append_block("pooled", metrics)
    for source, block in metrics.get("per_source", {}).items():
        append_block(str(source), block)

    # skill-versus-horizon figure: an ASCII sparkline, one character of vertical fill per
    # horizon's skill (the report is a text table; a plotted figure belongs to a later
    # change that renders metrics.json outside the runner's own text output).
    ticks = " .:-=+*#%@"
    skills = [per_horizon[h].get("skill") for h in horizons]
    spark = "".join(
        " " if s is None else ticks[min(max(int(s * (len(ticks) - 1)), 0), len(ticks) - 1)]
        for s in skills
    )
    lines.append(f"skill vs horizon: {spark}")
    return "\n".join(lines)
