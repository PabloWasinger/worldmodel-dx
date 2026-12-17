"""The canonical table and figure `frozen_rollout_probe` builds from its `metrics.json`: total,
floor and drift R² per horizon over `valid_dims`, with angle error in
degrees plotted alongside.

Implemented by task 3.2.
"""

from __future__ import annotations

from typing import Any


def _fmt(value: float | None) -> str:
    return "nan" if value is None else f"{value:.6f}"


def report(metrics: dict[str, Any]) -> str:
    """One row per horizon: total, floor and drift R² over `valid_dims`, and the drift
    comparison's angle error in degrees."""
    lines = ["horizon\ttotal_r2\tfloor_r2\tdrift_r2\tangle_err_deg"]
    for entry in metrics.get("per_horizon", []):
        lines.append(
            f"{entry['horizon']}\t"
            f"{_fmt(entry['total'].get('r2_valid_dims'))}\t"
            f"{_fmt(entry['floor'].get('r2_valid_dims'))}\t"
            f"{_fmt(entry['drift'].get('r2_valid_dims'))}\t"
            f"{_fmt(entry.get('angle_err_deg'))}"
        )
    return "\n".join(lines)
