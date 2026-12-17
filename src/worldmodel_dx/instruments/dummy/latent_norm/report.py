"""The canonical table and figure `dummy/latent_norm` builds from its `metrics.json`."""

from __future__ import annotations

from typing import Any


def report(metrics: dict[str, Any]) -> str:
    """The canonical table: one row per source with its mean L2 norm, plus the pooled
    `mean_norm` (design decision 8: reports are per source, the runner adds nothing
    pooled -- `measure` itself computes the pooled figure this table also prints).
    """
    lines = ["source\tmean_norm"]
    for source, value in sorted(metrics.get("per_source", {}).items()):
        lines.append(f"{source}\t{value:.6f}")
    pooled = metrics.get("mean_norm")
    if pooled is not None:
        lines.append(f"pooled\t{pooled:.6f}")
    return "\n".join(lines)
