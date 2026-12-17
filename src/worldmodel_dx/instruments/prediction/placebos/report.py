"""The canonical table `placebos` builds from its `metrics.json`: one row per placebo, its
mean/median/std/p90 plus ratios to `real` and AUROC.
"""

from __future__ import annotations

from typing import Any


def report(metrics: dict[str, Any]) -> str:
    """One row per name in `metrics` (`real` and every placebo), the `error_summary` fields
    `measure` reported (design "Contracts": instruments/prediction/placebos/measure.py,
    port-prediction-instruments)."""
    order = ("real", "action_shuffle", "target_shuffle", "copy_last")

    lines = [
        "source\tname\tmean\tmedian\tstd\tp90\tmean_ratio_vs_real\tmedian_ratio_vs_real\t"
        "auroc_impossible_higher\tratio_status"
    ]

    def cell(item: dict[str, Any], key: str) -> str:
        value = item.get(key)
        return "" if value is None else f"{value:.6f}"

    def append_block(source: str, block: dict[str, Any]) -> None:
        names = [name for name in order if name in block]
        names += [name for name in block if name not in order and name != "per_source"]
        for name in names:
            item = block[name]
            statuses = item.get("ratio_status", {})
            reason = "; ".join(status["reason"] for status in statuses.values())
            lines.append(
                f"{source}\t{name}\t{cell(item, 'mean')}\t{cell(item, 'median')}\t"
                f"{cell(item, 'std')}\t{cell(item, 'p90')}\t"
                f"{cell(item, 'mean_ratio_vs_real')}\t{cell(item, 'median_ratio_vs_real')}\t"
                f"{cell(item, 'auroc_impossible_higher')}\t{reason}"
            )

    append_block("pooled", metrics)
    for source, block in metrics.get("per_source", {}).items():
        append_block(str(source), block)
    return "\n".join(lines)
