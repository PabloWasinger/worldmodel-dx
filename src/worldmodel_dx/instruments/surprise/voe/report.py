"""Render VoE metrics with protocol and matched-support status."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _format_optional(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def _common_protocol(metrics: Mapping[str, Any]) -> str:
    """Derive the protocol from explicit per-violation tags, preserving old unknown data."""
    protocols: set[str] = set()
    tagged_count = 0
    untagged_count = 0
    for entry in metrics.values():
        if not isinstance(entry, Mapping) or "auroc" not in entry:
            continue
        if "protocol" not in entry:
            untagged_count += 1
            continue
        tagged_count += 1
        protocol = entry["protocol"]
        if not isinstance(protocol, str) or not protocol:
            raise ValueError("VoE protocol tags must be non-empty strings")
        protocols.add(protocol)
    if tagged_count and untagged_count:
        raise ValueError("mixed tagged and untagged VoE violation protocol entries")
    if len(protocols) > 1:
        raise ValueError(f"contradictory VoE protocol tags: {sorted(protocols)}")
    return next(iter(protocols), "unknown")


def report(metrics: dict[str, Any]) -> str:
    """Return a compact table that keeps unavailable matching visible."""
    protocol = _common_protocol(metrics)
    lines = [f"protocol\t{protocol}"]
    lines.append(
        "violation\tauroc\tauroc_ci\tdistance_matched\tmatching_status\tmatched_coverage\tvalid_action\tn"
    )
    for name in sorted(metrics):
        entry = metrics[name]
        if not isinstance(entry, dict) or "auroc" not in entry:
            # Not a violation's own field dict -- e.g. the automatic control dispatch's
            # sibling "controls" key, or a suite's "skipped" placeholder (module docstring).
            continue
        ci = entry.get("auroc_ci")
        ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"
        matching = entry.get("distance_matched", {})
        coverage = matching.get("coverage", {}) if isinstance(matching, dict) else {}
        coverage_text = (
            f"{float(coverage['real']):.3f}/{float(coverage['violated']):.3f}"
            if "real" in coverage and "violated" in coverage
            else "n/a"
        )
        lines.append(
            "\t".join(
                (
                    name,
                    f"{entry['auroc']:.3f}",
                    ci_text,
                    _format_optional(entry.get("auroc_distance_matched")),
                    str(matching.get("status", "unknown")),
                    coverage_text,
                    _format_optional(entry.get("auroc_valid_action")),
                    str(entry.get("n", 0)),
                )
            )
        )
    return "\n".join(lines)
