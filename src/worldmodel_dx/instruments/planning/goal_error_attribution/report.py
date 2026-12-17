"""The canonical table `goal_error_attribution` builds from its `metrics.json`

 -- per source site (plus the `latent` reference) and per group, the mean
fraction over solved and failed episodes, their difference and its interval, and the AUROC of
failure, alongside the remainder outside every group's span. Fractions of different groups do
not sum to 1 when their spans overlap (design.md decision 1: "normalizing would hide overlap"),
so this report never normalizes them -- reading two groups' rows together can show more than
100% covered, and that is the honest answer, not a bug.
"""

from __future__ import annotations

from typing import Any


def _fmt(value: Any, digits: int = 3) -> str:
    """`None` prints as `"-"` (an absent difference/interval/AUROC when a class is empty,
    spec.md "All solved"); a float rounds to `digits`; anything else prints as-is."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report(metrics: dict[str, Any]) -> str:
    """One header block with the episode counts, then one row per site and group (design.md
    decision 4)."""
    lines = [
        f"n_episodes\t{_fmt(metrics.get('n_episodes'))}",
        f"n_solved\t{_fmt(metrics.get('n_solved'))}",
        f"n_failed\t{_fmt(metrics.get('n_failed'))}",
        "note\tfractions do not sum to 1 across groups when their spans overlap",
    ]

    sites = metrics.get("sites") or {}
    for site_name in sorted(sites):
        lines.append(f"site: {site_name}")
        groups = sites[site_name].get("groups") or {}
        for group_name in sorted(groups):
            stats = groups[group_name]
            ci = stats.get("difference_ci")
            ci_text = f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else "-"
            lines.append(
                f"  {group_name}\tsolved={_fmt(stats.get('solved_mean'))}"
                f"\tfailed={_fmt(stats.get('failed_mean'))}"
                f"\tdiff={_fmt(stats.get('difference'))}"
                f"\tdiff_ci={ci_text}"
                f"\tauroc={_fmt(stats.get('auroc'))}"
            )

    return "\n".join(lines)
