"""The canonical table `probing/inlp` builds from its `metrics.json`: one
block per site's stopping round, `K*`, rebound count, the two controls and the chance level,
plus its own score curve -- mirrors `heads/benchmark/report.py`'s own tab-separated shape.
"""

from __future__ import annotations

from typing import Any


def _fmt(value: Any) -> str:
    if value is None:
        return "nan"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _site_lines(site: str, result: dict[str, Any]) -> list[str]:
    curve = result.get("curve") or []
    lines = [
        f"{site}\ttask\t{_fmt(result.get('task'))}",
        f"{site}\tstop_metric\t{_fmt(result.get('stop_metric'))}",
        f"{site}\treached\t{_fmt(result.get('reached'))}",
        f"{site}\tk_star\t{_fmt(result.get('k_star'))}",
        f"{site}\tn_rebounds\t{_fmt(result.get('n_rebounds'))}",
        f"{site}\tshuffled_k_star\t{_fmt(result.get('shuffled_k_star'))}",
        f"{site}\trandom_score_at_k_star\t{_fmt(result.get('random_score_at_k_star'))}",
        f"{site}\tchance\t{_fmt(result.get('chance'))}",
        f"{site}\tcurve\t{','.join(_fmt(v) for v in curve)}",
    ]
    return lines


def report(metrics: dict[str, Any]) -> str:
    """One block per site, in request order."""
    lines = ["site\tquantity\tvalue"]
    for site, result in metrics.items():
        if site == "controls":
            continue
        lines.extend(_site_lines(site, result))
    return "\n".join(lines)
