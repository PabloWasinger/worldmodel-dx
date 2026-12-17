"""The canonical table `probing/jacobian_lens` builds from its `metrics.json`: one row
per source site's fidelity/truth/target, plus the random-transport control beside it when the
run resolved it.
"""

from __future__ import annotations

from typing import Any


def _fmt(value: float | None) -> str:
    return "nan" if value is None else f"{value:.6f}"


def _fmt_ci(ci: list[float] | None) -> str:
    if ci is None:
        return "nan\tnan"
    return f"{_fmt(ci[0])}\t{_fmt(ci[1])}"


def _site_lines(site: str, result: dict[str, Any]) -> list[str]:
    lines = [f"{site}\tfidelity\t{_fmt(result.get('fidelity'))}"]
    if "truth" in result:
        lines.append(f"{site}\ttruth\t{_fmt(result.get('truth'))}")
        lines.append(f"{site}\ttruth_ci_low\t{_fmt_ci(result.get('truth_ci')).split(chr(9))[0]}")
        lines.append(f"{site}\ttruth_ci_high\t{_fmt_ci(result.get('truth_ci')).split(chr(9))[1]}")
    if "target" in result:
        lines.append(f"{site}\ttarget\t{_fmt(result.get('target'))}")
    return lines


def report(metrics: dict[str, Any]) -> str:
    """One block per source site, in request order; the `controls.random_transport` block (if
    resolved) follows, one row per site under `control_<site>`."""
    lines = ["site\tquantity\tvalue"]
    for site, result in metrics.items():
        if site == "controls":
            continue
        lines.extend(_site_lines(site, result))
    controls = metrics.get("controls")
    if isinstance(controls, dict) and "random_transport" in controls:
        for site, result in controls["random_transport"].items():
            lines.extend(_site_lines(f"control_{site}", result))
    return "\n".join(lines)
