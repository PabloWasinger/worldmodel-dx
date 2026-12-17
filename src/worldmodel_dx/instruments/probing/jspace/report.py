"""The canonical table `probing/jspace` builds from its `metrics.json`: one
block per source site's explained-fraction curve, support size, top-1% mass and
self-dictionary reference, plus the random-vocabulary control beside it when the run resolved
it -- mirrors `probing/jacobian_lens/report.py`'s own shape.
"""

from __future__ import annotations

from typing import Any


def _fmt(value: float | int | None) -> str:
    return "nan" if value is None else f"{value:.6f}" if isinstance(value, float) else str(value)


def _site_lines(site: str, result: dict[str, Any]) -> list[str]:
    explained = result.get("explained", {})
    lines = [
        f"{site}\texplained_1\t{_fmt(explained.get('1'))}",
        f"{site}\texplained_5\t{_fmt(explained.get('5'))}",
        f"{site}\texplained_10\t{_fmt(explained.get('10'))}",
        f"{site}\texplained_n_atoms\t{_fmt(explained.get('n_atoms'))}",
        f"{site}\tsupport_mean\t{_fmt(result.get('support_mean'))}",
        f"{site}\ttop1pct_mass\t{_fmt(result.get('top1pct_mass'))}",
        f"{site}\treference_self\t{_fmt(result.get('reference_self'))}",
        f"{site}\tvocabulary_size\t{_fmt(result.get('vocabulary_size'))}",
        f"{site}\tdropped\t{_fmt(result.get('dropped'))}",
    ]
    return lines


def report(metrics: dict[str, Any]) -> str:
    """One block per source site, in request order; the `controls.random_vocabulary` block
    (if resolved) follows, one row per site under `control_<site>`."""
    lines = ["site\tquantity\tvalue"]
    for site, result in metrics.items():
        if site == "controls":
            continue
        lines.extend(_site_lines(site, result))
    controls = metrics.get("controls")
    if isinstance(controls, dict) and "random_vocabulary" in controls:
        for site, result in controls["random_vocabulary"].items():
            lines.extend(_site_lines(f"control_{site}", result))
    return "\n".join(lines)
