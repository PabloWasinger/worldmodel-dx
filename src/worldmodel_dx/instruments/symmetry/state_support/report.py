"""The canonical table of `symmetry/state_support`, built from its `metrics.json`: each
divergence beside its `split_half` floor and their ratio."""

from __future__ import annotations

from typing import Any


def _fmt(value: Any) -> str:
    return "-" if value is None else f"{value:.3g}"


def report(metrics: dict[str, Any]) -> str:
    """Per group and turn: divergence, floor and ratio; then the sample sizes and bins."""
    floor = (metrics.get("controls") or {}).get("split_half") or {}
    floor_js = floor.get("js", {})
    lines = ["group\tturn\tjs\tfloor\tratio"]
    for group, per_turn in metrics.get("js", {}).items():
        for turn, value in per_turn.items():
            base = floor_js.get(group, {}).get(turn)
            ratio = value / base if base else None
            lines.append("\t".join([group, turn, _fmt(value), _fmt(base), _fmt(ratio)]))
    lines += [
        f"bins\t{metrics.get('bins')}",
        f"n_states\t{metrics.get('n_states')}",
        f"n_actions\t{metrics.get('n_actions')}\tdropped\t{metrics.get('n_actions_dropped')}",
    ]
    return "\n".join(lines)
