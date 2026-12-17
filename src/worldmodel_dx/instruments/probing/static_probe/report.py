"""The canonical table and figure `static_probe` builds from its `metrics.json`: per-dimension R²
over `valid_dims` with degenerate dimensions marked,
selectivity against the control task, the random-encoder / raw-pixel / nonlinearity-gap
baseline trio, the H1 gate verdict, and the R² interval resampled by episode (design
decision 7).

Implemented by task 3.2.
"""

from __future__ import annotations

from typing import Any


def _fmt(value: float | None) -> str:
    return "nan" if value is None else f"{value:.6f}"


def report(metrics: dict[str, Any]) -> str:
    """One row per target dimension (linear R², whether it is in `valid_dims`), plus a
    trailer of aggregate rows per target: the linear/MLP `r2_valid_dims`, the linear R²'s
    confidence interval (design decision 7: "intervals by episode"), selectivity, the
    random-encoder/raw-pixel baselines and the gate verdict."""
    lines = ["target\tdim\tlinear_r2\tvalid"]
    for target, block in sorted(metrics.items()):
        if target == "arrays" or not isinstance(block, dict) or "linear" not in block:
            continue
        valid_dims = set(block.get("valid_dims", []))
        for dim, r2 in enumerate(block["linear"].get("r2_per_dim", [])):
            lines.append(f"{target}\t{dim}\t{_fmt(r2)}\t{dim in valid_dims}")

    lines.append("")
    lines.append("target\tquantity\tvalue")
    for target, block in sorted(metrics.items()):
        if target == "arrays" or not isinstance(block, dict) or "linear" not in block:
            continue
        linear = block["linear"]
        lines.append(f"{target}\tlinear_r2_valid_dims\t{_fmt(linear.get('r2_valid_dims'))}")
        ci = linear.get("r2_ci")
        lines.append(f"{target}\tlinear_r2_ci_low\t{_fmt(ci[0] if ci else None)}")
        lines.append(f"{target}\tlinear_r2_ci_high\t{_fmt(ci[1] if ci else None)}")
        lines.append(
            f"{target}\tselectivity_valid_dims\t{_fmt(linear.get('selectivity_valid_dims'))}"
        )
        lines.append(f"{target}\tmlp_r2_valid_dims\t{_fmt(block['mlp'].get('r2_valid_dims'))}")
        baselines = block.get("baselines", {})
        random_baseline = baselines.get("random_encoder", {})
        lines.append(
            f"{target}\trandom_encoder_r2_valid_dims_mean\t"
            f"{_fmt(random_baseline.get('r2_valid_dims_mean'))}"
        )
        raw_pixels = baselines.get("raw_pixels", {})
        lines.append(f"{target}\traw_pixels_r2_valid_dims\t{_fmt(raw_pixels.get('r2_valid_dims'))}")
        gate = block.get("gate")
        if gate is not None:
            lines.append(f"{target}\tgate_verdict\t{gate['verdict']}")
    return "\n".join(lines)
