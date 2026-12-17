"""The canonical table of `symmetry/equivariance_encoder`, built from its `metrics.json`."""

from __future__ import annotations

from typing import Any


def _fmt(value: Any) -> str:
    return "-" if value is None else f"{value:.3g}"


def report(metrics: dict[str, Any]) -> str:
    """The three claims (linear map, group representation, isometry), per-turn residuals of
    the generator's powers, and the fit's sample size."""
    lines = [
        "claim: linear map",
        f"generator_residual\t{_fmt(metrics.get('generator_residual'))}",
        "turn\trel_residual\tfit_r2\tinvariance_distance",
    ]
    for key in [str(k) for k in metrics.get("turns", [])]:
        lines.append(
            "\t".join(
                [
                    key,
                    _fmt(metrics["rel_residual"].get(key)),
                    _fmt(metrics["fit_r2"].get(key)),
                    _fmt(metrics["invariance_distance"].get(key)),
                ]
            )
        )
    spectrum = metrics.get("spectrum", {})
    lines += [
        "claim: group representation",
        f"h_order\t{_fmt(metrics.get('h_order'))}",
        "rotating pairs\t{}\tfixed\t{}\tflip\t{}\tunassigned\t{}".format(
            spectrum.get("n_rotation_pairs"),
            spectrum.get("n_fixed"),
            spectrum.get("n_flip"),
            spectrum.get("n_unassigned"),
        ),
        "claim: isometry",
        f"orth_defect\t{_fmt(metrics.get('orth_defect'))}",
        f"subspace rank\t{metrics.get('subspace_rank')}",
        f"train pairs per dim\t{_fmt(metrics.get('n_over_d'))}",
    ]
    return "\n".join(lines)
