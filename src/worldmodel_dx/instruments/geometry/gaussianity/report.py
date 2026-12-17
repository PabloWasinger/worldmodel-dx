"""The canonical table and figure `gaussianity` builds from its `metrics.json`: the five static
levels and the OU dynamic level for the latents, the same
ladder for the `ground_truth` control side by side (design decision 1: "the report lists
each level with its own number; no verdict is computed").

Implemented by task 3.2.
"""

from __future__ import annotations

from typing import Any

#: The scalar static-level keys printed one per row, in ladder order (levels 0, 2, 2, 3, 5
#: of `instruments._common.gaussianity`; level 1, `marginal_moments`, is vector-valued and
#: summarized separately below).
_SCALAR_LEVEL_KEYS = (
    "epsilon_whitening_gap",
    "shapiro_reject_fraction",
    "shapiro_n_effective",
    "sliced_wasserstein_to_gaussian",
)


def _mean_abs(values: Any) -> float | None:
    if values is None:
        return None
    return sum(abs(float(v)) for v in values) / len(values) if len(values) else None


def _format(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def report(metrics: dict[str, Any]) -> str:
    """Level -> value, the latents' own ladder beside the `ground_truth` control's (design
    decision 1: "the report lists each level with its own number; no verdict is computed" --
    this table computes nothing beyond what `measure.py` already reported). Vector-valued
    levels (`marginal_moments`, `eigen_spectrum_deviation`) collapse to their mean absolute
    value, both target 0 for a Gaussian; the OU dynamic level prints its own three fields, or
    the reason it was omitted.
    """
    control = metrics.get("controls", {}).get("ground_truth", {})

    lines = ["level\tlatents\tground_truth"]
    for key in _SCALAR_LEVEL_KEYS:
        lines.append(f"{key}\t{_format(metrics.get(key))}\t{_format(control.get(key))}")

    moments = metrics.get("marginal_moments", {})
    control_moments = control.get("marginal_moments", {})
    for moment_key in ("skewness", "excess_kurtosis"):
        latents_value = _mean_abs(moments.get(moment_key))
        control_value = _mean_abs(control_moments.get(moment_key))
        lines.append(f"mean_abs_{moment_key}\t{_format(latents_value)}\t{_format(control_value)}")

    latents_eigen = _mean_abs(metrics.get("eigen_spectrum_deviation"))
    control_eigen = _mean_abs(control.get("eigen_spectrum_deviation"))
    lines.append(
        f"mean_abs_eigen_spectrum_deviation\t{_format(latents_eigen)}\t{_format(control_eigen)}"
    )

    if "ou" in metrics or "ou" in control:
        latents_ou = metrics.get("ou", {})
        control_ou = control.get("ou", {})
        for ou_key in (
            "rho_hat",
            "residual_shapiro_reject_fraction",
            "residual_sliced_wasserstein",
        ):
            lines.append(
                f"ou.{ou_key}\t{_format(latents_ou.get(ou_key))}\t{_format(control_ou.get(ou_key))}"
            )
    else:
        reason = metrics.get("ou_omitted_reason") or control.get("ou_omitted_reason") or "-"
        lines.append(f"ou_omitted_reason\t{reason}\t{reason}")

    return "\n".join(lines)
