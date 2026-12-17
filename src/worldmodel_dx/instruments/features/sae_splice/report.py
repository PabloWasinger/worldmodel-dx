"""The canonical table `features/sae_splice` builds from its `metrics.json`: the
three losses, the SAE's own recovery and the random-dictionary control's recovery.

Implemented by task 4.2.
"""

from __future__ import annotations

from typing import Any


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def report(metrics: dict[str, Any]) -> str:
    """One row per loss and per recovery, the control beside the primary."""
    lines = ["quantity\tvalue"]
    lines.append(f"L_base\t{_fmt(metrics.get('L_base'))}")
    lines.append(f"L_splice\t{_fmt(metrics.get('L_splice'))}")
    lines.append(f"L_mean\t{_fmt(metrics.get('L_mean'))}")
    lines.append(f"L_random_splice\t{_fmt(metrics.get('L_random_splice'))}")
    lines.append(f"recovery\t{_fmt(metrics.get('recovery'))}")
    if metrics.get("recovery_reason"):
        lines.append(f"recovery_reason\t{metrics['recovery_reason']}")
    lines.append(f"random_recovery\t{_fmt(metrics.get('random_recovery'))}")
    if metrics.get("random_recovery_reason"):
        lines.append(f"random_recovery_reason\t{metrics['random_recovery_reason']}")
    return "\n".join(lines)
