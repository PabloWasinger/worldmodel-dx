"""The canonical table `mdl` builds from its `metrics.json`:
codelength in bits set against the uniform codelength, the resulting compression, and the
shuffled-label control's compression side by side.

Implemented by task 3.2.
"""

from __future__ import annotations

from typing import Any


def report(metrics: dict[str, Any]) -> str:
    """Codelength (real vs. uniform) and compression (real vs. its shuffled control), one
    row per quantity."""
    lines = ["quantity\tvalue"]
    for key in (
        "codelength_bits",
        "uniform_codelength_bits",
        "compression",
        "compression_shuffled_control",
    ):
        value = metrics.get(key)
        if value is not None:
            lines.append(f"{key}\t{value:.6f}")
    return "\n".join(lines)
