"""The canonical table `features/sae_quality` builds from its `metrics.json`: the
SAE's own NMSE and per-feature firing statistics, both baselines beside it.

Implemented by task 4.1.
"""

from __future__ import annotations

from typing import Any


def _fmt(value: float | None) -> str:
    return "nan" if value is None else f"{value:.6f}"


def report(metrics: dict[str, Any]) -> str:
    """One row per quantity: the SAE's own `nmse`, per-feature firing statistics, then the
    `pca_nmse`/`random_dictionary_nmse` baselines."""
    lines = ["quantity\tvalue"]
    lines.append(f"site\t{metrics.get('site')}")
    lines.append(f"k\t{metrics.get('k')}")
    lines.append(f"n_features\t{metrics.get('n_features')}")
    lines.append(f"n_test\t{metrics.get('n_test')}")
    lines.append(f"nmse\t{_fmt(metrics.get('nmse'))}")
    lines.append(f"l0_mean\t{_fmt(metrics.get('l0_mean'))}")
    lines.append(f"live_fraction\t{_fmt(metrics.get('live_fraction'))}")
    lines.append(f"dense_fraction\t{_fmt(metrics.get('dense_fraction'))}")
    lines.append(f"dead_count\t{metrics.get('dead_count')}")
    lines.append(f"live_max_code_mean\t{_fmt(metrics.get('live_max_code_mean'))}")
    counts = metrics.get("log_frequency_counts") or []
    lines.append("log_frequency_counts\t" + ",".join(str(c) for c in counts))
    lines.append(f"pca_nmse\t{_fmt(metrics.get('pca_nmse'))}")
    lines.append(f"random_dictionary_nmse\t{_fmt(metrics.get('random_dictionary_nmse'))}")
    return "\n".join(lines)
