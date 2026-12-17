"""`clustered_bootstrap_ci`: the episode-clustered percentile bootstrap interval shared by
`instruments/prediction/one_step` and `instruments/prediction/rollout_error` (design
"Decisions" 5, port-prediction-instruments: "`clustered_bootstrap_ci` is ported into a
shared `instruments/_common/bootstrap.py`; `one_step` and `rollout_error` resample episodes
with replacement with a numpy generator seeded by the instrument parameter"), ported
verbatim from `probing/bootstrap.py::clustered_bootstrap_ci` at `2e5abcb`
(`WMDX_LEGACY_REPO`): windows within an episode are heavily correlated, so resampling whole
episodes -- not individual transitions or windows -- with replacement is the honest unit for
a confidence interval.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def clustered_bootstrap_ci(
    stat_fn: Callable[[np.ndarray], float],
    cluster_ids: np.ndarray,
    *,
    n_resamples: int,
    confidence: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """The `confidence` percentile interval of `stat_fn(indices)` evaluated over
    `n_resamples` draws of whole clusters of `cluster_ids` (one cluster per episode),
    resampled with replacement by `rng` -- ported verbatim from `probing/
    bootstrap.py::clustered_bootstrap_ci` (design "Decisions" 5, port-prediction-instruments)."""
    unique = np.unique(cluster_ids)
    members = {cluster: np.flatnonzero(cluster_ids == cluster) for cluster in unique}
    stats = []
    for _ in range(n_resamples):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([members[cluster] for cluster in sampled])
        stats.append(stat_fn(indices))
    tail = (1.0 - confidence) / 2.0
    return (
        float(np.nanquantile(stats, tail)),
        float(np.nanquantile(stats, 1.0 - tail)),
    )
