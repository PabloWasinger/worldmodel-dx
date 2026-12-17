"""`shuffled_costs`: the one control `calibration_gap` runs, permuting selector costs within
each pool with a seed (design.md decision 9; proposal.md: "control `shuffled_costs`").

A pure array transform (design.md decision 9: "shuffled_costs is the only in-instrument
control"): `core/runner/run.py::_named_arrays` groups a `plans` artifact's own `fixed_pool.*`
arrays under the bare key `fixed_pool` (the only alias that produces that prefix), so
`shuffled_costs` declares a plain `fixed_pool` parameter and returns a dict keyed the same
way, which `_apply_control` merges back in before `measure` runs again.

Every `<selector>_predicted_costs` array (`calibration_gap/measure.py::_selector_names`
discovers selector names from exactly this suffix) is permuted along its own candidate axis,
independently per pool row; `<selector>_real_costs` and `task_final_costs` stay untouched, so
the permuted predicted ranking becomes unrelated to both the real-latent ranking and the true
task cost -- `rho_predicted`/`calibration_gap` move accordingly, the same shape
`selection_availability/controls.py::shuffled_costs` gives `spearman_final_mean`.

Task 4.2 (tasks.md Section 4, "Runner integration").
"""

from __future__ import annotations

from typing import Any

import numpy as np

_PREDICTED_SUFFIX = "_predicted_costs"


def shuffled_costs(
    fixed_pool: dict[str, np.ndarray], *, rng: np.random.Generator | None = None
) -> dict[str, Any]:
    """Permute every selector's own `<selector>_predicted_costs` along the candidate axis,
    independently per pool row and per selector; `rng` defaults to a fixed seed so the
    control is reproducible run to run."""
    generator = rng if rng is not None else np.random.default_rng(0)
    shuffled_pool = dict(fixed_pool)
    for name, costs in fixed_pool.items():
        if not name.endswith(_PREDICTED_SUFFIX):
            continue
        costs = np.asarray(costs, dtype=np.float64)
        shuffled = np.empty_like(costs)
        for row in range(costs.shape[0]):
            shuffled[row] = costs[row, generator.permutation(costs.shape[1])]
        shuffled_pool[name] = shuffled
    return {"fixed_pool": shuffled_pool}
