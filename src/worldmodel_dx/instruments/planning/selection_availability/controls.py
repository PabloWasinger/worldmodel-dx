"""`shuffled_costs`: the one control `selection_availability` runs, permuting selector costs
within each pool with a seed (design.md decision 9: "shuffled_costs is the only
in-instrument control"; proposal.md: "control `shuffled_costs`").

A pure array transform (unlike `certified_success`/`control_resolution`'s `random_policy`/
`oracle`, design.md decision 9's other clause: "Controls are artifacts, not recomputation" --
this is the exception, the in-instrument one): `core/runner/run.py::_named_arrays` groups a
`plans` artifact's own `adaptive.*` arrays under the bare key `adaptive` (the only alias that
produces that prefix), so `shuffled_costs` declares a plain `adaptive` parameter and returns a
dict keyed the same way, which `_apply_control` merges back in before `measure` runs again.

Task 3.2 implemented `measure.py`'s own known answer this control relies on
(`tests/instruments/planning/test_selection_availability.py::
test_shuffled_costs_give_spearman_near_zero`): a `selector_costs` permutation unrelated to
`final_costs`' own ranking drives `spearman_final_mean` toward 0. Task 4.2 wires the control
itself (tasks.md Section 4, "Runner integration").
"""

from __future__ import annotations

from typing import Any

import numpy as np


def shuffled_costs(
    adaptive: dict[str, np.ndarray], *, rng: np.random.Generator | None = None
) -> dict[str, Any]:
    """Permute `adaptive["selector_costs"]` along its own candidate axis, independently per
    replan row, leaving every other array (in particular the true `final_costs`/
    `official_success`/`final_success`) untouched -- the selector's own ranking becomes
    unrelated to the true one it was permuted away from, the property `measure`'s own
    known-answer test relies on. `rng` defaults to a fixed seed so the control is
    reproducible run to run.
    """
    generator = rng if rng is not None else np.random.default_rng(0)
    selector_costs = np.asarray(adaptive["selector_costs"], dtype=np.float64)
    shuffled = np.empty_like(selector_costs)
    for row in range(selector_costs.shape[0]):
        shuffled[row] = selector_costs[row, generator.permutation(selector_costs.shape[1])]
    return {"adaptive": {**adaptive, "selector_costs": shuffled}}
