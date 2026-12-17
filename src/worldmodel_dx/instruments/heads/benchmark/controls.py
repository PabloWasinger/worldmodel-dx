"""`control`: the shuffled-label control `heads/benchmark` reports beside the primary head's
score.

Declared through `requires.yaml`'s `control_results: {control: [control_score]}`, the same
way `planning/certified_success` declares `oracle` (`certified_success/controls.py::oracle`):
the runner treats a control named in `control_results` as an internal reference into
`measure`'s own primary result (`core/runner/run.py::_measure_instrument`'s own
`internal_controls`) rather than re-running `measure` on array-substituted inputs, so this
function is never actually called at runtime -- it exists only so `control` is discovered as
a named control (the registry's own "at least one control" requirement) and so its contract
is documented in code, not only in `requires.yaml`'s comment.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def control(
    control_test_pred: np.ndarray,
    control_test_target: np.ndarray,
    control_test_clusters: np.ndarray,
) -> dict[str, Any]:
    """The `control` alias's own test predictions, target and clusters -- a head trained on
    labels permuted across training windows, the rest of the request identical (design
    decision 6). Never invoked by the runner (see module docstring); `measure` reads these
    same three arrays directly, under the `control_test_*` names the runner's own alias
    prefixing already gives them."""
    return {
        "control_test_pred": control_test_pred,
        "control_test_target": control_test_target,
        "control_test_clusters": control_test_clusters,
    }
