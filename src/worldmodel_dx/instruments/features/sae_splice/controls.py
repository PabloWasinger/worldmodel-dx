"""`random_splice`: the one control `features/sae_splice` reports beside the SAE's own
recovery.

Declared through `requires.yaml`'s `control_results: {random_splice: [random_recovery]}`, the
same way `features/sae_quality` declares `random_dictionary` and `heads/benchmark` declares
`control`: the runner treats a control named in `control_results` as an internal reference into
`measure`'s own primary result (`core/runner/run.py::_measure_instrument`'s own
`internal_controls`) rather than re-running `measure` on array-substituted inputs, so the
function below is never actually called at runtime -- it exists only so its name is discovered
as a control (the registry's own "at least one control" requirement) and so its contract is
documented in code, not only in `requires.yaml`'s comment.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def random_splice(random_splice_real: np.ndarray) -> dict[str, Any]:
    """The `random_splice` alias's own one-step prediction errors (`splice`'s edit, but with
    the SAE's own random-dictionary control, design decision 4, in place of the trained
    dictionary). Never invoked by the runner (see module docstring); `measure` computes
    `random_recovery` directly from this same array."""
    return {"random_splice_real": random_splice_real}
