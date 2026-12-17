"""`controls`: the control task `static_probe` reports selectivity against, the fixed-random-mapping
probe that `instruments._common.probes.run_probe_battery`
already fits alongside the ridge and MLP probes and scores the same way (design decision 3:
"the battery is ported, not rewritten").

Reuses `_common/controls.py`'s own `shuffled_train_labels` verbatim (`unify-probes` design.md
decision 6: "`shuffled_train_labels` moves to `_common/controls.py`; `mdl` and `static_probe`
import it") -- selectivity is the real probe's R² minus the control task's.

Wrapped, not re-exported directly: `core/runner/registry.py::_import_controls` only counts a
`controls.py` function whose own `__module__` matches this module (so a stray helper import
is never mistaken for a second control), so a bare `from ... import shuffled_train_labels`
would be invisible to it -- this thin wrapper is defined here, in this module, and delegates
to the exact same implementation (the same pattern `probing/layerwise/controls.py` used
before its retirement).

Implemented by task 3.2.
"""

from __future__ import annotations

import numpy as np

from worldmodel_dx.instruments._common.controls import (
    shuffled_train_labels as _shuffled_train_labels,
)


def shuffled_train_labels(
    train_targets_state: np.ndarray, *, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Permute `train_targets_state`'s rows (module docstring): delegates to
    `_common.controls.shuffled_train_labels` verbatim."""
    return _shuffled_train_labels(train_targets_state, rng=rng)
