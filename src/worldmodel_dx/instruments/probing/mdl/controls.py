"""`controls`: the shuffled-label control `mdl` reports its compression against

 -- the block labels permuted before online coding,
so a probe that only memorizes idiosyncrasies of the training blocks needs close to the full
uniform codelength while a probe recovering real structure still compresses.

Reuses `_common/controls.py`'s own `shuffled_train_labels` verbatim (`unify-probes` design.md
decision 6: "`shuffled_train_labels` moves to `_common/controls.py`; `mdl` and `static_probe`
import it") -- `measure`'s own `compression_shuffled_control` already applies this exact
block-label shuffle internally; exposed here so the runner can rerun `measure` on a
shuffled-in-advance training target (`core/runner/run.py`'s control contract) and see the
description length collapse toward the uniform code.

Wrapped, not re-exported directly, for the same reason `probing/static_probe/controls.py`
wraps it: `core/runner/registry.py::_import_controls` only counts a `controls.py` function
whose own `__module__` matches this module.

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
