"""`controls.copy_last`: the one control `one_step` runs alongside `measure`. The transitions
artifact's own persistence anchor stands in for the
model's own prediction error, so re-running `measure` on the substituted pair reports the
skill of "predicting" with the persistence anchor alone -- 0 by construction -- the sanity
check that `one_step` never reports a positive skill for a model that does no better than
doing nothing.

The second parameter is named `copy_last` (task 4.2), not a descriptive alias of it: the
runner's generic dispatch binds a control's array parameters by NAME against the required
artifact's own stored array names (`core/runner/run.py::_apply_control`/`_dispatch_kwargs`,
`tests/instruments/prediction/test_runner_integration.py`'s own module docstring), and the
`transitions` artifact stores this array under the key `copy_last` -- a differently named
parameter never receives it and `_dispatch_kwargs` raises naming the mismatch. The function
returns a dict keyed by the two array names it replaces (`real`, `copy_last`), the form
`core/runner/run.py::_apply_control` merges verbatim into the arrays `measure` is re-run on;
a bare-array return is only unambiguous for a control that names exactly one array parameter
(`_apply_control`'s own docstring), which this one, naming two, is not.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def copy_last(real: np.ndarray, copy_last: np.ndarray) -> dict[str, Any]:
    """`{"real": copy_last, "copy_last": copy_last}`: the persistence anchor's own error
    vector substituted for both arms of `measure`'s `(real, copy_last)` pair (proposal "What
    Changes": "instruments/prediction/one_step/: ...; control `copy_last`")."""
    del real  # unused: the control substitutes copy_last for both arms of the pair
    copy_last = np.asarray(copy_last)
    return {"real": copy_last, "copy_last": copy_last}
