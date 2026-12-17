"""`controls.copy_last`: the one control `rollout_error` runs alongside `measure`.
The persistence anchor already stored in the `rollouts` artifact stands in for the rollout's
own prediction at every horizon, so re-running `measure` on the substitution reports the
skill of "predicting" with the persistence anchor alone -- 0 by construction -- the sanity
check that a free-running rollout never reports a positive skill when it does no better than
"nothing moves".

The second parameter is named `copy_last` (task 4.2), not a descriptive alias of it: the
runner's generic dispatch binds a control's array parameters by NAME against the required
artifact's own stored array names (`core/runner/run.py::_apply_control`/`_dispatch_kwargs`,
`tests/instruments/prediction/test_runner_integration.py`'s own module docstring), and the
`rollouts` artifact stores this array under the key `copy_last` -- a differently named
parameter never receives it and `_dispatch_kwargs` raises naming the mismatch. The function
returns a dict naming the one array it replaces (`predicted`), rather than a bare array:
both `predicted` and `copy_last` are array parameters of this control's own signature, so a
bare-array return would be ambiguous between the two (`_apply_control`'s own docstring: "a
bare-array return replaces the control's sole array parameter ... `control_fn` must name
exactly one array for this form to be unambiguous").
"""

from __future__ import annotations

from typing import Any

import numpy as np


def copy_last(predicted: np.ndarray, copy_last: np.ndarray) -> dict[str, Any]:
    """`{"predicted": copy_last broadcast to predicted's shape}`: the persistence anchor
    substituted for the rollout's own prediction at every horizon (proposal "What Changes":
    "instruments/prediction/rollout_error/: ...; control `copy_last`")."""
    predicted = np.asarray(predicted)
    copy_last = np.asarray(copy_last)
    broadcast = np.broadcast_to(copy_last[:, None, :], predicted.shape).copy()
    return {"predicted": broadcast}
