"""`random_transport`: the random-transport control every lens instrument reports.

Unlike `heads/benchmark`'s `control` (an internal `control_results` reference into `measure`'s
own primary output), this control genuinely reruns `measure` -- the runner's own
`_apply_control` merges this function's returned mapping into the named arrays `measure`
receives, so `measure(..., random_control=True)` is dispatched a second time
(`core/runner/run.py::_apply_control`'s own docstring: "a dict return replaces exactly the
arrays it names"). The substitution itself -- swapping the Jacobian for a seeded Gaussian
matrix of equal Frobenius norm -- lives in `measure` (`instruments._common.lenses.
random_transport`), since only `measure` has the shapes and the per-source loop; this function
exists only to flip that flag.
"""

from __future__ import annotations

from typing import Any


def random_transport() -> dict[str, Any]:
    """Flip `measure`'s own `random_control` flag (module docstring)."""
    return {"random_control": True}
