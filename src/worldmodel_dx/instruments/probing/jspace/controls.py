"""`random_vocabulary`: the matched random-vocabulary control every J-space reading reports.

Like `probing/jacobian_lens`'s own `controls.random_transport`, this flips a flag on
`measure`'s own signature -- the runner's own `_apply_control` merges this function's returned
mapping into the named arrays/params `measure` receives a second time
(`core/runner/run.py::_apply_control`'s own docstring: "a dict return replaces exactly the
arrays it names"). The substitution itself -- swapping the clip vocabulary for a seeded
Gaussian vocabulary of the same size, pulled back through the same Jacobian -- lives in
`measure` (`core/model/jspace.py::random_vocabulary`), since only `measure` has the target
width and the vocabulary size; this function exists only to flip that flag.
"""

from __future__ import annotations

from typing import Any


def random_vocabulary() -> dict[str, Any]:
    """Flip `measure`'s own `random_control` flag (module docstring)."""
    return {"random_control": True}
