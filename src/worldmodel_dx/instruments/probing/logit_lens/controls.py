"""`random_transport`: the random-transport control every lens instrument reports. See
`probing/jacobian_lens/controls.py`'s own docstring: identical mechanism, this
instrument's own `measure` substitutes a random matrix for the identity instead of the
Jacobian.
"""

from __future__ import annotations

from typing import Any


def random_transport() -> dict[str, Any]:
    """Flip `measure`'s own `random_control` flag (module docstring)."""
    return {"random_control": True}
