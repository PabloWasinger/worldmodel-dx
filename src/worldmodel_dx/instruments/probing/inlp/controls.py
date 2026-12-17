"""`shuffled`/`random`: the two controls every `probing/inlp` reading reports.

Both controls are already computed inside `measure.py`'s own primary result --
`shuffled_k_star` reads the `shuffled` alias's own metadata, `random_score_at_k_star` reads
the `random` alias's own score curve (`measure.py`'s module docstring) -- because the
random-removal control in particular needs the projected features to refit a probe after
every random removal (design decision 5: "the features live only in the producer... so it is
a producer mode"), which a runner-level array substitution (`_apply_control`) cannot express.
`requires.yaml`'s own `control_results` declares both names as literal references into
`measure`'s own return value, the exact `heads/benchmark/controls.py::control` precedent this
module follows; these two functions exist only so `core/runner/registry.py::discover` finds
them by name and are never actually invoked.
"""

from __future__ import annotations

from typing import Any


def shuffled() -> dict[str, Any]:
    """Never invoked by the runner (module docstring): `measure.py` already reports
    `shuffled_k_star` from the `shuffled` alias's own metadata."""
    return {}


def random() -> dict[str, Any]:
    """Never invoked by the runner (module docstring): `measure.py` already reports
    `random_score_at_k_star` from the `random` alias's own score curve."""
    return {}
