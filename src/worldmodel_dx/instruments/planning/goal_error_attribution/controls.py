"""`goal_error_attribution`'s own controls. Both are bare-flag controls,
the same pattern `probing/jacobian_lens/controls.py::random_transport` uses for its own
`random_control`: the runner's `_apply_control` merges the returned mapping into the named
arrays `measure` receives, so `measure(..., random_subspace=True)` or `measure(...,
shuffle_success=True)` is dispatched a second time (`core/runner/run.py::_apply_control`'s own
docstring). The substitution itself lives in `measure.py`, since only `measure` has the shapes
(directions) and the episode array (success) to substitute; these functions exist only to flip
their own flag."""

from __future__ import annotations

from typing import Any


def random_subspace() -> dict[str, Any]:
    """Flip `measure`'s own `random_subspace` flag: every site's pulled-back directions are
    replaced by seeded Gaussian directions of the same shape (design.md decision 5; spec.md
    "Controls": "replaces each group's directions with seeded random directions of equal
    rank")."""
    return {"random_subspace": True}


def shuffled_success() -> dict[str, Any]:
    """Flip `measure`'s own `shuffle_success` flag: success is permuted across episodes with
    `measure`'s own seed (design.md decision 5; spec.md "Controls": "permutes success across
    episodes with a seed")."""
    return {"shuffle_success": True}
