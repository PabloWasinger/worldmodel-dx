"""`controls.placebos`: the one control `placebos` exposes to the registry. `placebos` already
measures the three placebo error vectors the
`transitions` producer computed with its own verbatim-ported protocol (design "Decisions"
3, 7: "placebos is the control set of one_step made citable on its own") -- there is nothing
left to transform, so this control names the three placebos the measurement already reports
on, rather than synthesizing a new one the way `one_step.controls.copy_last` or
`dummy/latent_norm.controls.shuffled_dims` do.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def placebos(
    action_shuffle: np.ndarray, target_shuffle: np.ndarray, copy_last: np.ndarray
) -> dict[str, Any]:
    """The three placebo error vectors, named (design "Contracts": instruments/prediction/
    placebos/measure.py: "controls.py names the three placebos")."""
    return {
        "action_shuffle": np.asarray(action_shuffle),
        "target_shuffle": np.asarray(target_shuffle),
        "copy_last": np.asarray(copy_last),
    }
