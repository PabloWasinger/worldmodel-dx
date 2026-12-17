"""`controls.ground_truth(latents, targets_state) -> {"latents": targets_state}` (design
"Contracts": `instruments/geometry/gaussianity/controls.py`): the one control
`gaussianity` runs, the same ladder as `measure.py` re-run on the state targets stored
beside the latents, per the control rule of `generalize-runner-dispatch`.

The control is the same ladder on the states because a latent that looks less Gaussian
than the state it encodes says something about the encoder, not the world (design decision
3).

Ports the origin's `ground_truth` block (`WMDX_LEGACY_REPO` at commit 2e5abcb,
`run_probe_experiment.py`, port-module skill "Provenance").

Implemented by task 3.2.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def ground_truth(latents: np.ndarray, targets_state: np.ndarray) -> dict[str, Any]:
    """Replace the `latents` array with `targets_state` verbatim (design "Contracts": "->
    {'latents': targets_state}") -- a dict-returning control replaces exactly the array it
    names (`generalize-runner-dispatch`'s control rule, `core/runner/run.py::_apply_control`),
    so the runner re-runs `measure` on the state targets stored beside the latents in
    `latents`'s place. `targets_state` carries the same `(N, T, S)` shape as `latents`
    (`core/artifacts/latents.py`'s `targets.<key>`), so `measure`'s own last-frame and
    consecutive-frame reductions apply to it unchanged: the control's ladder is exactly
    `measure(targets_state)`, static levels and the OU dynamic level alike.
    """
    return {"latents": targets_state}
