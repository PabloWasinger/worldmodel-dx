"""`shuffled_train_labels`: the shuffled-label control shared by `probing/static_probe` and
`probing/mdl` (`unify-probes` design.md decision 6: "`shuffled_train_labels` moves to
`_common/controls.py`; `mdl` and `static_probe` import it"). Both instruments' own
`controls.py` used to define byte-identical copies of this permutation (the same duplicate
`probing/layerwise/controls.py` also carried before its retirement); this module is now its
one home.

Permutes `train_targets_state`'s rows against `train_latents`, the same control task
`run_probe_battery` (`static_probe`) and `online_code_mdl` (`mdl`) already apply internally
to compute their own `r2_shuffled_control`/`compression_shuffled_control` -- exposing it here
lets the runner rerun `measure` on this shuffled-in-advance array (`core/runner/run.py`'s
control contract) and report that same control task at the runner level, rather than only
buried inside each instrument's own arithmetic.
"""

from __future__ import annotations

import numpy as np


def shuffled_train_labels(
    train_targets_state: np.ndarray, *, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Permute `train_targets_state`'s rows (module docstring). `rng` defaults to a fixed
    seed so the control is reproducible run to run, mirroring `dummy/latent_norm.controls.
    shuffled_dims`."""
    generator = rng if rng is not None else np.random.default_rng(0)
    permutation = generator.permutation(len(train_targets_state))
    return np.asarray(train_targets_state)[permutation]
