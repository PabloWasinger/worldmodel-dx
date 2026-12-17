"""`controls.shuffled_dims`: the one control `dummy/latent_norm` runs alongside `measure`.

Like `measure.py` (generalize-runner-dispatch decision 4: "the runner never slices"), this
control takes the last frame of a 3D `(window, frame, dim)` input itself, so its bare-array
return is the same `(window, dim)` shape `measure` runs again over (decision 7) -- shuffling
the raw 3D array's own axis 1 would permute frames, not embedding dimensions, and no longer
leave the L2 norm invariant.
"""

from __future__ import annotations

import numpy as np


def shuffled_dims(latents: np.ndarray, *, rng: np.random.Generator | None = None) -> np.ndarray:
    """Permute each row's own dimensions independently: an operation the L2 norm `measure`
    reports is invariant to, so a real signal survives this control unchanged while an
    artifact of dimension ordering would not. `rng` defaults to a fixed seed so the control
    is reproducible run to run.
    """
    latents = np.asarray(latents)
    if latents.ndim == 3:
        # Mirrors `measure.py`'s own last-frame reduction: shuffling stays scoped to the
        # embedding dimensions of the window's most recent frame, the same slice `measure`
        # reports on.
        latents = latents[:, -1, :]
    generator = rng if rng is not None else np.random.default_rng(0)
    shuffled = np.empty_like(latents)
    for row in range(latents.shape[0]):
        shuffled[row] = latents[row, generator.permutation(latents.shape[1])]
    return shuffled
