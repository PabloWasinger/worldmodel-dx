"""`measure(latents, *, params) -> {"mean_norm": float, "per_source": {...}}` (design
"Contracts": instruments/dummy/latent_norm/; decision 10): the known-answer measurement of
`dummy/latent_norm`, a pure function over the `latents` artifact's arrays that imports no
model, no environment and no Hydra, receiving the window
source labels through `params` so the result is reported per source (decision 8).

The runner never slices arrays (generalize-runner-dispatch decision 4: "an instrument that
wants the last frame slices"), so `measure` itself takes the last frame of a 3D `(window,
frame, dim)` `latents` array before reducing to the known `(window, dim)` answer.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def measure(latents: np.ndarray, *, params: dict[str, Any]) -> dict[str, Any]:
    """The mean L2 norm of every row of `latents`, plus the same statistic broken down by
    `params["source_labels"]` (one label per row, decision 8: "measure receives arrays plus
    ... the source labels of the composition, and returns per_source").
    """
    latents = np.asarray(latents, dtype=float)
    if latents.ndim == 3:
        # `produce_latents` stores `(N, T, D)`: every frame of each window. Only the most
        # recent frame matters for this known-answer measurement (the convention the
        # fixture's own predictor and adapters already use, `synthetic/model.py`), and the
        # runner itself passes arrays as stored (generalize-runner-dispatch decision 4).
        latents = latents[:, -1, :]
    if latents.ndim != 2:
        raise ValueError(
            f"latents must be a 2D array of (window, dim) or a 3D array of (window, frame, "
            f"dim), got shape {latents.shape}"
        )

    source_labels = list(params["source_labels"])
    if len(source_labels) != latents.shape[0]:
        raise ValueError(
            f"params['source_labels'] names {len(source_labels)} rows for "
            f"{latents.shape[0]} rows of latents"
        )

    norms = np.linalg.norm(latents, axis=1)
    per_source: dict[str, float] = {}
    for label in dict.fromkeys(source_labels):
        mask = np.array([entry == label for entry in source_labels])
        per_source[label] = float(norms[mask].mean())

    return {"mean_norm": float(norms.mean()), "per_source": per_source}
