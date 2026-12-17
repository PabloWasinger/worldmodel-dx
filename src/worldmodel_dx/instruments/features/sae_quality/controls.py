"""`pca`/`random_dictionary`: the two controls `features/sae_quality` reports beside the
primary SAE's own NMSE.

Declared through `requires.yaml`'s `control_results: {pca: [pca_nmse], random_dictionary:
[random_dictionary_nmse]}`, the same way `heads/benchmark` declares `control` and
`planning/certified_success` declares `oracle`: the runner treats a control named in
`control_results` as an internal reference into `measure`'s own primary result
(`core/runner/run.py::_measure_instrument`'s own `internal_controls`) rather than re-running
`measure` on array-substituted inputs, so neither function below is ever actually called at
runtime -- each exists only so its name is discovered as a control (the registry's own "at
least one control" requirement) and so its contract is documented in code, not only in
`requires.yaml`'s comment.

`measure.py` computes both baselines itself because the runner's ordinary array-substitution
control (`core/runner/run.py::_apply_control`, re-invoking `measure` on replaced arrays) would
have to run the *same* `measure` function -- built around `core/artifacts/sae.py`'s own TopK-SAE
encode/decode -- over a PCA basis or a random dictionary it was never written for; neither
baseline is itself a TopK SAE.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def pca(train_act: dict[str, np.ndarray], test_act: dict[str, np.ndarray]) -> dict[str, Any]:
    """PCA with the SAE's own `k` components, fitted on the `train` alias's activations and
    evaluated on the `test` alias's (design decision 6). Never invoked by the runner (see
    module docstring); `measure` computes `pca_nmse` directly from these same two arrays."""
    return {"train_act": train_act, "test_act": test_act}


def random_dictionary(sae_W_dec: np.ndarray, sae: dict[str, Any]) -> dict[str, Any]:
    """A seeded random unit dictionary of the SAE's own size (`sae_W_dec.shape[0]`) and `k`
    (`sae["k"]`, design decision 4). Never invoked by the runner (see module docstring);
    `measure` computes `random_dictionary_nmse` directly from these same arrays."""
    return {"sae_W_dec": sae_W_dec, "sae": sae}
