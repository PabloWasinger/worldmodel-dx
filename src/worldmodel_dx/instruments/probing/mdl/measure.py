"""`measure(train_latents, train_targets_state, test_latents, test_targets_state, *, seed) ->
{"codelength_bits", "uniform_codelength_bits", "compression",
"compression_shuffled_control"}` (design "Contracts": `instruments/probing/mdl/measure.py`):
the thin adapter from the `latents` artifact's arrays to `instruments._common.probes.
online_code_mdl` (decision 3), a pure function over arrays that imports no model, no
environment and no Hydra.

Ports `src/jepa_interp/probing/mdl.py` (`WMDX_LEGACY_REPO` at commit 2e5abcb, port-module
skill "Provenance"): the online-code description length, its uniform-code counterpart, their
compression, and the shuffled-label control that reinforces the static probe's selectivity
check (proposal "What Changes": "the MDL codelength").

Implemented by task 3.2.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from worldmodel_dx.instruments._common.probes import last_observed_step, online_code_mdl


def measure(
    train_latents: np.ndarray,
    train_targets_state: np.ndarray,
    test_latents: np.ndarray,
    test_targets_state: np.ndarray,
    *,
    seed: int,
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Adapt the `latents` artifact's train arrays to `online_code_mdl` (design "Contracts").

    `test_latents`/`test_targets_state` are accepted for signature parity with the other two
    probing instruments (so the runner's dispatch can hand every instrument the same
    `train`/`test` aliases, generalize-runner-dispatch decision 5), but online-code MDL is a
    train-only protocol (Voita & Titov, arXiv:2003.12298: reveal training blocks, refit,
    score the next block) -- neither array is read here.

    `train_latents`/`train_targets_state` accept either an already-reduced `(N, D)` array or
    a raw `(N, T, D)` window (task 4.2 fix): `instruments._common.probes.last_observed_step`
    reduces the latter to the last observed step, mirroring `generalize-runner-dispatch`
    decision 4 ("the runner never slices; an instrument that wants the last frame slices").
    """
    del test_latents, test_targets_state

    x_train = last_observed_step(np.asarray(train_latents, dtype=np.float32))
    y_train = last_observed_step(np.asarray(train_targets_state, dtype=np.float32))

    real = online_code_mdl(x_train, y_train, alpha=alpha, seed=seed)
    # Same control `run_probe_battery`'s own `run_mdl=True` branch computes inline
    # (`instruments._common.probes.run_probe_battery`): the block labels permuted before
    # online coding, so a probe that only memorizes idiosyncrasies of the training blocks
    # needs close to the full uniform codelength.
    shuffled_labels = y_train[np.random.default_rng(seed).permutation(len(y_train))]
    control = online_code_mdl(x_train, shuffled_labels, alpha=alpha, seed=seed)

    return {
        "codelength_bits": real.codelength_bits,
        "uniform_codelength_bits": real.uniform_codelength_bits,
        "compression": real.compression,
        "compression_shuffled_control": control.compression,
    }
