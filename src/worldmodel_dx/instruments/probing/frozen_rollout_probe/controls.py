"""`controls`: the floor decoding (`real` latents run through the frozen probe against the
truth at each horizon) that `measure` already reports per horizon as `frozen_rollout_probe`'s
control
 -- a real latent decoded at any offset is the
baseline `total` and `drift` are read against, expected flat in the horizon.

Ports the floor comparison of `src/jepa_interp/probing/rollout_probe.py`
(`WMDX_LEGACY_REPO` at commit 2e5abcb; design decision 5).

Implemented by task 3.2.
"""

from __future__ import annotations

import numpy as np


def identity_predictor(real: np.ndarray) -> dict[str, np.ndarray]:
    """Replace `predicted` with `real`, bitwise.

    Forces `decode(predicted) == decode(real)` for whatever probe `measure` fits, so `total`
    reads exactly as `floor` and `drift` reads exactly `1.0` at every horizon (the identity
    `measure.py`'s own reduction test, `tests/instruments/probing/test_frozen_rollout_probe.
    py::test_bitwise_identical_predicted_and_real_gives_perfect_drift_and_equal_total_floor`,
    exercises directly) -- an oracle-predictor baseline that isolates the frozen probe's own
    decode error (`floor`) from anything the predictor itself contributes.
    """
    return {"predicted": np.array(real, copy=True)}
