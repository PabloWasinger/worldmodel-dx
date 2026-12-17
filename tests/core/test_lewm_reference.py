"""Reference-encoding test for the LeWM adapter (design "Contracts", decision 9; spec.md
"Reference encoding"; ADR-0020).

Loads the real run `tp_pusht_4090_converge_20260616-221527` from `WMDX_LEGACY_OUTPUTS` and
encodes the 8 stored `target` frames of `decoder/v1/samples.npz` -- the last observed frame of
each val window `training/decoder.py::_save_samples` sampled, denormalized back to `[0, 1]`
pixel space (`SatelliteDecoder.imagenet_denormalize`) -- as one `T=1` window each, through
`LewmModel.encode`'s own pixel pipeline (uint8 -> float `[0, 1]` -> ImageNet normalize ->
resize, design decision 2). `JEPA.encode` flattens `(B, T, ...)` to `(B*T, ...)` before the
encoder and reshapes back (`b t ... -> (b t) ...`), so it never mixes frames within a window --
a stored frame encoded as its own `T=1` window reproduces exactly what that frame saw as the
last step of the original multi-frame window the decoder was trained on.

Asserts the maximum absolute difference to the stored `latent` is at most `1e-4` (design
decision 9's tolerance: the reference ran on a CUDA GPU with torch 2.12, this repository on
CPU or MPS with torch 2.14, and bit identity is not a property of the code across that gap) and
prints the measured value for the change's ledger (task 5.2 records it in `progress.md`). A
value above the tolerance escalates to the owner (ADR-0020) rather than a code change to match.

`slow` and skipped outright (`pytest.skip`, not just the marker) when `WMDX_LEGACY_OUTPUTS` is
unset, the same convention `tests/core/test_runs.py`'s own legacy-run test uses, so CI -- which
never sets it -- never touches the 45 GB tree.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from worldmodel_dx.core.model.families.lewm.loading import load_lewm_run

_RUN_ID = "tp_pusht_4090_converge_20260616-221527"
_SAMPLES_RELPATH = Path("decoder") / "v1" / "samples.npz"
_MAX_ABS_ERROR = 1e-4


@pytest.mark.slow
def test_lewm_encode_reproduces_reference_latents_within_tolerance() -> None:
    """spec.md "Reference encoding": the LeWM adapter loaded from the source run reproduces
    the stored latents of the 8 stored frames within a maximum absolute error of 1e-4."""
    legacy_outputs = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not legacy_outputs:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")

    run_dir = Path(legacy_outputs) / "train" / _RUN_ID
    samples_path = run_dir / _SAMPLES_RELPATH
    data = np.load(samples_path)
    target, latent = data["target"], data["latent"]
    assert target.shape == (8, 3, 64, 64)
    assert latent.shape == (8, 192)

    model = load_lewm_run(run_dir, device="cpu")

    # Undo `imagenet_denormalize`'s scaling back to uint8 pixel space, one T=1 window per
    # stored frame (see module docstring for why a T=1 window is exact here).
    pixels = torch.from_numpy(np.clip(np.round(target * 255.0), 0, 255).astype(np.uint8))
    pixels = pixels.unsqueeze(1)  # (8, 1, C, H, W)

    with torch.no_grad():
        encoded = model.encode(pixels)  # (8, 1, D)
    encoded = encoded.squeeze(1).numpy()

    max_abs_error = float(np.abs(encoded - latent).max())
    print(f"max abs error to reference latent: {max_abs_error:.3e}")

    assert max_abs_error <= _MAX_ABS_ERROR
