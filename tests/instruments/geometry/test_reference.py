"""Reference test for the geometry instrument (`geometry/gaussianity`) against the stored
`diagnostics` block of the source run `tp_pusht_4090_converge_20260616-221527`.

One stored block, one test function (spec.md "reference-reproduction", requirement
"Geometry reproduces the stored diagnostics"): `gaussianity.measure` on the source run's
own dataset (`pusht_weak_10k_64_swm__PushT-v1`) under the `probing/v1-h4-baseline` protocol
(`train/tp_pusht_4090_converge_20260616-221527/probing/v1-h4-baseline/metrics.json::
diagnostics`), on the full, uncapped test split (deferred task 4.1's own text: "the source
run's last-step test latents ... full split"), compared at three decimals:

- `diagnostics.embedding`: the ladder on the last-step test latents (`num_steps=4`,
  `frameskip=5`, the same convention `v1-h4-baseline`'s probing block uses, since this is
  the same protocol's own diagnostics entry).
- `diagnostics.ground_truth.state`: the same ladder on the last-step `targets_state`
  (`geometry/gaussianity/controls.py::ground_truth`'s own replacement, spec.md "Ground-truth
  control": "the ladder on the states"), reproduced here directly rather than through the
  control, matching the deferred task's own text ("... and states").

Parameters (`n_proj=256`, `shapiro_alpha=0.05`, `shapiro_max_samples=5000`, `seed=0`) are the
deferred task's own text, literally, and match `metrics.json::probe_config.diagnostics`/
`probe_config.seed` for this run. `measure`'s own reduction (last frame of each window, its
own module docstring) makes the explicit `last_observed_step` calls below redundant for the
ladder itself, but `test_targets_state` is reduced here the same way `static_probe.measure`
reduces it internally (`instruments/probing/static_probe/measure.py`: "`train_targets_state`/
`test_targets_state` accept either an already-reduced `(N, D)` array or a raw `(N, T, D)`
window"), so both arrays reach `measure` already 2D, exactly as the stored `test_features`/
`probe_state_y_true` arrays in the origin's own `arrays.npz` were.

No `angle_dims`/`exclude_dims` expansion: `v1-h4-baseline`'s probing block carries none
(`tests/instruments/probing/test_reference.py`'s own docstring establishes this for the same
protocol/run), and the stored `diagnostics.ground_truth.state` block is the ladder on the
raw, un-expanded state targets.

Device: MPS if available, else CPU (module docstring's precedent in the sibling reference
files); the gaussianity ladder itself is plain NumPy (`instruments/geometry/gaussianity/
measure.py` imports no model, no environment), so device only affects
`compute_latents`'s model forward pass. Design decision 3 asks for CPU if an MPS run disagrees
beyond printed precision -- the device actually used is printed and recorded in `progress.md`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.latents import _BATCH_SIZE, _extract_targets, compute_latents
from worldmodel_dx.core.artifacts.targets import train_split_stats
from worldmodel_dx.core.artifacts.windows import select_windows, window_loader
from worldmodel_dx.core.data.composition import CompositionSpec, SourceSpec, load_composition
from worldmodel_dx.core.data.windows import action_stats
from worldmodel_dx.core.model.families.lewm.loading import load_lewm_run
from worldmodel_dx.instruments._common.probes import last_observed_step
from worldmodel_dx.instruments.geometry.gaussianity.measure import measure as gaussianity_measure

_RUN_ID = "tp_pusht_4090_converge_20260616-221527"
_ROUND_DECIMALS = 3

# probing/v1-h4-baseline (`metrics.json::probe_config.probe`, `probe_config.diagnostics`).
_H4_NUM_STEPS = 4
_FRAMESKIP = 5
_H4_DATASET = "pusht_weak_10k_64_swm__PushT-v1"
_SEED = 0
_N_PROJ = 256
_SHAPIRO_ALPHA = 0.05
_SHAPIRO_MAX_SAMPLES = 5000


def _resolve_device() -> torch.device:
    """MPS when available, else CPU (module docstring's precedent, sibling reference files'
    own `_resolve_device`)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _skip_unless_legacy_outputs() -> Path:
    legacy_outputs = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not legacy_outputs:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")
    return Path(legacy_outputs)


def _load_model_for(dataset, spec: CompositionSpec, run_dir: Path, device: torch.device):
    """`load_lewm_run` plus the action scaler computed from `dataset`'s own train split
    (sibling reference files' own `_load_model_for`)."""
    mean, std = action_stats(dataset, spec)
    action_mean = mean.repeat(1, spec.frameskip).to(device)
    action_std = std.repeat(1, spec.frameskip).to(device)
    model = load_lewm_run(run_dir, device=str(device))
    model.action_scaler = (action_mean, action_std)
    return model


def _round(value: float) -> float:
    return round(float(value), _ROUND_DECIMALS)


def _check_scalar(name: str, observed: float, stored: float, failures: list[str]) -> None:
    observed_rounded, stored_rounded = _round(observed), _round(stored)
    print(
        f"{name}: observed={observed!r} (rounds to {observed_rounded}), "
        f"stored={stored!r} (rounds to {stored_rounded})"
    )
    if observed_rounded != stored_rounded:
        failures.append(
            f"{name}: observed {observed_rounded} != stored {stored_rounded} "
            f"(raw observed={observed!r}, stored={stored!r})"
        )


def _check_vector(name: str, observed, stored, failures: list[str]) -> None:
    observed_rounded = np.round(np.asarray(observed, dtype=float), _ROUND_DECIMALS)
    stored_rounded = np.round(np.asarray(stored, dtype=float), _ROUND_DECIMALS)
    print(f"{name}: observed={observed_rounded.tolist()}, stored={stored_rounded.tolist()}")
    if not np.array_equal(observed_rounded, stored_rounded):
        failures.append(
            f"{name}: observed {observed_rounded.tolist()} != stored {stored_rounded.tolist()} "
            f"(raw observed={list(observed)!r}, stored={list(stored)!r})"
        )


def _check_ladder(prefix: str, observed: dict, stored: dict, failures: list[str]) -> None:
    _check_scalar(
        f"{prefix}.epsilon_whitening_gap",
        observed["epsilon_whitening_gap"],
        stored["epsilon_whitening_gap"],
        failures,
    )
    _check_vector(
        f"{prefix}.marginal_moments.skewness",
        observed["marginal_moments"]["skewness"],
        stored["marginal_moments"]["skewness"],
        failures,
    )
    _check_vector(
        f"{prefix}.marginal_moments.excess_kurtosis",
        observed["marginal_moments"]["excess_kurtosis"],
        stored["marginal_moments"]["excess_kurtosis"],
        failures,
    )
    _check_scalar(
        f"{prefix}.shapiro_reject_fraction",
        observed["shapiro_reject_fraction"],
        stored["shapiro_reject_fraction"],
        failures,
    )
    if observed["shapiro_n_effective"] != stored["shapiro_n_effective"]:
        failures.append(
            f"{prefix}.shapiro_n_effective: observed {observed['shapiro_n_effective']} != "
            f"stored {stored['shapiro_n_effective']}"
        )
    _check_scalar(
        f"{prefix}.sliced_wasserstein_to_gaussian",
        observed["sliced_wasserstein_to_gaussian"],
        stored["sliced_wasserstein_to_gaussian"],
        failures,
    )
    _check_vector(
        f"{prefix}.eigen_spectrum_deviation",
        observed["eigen_spectrum_deviation"],
        stored["eigen_spectrum_deviation"],
        failures,
    )


@pytest.mark.slow
def test_gaussianity_reproduces_h4_baseline_diagnostics() -> None:
    """spec.md "Geometry reproduces the stored diagnostics": `gaussianity.measure` on the
    source run's last-step test latents and states matches `probing/v1-h4-baseline/
    metrics.json::diagnostics` at three decimals (module docstring)."""
    legacy_outputs = _skip_unless_legacy_outputs()
    run_dir = legacy_outputs / "train" / _RUN_ID
    dataset_path = legacy_outputs / "data" / f"{_H4_DATASET}.lance"
    block_path = run_dir / "probing" / "v1-h4-baseline" / "metrics.json"

    spec = CompositionSpec(
        sources=[SourceSpec(str(dataset_path))], num_steps=_H4_NUM_STEPS, frameskip=_FRAMESKIP
    )
    dataset = load_composition(spec)

    device = _resolve_device()
    print(f"h4-baseline geometry: device={device}")
    model = _load_model_for(dataset, spec, run_dir, device)

    # Match `produce_latents`'s full test-split selection exactly. With no limit,
    # `select_windows` preserves split order and consumes no random draw; `compute_latents`
    # returns the producer's float32 encoding before its documented float16 storage cast.
    rng = np.random.default_rng(_SEED)
    test_windows = select_windows(dataset, "test", limit=None, rng=rng)
    loader = window_loader(dataset, test_windows, batch_size=_BATCH_SIZE)
    latents, window_episodes, window_indices = compute_latents(model, loader, device=device)
    assert np.array_equal(window_indices, np.asarray(test_windows))
    test_features = last_observed_step(latents)

    # Reuse the target extraction and train-split standardization used by the same producer.
    target_arrays = _extract_targets(
        dataset,
        test_windows,
        ("state",),
        pixel_pool=None,
        target_stats=train_split_stats(dataset, ("state",)),
    )
    test_state = last_observed_step(target_arrays["targets_state"])

    print(
        f"h4-baseline geometry: n_test_windows={len(test_features)}, "
        f"latent_dtype={latents.dtype}, episode_rows={len(window_episodes)}"
    )

    embedding = gaussianity_measure(
        test_features,
        n_proj=_N_PROJ,
        shapiro_alpha=_SHAPIRO_ALPHA,
        shapiro_max_samples=_SHAPIRO_MAX_SAMPLES,
        seed=_SEED,
        params={},
    )
    ground_truth_state = gaussianity_measure(
        test_state,
        n_proj=_N_PROJ,
        shapiro_alpha=_SHAPIRO_ALPHA,
        shapiro_max_samples=_SHAPIRO_MAX_SAMPLES,
        seed=_SEED,
        params={},
    )

    stored = json.loads(block_path.read_text())["diagnostics"]

    failures: list[str] = []
    _check_ladder("embedding", embedding, stored["embedding"], failures)
    _check_ladder(
        "ground_truth.state", ground_truth_state, stored["ground_truth"]["state"], failures
    )

    assert not failures, (
        f"{len(failures)} reference check(s) outside tolerance against "
        f"{block_path} (ADR-0020, module docstring):\n" + "\n".join(failures)
    )
