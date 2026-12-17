"""Reference test for the transitions producer and the `one_step` / `rollout_error`
instruments (design "Contracts": transitions.py, instruments/prediction/one_step/measure.py,
instruments/prediction/rollout_error/measure.py; design "Verification": "Reference (ADR-0020,
owner's machine, `slow`)"; spec.md "Reference numbers reproduced"; `tasks.md` task 5.1;
ADR-0020).

Reproduces, with nothing but this port's own `core/artifacts/transitions.py`,
`core/artifacts/rollouts.py` and `instruments/prediction/{one_step,rollout_error}` over the
real `pusht_color_weak_10k_64_swm__PushT-v1`, `pusht_square_weak_10k_64_swm__PushT-v1` and
`pusht_weak_10k_64_swm__PushT-v1` datasets in `WMDX_LEGACY_OUTPUTS`, numbers the origin
codebase already published from the run `tp_pusht_4090_converge_20260616-221527`
(`eval/v1-h4-fulltarget-{color,square}/{arrays.npz,metrics.json}` and
`eval/v1/metrics.json::rollout.per_horizon`).

Three functions, `slow` and skipped outright (`pytest.skip`, not just the marker) when
`WMDX_LEGACY_OUTPUTS` is unset -- the convention `tests/core/test_artifacts_reference.py`,
`test_lewm_reference.py`, `test_pusht_reference.py` and `test_data_reference.py` already use:

1. `test_transitions_reproduce_color_reference` / `test_transitions_reproduce_square_reference`.
   `compute_transition_errors` (`num_steps=4`, `frameskip=5`, `batch_size=256`,
   `placebo_seed=0`, action stats from the SAME dataset's own train split -- the origin's
   `attach_input_transform` computes cross-dataset-eval normalization from the *evaluated*
   composition, `training/transforms.py` at `2e5abcb`, not from the pretraining dataset) over
   the FULL, uncapped test split, compared directly against
   `eval/v1-h4-fulltarget-{color,square}/arrays.npz::error_{real,action_shuffle,
   target_shuffle,copy_last}`, and `one_step.measure` on the result compared against the same
   directory's `metrics.json::prediction.{mse_pred,mse_copy_last}`.

2. `test_rollout_error_reproduces_v1_reference`. The `rollouts` artifact
   (`core/artifacts/rollouts.py::produce_rollouts`, `num_steps=8=history+max_horizon`,
   `frameskip=5`, `max_horizon=5`) over the FULL, uncapped test split of the in-distribution
   `pusht_weak_10k_64_swm__PushT-v1` dataset, reduced through `rollout_error.measure`,
   compared against `eval/v1/metrics.json::rollout.per_horizon[h].skill`.

## Why a direct, per-transition comparison is now the right check

Before task 2.4 (ADR-0020), `compute_transition_errors` built one FIXED-length
`model.history`-frame window per `num_steps=4` window (`num_steps - history == 1`
transition), while the origin fed all `num_steps - 1 == 3` positions of a window to a
causal predictor in ONE call and stored all three (`extraction.py`'s own
`transition_episodes = np.repeat(window_episodes, steps_per_window - 1)`,
`542385 / 180795 == 3` in the stored color arrays). An earlier version of this file could
only align the two on the window's LAST position (`ARPredictor`'s positional embedding is
indexed by the call's own length, so a length-3 standalone call's last position is
bit-identical to the origin's own length-3 call's last position) -- `real`/`copy_last`
matched that way, but the placebo legs and the `one_step` aggregate genuinely did not, since
the origin's placebo draws one partner per `(window, position)` independently and its
aggregate averages over all three positions, not just the last. That gap is recorded in this
change's git history (commit `b0a0476`) and is exactly what task 2.4 closed (`tasks.md`
"4b"): `compute_transition_errors` now makes one `predict` call per position over the
growing, `history`-truncated prefix `latents[:, max(0, t-history):t]`, giving
`num_steps - 1` transitions per window, window-major, and draws the cross-episode placebo
partner per flattened `(window, position)` transition -- the same grid and the same protocol
the origin used (`transitions.py`'s own module docstring, decision 3 as amended). Since
`num_steps = history + 1` for this run, no truncation ever fires and every position's prefix
call is bit-identical to the origin's own causal pass at that position, so this test compares
the FULL flattened arrays directly against `arrays.npz`, no last-position trick needed. A
mismatch here would mean the ADR-0020 fix did not fully close the gap it was written to
close, and is a matter for the owner (ADR-0020: "the code is never adjusted to match"), not
this test.

`rollout_latents`/`produce_rollouts` never went through this gap: `JEPA.rollout` (and this
port's `rollout_latents`) always predicts from a FIXED `history`-length context, never a
growing one, and never resamples a placebo -- `tests/core/test_artifacts_reference.py::
test_rollout_latents_reproduces_reference_rollout_errors` already proved the per-window
rollout errors match `eval/v1/arrays.npz` within 1e-4 on a 512-window prefix; this file's
own function 2 extends that to the full split and the `skill` `rollout_error.measure`
derives from it.

Both max-abs/rounding checks below use `1e-4` per transition and three decimals per
aggregate (design "Decisions" / "Risks": the reference ran on a CUDA GPU with torch 2.12,
this repository on CPU or MPS with a newer torch -- the same tolerance
`test_artifacts_reference.py` and `test_lewm_reference.py` already use), printed for the
change's ledger (task 5.2 records them in `progress.md`). Uses MPS when available (design
"Risks": "Full-split references take tens of minutes on MPS -> slow, owner's machine, one
dataset per test function so a failure names the dataset").
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.rollouts import produce_rollouts
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.transitions import compute_transition_errors
from worldmodel_dx.core.artifacts.windows import select_windows, window_loader
from worldmodel_dx.core.data.composition import CompositionSpec, SourceSpec, load_composition
from worldmodel_dx.core.data.windows import action_stats
from worldmodel_dx.core.model.families.lewm.loading import load_lewm_run
from worldmodel_dx.instruments.prediction.one_step.measure import measure as one_step_measure
from worldmodel_dx.instruments.prediction.rollout_error.measure import (
    measure as rollout_error_measure,
)

_RUN_ID = "tp_pusht_4090_converge_20260616-221527"
_MAX_ABS_ERROR = 1e-4
_ROUND_DECIMALS = 3

_NUM_STEPS = 4
_FRAMESKIP = 5
_BATCH_SIZE = 256
_PLACEBO_SEED = 0

_HISTORY = 3
_MAX_HORIZON = 5
_ROLLOUT_NUM_STEPS = _HISTORY + _MAX_HORIZON


def _resolve_device() -> torch.device:
    """MPS when available, else CPU (module docstring's precedent, `test_artifacts_
    reference.py`'s own `_resolve_device`)."""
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
    (module docstring: cross-dataset eval z-scores with the EVALUATED composition's own
    statistics, `training/transforms.py::attach_input_transform` at `2e5abcb`), tiled to the
    frameskip-flattened window width `LewmModel._scale_actions` normalizes (`test_artifacts_
    reference.py`'s own derivation)."""
    mean, std = action_stats(dataset, spec)
    action_mean = mean.repeat(1, spec.frameskip).to(device)
    action_std = std.repeat(1, spec.frameskip).to(device)
    model = load_lewm_run(run_dir, device=str(device))
    model.action_scaler = (action_mean, action_std)
    return model


def _check_transitions_reference(dataset_name: str, protocol_suffix: str) -> None:
    """The body shared by the color and square reference functions (module docstring, "Why a
    direct, per-transition comparison is now the right check"): full-split
    `compute_transition_errors` checked directly, transition by transition, against
    `arrays.npz`, and through `one_step.measure` against `metrics.json`."""
    legacy_outputs = _skip_unless_legacy_outputs()
    run_dir = legacy_outputs / "train" / _RUN_ID
    dataset_path = legacy_outputs / "data" / f"{dataset_name}.lance"

    spec = CompositionSpec(
        sources=[SourceSpec(str(dataset_path))], num_steps=_NUM_STEPS, frameskip=_FRAMESKIP
    )
    dataset = load_composition(spec)
    windows = select_windows(dataset, "test", limit=None)
    assert len(windows) > 0

    device = _resolve_device()
    model = _load_model_for(dataset, spec, run_dir, device)

    loader = window_loader(dataset, windows, batch_size=_BATCH_SIZE)
    errors = compute_transition_errors(model, loader, placebo_seed=_PLACEBO_SEED, device=device)

    eval_dir = run_dir / "eval" / f"v1-h4-fulltarget-{protocol_suffix}"
    reference = np.load(eval_dir / "arrays.npz")

    # Window/position order correctness signal, independent of the numeric comparisons below
    # (`test_artifacts_reference.py`'s own rationale): the SAME (window, position) must land
    # on the SAME episode in both codebases, over the WHOLE flattened split.
    np.testing.assert_array_equal(errors["transition_episodes"], reference["transition_episodes"])

    failures: list[str] = []

    for name in ("real", "copy_last", "action_shuffle", "target_shuffle"):
        ref = reference[f"error_{name}"]
        assert errors[name].shape == ref.shape, (name, errors[name].shape, ref.shape)
        max_abs_error = float(np.abs(errors[name] - ref).max())
        print(f"{dataset_name} {name}: max abs error to reference = {max_abs_error:.3e}")
        if max_abs_error > _MAX_ABS_ERROR:
            failures.append(
                f"{name}: max abs error {max_abs_error:.3e} exceeds {_MAX_ABS_ERROR:.0e}"
            )

    metrics = json.load(open(eval_dir / "metrics.json"))
    stored_mse_pred = float(metrics["prediction"]["mse_pred"])
    stored_mse_copy_last = float(metrics["prediction"]["mse_copy_last"])

    result = one_step_measure(
        errors["real"],
        errors["copy_last"],
        errors["transition_episodes"],
        n_resamples=1000,
        confidence=0.95,
        seed=0,
    )
    print(
        f"{dataset_name} one_step: mse_pred={result['mse_pred']:.6f} "
        f"(stored {stored_mse_pred:.6f}), mse_copy_last={result['mse_copy_last']:.6f} "
        f"(stored {stored_mse_copy_last:.6f})"
    )
    if round(result["mse_pred"], _ROUND_DECIMALS) != round(stored_mse_pred, _ROUND_DECIMALS):
        failures.append(
            f"mse_pred: {result['mse_pred']:.6f} rounds to "
            f"{round(result['mse_pred'], _ROUND_DECIMALS)}, stored rounds to "
            f"{round(stored_mse_pred, _ROUND_DECIMALS)}"
        )
    if round(result["mse_copy_last"], _ROUND_DECIMALS) != round(
        stored_mse_copy_last, _ROUND_DECIMALS
    ):
        failures.append(
            f"mse_copy_last: {result['mse_copy_last']:.6f} rounds to "
            f"{round(result['mse_copy_last'], _ROUND_DECIMALS)}, stored rounds to "
            f"{round(stored_mse_copy_last, _ROUND_DECIMALS)}"
        )

    assert not failures, (
        f"{dataset_name}: {len(failures)} reference check(s) outside tolerance (ADR-0020, "
        "module docstring):\n" + "\n".join(failures)
    )


@pytest.mark.slow
def test_transitions_reproduce_color_reference() -> None:
    """spec.md "Reference numbers reproduced", "Color and square zero-shot": color half."""
    _check_transitions_reference("pusht_color_weak_10k_64_swm__PushT-v1", "color")


@pytest.mark.slow
def test_transitions_reproduce_square_reference() -> None:
    """spec.md "Reference numbers reproduced", "Color and square zero-shot": square half."""
    _check_transitions_reference("pusht_square_weak_10k_64_swm__PushT-v1", "square")


@pytest.mark.slow
def test_rollout_error_reproduces_v1_reference(tmp_path: Path) -> None:
    """spec.md "Reference numbers reproduced": `rollout_error`'s skill, over the full test
    split of the in-distribution dataset, matches `eval/v1/metrics.json::rollout.per_horizon`
    at three decimals (module docstring, "Why a direct, per-transition comparison is now the
    right check"). Goes through the actual `rollouts` artifact producer (`produce_rollouts`),
    not a hand-rolled loop over `rollout_latents`, so this exercises the same code path
    `prediction/rollout_error` runs through the runner (`tests/instruments/prediction/
    test_rollout_error.py`'s own convention for reconstructing `window_episodes`)."""
    legacy_outputs = _skip_unless_legacy_outputs()
    run_dir = legacy_outputs / "train" / _RUN_ID
    dataset_path = legacy_outputs / "data" / "pusht_weak_10k_64_swm__PushT-v1.lance"

    spec = CompositionSpec(
        sources=[SourceSpec(str(dataset_path))],
        num_steps=_ROLLOUT_NUM_STEPS,
        frameskip=_FRAMESKIP,
    )
    dataset = load_composition(spec)
    windows = select_windows(dataset, "test", limit=None)
    assert len(windows) > 0
    window_episodes = np.array([dataset.clip_indices[w][0] for w in windows], dtype=np.int64)

    device = _resolve_device()
    model = _load_model_for(dataset, spec, run_dir, device)

    store = ArtifactStore(tmp_path)
    artifact = produce_rollouts(
        store=store,
        model=model,
        model_identity={"run_id": _RUN_ID},
        dataset=dataset,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        max_horizon=_MAX_HORIZON,
        device=device,
    )

    result = rollout_error_measure(
        artifact.arrays["predicted"],
        artifact.arrays["real"],
        artifact.arrays["copy_last"],
        window_episodes,
        horizons=list(range(1, _MAX_HORIZON + 1)),
        n_resamples=1000,
        confidence=0.95,
        seed=0,
    )

    metrics = json.load(open(run_dir / "eval" / "v1" / "metrics.json"))
    reference_per_horizon = {row["horizon"]: row for row in metrics["rollout"]["per_horizon"]}

    failures: list[str] = []
    for h in range(1, _MAX_HORIZON + 1):
        ours = result["per_horizon"][h]["skill"]
        stored = float(reference_per_horizon[h]["skill"])
        print(f"rollout h={h}: skill={ours:.6f} (stored {stored:.6f})")
        if round(ours, _ROUND_DECIMALS) != round(stored, _ROUND_DECIMALS):
            failures.append(
                f"h={h}: skill {ours:.6f} rounds to {round(ours, _ROUND_DECIMALS)}, "
                f"stored rounds to {round(stored, _ROUND_DECIMALS)}"
            )

    assert not failures, "rollout_error: skill mismatch at:\n" + "\n".join(failures)
