"""`measure(train_latents, train_targets_state, test_latents, test_targets_state,
test_window_episodes, *, alpha, scale_targets, train_pixels_pooled=None,
test_pixels_pooled=None, random_encoder_features=(), mlp_hidden=(256, 128),
mlp_max_iter=300, mlp_alpha=1e-3, mlp_early_stopping=True, seed=0,
n_bootstrap_resamples=1000, bootstrap_confidence=0.95, control_gate=0.05, run_mdl=False,
gate_threshold=0.05, angle_dims=None, exclude_dims=()) -> results per target key` (design
"Contracts": `instruments/probing/static_probe/measure.py`): the thin adapter from the
`latents` artifact's arrays to `instruments._common.probes.run_probe_battery` (decision 3),
a pure function over arrays that imports no model, no environment and no Hydra.

Ports the protocol of `src/jepa_interp/probing/run_probe_experiment.py`
(`WMDX_LEGACY_REPO` at commit 2e5abcb, port-module skill "Provenance"): ridge and MLP probes
fit on train windows, scored per dimension on test windows with `valid_dims` excluding
degenerate and `exclude_dims`-named dimensions, the control task and its selectivity, the
random-encoder / raw-pixel / nonlinearity-gap baselines, and the H1 gate verdict. Held-out
predictions ride in `arrays` beside the metrics.

Every knob `run_probe_battery`/`check_gate` needs is its own keyword parameter, not bundled
under a single `params: dict` (task 4.2 fix, superseding design.md's original `params`
bundling): `core/runner/run.py::_dispatch_kwargs` (generalize-runner-dispatch decisions 6,
8) reserves the literal keyword `params` for its own computed dict (`episode_sources`,
`meta`, `source_labels`) and always overwrites it with that dict when `measure` declares a
`params` parameter, so a suite entry's own config never reaches a `params` argument -- only
`measure`'s individually-declared keyword parameters receive the entry's own values.
`mdl.measure` already followed this pattern; `static_probe` and `frozen_rollout_probe`
(`instruments/probing/frozen_rollout_probe/measure.py`) are brought in line with it here.

Implemented by task 3.2; the individually-named keyword parameters by task 4.2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from worldmodel_dx.instruments._common.probes import (
    check_gate,
    expand_angle_dims,
    last_observed_step,
    run_probe_battery,
    shift_dims_after_angle_expansion,
)

#: The single target key this adapter scores (design "Contracts" names `train_targets_state`,
#: not a `dict` of several targets) -- every probing instrument in this change reads the
#: `latents`/`rollouts` artifacts' `targets_state` array (proposal "What Changes").
_TARGET_KEY = "state"


def measure(
    train_latents: np.ndarray,
    train_targets_state: np.ndarray,
    test_latents: np.ndarray,
    test_targets_state: np.ndarray,
    test_window_episodes: np.ndarray,
    *,
    alpha: float,
    scale_targets: bool,
    train_pixels_pooled: np.ndarray | None = None,
    test_pixels_pooled: np.ndarray | None = None,
    random_encoder_features: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    mlp_hidden: Sequence[int] = (256, 128),
    mlp_max_iter: int = 300,
    mlp_alpha: float = 1e-3,
    mlp_early_stopping: bool = True,
    seed: int = 0,
    n_bootstrap_resamples: int = 1000,
    bootstrap_confidence: float = 0.95,
    control_gate: float = 0.05,
    run_mdl: bool = False,
    gate_threshold: float = 0.05,
    angle_dims: Sequence[int] | None = None,
    exclude_dims: Sequence[int] = (),
) -> dict[str, Any]:
    """Adapt the `latents` artifact's arrays to `run_probe_battery` and return its
    single-target result (`{"state": {...}}`) with a sibling `"arrays"` key of held-out
    predictions (design "Contracts").

    `train_latents`/`test_latents` and `train_targets_state`/`test_targets_state` accept
    either an already-reduced `(N, D)` array or a raw `(N, T, D)` window (task 4.2 fix):
    `instruments._common.probes.last_observed_step` reduces the latter to the last observed
    step, mirroring `generalize-runner-dispatch` decision 4 ("the runner never slices; an
    instrument that wants the last frame slices").

    `exclude_dims` names dimension indices pre-angle-expansion (the same space `angle_dims`
    names) to force out of `valid_dims` regardless of statistical degeneracy, for the one
    `"state"` target.

    Angle dims (decision 6) are expanded here with an identity mean/std: `targets_state`
    rides the artifact raw, never z-scored (design decision 1 stores it straight from the
    dataset window), so `expand_angle_dims`'s own denormalization step (`raw = y * std +
    mean`) is already a no-op at `mean=0, std=1`. `exclude_dims` is read pre-expansion (the
    same space `angle_dims` names, per this module's own contract line); once
    `expand_angle_dims` has run, every dim after an expanded angle shifts by +1, so
    `exclude_dims` is remapped through `shift_dims_after_angle_expansion` before it reaches
    `run_probe_battery` -- otherwise it would exclude the wrong post-expansion column
    (`_common/probes.py::run_probe_battery`'s own docstring: "the caller is responsible for
    shifting them if it also expands an angle", ported from `run_probe_experiment.py`'s
    caller at `WMDX_LEGACY_REPO@2e5abcb:217-221`).
    """
    if train_pixels_pooled is None or test_pixels_pooled is None:
        raise ValueError(
            "static_probe.measure needs train_pixels_pooled and test_pixels_pooled for its "
            "raw-pixel baseline (run_probe_battery); request pixel_pool on the latents "
            "artifact producing them"
        )

    train_features = last_observed_step(np.asarray(train_latents, dtype=np.float32))
    test_features = last_observed_step(np.asarray(test_latents, dtype=np.float32))
    # `random_encoder_features` rides the same raw runner-supplied `(N, T, D)` windows as
    # `train_latents`/`test_latents` (`_auxiliary_source_run`/`_produce_auxiliary_features` in
    # `core/runner/run.py` never reduce it -- generalize-runner-dispatch decision 4: "the
    # runner never slices"), so it needs the identical `last_observed_step` reduction this
    # docstring already promises for the primary pair (add-backbone-adapter tasks.md 6.1: a
    # gap this test file's own E2E run against a real windowed encoder exposed -- every prior
    # exercise of this parameter used pre-reduced, hand-built `(N, D)` arrays directly).
    random_encoder_features = [
        (
            last_observed_step(np.asarray(r_train, dtype=np.float32)),
            last_observed_step(np.asarray(r_test, dtype=np.float32)),
        )
        for r_train, r_test in random_encoder_features
    ]
    train_targets = last_observed_step(np.asarray(train_targets_state, dtype=np.float64))
    test_targets = last_observed_step(np.asarray(test_targets_state, dtype=np.float64))

    angle_dims_list = [int(d) for d in (angle_dims or ())]
    exclude_dims_list = sorted({int(d) for d in (exclude_dims or ())})
    if angle_dims_list:
        n_dims = train_targets.shape[1]
        identity_mean = np.zeros(n_dims)
        identity_std = np.ones(n_dims)
        train_targets = expand_angle_dims(
            train_targets, angle_dims_list, identity_mean, identity_std
        )
        test_targets = expand_angle_dims(test_targets, angle_dims_list, identity_mean, identity_std)
        exclude_dims_list = shift_dims_after_angle_expansion(exclude_dims_list, angle_dims_list)

    seed = int(seed)
    rng = np.random.default_rng(seed)

    results, arrays = run_probe_battery(
        train_features=train_features,
        test_features=test_features,
        train_targets={_TARGET_KEY: train_targets.astype(np.float32)},
        test_targets={_TARGET_KEY: test_targets.astype(np.float32)},
        train_pixels=np.asarray(train_pixels_pooled, dtype=np.float32),
        test_pixels=np.asarray(test_pixels_pooled, dtype=np.float32),
        random_encoder_features=list(random_encoder_features),
        test_window_episodes=np.asarray(test_window_episodes),
        rng=rng,
        alpha=float(alpha),
        mlp_hidden=mlp_hidden,
        mlp_max_iter=int(mlp_max_iter),
        mlp_alpha=float(mlp_alpha),
        mlp_early_stopping=bool(mlp_early_stopping),
        scale_targets=bool(scale_targets),
        control_gate=float(control_gate),
        seed=seed,
        n_bootstrap_resamples=int(n_bootstrap_resamples),
        bootstrap_confidence=float(bootstrap_confidence),
        run_mdl=bool(run_mdl),
        exclude_dims={_TARGET_KEY: exclude_dims_list},
    )

    selectivity_per_target = {key: block["linear"]["selectivity"] for key, block in results.items()}
    for key, verdict in check_gate(selectivity_per_target, threshold=float(gate_threshold)).items():
        results[key]["gate"] = {
            "verdict": verdict.verdict,
            "selectivity": verdict.selectivity,
            "threshold": verdict.threshold,
        }

    # `metrics.json` is plain JSON (`core/runner/run.py::_write_metrics`, `json.dumps` with
    # no encoder hook), so `run_probe_battery`'s raw `ndarray` predictions (task 4.2 fix)
    # are converted to nested lists here -- the same values, JSON-native, still under
    # `"arrays"` (design "Contracts": "held-out predictions ride in `arrays` beside the
    # metrics").
    json_arrays = {name: np.asarray(value).tolist() for name, value in arrays.items()}
    return {**results, "arrays": json_arrays}
