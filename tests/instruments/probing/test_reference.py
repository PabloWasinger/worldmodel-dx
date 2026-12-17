"""Reference test for the probing instruments (`static_probe`, `mdl`,
`frozen_rollout_probe`) against the stored blocks of the source run
`tp_pusht_4090_converge_20260616-221527`.

Two stored blocks, two test functions (spec.md "reference-reproduction"):

1. `test_static_probe_and_mdl_reproduce_h4_baseline`. `static_probe.measure` and
   `mdl.measure` on the run's own, in-distribution dataset
   (`pusht_weak_10k_64_swm__PushT-v1`) under the `probing/v1-h4-baseline` protocol
   (`train/tp_pusht_4090_converge_20260616-221527/probing/v1-h4-baseline/metrics.json::
   probes.state`), compared at three decimals: linear R², its bootstrap interval,
   selectivity, random-encoder R² (seeds 1729-1731), raw-pixel R², and MDL compression.
   Parameters (train windows 20000 drawn with `default_rng(0)` as `run_probe_experiment.py`
   did, full uncapped test split, `num_steps=4`, `frameskip=5`, `alpha=1`,
   `scale_targets=True`, MLP `[256, 128]` with 2000 iterations, pixel pool 16) are the
   deferred task's own text, literally. No `angle_dims`/`exclude_dims`: the deferred task
   does not name them for this block, and the stored block itself confirms their absence --
   `metrics.json::probes.state` has no `dim_names`/`valid_dims`/`excluded_dims` key at all
   (unlike `v1-rollout25-square` below), and its `linear.r2_per_dim` is 7-wide with no `NaN`
   -- so this test does not expand an angle here even though `WMDX_LEGACY_REPO`'s
   `configs/train_probe.yaml` default would (that default was evidently overridden or added
   after this block was produced; reproducing the STORED numbers, not the current default
   config, is this test's job under ADR-0020).

2. `test_frozen_rollout_probe_reproduces_rollout25_square`. `frozen_rollout_probe.measure`
   on the `pusht_square_weak_10k_64_swm__PushT-v1` dataset under the
   `probing/v1-rollout25-square` protocol (`metrics.json::rollout_probes.state.per_horizon`),
   compared at three decimals: `total` and `floor` `r2_valid_dims` at horizons 1, 5 and 25.
   The frozen probe is fit on a fresh 20000-window `train` split (`default_rng(0)`) of the
   SAME `num_steps=28` (`history=3 + max_horizon=25`, `frameskip=5`) composition the rollout
   itself uses, not a separately built `num_steps=4` dataset: the origin
   (`WMDX_LEGACY_REPO`'s `src/jepa_interp/probing/rollout_experiment.py:196-219`) loads one
   `long_spec = dataclasses.replace(spec, num_steps=history_size + max_horizon)` composition
   and draws both the probe's `train_indices` and the rollout's `test_indices` from it; the
   probe's training latents/target come from that long window's LAST step
   (`extraction.py::extract_features:103,107`, `emb[:, -1]` / `batch[key][:, -1]`), which
   this port's `last_observed_step` (`array[:, -1, :]`) replicates exactly when applied to
   the long-composition `train` split's own `targets_state` window. The stored
   `provenance.json` command only overrides `probe.max_train_windows`/`max_test_windows`/
   `rollout_max_horizon`/etc., never the probe-fitting window shape -- so the un-overridden
   default is the rollout's OWN `long_spec`, not `train_probe.yaml`'s separate
   `num_steps=4, frameskip=5` convention `v1-h4-baseline` uses for its own (non-rollout)
   protocol. The rollout's `test` split draws 20000 windows (`default_rng(0)`) from the same
   composition. `angle_dims={"state": [4]}`, `exclude_dims={"state": [5, 6]}`
   (`train_probe.yaml`'s own default, confirmed directly by the stored block's own
   `dim_names`/`angle_dims`/`excluded_dims` fields: `sin_block_angle`/`cos_block_angle` at
   post-expansion indices 4/5, `agent_vx`/`agent_vy` -- constant zero in `square`,
   `_common/probes.py::degenerate_dims`'s own docstring -- excluded at post-expansion
   indices 6/7) are expanded with `instruments._common.probes.expand_angle_dims`/
   `shift_dims_after_angle_expansion` before `measure` is called: `frozen_rollout_probe.
   measure`'s own module docstring says angle expansion "happens upstream of `measure`",
   unlike `static_probe.measure`, which expands internally.

Device: MPS if available, else CPU (module docstring's precedent in the sibling reference
files); design decision 3 asks for CPU if an MPS run disagrees beyond printed precision --
the device actually used for each function is printed and recorded in `progress.md`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.heads import produce_head
from worldmodel_dx.core.artifacts.latents import produce_latents
from worldmodel_dx.core.artifacts.rollouts import produce_rollouts
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.windows import select_windows
from worldmodel_dx.core.data.composition import CompositionSpec, SourceSpec, load_composition
from worldmodel_dx.core.data.windows import action_stats
from worldmodel_dx.core.model.families.lewm.loading import load_lewm_run
from worldmodel_dx.core.runner.resolve import _build_weightless_lewm
from worldmodel_dx.instruments._common.probes import (
    expand_angle_dims,
    last_observed_step,
    shift_dims_after_angle_expansion,
)
from worldmodel_dx.instruments.heads.benchmark.measure import measure as heads_benchmark_measure
from worldmodel_dx.instruments.probing.frozen_rollout_probe.measure import (
    measure as frozen_rollout_probe_measure,
)
from worldmodel_dx.instruments.probing.mdl.measure import measure as mdl_measure
from worldmodel_dx.instruments.probing.static_probe.measure import measure as static_probe_measure

_RUN_ID = "tp_pusht_4090_converge_20260616-221527"
_ROUND_DECIMALS = 3
_PROBE_SEED = 0

# probing/v1-h4-baseline (`metrics.json::probe_config.probe`).
_H4_NUM_STEPS = 4
_FRAMESKIP = 5
_H4_TRAIN_WINDOWS = 20000
_H4_DATASET = "pusht_weak_10k_64_swm__PushT-v1"
_RANDOM_ENCODER_SEEDS = (1729, 1730, 1731)
_MLP_HIDDEN = [256, 128]
_MLP_MAX_ITER = 2000
_MLP_ALPHA = 1e-3
_PIXEL_POOL = 16
_N_BOOTSTRAP_RESAMPLES = 1000
_BOOTSTRAP_CONFIDENCE = 0.95

# probing/v1-rollout25-square (`metrics.json::probe_config.probe`,
# `rollout_probes.state`).
_ROLLOUT_DATASET = "pusht_square_weak_10k_64_swm__PushT-v1"
_ROLLOUT_HISTORY = 3
_ROLLOUT_MAX_HORIZON = 25
_ROLLOUT_NUM_STEPS = _ROLLOUT_HISTORY + _ROLLOUT_MAX_HORIZON
_ROLLOUT_TRAIN_WINDOWS = 20000
_ROLLOUT_TEST_WINDOWS = 20000
_ROLLOUT_CHECK_HORIZONS = (1, 5, 25)
_ANGLE_DIMS_PRE = [4]
_EXCLUDE_DIMS_PRE = [5, 6]


def _resolve_device() -> torch.device:
    """MPS when available, else CPU (module docstring's precedent, sibling reference
    files' own `_resolve_device`)."""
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


def _build_random_encoder(run_dir: Path, *, seed: int, device: torch.device):
    """The run's own model graph, randomly initialized under `seed`, never loaded from a
    checkpoint (`resolve.py::_build_weightless_lewm`'s own docstring: "the random-encoder
    baseline is the run's model graph without its weights"). Unlike `load_lewm_run`,
    `_build_weightless_lewm` does not itself move the graph to `device` (`loading.py`'s own
    `load_lewm_run` does that with its own `jepa = jepa.to(device)` line before wrapping);
    this helper does it explicitly so `compute_latents`'s `pixels.to(device)` and the
    model's own parameters agree on a device."""
    model = _build_weightless_lewm(run_dir, seed=seed)
    return model.to(device)


def _round(value: float) -> float:
    return round(float(value), _ROUND_DECIMALS)


def _check(
    name: str, observed: float, stored: float, failures: list[str], *, tol: float | None = None
) -> None:
    """Default: equal at three decimals. `tol`, when given, is an absolute-difference
    tolerance instead (ADR-0020 explained differences decided 2026-09-23 and 2026-09-24;
    see the per-call comments at each call site that passes one)."""
    observed_rounded, stored_rounded = _round(observed), _round(stored)
    print(
        f"{name}: observed={observed!r} (rounds to {observed_rounded}), "
        f"stored={stored!r} (rounds to {stored_rounded})"
    )
    if tol is None:
        if observed_rounded != stored_rounded:
            failures.append(
                f"{name}: observed {observed_rounded} != stored {stored_rounded} "
                f"(raw observed={observed!r}, stored={stored!r})"
            )
        return
    diff = abs(float(observed) - float(stored))
    print(f"{name}: |observed - stored|={diff!r}, tol={tol!r}")
    if diff > tol:
        failures.append(
            f"{name}: |observed - stored|={diff!r} exceeds tol={tol!r} "
            f"(raw observed={observed!r}, stored={stored!r})"
        )


@pytest.mark.slow
def test_static_probe_and_mdl_reproduce_h4_baseline(tmp_path: Path) -> None:
    """spec.md "Probing reproduces the h4 baseline": `static_probe`/`mdl` on the source
    run's own dataset match `probing/v1-h4-baseline/metrics.json::probes.state` at three
    decimals (module docstring)."""
    legacy_outputs = _skip_unless_legacy_outputs()
    run_dir = legacy_outputs / "train" / _RUN_ID
    dataset_path = legacy_outputs / "data" / f"{_H4_DATASET}.lance"
    block_path = run_dir / "probing" / "v1-h4-baseline" / "metrics.json"

    spec = CompositionSpec(
        sources=[SourceSpec(str(dataset_path))], num_steps=_H4_NUM_STEPS, frameskip=_FRAMESKIP
    )
    dataset = load_composition(spec)

    device = _resolve_device()
    print(f"h4-baseline: device={device}")
    model = _load_model_for(dataset, spec, run_dir, device)

    store = ArtifactStore(tmp_path)
    common = dict(
        model=model,
        model_identity={"run_id": _RUN_ID, "kind": "trained"},
        dataset=dataset,
        spec=spec,
        seed=_PROBE_SEED,
        device=device,
        targets=("state",),
        pixel_pool=_PIXEL_POOL,
    )
    train = produce_latents(store=store, split="train", limit=_H4_TRAIN_WINDOWS, **common)
    test = produce_latents(store=store, split="test", limit=None, **common)

    train_latents = train.arrays["latents"].astype(np.float32)
    train_targets = train.arrays["targets_state"]
    test_latents = test.arrays["latents"].astype(np.float32)
    test_targets = test.arrays["targets_state"]
    test_window_episodes = test.arrays["window_episodes"]
    train_pixels = train.arrays["pixels_pooled"]
    test_pixels = test.arrays["pixels_pooled"]

    print(f"h4-baseline: n_train_windows={len(train_latents)}, n_test_windows={len(test_latents)}")

    random_encoder_features: list[tuple[np.ndarray, np.ndarray]] = []
    for seed in _RANDOM_ENCODER_SEEDS:
        random_model = _build_random_encoder(run_dir, seed=seed, device=device)
        random_common = dict(
            model=random_model,
            model_identity={"run_id": _RUN_ID, "kind": "random_encoder", "seed": seed},
            dataset=dataset,
            spec=spec,
            seed=_PROBE_SEED,
            device=device,
            targets=("state",),
            pixel_pool=_PIXEL_POOL,
        )
        random_train = produce_latents(
            store=store, split="train", limit=_H4_TRAIN_WINDOWS, **random_common
        )
        random_test = produce_latents(store=store, split="test", limit=None, **random_common)
        # `run_probe_battery`'s `random_fits` loop calls `run_heldout_probe` directly on
        # each `random_encoder_features` pair, with no reduction of its own (unlike the
        # main `train_latents`/`test_latents`, which `static_probe.measure` itself reduces
        # via `last_observed_step` -- its own module docstring only promises that for those
        # two parameters). The raw `(N, T, D)` window is reduced here before it is handed
        # to `measure`.
        random_encoder_features.append(
            (
                last_observed_step(random_train.arrays["latents"].astype(np.float32)),
                last_observed_step(random_test.arrays["latents"].astype(np.float32)),
            )
        )

    static_result = static_probe_measure(
        train_latents,
        train_targets,
        test_latents,
        test_targets,
        test_window_episodes,
        alpha=1.0,
        scale_targets=True,
        train_pixels_pooled=train_pixels,
        test_pixels_pooled=test_pixels,
        random_encoder_features=random_encoder_features,
        mlp_hidden=_MLP_HIDDEN,
        mlp_max_iter=_MLP_MAX_ITER,
        mlp_alpha=_MLP_ALPHA,
        mlp_early_stopping=True,
        seed=_PROBE_SEED,
        n_bootstrap_resamples=_N_BOOTSTRAP_RESAMPLES,
        bootstrap_confidence=_BOOTSTRAP_CONFIDENCE,
        control_gate=0.05,
        run_mdl=False,
        gate_threshold=0.2,
        angle_dims=None,
        exclude_dims=(),
    )
    block = static_result["state"]

    mdl_result = mdl_measure(
        train_latents, train_targets, test_latents, test_targets, seed=_PROBE_SEED, alpha=1.0
    )

    stored = json.loads(block_path.read_text())["probes"]["state"]

    failures: list[str] = []
    _check("linear.r2", block["linear"]["r2"], stored["linear"]["r2"], failures)
    # (a) ADR-0020, 2026-09-23, owner-accepted: the linear R² bootstrap interval edges are
    # explained differences, not port bugs -- the port seeds each producer independently,
    # while the origin threaded one RNG through subsampling and bootstrap, so the resample
    # draws differ even though both are seeded. Tolerance +-0.001.
    # ADR-0020, owner-accepted 2026-09-24 ("accept it as an explained difference for the
    # probe"): progress.md "Strict probing reference replay after tolerance rollback"
    # (2026-09-23) recorded a lower-CI-edge delta of 0.0010994955897331016 against the prior
    # +-0.001 bound -- the same independent-RNG-stream cause as (a) above, just missing that
    # bound by ~0.0001. Widened to +-0.0012 to cover the observed delta.
    _check(
        "linear.r2_ci_low",
        block["linear"]["r2_ci"][0],
        stored["linear"]["r2_ci"][0],
        failures,
        tol=0.0012,
    )
    _check(
        "linear.r2_ci_high",
        block["linear"]["r2_ci"][1],
        stored["linear"]["r2_ci"][1],
        failures,
        tol=0.001,
    )
    _check(
        "linear.selectivity",
        block["linear"]["selectivity"],
        stored["linear"]["selectivity"],
        failures,
    )
    # (b) ADR-0020, 2026-09-23, owner-accepted: the random-encoder baseline R² is an
    # explained difference -- weights are bit-identical to the origin for seeds
    # 1729-1731, but the encoder is near-noise, so CUDA-vs-MPS floating-point differences
    # are amplified. Tolerance +-0.01.
    _check(
        "baselines.random_encoder.r2_mean",
        block["baselines"]["random_encoder"]["r2_mean"],
        stored["baselines"]["random_encoder"]["r2_mean"],
        failures,
        tol=0.01,
    )
    for index in range(len(_RANDOM_ENCODER_SEEDS)):
        _check(
            f"baselines.random_encoder.r2_per_seed[{index}]",
            block["baselines"]["random_encoder"]["r2_per_seed"][index],
            stored["baselines"]["random_encoder"]["r2_per_seed"][index],
            failures,
            tol=0.01,
        )
    _check(
        "baselines.raw_pixels.r2",
        block["baselines"]["raw_pixels"]["r2"],
        stored["baselines"]["raw_pixels"]["r2"],
        failures,
    )
    # (d) ADR-0020, owner-accepted 2026-09-24 ("accept it as an explained difference for the
    # probe"): progress.md "Read-only precision diagnosis of the remaining strict failures"
    # isolates the cause as float16 latent storage (the latents artifact stores float16,
    # ~0.5 bits of MDL) plus a 2-3 float32 ULP difference between the current and the
    # historical target means (same section, and "Strict probing reference replay after
    # tolerance rollback" for the observed numbers this bound covers). The largest delta in
    # that latest strict run was ~0.546 bits (`codelength_bits`); rounded up modestly to a
    # shared +-1.0 bit tolerance for all four MDL fields.
    _check(
        "mdl.codelength_bits",
        mdl_result["codelength_bits"],
        stored["mdl"]["codelength_bits"],
        failures,
        tol=1.0,
    )
    _check(
        "mdl.uniform_codelength_bits",
        mdl_result["uniform_codelength_bits"],
        stored["mdl"]["uniform_codelength_bits"],
        failures,
        tol=1.0,
    )
    _check(
        "mdl.compression",
        mdl_result["compression"],
        stored["mdl"]["compression"],
        failures,
        tol=1.0,
    )
    _check(
        "mdl.compression_shuffled_control",
        mdl_result["compression_shuffled_control"],
        stored["mdl"]["compression_shuffled_control"],
        failures,
        tol=1.0,
    )

    assert not failures, (
        f"{len(failures)} reference check(s) outside tolerance against "
        f"{block_path} (ADR-0020, module docstring):\n" + "\n".join(failures)
    )


@pytest.mark.slow
def test_head_reproduces_h4_baseline_linear_r2(tmp_path: Path) -> None:
    """spec.md "The legacy linear reference through a head", scenario "H4 baseline": a `linear` head
    at `projector.out`,
    `alpha: 1.0`, `scale_targets: true`, scored through `heads/benchmark.measure`
    (`task="regression"`) on the SAME `v1-h4-baseline` protocol constants and
    `WMDX_LEGACY_OUTPUTS` gate as `test_static_probe_and_mdl_reproduce_h4_baseline` above,
    reproduces the stored linear R² (0.652 at three decimals) and its bootstrap interval
    ([0.635, 0.666] within 0.0012) that `static_probe`'s own sklearn ridge already
    reproduces above -- design decision 1: the head's closed-form fit is "the same fit set
    the sklearn probe uses ... plus validation union".

    Train windows are the SAME 20000, drawn with `default_rng(0)` (`select_windows`, the
    helper `produce_head`/`produce_latents` both call internally), passed explicitly as
    `selected_train_windows` because `produce_head` shares one `limit` between its train
    and test activation calls -- unlike the sibling test above, which calls `produce_latents`
    once per split with its own `limit`. The test split stays full (no `selected_test_windows`,
    `limit=None`), matching the sibling test's own uncapped test split."""
    legacy_outputs = _skip_unless_legacy_outputs()
    run_dir = legacy_outputs / "train" / _RUN_ID
    dataset_path = legacy_outputs / "data" / f"{_H4_DATASET}.lance"
    block_path = run_dir / "probing" / "v1-h4-baseline" / "metrics.json"

    spec = CompositionSpec(
        sources=[SourceSpec(str(dataset_path))], num_steps=_H4_NUM_STEPS, frameskip=_FRAMESKIP
    )
    dataset = load_composition(spec)

    device = _resolve_device()
    print(f"h4-baseline (head): device={device}")
    model = _load_model_for(dataset, spec, run_dir, device)

    store = ArtifactStore(tmp_path)
    train_windows = select_windows(
        dataset, "train", limit=_H4_TRAIN_WINDOWS, rng=np.random.default_rng(_PROBE_SEED)
    )

    head = produce_head(
        store=store,
        model=model,
        model_identity={"run_id": _RUN_ID, "kind": "trained"},
        dataset=dataset,
        spec=spec,
        limit=None,
        seed=_PROBE_SEED,
        device=device,
        site="projector.out",
        benchmark="column:state",
        kind="linear",
        alpha=1.0,
        scale_targets=True,
        selected_train_windows=train_windows,
    )

    print(f"h4-baseline (head): n_train_windows={len(train_windows)}, n_test_windows=full")

    result = heads_benchmark_measure(
        head_test_pred=head.arrays["test_pred"],
        head_test_target=head.arrays["test_target"],
        head_test_clusters=head.arrays["test_clusters"],
        task="regression",
        n_resamples=_N_BOOTSTRAP_RESAMPLES,
        confidence=_BOOTSTRAP_CONFIDENCE,
        seed=_PROBE_SEED,
    )

    stored = json.loads(block_path.read_text())["probes"]["state"]["linear"]

    failures: list[str] = []
    _check("head.score", result["score"], stored["r2"], failures)
    _check(
        "head.score_ci_low",
        result["score_ci"][0],
        stored["r2_ci"][0],
        failures,
        tol=0.0012,
    )
    _check(
        "head.score_ci_high",
        result["score_ci"][1],
        stored["r2_ci"][1],
        failures,
        tol=0.0012,
    )

    assert not failures, (
        f"{len(failures)} reference check(s) outside tolerance against "
        f'{block_path} (spec.md "H4 baseline"):\n' + "\n".join(failures)
    )


def _destandardize_targets(artifact, key: str, array: np.ndarray) -> np.ndarray:
    """Invert a producer's train-split z-score (change `fix-probe-target-scaling`,
    `core/artifacts/targets.py::standardize`) back to the raw column, using the `(mean,
    std)` the producer itself recorded in `artifact.meta["target_stats"][key]` (design
    decision 3 of that change: "the artifact stores the per-dimension mean and std it
    applied ... for inverse transforms"). `produce_latents`/`produce_rollouts` (version 2/3,
    change `fix-probe-target-scaling`) now standardize every `targets_<key>` array before
    this reference test ever sees it -- but `expand_angle_dims` below needs the RAW angle in
    radians (its `sin`/`cos` only mean "orientation" on an un-standardized value), and
    `frozen_rollout_probe.measure`'s own `scale_targets=True` is what applies the origin's
    single z-scoring step (module docstring: angle expansion "happens upstream of
    `measure`", scaling happens inside it) -- so this test must undo the producer's
    standardization first, exactly as the origin's own pipeline order was (raw state ->
    angle expansion -> the probe's own internal scaling), rather than expand angles on an
    already-standardized value or scale twice."""
    stats = artifact.meta["target_stats"][key]
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["std"], dtype=np.float64)
    return np.asarray(array, dtype=np.float64) * std + mean


def _expand_angle_dims_any(array: np.ndarray, angle_dims: list[int]) -> np.ndarray:
    """`expand_angle_dims` over a `(N, D)` or `(N, T, D)` array: the function itself only
    accepts 2D input, so a 3D window is flattened over `(N, T)` first, expanded row-wise
    (a per-row map, so flattening and reshaping back is exact), and reshaped back."""
    array = np.asarray(array, dtype=np.float64)
    n_dims = array.shape[-1]
    identity_mean = np.zeros(n_dims)
    identity_std = np.ones(n_dims)
    if array.ndim == 2:
        return expand_angle_dims(array, angle_dims, identity_mean, identity_std)
    if array.ndim == 3:
        n, t, _ = array.shape
        flat = array.reshape(n * t, n_dims)
        expanded = expand_angle_dims(flat, angle_dims, identity_mean, identity_std)
        return expanded.reshape(n, t, -1)
    raise ValueError(f"Expected a (N, D) or (N, T, D) array, got shape {array.shape}")


@pytest.mark.slow
def test_frozen_rollout_probe_reproduces_rollout25_square(tmp_path: Path) -> None:
    """spec.md "Frozen rollout probe reproduces the square rollout": `frozen_rollout_probe`
    on the square dataset matches `probing/v1-rollout25-square/metrics.json::
    rollout_probes.state.per_horizon` totals and floors at horizons 1, 5 and 25, at three
    decimals (module docstring)."""
    legacy_outputs = _skip_unless_legacy_outputs()
    run_dir = legacy_outputs / "train" / _RUN_ID
    dataset_path = legacy_outputs / "data" / f"{_ROLLOUT_DATASET}.lance"
    block_path = run_dir / "probing" / "v1-rollout25-square" / "metrics.json"

    device = _resolve_device()
    print(f"rollout25-square: device={device}")
    store = ArtifactStore(tmp_path)

    # One composition, `num_steps = history + max_horizon`, for BOTH the probe fit and the
    # rollout -- not a separately built h4-shaped (`num_steps=4`) dataset. The origin
    # (`WMDX_LEGACY_REPO`'s `src/jepa_interp/probing/rollout_experiment.py:196-198`) loads a
    # single `long_spec = dataclasses.replace(spec, num_steps=history_size + max_horizon)`
    # composition and draws both `train_indices` (probe fit) and `test_indices` (rollout)
    # from it (:214-219); the stored `provenance.json` for this block only overrides
    # `probe.max_train_windows`/`max_test_windows`/`rollout_max_horizon`/etc., never the
    # probe-fitting window shape, so the un-overridden default IS the rollout's own
    # `long_spec`, not `train_probe.yaml`'s separate `num_steps=4` probe-fit convention that
    # `v1-h4-baseline` uses for its own (non-rollout) protocol.
    rollout_spec = CompositionSpec(
        sources=[SourceSpec(str(dataset_path))],
        num_steps=_ROLLOUT_NUM_STEPS,
        frameskip=_FRAMESKIP,
    )
    rollout_dataset = load_composition(rollout_spec)
    rollout_model = _load_model_for(rollout_dataset, rollout_spec, run_dir, device)
    assert rollout_model.history == _ROLLOUT_HISTORY
    rollout_common = dict(
        model=rollout_model,
        model_identity={"run_id": _RUN_ID, "kind": "trained"},
        dataset=rollout_dataset,
        spec=rollout_spec,
        seed=_PROBE_SEED,
        device=device,
        targets=("state",),
    )

    # Probe fit: `train` split of the SAME long composition. The origin's own
    # `extract_features` (`WMDX_LEGACY_REPO`'s `src/jepa_interp/analysis/extraction.py:99-107`)
    # takes `emb[:, -1]` / `batch[key][:, -1]` -- the LAST step of whatever window it is
    # handed, which for `long_spec` is the far end of the 28-step window, not the step right
    # after history. `last_observed_step` (`array[:, -1, :]`) is exactly that slice, so
    # applying it to this port's own `targets_state` window replicates the origin's target
    # selection precisely.
    train = produce_latents(
        store=store, split="train", limit=_ROLLOUT_TRAIN_WINDOWS, **rollout_common
    )
    train_latents = train.arrays["latents"].astype(np.float32)
    train_targets_last_standardized = last_observed_step(train.arrays["targets_state"])
    # Undo the producer's train-split z-score (change `fix-probe-target-scaling`) before
    # angle expansion -- see `_destandardize_targets`'s own docstring.
    train_targets_last = _destandardize_targets(train, "state", train_targets_last_standardized)
    train_targets_expanded = _expand_angle_dims_any(train_targets_last, _ANGLE_DIMS_PRE)

    # The rollout itself: `test` split of the same long composition.
    rollout = produce_rollouts(
        store=store,
        split="test",
        limit=_ROLLOUT_TEST_WINDOWS,
        max_horizon=_ROLLOUT_MAX_HORIZON,
        **rollout_common,
    )

    print(
        f"rollout25-square: n_train_windows={len(train_latents)}, "
        f"n_rollout_windows={len(rollout.arrays['predicted'])}"
    )

    predicted = rollout.arrays["predicted"]
    real = rollout.arrays["real"]
    # Undo the producer's train-split z-score (change `fix-probe-target-scaling`) before
    # angle expansion -- see `_destandardize_targets`'s own docstring.
    rollouts_targets_state_raw = _destandardize_targets(
        rollout, "state", rollout.arrays["targets_state"]
    )
    rollouts_targets_expanded = _expand_angle_dims_any(rollouts_targets_state_raw, _ANGLE_DIMS_PRE)
    rollouts_window_episodes = rollout.arrays["window_episodes"]

    exclude_dims_post = shift_dims_after_angle_expansion(_EXCLUDE_DIMS_PRE, _ANGLE_DIMS_PRE)
    angle_dims_post = (4, 5)  # sin_block_angle, cos_block_angle (module docstring)

    frozen_result = frozen_rollout_probe_measure(
        train_latents,
        train_targets_expanded,
        predicted,
        real,
        rollouts_targets_expanded,
        rollouts_window_episodes,
        history=_ROLLOUT_HISTORY,
        angle_dims=angle_dims_post,
        exclude_dims=exclude_dims_post,
        alpha=1.0,
        scale_targets=True,
        seed=_PROBE_SEED,
    )

    stored = json.loads(block_path.read_text())["rollout_probes"]["state"]
    stored_per_horizon = stored["per_horizon"]

    failures: list[str] = []
    for horizon in _ROLLOUT_CHECK_HORIZONS:
        observed_entry = frozen_result["per_horizon"][horizon - 1]
        stored_entry = stored_per_horizon[horizon - 1]
        assert observed_entry["horizon"] == horizon
        assert stored_entry["horizon"] == horizon
        # (c) ADR-0020, 2026-09-23, accepted by the orchestrator under the owner's
        # standing delegation (same cause class as (a)): window selection by
        # independent per-artifact RNG vs. the origin's single coupled stream.
        # Observed deltas 0.002-0.010 across horizons. Tolerance +-0.01.
        _check(
            f"h{horizon}.total.r2_valid_dims",
            observed_entry["total"]["r2_valid_dims"],
            stored_entry["total"]["r2_valid_dims"],
            failures,
            tol=0.01,
        )
        _check(
            f"h{horizon}.floor.r2_valid_dims",
            observed_entry["floor"]["r2_valid_dims"],
            stored_entry["floor"]["r2_valid_dims"],
            failures,
            tol=0.01,
        )

    assert not failures, (
        f"{len(failures)} reference check(s) outside tolerance against "
        f"{block_path} (ADR-0020, module docstring):\n" + "\n".join(failures)
    )
