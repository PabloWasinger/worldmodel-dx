"""Tests for `instruments/geometry/gaussianity/{measure,controls}.py`.

`measure(latents, *, n_proj=256, shapiro_alpha=0.05, shapiro_max_samples=5000, seed=0,
params) -> {"epsilon_whitening_gap", "marginal_moments", "shapiro_reject_fraction",
"shapiro_n_effective", "sliced_wasserstein_to_gaussian", "eigen_spectrum_deviation", "ou"?}`
is the thin adapter from a `latents` artifact's arrays to `instruments._common.gaussianity`'s
ladder (design decisions 1, 2): the five static levels run on the last frame of a window, the
OU dynamic level (design decision 2's "over consecutive frames") needs a 3D `(N, T, D)` input
and is *omitted*, never merely absent by accident, when the input has no frame axis to draw
consecutive frames from -- this file pins the omission as `"ou" not in result` plus a
non-empty `"ou_omitted_reason"` string, the contract task 3.2's implementer must satisfy.

`controls.ground_truth(latents, targets_state) -> {"latents": targets_state}` (design
decision 3; design "Contracts": `controls.py`) is the one control `gaussianity` ships: a
dict-returning control replaces exactly the array it names, so the
runner re-runs `measure` on the state targets in its place -- "a latent that looks less
Gaussian than the state it encodes says something about the encoder, not the world" (design
decision 3).

Status (task 3.1, round 3): task 3.2 landed `measure.py` and `controls.py` partially (commit
`b2b2b83`), so both functions are real implementations, not task 1.2's docstring-only
skeleton, and all six tests in this file pass -- they exercise `measure` and `ground_truth`'s
actual behavior, not an import failure. The one test that still fails is the sibling
`test_runner_integration.py::test_gaussianity_runs_through_run_resolved_with_latents_and_
ground_truth_control`, and not on import either: it fails inside the runner's control
dispatch, because `controls.ground_truth(latents, targets_state)`'s parameter name
`targets_state` matches no array the runner's dispatch provides by that name (the artifact
exposes the state target as `targets.state`, with a literal dot, per `core/artifacts/
latents.py`). That is a pre-existing gap between this instrument's `design.md` contract and
`core/runner/run.py`'s name-matching dispatch, tracked for task 3.2 to close (round 2's
`progress.md` entry reproduces it directly); it is not a defect in either test file and not
this task's to fix.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from worldmodel_dx.instruments._common.gaussianity import marginal_moments, shapiro_reject_fraction
from worldmodel_dx.instruments.geometry.gaussianity.controls import ground_truth
from worldmodel_dx.instruments.geometry.gaussianity.measure import measure

#: The keys every one of `measure`'s five static levels must report, present whether the
#: input is a plain `latents` array or the `ground_truth` control's state targets in its
#: place (spec.md "Ground-truth control": "the ladder on the states").
_STATIC_LEVEL_KEYS = (
    "epsilon_whitening_gap",
    "marginal_moments",
    "shapiro_reject_fraction",
    "shapiro_n_effective",
    "sliced_wasserstein_to_gaussian",
    "eigen_spectrum_deviation",
)


def _assert_reports_every_static_level(result: dict) -> None:
    for key in _STATIC_LEVEL_KEYS:
        assert key in result, f"measure() result is missing level {key!r}: {sorted(result)}"
    assert set(result["marginal_moments"]) == {"skewness", "excess_kurtosis"}


# ---------------------------------------------------------------------------
# Known answers: standard Gaussian passes every level, uniform fails Shapiro and sliced
# (spec.md "Gaussianity ladder" / scenario "Known distributions")
# ---------------------------------------------------------------------------


def test_measure_reports_the_ladder_for_standard_gaussian_samples() -> None:
    """2D `(N, D)` input: no frame axis, so the five static levels run directly on the rows
    -- the same known-answer thresholds `tests/instruments/_common/test_gaussianity.py`
    pins for the ladder functions themselves, now read off `measure`'s own result dict."""
    rng = np.random.default_rng(0)
    latents = rng.normal(size=(3000, 6))

    result = measure(latents, seed=0, params={})

    _assert_reports_every_static_level(result)
    assert result["epsilon_whitening_gap"] < 0.3
    assert result["shapiro_reject_fraction"] < 0.34
    assert result["sliced_wasserstein_to_gaussian"] < 0.1
    moments = result["marginal_moments"]
    assert np.all(np.abs(moments["skewness"]) < 0.3)
    assert np.all(np.abs(moments["excess_kurtosis"]) < 0.5)
    assert np.all(np.abs(np.asarray(result["eigen_spectrum_deviation"])) < 0.3)


def test_measure_reports_the_ladder_for_uniform_samples_failing_shapiro_and_sliced() -> None:
    """Zero-mean, unit-variance uniform samples: match a `N(0,1)` up to the second moment but
    are clearly non-Gaussian in shape -- the Shapiro and sliced-Wasserstein levels catch it
    (spec.md scenario "Known distributions": "the uniform fails the Shapiro and sliced
    levels"), mirroring `tests/instruments/_common/test_gaussianity.py::
    test_uniform_distribution_fails_the_ladder` exactly, `n_proj` included: that origin test
    pins `uniform > gaussian` at `n_proj=128` (its own validated margin, u=0.050 > g=0.037),
    not `measure`'s default `n_proj=256` -- at 256 projections this same seeded pair of draws
    lands the other way (u=0.039 < g=0.041), since a single sliced-Wasserstein draw against a
    second random Gaussian sample is not monotone in `n_proj`. Passing `n_proj=128` here
    keeps the comparison the ported, already-validated one rather than a fresh, unverified
    claim about the default."""
    rng = np.random.default_rng(1)
    latents = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=(3000, 6))
    gaussian_reference = measure(rng.normal(size=(3000, 6)), seed=0, params={}, n_proj=128)

    result = measure(latents, seed=0, params={}, n_proj=128)

    _assert_reports_every_static_level(result)
    assert result["shapiro_reject_fraction"] > 0.8
    assert (
        result["sliced_wasserstein_to_gaussian"]
        > gaussian_reference["sliced_wasserstein_to_gaussian"]
    )


# ---------------------------------------------------------------------------
# OU level: present for a 3D (N, T, D) window, omitted with a reason for 2D input
# (design decision 2: "consecutive frames ... omitted with a reason when only one frame is
# stored")
# ---------------------------------------------------------------------------


def test_measure_includes_the_ou_level_for_a_three_dimensional_window_of_latents() -> None:
    """Every frame of the window follows the same AR(1) recursion with a known `rho`, so
    `rho_hat` is recoverable from any consecutive pair -- robust to whichever consecutive
    frames `measure` draws its `z_t, z_{t+1}` from (design decision 2's "consecutive frames",
    left unspecified beyond that by design.md)."""
    rng = np.random.default_rng(2)
    n, t, d = 2000, 6, 3
    rho = 0.6
    latents = np.empty((n, t, d))
    latents[:, 0, :] = rng.normal(size=(n, d))
    for frame in range(1, t):
        noise = rng.normal(size=(n, d))
        latents[:, frame, :] = rho * latents[:, frame - 1, :] + np.sqrt(1 - rho**2) * noise

    result = measure(latents, seed=0, params={})

    _assert_reports_every_static_level(result)
    assert "ou" in result
    assert "ou_omitted_reason" not in result
    ou = result["ou"]
    assert set(ou) >= {"rho_hat", "residual_shapiro_reject_fraction", "residual_sliced_wasserstein"}
    assert abs(ou["rho_hat"] - rho) < 0.1
    assert ou["residual_shapiro_reject_fraction"] < 0.34


def test_measure_omits_the_ou_level_with_a_reason_for_two_dimensional_latents() -> None:
    """A 2D `(N, D)` array has no frame axis to draw consecutive frames from -- `"ou"` is
    absent (never a placeholder `None`) and `"ou_omitted_reason"` names why, in the same
    spirit as a suite's own `{"skipped": <reason>}` entry (`core/runner/run.py`): a run
    result says what happened, it does not silently drop a level."""
    rng = np.random.default_rng(3)
    latents = rng.normal(size=(500, 4))

    result = measure(latents, seed=0, params={})

    _assert_reports_every_static_level(result)
    assert "ou" not in result
    reason = result.get("ou_omitted_reason")
    assert isinstance(reason, str) and reason


def test_measure_preserves_float32_precision_for_marginal_moments() -> None:
    """The adapter must not coerce float32 inputs to float64 before measuring moments."""
    values = np.array([1_000_000.0 + index * 0.125 for index in range(1000)], dtype=np.float32)
    latents = values.reshape(500, 2)

    result = measure(latents, seed=0, params={})
    float32_reference = marginal_moments(latents)
    float64_reference = marginal_moments(latents.astype(np.float64))

    np.testing.assert_array_equal(
        result["marginal_moments"]["skewness"], float32_reference["skewness"]
    )
    assert not np.array_equal(float32_reference["skewness"], float64_reference["skewness"])


def test_measure_promotes_float16_inputs_to_float32_for_marginal_moments() -> None:
    """Float16 is promoted to float32 because the diagnostic helper does not support it."""
    values = np.array([10_000.0 + index * 0.5 for index in range(200)], dtype=np.float16)
    latents = values.reshape(100, 2)

    result = measure(latents, seed=0, params={})
    float32_reference = marginal_moments(latents.astype(np.float32))
    float64_reference = marginal_moments(latents.astype(np.float64))

    np.testing.assert_array_equal(
        result["marginal_moments"]["skewness"], float32_reference["skewness"]
    )
    assert not np.array_equal(float32_reference["skewness"], float64_reference["skewness"])


def test_measure_passes_ou_shapiro_sampling_parameters_and_reports_effective_count() -> None:
    """The OU residual check uses the adapter's cap and seed, and reports its effective N."""
    rng = np.random.default_rng(6)
    n, t, d = 100, 4, 2
    latents = np.empty((n, t, d))
    latents[:, 0, :] = rng.normal(size=(n, d))
    for frame in range(1, t):
        latents[:, frame, :] = 0.5 * latents[:, frame - 1, :] + rng.laplace(size=(n, d))

    result = measure(latents, n_proj=8, shapiro_max_samples=17, seed=7, params={})

    assert result["ou"]["residual_shapiro_n_effective"] == 17
    z_t = latents[:, :-1, :].reshape(-1, d)
    z_tp1 = latents[:, 1:, :].reshape(-1, d)
    rho_hat = result["ou"]["rho_hat"]
    residual = z_tp1 - rho_hat * z_t
    scale = np.sqrt(max(1.0 - rho_hat**2, 1e-6))
    expected = shapiro_reject_fraction(residual / scale, max_samples=17, seed=7)
    assert result["ou"]["residual_shapiro_reject_fraction"] == expected


# ---------------------------------------------------------------------------
# ground_truth control: replaces the latents array with the state targets
# (spec.md "Ground-truth control"; design decision 3)
# ---------------------------------------------------------------------------


def test_ground_truth_control_replaces_latents_with_the_state_targets() -> None:
    """`_apply_control` (`core/runner/run.py`) re-runs `measure` on whatever a dict-returning
    control replaces -- `ground_truth` must therefore return `{"latents": targets_state}`
    verbatim, not a copy or a derived array, so the control's own ladder is exactly
    `measure(targets_state)` (design "Contracts": "the same ladder on the states")."""
    rng = np.random.default_rng(4)
    latents = rng.normal(size=(10, 3))
    targets_state = rng.normal(size=(10, 5))

    replaced = ground_truth(latents, targets_state)

    assert set(replaced) == {"latents"}
    np.testing.assert_array_equal(replaced["latents"], targets_state)


def test_ground_truth_control_ladder_matches_measuring_the_state_targets_directly() -> None:
    """End to end at the `measure`/`controls` boundary, without the runner: running
    `measure` on `ground_truth`'s replaced array is the state ladder `metrics.json`'s
    `controls.ground_truth` entry reports (spec.md "Ground-truth control" scenario "Control
    on the fixture": "`metrics.json` holds the ladder on latents and the ladder on states
    under `controls`")."""
    rng = np.random.default_rng(5)
    latents = rng.normal(size=(3000, 4))
    targets_state = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=(3000, 4))

    replaced = ground_truth(latents, targets_state)
    control_result = measure(replaced["latents"], seed=0, params={})
    direct_result = measure(targets_state, seed=0, params={})

    assert control_result["shapiro_reject_fraction"] == pytest.approx(
        direct_result["shapiro_reject_fraction"]
    )
    assert control_result["epsilon_whitening_gap"] == pytest.approx(
        direct_result["epsilon_whitening_gap"]
    )


_GEOMETRY_REFERENCE_RUN = "tp_pusht_4090_converge_20260616-221527"
_GEOMETRY_REFERENCE_ARRAYS = (
    Path("train") / _GEOMETRY_REFERENCE_RUN / "probing" / "v1-h4-baseline" / "arrays.npz"
)
_GEOMETRY_REFERENCE_METRICS = (
    Path("train") / _GEOMETRY_REFERENCE_RUN / "probing" / "v1-h4-baseline" / "metrics.json"
)
_GEOMETRY_REFERENCE_PROVENANCE = (
    Path("train") / _GEOMETRY_REFERENCE_RUN / "probing" / "v1-h4-baseline" / "provenance.json"
)
_GEOMETRY_REFERENCE_N_WINDOWS = 178_261
_GEOMETRY_REFERENCE_FEATURE_DIM = 192
_GEOMETRY_REFERENCE_STATE_DIM = 7
_GEOMETRY_REFERENCE_PROBE_COMMIT = "a91d4a73e3f49c3fa1a7d668f5214467d5d6bad6"
_GEOMETRY_REFERENCE_CHECKPOINT = (
    "outputs/train/tp_pusht_4090_converge_20260616-221527/"
    "checkpoints/epoch=048-val_pred_mse=0.0226.ckpt"
)
_GEOMETRY_MANIFEST_ENV = "WMDX_REFERENCE_SOURCE_MANIFEST"


def _skip_unless_geometry_reference() -> Path:
    """The real stored feature arrays are opened only under the root's explicit lease."""
    if os.environ.get("WMDX_REFERENCE_LEASE") != "task5-reference-round1":
        pytest.skip("WMDX_REFERENCE_LEASE=task5-reference-round1 is required")
    legacy_outputs = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not legacy_outputs:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")
    return Path(legacy_outputs)


def _geometry_episode_hash(episodes: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(episodes.dtype).encode())
    digest.update(repr(episodes.shape).encode())
    digest.update(np.ascontiguousarray(episodes).tobytes())
    return f"sha256:{digest.hexdigest()}"


def _geometry_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _export_geometry_reference(
    *,
    status: str,
    arrays_path: Path,
    metrics_path: Path,
    provenance_path: Path,
    manifest: dict[str, object] | None,
    arrays: dict[str, np.ndarray] | None,
    metrics: dict[str, object] | None,
    parameters: dict[str, object],
    error: str | None = None,
) -> None:
    evidence_root = os.environ.get("WMDX_TASK5_EVIDENCE")
    if not evidence_root:
        return
    try:
        output = Path(evidence_root)
        output.mkdir(parents=True, exist_ok=True)
        safe_manifest = manifest if isinstance(manifest, dict) else {}
        safe_arrays = arrays if isinstance(arrays, dict) else {}
        episodes = safe_arrays.get("window_episodes")
        metadata = {
            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in safe_arrays.items()
            if isinstance(value, np.ndarray)
        }

        def optional_file_hash(path: Path) -> str | None:
            return _geometry_file_hash(path) if path.is_file() else None

        record = {
            "status": status,
            "source": {
                "arrays": str(arrays_path),
                "arrays_sha256": optional_file_hash(arrays_path),
                "metrics": str(metrics_path),
                "metrics_sha256": optional_file_hash(metrics_path),
                "provenance": str(provenance_path),
                "provenance_sha256": optional_file_hash(provenance_path),
                "manifest_geometry_episode_identity": safe_manifest.get(
                    "geometry_episode_identity"
                ),
            },
            "arrays": metadata,
            "window_episodes_sha256": (
                _geometry_episode_hash(episodes) if isinstance(episodes, np.ndarray) else None
            ),
            "parameters": parameters,
            "metrics": metrics,
            "error": error,
        }
        (output / "geometry-reference.json").write_text(json.dumps(record, indent=2, default=str))
    except Exception:
        # Evidence export must never replace the original source or measurement failure.
        return


def _run_geometry_reference(
    *,
    arrays_path: Path,
    metrics_path: Path,
    provenance_path: Path,
    manifest: dict[str, object],
    expected_provenance: dict[str, object] | None = None,
    expected_feature_dim: int | None = None,
    expected_state_dim: int | None = None,
    expected_windows: int | None = None,
) -> None:
    """Measure a stored geometry fixture and export before every value comparison."""
    provenance: dict[str, object] = {}
    metrics_record: dict[str, object] = {}
    parameters: dict[str, object] = {}
    try:
        provenance = json.loads(provenance_path.read_text())
        if expected_provenance is not None:
            assert provenance == expected_provenance
        metrics_record = json.loads(metrics_path.read_text())
        diagnostics_config = metrics_record["probe_config"]["diagnostics"]
        parameters = {
            "n_proj": int(diagnostics_config["n_proj"]),
            "shapiro_alpha": float(diagnostics_config["shapiro_alpha"]),
            "shapiro_max_samples": int(diagnostics_config["shapiro_max_samples"]),
            "seed": int(metrics_record["probe_config"]["seed"]),
        }
    except Exception as exc:
        _export_geometry_reference(
            status="failed",
            arrays_path=arrays_path,
            metrics_path=metrics_path,
            provenance_path=provenance_path,
            manifest=manifest,
            arrays=None,
            metrics=None,
            parameters=parameters,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    try:
        with np.load(arrays_path) as archive:
            assert {"test_features", "probe_state_y_true", "window_episodes"} <= set(archive.files)
            features = np.asarray(archive["test_features"])
            state_targets = np.asarray(archive["probe_state_y_true"])
            episodes = np.asarray(archive["window_episodes"])
    except Exception as exc:
        _export_geometry_reference(
            status="failed",
            arrays_path=arrays_path,
            metrics_path=metrics_path,
            provenance_path=provenance_path,
            manifest=manifest,
            arrays=None,
            metrics=None,
            parameters=parameters,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    arrays = {
        "test_features": features,
        "probe_state_y_true": state_targets,
        "window_episodes": episodes,
    }
    try:
        identity = manifest["geometry_episode_identity"]
        assert features.dtype == np.float32
        assert state_targets.dtype == np.float32
        assert episodes.dtype == np.int64
        assert list(episodes.shape) == identity["shape"]
        assert _geometry_episode_hash(episodes) == identity["sha256_dtype_shape_bytes"]
        unique, counts = np.unique(episodes, return_counts=True)
        assert len(unique) == identity["unique_episode_count"]
        assert unique.tolist() == identity["episode_ids"]
        if "rows_per_episode" in identity:
            assert counts.tolist() == identity["rows_per_episode"]
        assert features.shape[0] == episodes.shape[0]
        assert state_targets.shape[0] == episodes.shape[0]
        if expected_feature_dim is not None:
            assert features.shape == (expected_windows, expected_feature_dim)
        if expected_state_dim is not None:
            assert state_targets.shape == (expected_windows, expected_state_dim)
    except Exception as exc:
        _export_geometry_reference(
            status="failed",
            arrays_path=arrays_path,
            metrics_path=metrics_path,
            provenance_path=provenance_path,
            manifest=manifest,
            arrays=arrays,
            metrics=None,
            parameters=parameters,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    try:
        embedding = measure(
            features,
            n_proj=int(diagnostics_config["n_proj"]),
            shapiro_alpha=float(diagnostics_config["shapiro_alpha"]),
            shapiro_max_samples=int(diagnostics_config["shapiro_max_samples"]),
            seed=int(metrics_record["probe_config"]["seed"]),
            params={},
        )
        state = measure(
            state_targets,
            n_proj=int(diagnostics_config["n_proj"]),
            shapiro_alpha=float(diagnostics_config["shapiro_alpha"]),
            shapiro_max_samples=int(diagnostics_config["shapiro_max_samples"]),
            seed=int(metrics_record["probe_config"]["seed"]),
            params={},
        )
    except Exception as exc:
        _export_geometry_reference(
            status="error",
            arrays_path=arrays_path,
            metrics_path=metrics_path,
            provenance_path=provenance_path,
            manifest=manifest,
            arrays=arrays,
            metrics=None,
            parameters=parameters,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    measured = {"embedding": embedding, "ground_truth": {"state": state}}
    _export_geometry_reference(
        status="measured",
        arrays_path=arrays_path,
        metrics_path=metrics_path,
        provenance_path=provenance_path,
        manifest=manifest,
        arrays=arrays,
        metrics=measured,
        parameters=parameters,
    )
    try:
        stored_pairs = (
            (embedding, metrics_record["diagnostics"]["embedding"]),
            (state, metrics_record["diagnostics"]["ground_truth"]["state"]),
        )
        for measured_result, expected in stored_pairs:
            for key in (
                "epsilon_whitening_gap",
                "shapiro_reject_fraction",
                "sliced_wasserstein_to_gaussian",
            ):
                np.testing.assert_array_equal(
                    np.round(measured_result[key], 3), np.round(expected[key], 3), err_msg=key
                )
            assert measured_result["shapiro_n_effective"] == expected["shapiro_n_effective"]
            for moment in ("skewness", "excess_kurtosis"):
                np.testing.assert_array_equal(
                    np.round(measured_result["marginal_moments"][moment], 3),
                    np.round(expected["marginal_moments"][moment], 3),
                    err_msg=f"marginal_moments.{moment}",
                )
            np.testing.assert_array_equal(
                np.round(measured_result["eigen_spectrum_deviation"], 3),
                np.round(expected["eigen_spectrum_deviation"], 3),
                err_msg="eigen_spectrum_deviation",
            )
            assert "ou" not in measured_result
            assert measured_result["ou_omitted_reason"]
    except Exception as exc:
        _export_geometry_reference(
            status="failed",
            arrays_path=arrays_path,
            metrics_path=metrics_path,
            provenance_path=provenance_path,
            manifest=manifest,
            arrays=arrays,
            metrics=measured,
            parameters=parameters,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    _export_geometry_reference(
        status="passed",
        arrays_path=arrays_path,
        metrics_path=metrics_path,
        provenance_path=provenance_path,
        manifest=manifest,
        arrays=arrays,
        metrics=measured,
        parameters=parameters,
    )


@pytest.mark.slow
def test_native_measure_matches_stored_geometry_reference_at_three_decimals() -> None:
    """Run the native adapter on stored features and state targets from the probing run.

    This is the archived ``v1-h4-baseline`` fixture for the source run itself. Its provenance
    and metrics record the exact ``test_features``/state-target pair and diagnostic parameters
    used here. The five static levels, including vector moments and eigen entries, are compared
    by exact equality after rounding each printed value to three decimals; effective Shapiro N
    is an exact integer comparison.
    """
    legacy_outputs = _skip_unless_geometry_reference()
    arrays_path = legacy_outputs / _GEOMETRY_REFERENCE_ARRAYS
    metrics_path = legacy_outputs / _GEOMETRY_REFERENCE_METRICS
    provenance_path = legacy_outputs / _GEOMETRY_REFERENCE_PROVENANCE
    manifest: dict[str, object] = {}
    try:
        manifest_path_name = os.environ.get(_GEOMETRY_MANIFEST_ENV)
        if not manifest_path_name:
            raise AssertionError(f"{_GEOMETRY_MANIFEST_ENV} is required under the reference lease")
        manifest = json.loads(Path(manifest_path_name).read_text())
        assert Path(manifest["legacy_outputs_root"]).resolve() == legacy_outputs.resolve()
        source_files = manifest.get("files", [])
        for entry in source_files:
            source_path = legacy_outputs / entry["relative_path"]
            assert source_path.is_file(), source_path
            assert source_path.stat().st_size == entry["bytes"]
            assert _geometry_file_hash(source_path) == entry["sha256"]
        assert manifest["source_run_id"] == _GEOMETRY_REFERENCE_RUN
        if not arrays_path.is_file() or not metrics_path.is_file() or not provenance_path.is_file():
            pytest.skip("stored probing geometry reference is unavailable")

        provenance = json.loads(provenance_path.read_text())
        assert provenance["checkpoint"] == _GEOMETRY_REFERENCE_CHECKPOINT
        assert provenance["commit_hash"] == _GEOMETRY_REFERENCE_PROBE_COMMIT
        assert provenance["dataset_id"] == "pusht_weak_10k_64_swm__PushT-v1"
        assert provenance["dataset_content_hash"] == (
            "sha256:7dc60b4a8bc776595316c2b478ecc9a02b720bd74cf08af65aa5a7c2d43dcb00"
        )
        assert provenance["composition"][0]["dataset_uid"] == ("1360675bd1d24af28e71e24b0fccbbe9")
        assert provenance["composition"][0]["split_sizes"]["test"] == 985
        assert provenance["seed"] == 0

        metrics_record = json.loads(metrics_path.read_text())
        assert metrics_record["run_id"] == _GEOMETRY_REFERENCE_RUN
        assert metrics_record["checkpoint"] == _GEOMETRY_REFERENCE_CHECKPOINT
        assert metrics_record["dataset_id"] == "pusht_weak_10k_64_swm__PushT-v1"
        assert metrics_record["split"]["n_test_episodes"] == 985
        assert metrics_record["split"]["n_test_windows"] == _GEOMETRY_REFERENCE_N_WINDOWS
        assert metrics_record["probe_config"]["seed"] == 0
        assert metrics_record["probe_config"]["protocol"] == "v1"
        assert metrics_record["probe_config"]["diagnostics"] == {
            "n_proj": 256,
            "shapiro_alpha": 0.05,
            "shapiro_max_samples": 5000,
        }
        assert metrics_record["split"]["n_test_windows"] == _GEOMETRY_REFERENCE_N_WINDOWS
    except Exception as exc:
        _export_geometry_reference(
            status="failed",
            arrays_path=arrays_path,
            metrics_path=metrics_path,
            provenance_path=provenance_path,
            manifest=manifest,
            arrays=None,
            metrics=None,
            parameters={},
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    _run_geometry_reference(
        arrays_path=arrays_path,
        metrics_path=metrics_path,
        provenance_path=provenance_path,
        manifest=manifest,
        expected_feature_dim=_GEOMETRY_REFERENCE_FEATURE_DIM,
        expected_state_dim=_GEOMETRY_REFERENCE_STATE_DIM,
        expected_windows=_GEOMETRY_REFERENCE_N_WINDOWS,
    )


def test_round2_geometry_fixture_binds_population_and_exports_before_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features = np.arange(24, dtype=np.float32).reshape(6, 4)
    state_targets = np.arange(18, dtype=np.float32).reshape(6, 3)
    episodes = np.array([4, 4, 7, 7, 9, 9], dtype=np.int64)
    arrays_path = tmp_path / "arrays.npz"
    np.savez(
        arrays_path,
        test_features=features,
        probe_state_y_true=state_targets,
        window_episodes=episodes,
    )
    embedding = measure(
        features,
        n_proj=8,
        shapiro_alpha=0.05,
        shapiro_max_samples=5,
        seed=0,
        params={},
    )
    state = measure(
        state_targets, n_proj=8, shapiro_alpha=0.05, shapiro_max_samples=5, seed=0, params={}
    )
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "fixture",
                "checkpoint": "fixture.ckpt",
                "dataset_id": "fixture",
                "split": {"n_test_episodes": 3, "n_test_windows": 6},
                "probe_config": {
                    "seed": 0,
                    "protocol": "v1",
                    "diagnostics": {
                        "n_proj": 8,
                        "shapiro_alpha": 0.05,
                        "shapiro_max_samples": 5,
                    },
                },
                "diagnostics": {"embedding": embedding, "ground_truth": {"state": state}},
            }
        )
    )
    provenance_path = tmp_path / "provenance.json"
    provenance_path.write_text(json.dumps({"fixture": True}))
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "legacy_outputs_root": str(tmp_path),
                "files": [],
                "geometry_episode_identity": {
                    "array": "window_episodes",
                    "shape": [6],
                    "dtype": "int64",
                    "sha256_dtype_shape_bytes": _geometry_episode_hash(episodes),
                    "unique_episode_count": 3,
                    "episode_ids": [4, 7, 9],
                },
            }
        )
    )
    evidence = tmp_path / "evidence"
    monkeypatch.setenv("WMDX_TASK5_EVIDENCE", str(evidence))
    _run_geometry_reference(
        arrays_path=arrays_path,
        metrics_path=metrics_path,
        provenance_path=provenance_path,
        manifest=json.loads(manifest_path.read_text()),
        expected_provenance={"fixture": True},
    )
    exported = json.loads((evidence / "geometry-reference.json").read_text())
    assert exported["status"] == "passed"
    assert exported["arrays"]["window_episodes"]["dtype"] == "int64"
    assert exported["metrics"]["embedding"]["shapiro_n_effective"] == 5


def test_round3_geometry_provenance_failure_exports_evidence_before_reraising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source-identity failure must leave auditable evidence before it escapes."""
    features = np.arange(24, dtype=np.float32).reshape(6, 4)
    state_targets = np.arange(18, dtype=np.float32).reshape(6, 3)
    episodes = np.array([4, 4, 7, 7, 9, 9], dtype=np.int64)
    arrays_path = tmp_path / "arrays.npz"
    np.savez(
        arrays_path,
        test_features=features,
        probe_state_y_true=state_targets,
        window_episodes=episodes,
    )
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps({"fixture": "metrics"}))
    provenance_path = tmp_path / "provenance.json"
    provenance_path.write_text(json.dumps({"fixture": True}))
    manifest = {
        "legacy_outputs_root": str(tmp_path),
        "files": [],
        "geometry_episode_identity": {
            "array": "window_episodes",
            "shape": [6],
            "dtype": "int64",
            "sha256_dtype_shape_bytes": _geometry_episode_hash(episodes),
            "unique_episode_count": 3,
            "episode_ids": [4, 7, 9],
        },
    }
    evidence = tmp_path / "evidence"
    monkeypatch.setenv("WMDX_TASK5_EVIDENCE", str(evidence))

    with pytest.raises(AssertionError):
        _run_geometry_reference(
            arrays_path=arrays_path,
            metrics_path=metrics_path,
            provenance_path=provenance_path,
            manifest=manifest,
            expected_provenance={"fixture": False},
        )

    exported_path = evidence / "geometry-reference.json"
    assert exported_path.is_file()
    exported = json.loads(exported_path.read_text())
    assert exported["status"] == "failed"
    assert exported["error"]
    assert exported["source"]["arrays"] == str(arrays_path)
    assert exported["source"]["metrics"] == str(metrics_path)
    assert exported["source"]["provenance"] == str(provenance_path)
    assert exported["source"]["arrays_sha256"].startswith("sha256:")


def test_round3_geometry_entrypoint_manifest_failure_exports_without_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lease-gated entrypoint must retain a manifest failure without real payloads."""
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "legacy_outputs_root": str(tmp_path / "wrong-root"),
                "source_run_id": _GEOMETRY_REFERENCE_RUN,
                "files": [],
                "geometry_episode_identity": {},
            }
        )
    )
    evidence = tmp_path / "evidence"
    monkeypatch.setenv("WMDX_REFERENCE_LEASE", "task5-reference-round1")
    monkeypatch.setenv("WMDX_LEGACY_OUTPUTS", str(tmp_path))
    monkeypatch.setenv("WMDX_REFERENCE_SOURCE_MANIFEST", str(manifest_path))
    monkeypatch.setenv("WMDX_TASK5_EVIDENCE", str(evidence))

    with pytest.raises(AssertionError):
        test_native_measure_matches_stored_geometry_reference_at_three_decimals()

    exported_path = evidence / "geometry-reference.json"
    assert exported_path.is_file()
    exported = json.loads(exported_path.read_text())
    assert exported["status"] == "failed"
    assert exported["error"]
    assert exported["source"]["arrays"]
    assert exported["source"]["metrics"]
    assert exported["source"]["provenance"]
