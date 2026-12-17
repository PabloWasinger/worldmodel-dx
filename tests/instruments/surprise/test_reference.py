"""Slow source and bounded global-v2 references for the surprise instrument.

The historical source run is checked explicitly under ``legacy-batch-v1``. The
archived controls are descriptive values from that batch-local protocol; they are
not the global-v2 estimand. The global smoke is opt-in through an explicit root
lease so fast and ordinary slow test runs never open the real dataset or model.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.artifacts.surprise import produce_surprise
from worldmodel_dx.core.data.composition import CompositionSpec, SourceSpec, load_composition
from worldmodel_dx.core.data.windows import action_stats
from worldmodel_dx.core.model.families.lewm.loading import load_lewm_run, resolve_checkpoint
from worldmodel_dx.instruments.surprise.voe.measure import measure

_RUN_ID = "tp_pusht_4090_converge_20260616-221527"
_DATASET_ID = "pusht_weak_10k_64_swm__PushT-v1"
_DATASET_RELPATH = Path("data") / f"{_DATASET_ID}.lance"
_RUN_RELPATH = Path("train") / _RUN_ID
_CHECKPOINT_RELPATH = _RUN_RELPATH / "checkpoints" / "epoch=048-val_pred_mse=0.0226.ckpt"
_TRAINING_PROVENANCE_RELPATH = _RUN_RELPATH / "provenance.json"
_RUN_RECORD_RELPATH = _RUN_RELPATH / "run_record.json"
_CONFIG_RELPATH = _RUN_RELPATH / "config.yaml"

_SEED = 0
_HISTORY = 3
_FRAMESKIP = 5
_WINDOW_LENGTH = 4
_N_WINDOWS = 178_261
_N_TEST_EPISODES = 985
_BATCH_SIZE = 64
_VIOLATIONS = ("target_teleport", "time_reversal", "freeze", "cross_episode")
_BOOTSTRAP_N_RESAMPLES = 1000
_BOOTSTRAP_CONFIDENCE = 0.95
_REFERENCE_LEASE = "task5-reference-round1"
_SOURCE_MANIFEST_ENV = "WMDX_REFERENCE_SOURCE_MANIFEST"

# Fixed by design.md decision 8. Ordinary AUROCs use the precision of the archived
# report; both legacy controls are asserted at four decimals.
_EXPECTED_AUROC: dict[str, tuple[float, int]] = {
    "target_teleport": (0.966, 3),
    "time_reversal": (0.951, 3),
    "freeze": (0.920, 3),
    "cross_episode": (0.9998, 4),
}
_EXPECTED_CONTROLS: dict[str, tuple[float, float]] = {
    "target_teleport": (0.7238153348808608, 0.6779782086608546),
    "time_reversal": (0.6355713772485502, 0.5727908977986175),
    "freeze": (0.4861828848709843, 0.40121710938497906),
    "cross_episode": (0.9983048208105835, 0.9935581281653245),
}

# This identity is passed into the producer. Keep it explicit so a source run cannot be
# accidentally replaced by a different checkpoint or a differently scaled action stream.
_MODEL_IDENTITY: dict[str, Any] = {
    "run_id": _RUN_ID,
    "checkpoint": str(_CHECKPOINT_RELPATH),
    "checkpoint_selection": "best non-last checkpoint from run directory",
    "training_commit": "c709e78955a8f0a8d2f2ba1a3e70ad98f0b0785c",
    "input_norm": True,
    "action_scaler": "train-episode action_stats repeated frameskip times",
}


def _reference_source_identity() -> dict[str, Any]:
    """The predeclared source/protocol identity shared by the slow tests and run plan."""
    return {
        "source_run": {
            "run_id": _RUN_ID,
            "dataset_id": _DATASET_ID,
            "dataset_relpath": str(_DATASET_RELPATH),
            "run_relpath": str(_RUN_RELPATH),
            "checkpoint_relpath": str(_CHECKPOINT_RELPATH),
            "training_provenance_relpath": str(_TRAINING_PROVENANCE_RELPATH),
            "run_record_relpath": str(_RUN_RECORD_RELPATH),
            "config_relpath": str(_CONFIG_RELPATH),
            "training_commit": _MODEL_IDENTITY["training_commit"],
            "dataset_uid": "1360675bd1d24af28e71e24b0fccbbe9",
            "dataset_content_hash": (
                "sha256:7dc60b4a8bc776595316c2b478ecc9a02b720bd74cf08af65aa5a7c2d43dcb00"
            ),
            "n_selected_episodes": 10_000,
            "n_test_episodes": _N_TEST_EPISODES,
            "n_test_windows": _N_WINDOWS,
        },
        "protocol": {
            "name": "legacy-batch-v1",
            "historical": True,
            "seed": _SEED,
            "history": _HISTORY,
            "frameskip": _FRAMESKIP,
            "window_length": _WINDOW_LENGTH,
            "batch_size": _BATCH_SIZE,
            "max_windows": None,
            "violations": list(_VIOLATIONS),
            "precision": "float32 producer arrays; source checkpoint native inference",
            "input_norm": True,
            "action_scaler": "train-episode action_stats repeated frameskip times",
            "partner_sampling": "batch-local archived fallback with generator order preserved",
        },
        "model_identity": copy.deepcopy(_MODEL_IDENTITY),
        "why": "Task 5.1 historical descriptive reference and control validity remediation",
    }


def _resolve_device(*, default: str) -> torch.device:
    """Resolve an explicit device, with CPU as the bounded-smoke default."""
    requested = os.environ.get("WMDX_REFERENCE_DEVICE", default).lower()
    if requested not in {"cpu", "mps"}:
        pytest.fail("WMDX_REFERENCE_DEVICE must be cpu or mps")
    if requested == "mps" and not torch.backends.mps.is_available():
        pytest.fail("WMDX_REFERENCE_DEVICE=mps was requested but MPS is unavailable")
    return torch.device(requested)


def _skip_unless_reference_lease() -> Path:
    """Require both source outputs and the root's explicit compute lease."""
    lease = os.environ.get("WMDX_REFERENCE_LEASE")
    if lease != _REFERENCE_LEASE:
        pytest.skip(f"WMDX_REFERENCE_LEASE={_REFERENCE_LEASE} is required")
    legacy_outputs = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not legacy_outputs:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")
    return Path(legacy_outputs)


def _parse_and_assert_source_config(path: Path) -> dict[str, Any]:
    """Parse the source YAML and bind the exact nested fields used by inference."""
    payload = yaml.safe_load(path.read_text())
    assert isinstance(payload, dict)
    assert payload["history_size"] == _HISTORY
    assert payload["seed"] == _SEED
    assert payload["input_norm"] is True
    data = payload["data"]
    assert isinstance(data, dict)
    assert data["num_steps"] == _WINDOW_LENGTH
    assert data["frameskip"] == _FRAMESKIP
    assert data["action_transform"] == "identity"
    model = payload["model"]
    assert isinstance(model, dict)
    assert model["encoder"]["image_size"] == 64
    predictor = model["predictor"]
    assert predictor["num_frames"] == _HISTORY
    assert predictor["input_dim"] == 192
    assert predictor["output_dim"] == 192
    assert model["action_encoder"]["input_dim"] == 10
    return payload


def _load_source_manifest(path: Path) -> dict[str, Any]:
    """Load a root-predeclared source manifest without deriving a substitute identity."""
    payload = json.loads(path.read_text())
    assert isinstance(payload, dict)
    assert isinstance(payload.get("files"), list)
    assert isinstance(payload.get("geometry_episode_identity"), dict)
    return payload


def _verify_source_manifest(legacy_outputs: Path) -> dict[str, Any]:
    """Verify every predeclared source byte before loading data, arrays, or a model."""
    manifest_name = os.environ.get(_SOURCE_MANIFEST_ENV)
    if not manifest_name:
        pytest.fail(f"{_SOURCE_MANIFEST_ENV} is required under the reference lease")
    manifest_path = Path(manifest_name)
    if not manifest_path.is_file():
        pytest.fail(f"source manifest is unavailable: {manifest_path}")
    manifest = _load_source_manifest(manifest_path)
    declared_root = Path(manifest["legacy_outputs_root"]).resolve()
    assert declared_root == legacy_outputs.resolve()
    assert manifest["source_run_id"] == _RUN_ID
    for entry in manifest["files"]:
        relative_path = Path(entry["relative_path"])
        source_path = legacy_outputs / relative_path
        assert source_path.is_file(), source_path
        assert source_path.stat().st_size == entry["bytes"], str(source_path)
        assert _sha256_file(source_path) == entry["sha256"], str(source_path)
    scaler_policy = manifest.get("scaler_policy", {})
    derivation_hash = scaler_policy.get("derivation_code_sha256")
    if derivation_hash is not None:
        derivation_path = (
            Path(__file__).resolve().parents[3] / "src/worldmodel_dx/core/data/windows.py"
        )
        assert _sha256_file(derivation_path) == derivation_hash
    return manifest


def _assert_run_provenance(legacy_outputs: Path) -> dict[str, Any]:
    """Cross-check source metadata before model/data work is accepted as this reference."""
    manifest = _verify_source_manifest(legacy_outputs)
    run_dir = legacy_outputs / _RUN_RELPATH
    provenance = json.loads((run_dir / "provenance.json").read_text())
    record = json.loads((run_dir / "run_record.json").read_text())
    _parse_and_assert_source_config(run_dir / "config.yaml")
    source = _reference_source_identity()["source_run"]

    assert provenance["commit_hash"] == _MODEL_IDENTITY["training_commit"]
    assert provenance["seed"] == _SEED
    assert provenance["dataset_id"] == _DATASET_ID
    assert provenance["dataset_content_hash"] == source["dataset_content_hash"]
    assert provenance["composition"][0]["dataset_uid"] == source["dataset_uid"]
    assert provenance["composition"][0]["split_sizes"]["test"] == _N_TEST_EPISODES
    assert record["run_id"] == _RUN_ID
    assert record["seed"] == _SEED
    assert record["dataset_id"] == _DATASET_ID
    assert (legacy_outputs / _CHECKPOINT_RELPATH).is_file()
    assert resolve_checkpoint(run_dir).resolve() == (legacy_outputs / _CHECKPOINT_RELPATH).resolve()
    return manifest


def _assert_reference_values(result: dict[str, Any]) -> None:
    """Assert archived ordinary and control values at the declared precision."""
    assert set(result) == set(_VIOLATIONS)
    for name in _VIOLATIONS:
        entry = result[name]
        expected_auroc, decimals = _EXPECTED_AUROC[name]
        expected_distance, expected_action = _EXPECTED_CONTROLS[name]
        measured_auroc = round(float(entry["auroc"]), decimals)
        measured_distance = round(float(entry["auroc_distance_matched"]), 4)
        measured_action = round(float(entry["auroc_valid_action"]), 4)
        assert entry["protocol"] == "legacy-batch-v1", name
        assert measured_auroc == expected_auroc, f"{name} ordinary AUROC changed"
        assert measured_distance == round(expected_distance, 4), (
            f"{name} legacy distance control changed: {measured_distance}"
        )
        assert measured_action == round(expected_action, 4), (
            f"{name} valid-action control changed: {measured_action}"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _sha256_tensor(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(repr(array.shape).encode())
    digest.update(array.tobytes())
    return f"sha256:{digest.hexdigest()}"


def _freeze_action_scaler(
    action_mean: torch.Tensor, action_std: torch.Tensor, spec: CompositionSpec
) -> tuple[tuple[torch.Tensor, torch.Tensor], dict[str, Any]]:
    """Freeze the derived train scaler before the first model encode/predict call."""
    frozen = (
        action_mean.repeat(1, spec.frameskip).detach().clone().contiguous(),
        action_std.repeat(1, spec.frameskip).detach().clone().contiguous(),
    )
    record = {
        "source": "exact train-episode action_stats from the manifest-bound composition",
        "frameskip": spec.frameskip,
        "shape": list(frozen[0].shape),
        "mean_sha256": _sha256_tensor(frozen[0]),
        "std_sha256": _sha256_tensor(frozen[1]),
        "historical_sha256": None,
    }
    return frozen, record


def _scaler_record(scaler: tuple[torch.Tensor, torch.Tensor], *, frameskip: int) -> dict[str, Any]:
    mean, std = scaler
    return {
        "source": "exact train-episode action_stats from the manifest-bound composition",
        "frameskip": frameskip,
        "shape": list(mean.shape),
        "mean_sha256": _sha256_tensor(mean),
        "std_sha256": _sha256_tensor(std),
        "historical_sha256": None,
    }


def _bind_model_identity(scaler_identity: dict[str, Any]) -> dict[str, Any]:
    identity = copy.deepcopy(_MODEL_IDENTITY)
    identity["action_scaler"] = copy.deepcopy(scaler_identity)
    return identity


def _assert_artifact_array(
    arrays: dict[str, np.ndarray], name: str, *, n: int, dtype: np.dtype[Any]
) -> np.ndarray:
    assert name in arrays, name
    value = np.asarray(arrays[name])
    assert value.shape == (n,), name
    assert value.dtype == dtype, f"{name}: {value.dtype} != {dtype}"
    if value.dtype.kind == "f":
        assert np.all(np.isfinite(value)), name
    return value


def _assert_artifact_schema(
    artifact: Artifact,
    *,
    protocol: str,
    violations: tuple[str, ...],
    n: int,
    model_identity: dict[str, Any] | None = None,
) -> None:
    """Validate the complete producer array, partner mapping, and input metadata schema."""
    meta = artifact.meta
    assert meta["protocol"] == protocol
    assert meta["historical"] is (protocol == "legacy-batch-v1")
    inputs = meta["inputs"]
    assert inputs["protocol"] == protocol
    assert inputs["split"] == "test"
    assert inputs["seed"] == _SEED
    assert inputs["violations"] == list(violations)
    assert inputs["dataset"]["num_steps"] == _WINDOW_LENGTH
    assert inputs["dataset"]["frameskip"] == _FRAMESKIP
    if model_identity is not None:
        assert inputs["model"] == model_identity
    expected_controls = {"valid_action"}
    if "cross_episode" in violations:
        expected_controls.add("cross_episode")
    assert set(meta["partner_controls"]) == expected_controls

    arrays = artifact.arrays
    real_indices = _assert_artifact_array(arrays, "window_indices", n=n, dtype=np.dtype(np.int64))
    real_episodes = _assert_artifact_array(arrays, "window_episodes", n=n, dtype=np.dtype(np.int64))
    _assert_artifact_array(arrays, "surprise_real", n=n, dtype=np.dtype(np.float32))
    for field in (
        "transition_distance_pixels_real",
        "transition_distance_latent_real",
        "history_distance_pixels_real",
        "history_distance_latent_real",
    ):
        _assert_artifact_array(arrays, field, n=n, dtype=np.dtype(np.float32))

    assert len(np.unique(real_indices)) == n, "recipient window_indices must be unique"
    index_to_episode = dict(zip(real_indices.tolist(), real_episodes.tolist(), strict=True))
    for control in expected_controls:
        partner_indices = _assert_artifact_array(
            arrays,
            f"partner_window_indices_{control}",
            n=n,
            dtype=np.dtype(np.int64),
        )
        partner_episodes = _assert_artifact_array(
            arrays,
            f"partner_window_episodes_{control}",
            n=n,
            dtype=np.dtype(np.int64),
        )
        partner_alias = _assert_artifact_array(
            arrays, f"partner_episodes_{control}", n=n, dtype=np.dtype(np.int64)
        )
        np.testing.assert_array_equal(partner_alias, partner_episodes)
        expected_episodes = np.asarray(
            [index_to_episode[int(index)] for index in partner_indices], dtype=np.int64
        )
        np.testing.assert_array_equal(partner_episodes, expected_episodes)
        if control == "valid_action":
            assert np.all(partner_indices != real_indices)
        if control == "cross_episode":
            assert np.all(partner_episodes != real_episodes)

    for name in violations:
        for field in (
            "surprise",
            "target_distance_pixels",
            "target_distance_latent",
            "valid_action",
            "transition_distance_pixels",
            "transition_distance_latent",
            "history_distance_pixels",
            "history_distance_latent",
        ):
            _assert_artifact_array(arrays, f"{field}_{name}", n=n, dtype=np.dtype(np.float32))


def _assert_probability_scalar(value: Any, *, name: str) -> None:
    assert not isinstance(value, (bool, np.bool_)), f"{name} must be a numeric scalar"
    assert isinstance(value, (int, float, np.integer, np.floating)), (
        f"{name} must be a numeric scalar"
    )
    numeric = float(value)
    assert np.isfinite(numeric), f"{name} must be finite"
    assert 0.0 <= numeric <= 1.0, f"{name} must be between 0 and 1"


def _assert_distance_diagnostics(diagnostics: dict[str, Any], *, protocol: str) -> None:
    assert diagnostics["protocol"] == protocol
    assert diagnostics["status"] in {"available", "unavailable"}
    if protocol == "legacy-batch-v1":
        assert set(diagnostics) >= {
            "protocol",
            "status",
            "reason",
            "scalar",
            "legacy_distance_diagnostic",
            "n_bins",
            "min_per_bin",
            "estimator",
        }
        if diagnostics["status"] == "available":
            assert diagnostics["reason"] is None
            _assert_probability_scalar(diagnostics["scalar"], name="legacy distance scalar")
            assert diagnostics["legacy_distance_diagnostic"] == diagnostics["scalar"]
        else:
            assert diagnostics["scalar"] is None
            assert diagnostics["legacy_distance_diagnostic"] is None
            assert isinstance(diagnostics["reason"], str) and diagnostics["reason"]
        return

    assert set(diagnostics) >= {
        "protocol",
        "status",
        "reason",
        "scalar",
        "auroc_distance_matched",
        "n_bins",
        "min_per_bin",
        "edges",
        "counts",
        "support",
        "excluded",
        "coverage",
        "mean_distance",
        "mean_distances",
        "retained_bins",
    }
    if diagnostics["status"] == "available":
        assert diagnostics["reason"] is None
        _assert_probability_scalar(diagnostics["scalar"], name="distance scalar")
        _assert_probability_scalar(diagnostics["auroc_distance_matched"], name="distance AUROC")
        assert diagnostics["auroc_distance_matched"] == diagnostics["scalar"]
        assert diagnostics["retained_bins"]
    else:
        assert diagnostics["scalar"] is None
        assert diagnostics["auroc_distance_matched"] is None
        assert isinstance(diagnostics["reason"], str) and diagnostics["reason"]
    assert diagnostics["mean_distance"] == diagnostics["mean_distances"]
    edges = diagnostics["edges"]
    assert isinstance(edges, list) and len(edges) >= 1
    edge_values = np.asarray(edges, dtype=np.float64)
    assert np.all(np.isfinite(edge_values))
    assert np.all(edge_values[1:] >= edge_values[:-1])
    expected_bins = 1 if len(edges) == 1 else len(edges) - 1
    assert len(diagnostics["support"]) == expected_bins
    counts = diagnostics["counts"]
    assert set(counts) >= {
        "real",
        "violated",
        "before_support",
        "after_distance_support",
        "after_support",
    }
    assert len(counts["real"]) == expected_bins
    assert len(counts["violated"]) == expected_bins
    for stage in ("before_support", "after_distance_support", "after_support"):
        assert set(counts[stage]) == {"real", "violated"}
    assert set(diagnostics["excluded"]) == {"real", "violated", "violated_outside_real_support"}
    assert set(diagnostics["coverage"]) >= {
        "real",
        "violated",
        "retained_real",
        "retained_violated",
    }
    for index, item in enumerate(diagnostics["support"]):
        assert set(item) >= {"bin", "lower", "upper", "n_real", "n_violated", "retained"}
        assert item["bin"] == index
        expected_lower = edges[0] if len(edges) == 1 else edges[index]
        expected_upper = edges[0] if len(edges) == 1 else edges[index + 1]
        assert item["lower"] == expected_lower
        assert item["upper"] == expected_upper
        assert item["n_real"] == counts["real"][index]
        assert item["n_violated"] == counts["violated"][index]
    for item in diagnostics["retained_bins"]:
        assert set(item) >= {
            "bin",
            "lower",
            "upper",
            "n_real",
            "n_violated",
            "auroc",
            "weight",
            "mean_distance_real",
            "mean_distance_violated",
        }
        assert 0 <= item["bin"] < expected_bins
        support_item = diagnostics["support"][item["bin"]]
        assert support_item["retained"] is True
        assert item["n_real"] == support_item["n_real"]
        assert item["n_violated"] == support_item["n_violated"]


def _assert_measurement_schema(
    metrics: dict[str, Any], *, protocol: str, violations: tuple[str, ...], n: int
) -> None:
    assert set(metrics) == set(violations)
    for name in violations:
        entry = metrics[name]
        assert entry["protocol"] == protocol
        assert entry["n"] == n
        _assert_probability_scalar(entry["auroc"], name=f"{name} AUROC")
        uncertainty = entry["uncertainty"]
        assert uncertainty["status"] in {"available", "unavailable"}
        if uncertainty["status"] == "unavailable":
            assert entry["auroc_ci"] is None
            assert uncertainty["reason"]
        else:
            assert len(entry["auroc_ci"]) == 2
            assert 0.0 <= entry["auroc_ci"][0] <= entry["auroc_ci"][1] <= 1.0
        assert "auroc_distance_matched" in entry
        assert "auroc_valid_action" in entry
        _assert_probability_scalar(entry["auroc_valid_action"], name=f"{name} valid-action")
        distance_diagnostics = entry["distance_matched"]
        _assert_distance_diagnostics(distance_diagnostics, protocol=protocol)
        if distance_diagnostics["status"] == "available":
            _assert_probability_scalar(
                entry["auroc_distance_matched"], name=f"{name} distance-matched"
            )
            assert entry["auroc_distance_matched"] == distance_diagnostics["scalar"]
        else:
            assert entry["auroc_distance_matched"] is None
        assert entry["distance_matched_diagnostics"] == distance_diagnostics


def _assert_provenance_matches_artifact(
    artifact: Artifact,
    provenance: dict[str, Any],
    *,
    protocol: str,
    violations: list[str],
    limit: int | None,
    batch_size: int,
) -> None:
    """Ensure exported protocol metadata still agrees with the producer artifact."""
    inputs = artifact.meta["inputs"]
    protocol_record = provenance["protocol"]
    assert provenance["model_identity"] == inputs["model"]
    assert protocol_record["name"] == protocol
    assert protocol_record["seed"] == inputs["seed"] == _SEED
    assert protocol_record["history"] == _HISTORY
    assert protocol_record["window_length"] == _WINDOW_LENGTH
    assert protocol_record["frameskip"] == _FRAMESKIP
    assert protocol_record["precision"]
    assert protocol_record["input_norm"] is True
    assert protocol_record["action_scaler"]
    assert protocol_record["partner_sampling"]
    assert protocol_record["violations"] == violations
    assert protocol_record["batch_size"] == batch_size
    assert inputs["protocol"] == protocol
    assert inputs["violations"] == violations
    assert inputs["limit"] == limit
    assert artifact.meta["batch_size"] == batch_size
    assert provenance["execution"]["action_scaler"]["historical_sha256"] is None
    assert provenance["execution"]["source_manifest"]
    if protocol == "global-v2":
        assert protocol_record["historical"] is False
        assert protocol_record["limit"] == limit
    else:
        assert protocol_record["historical"] is True
        assert protocol_record["max_windows"] is None


def _runtime_provenance(
    *,
    legacy_outputs: Path,
    run_dir: Path,
    device: torch.device,
    action_mean: torch.Tensor,
    action_std: torch.Tensor,
    spec: CompositionSpec,
    model_identity: dict[str, Any],
    frozen_scaler: tuple[torch.Tensor, torch.Tensor],
    source_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Bind source bytes and the actual train scaler used by an exported attempt."""
    checkpoint = resolve_checkpoint(run_dir).resolve()
    config = run_dir / "config.yaml"
    actual_scaler = (
        action_mean.repeat(1, spec.frameskip),
        action_std.repeat(1, spec.frameskip),
    )
    assert _scaler_record(actual_scaler, frameskip=spec.frameskip) == _scaler_record(
        frozen_scaler, frameskip=spec.frameskip
    )
    source_records = {entry["relative_path"]: entry["sha256"] for entry in source_manifest["files"]}
    checkpoint_relpath = str(_CHECKPOINT_RELPATH)
    config_relpath = str(_CONFIG_RELPATH)
    assert source_records[checkpoint_relpath] == _sha256_file(checkpoint)
    assert source_records[config_relpath] == _sha256_file(config)
    scaler = _scaler_record(frozen_scaler, frameskip=spec.frameskip)
    provenance = {
        **_reference_source_identity(),
        "model_identity": copy.deepcopy(model_identity),
        "execution": {
            "device": str(device),
            "source_manifest": os.environ.get(_SOURCE_MANIFEST_ENV),
            "checkpoint_resolved": str(checkpoint.relative_to(legacy_outputs.resolve())),
            "checkpoint_sha256": source_records[checkpoint_relpath],
            "config_sha256": source_records[config_relpath],
            "action_scaler": scaler,
        },
    }
    return provenance


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def test_reference_assertions_reject_mutated_control_with_ordinary_auroc_unchanged() -> None:
    """The archived control checks are load-bearing and run without real data."""
    result = {
        name: {
            "protocol": "legacy-batch-v1",
            "auroc": expected,
            "auroc_distance_matched": controls[0],
            "auroc_valid_action": controls[1],
        }
        for name, (expected, _decimals) in _EXPECTED_AUROC.items()
        for controls in [_EXPECTED_CONTROLS[name]]
    }
    _assert_reference_values(result)
    mutated = copy.deepcopy(result)
    mutated["freeze"]["auroc_valid_action"] += 0.001
    assert mutated["freeze"]["auroc"] == result["freeze"]["auroc"]
    with pytest.raises(AssertionError, match="freeze valid-action control changed"):
        _assert_reference_values(mutated)


def test_round2_source_identity_parses_nested_yaml_and_rejects_comment_substrings(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("# history_size: 3\n# num_steps: 4\n# frameskip: 5\n# input_norm: true\n")
    with pytest.raises(AssertionError):
        _parse_and_assert_source_config(config)

    config.write_text(
        "history_size: 3\nseed: 0\ninput_norm: true\n"
        "data:\n  num_steps: 4\n  frameskip: 5\n  action_transform: identity\n"
        "model:\n  encoder:\n    image_size: 64\n"
        "  predictor:\n    num_frames: 3\n    input_dim: 192\n    output_dim: 192\n"
        "  action_encoder:\n    input_dim: 10\n"
    )
    parsed = _parse_and_assert_source_config(config)
    assert parsed["data"]["frameskip"] == 5


def test_round2_fake_producer_schema_mapping_and_export_are_exercised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = 4
    recipient_indices = np.arange(10, 10 + n, dtype=np.int64)
    recipient_episodes = np.arange(n, dtype=np.int64)
    arrays: dict[str, np.ndarray] = {
        "surprise_real": np.ones(n, dtype=np.float32),
        "window_indices": recipient_indices,
        "window_episodes": recipient_episodes,
        "transition_distance_pixels_real": np.ones(n, dtype=np.float32),
        "transition_distance_latent_real": np.ones(n, dtype=np.float32),
        "history_distance_pixels_real": np.ones(n, dtype=np.float32),
        "history_distance_latent_real": np.ones(n, dtype=np.float32),
    }
    partner_positions_by_control = {
        "valid_action": [1, 2, 3, 0],
        "cross_episode": [1, 2, 3, 0],
    }
    for control, partner_positions in partner_positions_by_control.items():
        partner_indices = recipient_indices[partner_positions]
        partner_episodes = recipient_episodes[partner_positions]
        arrays[f"partner_window_indices_{control}"] = partner_indices
        arrays[f"partner_window_episodes_{control}"] = partner_episodes
        arrays[f"partner_episodes_{control}"] = partner_episodes
    for name in ("freeze", "cross_episode"):
        for field in (
            "surprise",
            "target_distance_pixels",
            "target_distance_latent",
            "valid_action",
            "transition_distance_pixels",
            "transition_distance_latent",
            "history_distance_pixels",
            "history_distance_latent",
        ):
            arrays[f"{field}_{name}"] = np.ones(n, dtype=np.float32)
    artifact = Artifact(
        hash="fixture",
        arrays=arrays,
        meta={
            "protocol": "global-v2",
            "historical": False,
            "batch_size": 2,
            "partner_controls": ["cross_episode", "valid_action"],
            "inputs": {
                "model": _MODEL_IDENTITY,
                "split": "test",
                "limit": n,
                "seed": 0,
                "violations": ["freeze", "cross_episode"],
                "protocol": "global-v2",
                "dataset": {"num_steps": 4, "frameskip": 5},
            },
        },
        path=tmp_path,
    )
    _assert_artifact_schema(
        artifact, protocol="global-v2", violations=("freeze", "cross_episode"), n=n
    )
    evidence = tmp_path / "evidence"
    monkeypatch.setenv("WMDX_TASK5_EVIDENCE", str(evidence))
    _export_reference(
        "fixture",
        artifact=artifact,
        metrics={"fixture": "measured"},
        provenance={"protocol": {"name": "global-v2"}},
        status="measured",
    )
    exported = json.loads((evidence / "fixture-metadata.json").read_text())
    assert exported["status"] == "measured"
    assert exported["metrics"] == {"fixture": "measured"}


def _export_reference(
    name: str,
    *,
    artifact: Any,
    metrics: dict[str, Any] | None,
    provenance: dict[str, Any],
    status: str = "measured",
) -> None:
    """Persist arrays, metadata and diagnostics when the root provides an evidence path.

    The initial call happens immediately after production with ``metrics=None`` so an
    assertion or diagnostic failure still leaves the native arrays and artifact metadata.
    A second call after measurement fills in the metrics for successful and failed assertions.
    """
    evidence_root = os.environ.get("WMDX_TASK5_EVIDENCE")
    if not evidence_root:
        return
    output = Path(evidence_root)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / f"{name}-arrays.npz", **artifact.arrays)
    (output / f"{name}-metadata.json").write_text(
        json.dumps(
            {
                "status": status,
                "artifact": artifact.meta,
                "metrics": metrics,
                "provenance": provenance,
            },
            default=_json_default,
            indent=2,
        )
    )


@pytest.mark.slow
def test_reference_reproduces_the_plans_four_aurocs(tmp_path: Path) -> None:
    """Reproduce the full archived legacy population and both recorded controls."""
    legacy_outputs = _skip_unless_reference_lease()
    source_manifest = _assert_run_provenance(legacy_outputs)
    dataset_path = legacy_outputs / _DATASET_RELPATH
    run_dir = legacy_outputs / _RUN_RELPATH
    spec = CompositionSpec(
        sources=[SourceSpec(str(dataset_path))], num_steps=_WINDOW_LENGTH, frameskip=_FRAMESKIP
    )
    dataset = load_composition(spec)
    action_mean, action_std = action_stats(dataset, spec)
    frozen_scaler, scaler_identity = _freeze_action_scaler(action_mean, action_std, spec)
    model_identity = _bind_model_identity(scaler_identity)
    device = _resolve_device(default="mps" if torch.backends.mps.is_available() else "cpu")
    model = load_lewm_run(
        run_dir,
        checkpoint=legacy_outputs / _CHECKPOINT_RELPATH,
        device=str(device),
    )
    model.action_scaler = (
        frozen_scaler[0].to(device),
        frozen_scaler[1].to(device),
    )
    artifact = produce_surprise(
        store=ArtifactStore(tmp_path),
        model=model,
        model_identity=model_identity,
        dataset=dataset,
        spec=spec,
        split="test",
        limit=None,
        seed=_SEED,
        violations=list(_VIOLATIONS),
        protocol="legacy-batch-v1",
        device=device,
    )
    provenance = _runtime_provenance(
        legacy_outputs=legacy_outputs,
        run_dir=run_dir,
        device=device,
        action_mean=action_mean,
        action_std=action_std,
        spec=spec,
        model_identity=model_identity,
        frozen_scaler=frozen_scaler,
        source_manifest=source_manifest,
    )
    _export_reference(
        "legacy-batch-v1-reference",
        artifact=artifact,
        metrics=None,
        provenance=provenance,
        status="produced",
    )
    try:
        assert _scaler_record(model.action_scaler, frameskip=spec.frameskip) == scaler_identity
    except Exception as exc:
        _export_reference(
            "legacy-batch-v1-reference",
            artifact=artifact,
            metrics={"error": f"{type(exc).__name__}: {exc}"},
            provenance=provenance,
            status="failed",
        )
        raise
    result: dict[str, Any] | None = None
    try:
        _assert_artifact_schema(
            artifact,
            protocol="legacy-batch-v1",
            violations=_VIOLATIONS,
            n=_N_WINDOWS,
            model_identity=model_identity,
        )
        dataset_identity = artifact.meta["inputs"]["dataset"]
        assert dataset_identity["sources"][0]["dataset_id"] == _DATASET_ID
        assert dataset_identity["sources"][0]["dataset_uid"] == ("1360675bd1d24af28e71e24b0fccbbe9")
        assert dataset_identity["sources"][0]["content_hash"] == (
            "sha256:7dc60b4a8bc776595316c2b478ecc9a02b720bd74cf08af65aa5a7c2d43dcb00"
        )
        assert dataset_identity["sources"][0]["n_selected_episodes"] == 10_000
        _assert_provenance_matches_artifact(
            artifact,
            provenance,
            protocol="legacy-batch-v1",
            violations=list(_VIOLATIONS),
            limit=None,
            batch_size=_BATCH_SIZE,
        )
        params = {
            "meta": {"surprise": {"violations": list(_VIOLATIONS), "protocol": "legacy-batch-v1"}}
        }
        result = measure(
            surprise_real=artifact.arrays["surprise_real"],
            window_episodes=artifact.arrays["window_episodes"],
            n_resamples=_BOOTSTRAP_N_RESAMPLES,
            confidence=_BOOTSTRAP_CONFIDENCE,
            seed=_SEED,
            params=params,
            **{
                key: value
                for key, value in artifact.arrays.items()
                if key not in ("surprise_real", "window_episodes")
            },
        )
    except Exception as exc:
        _export_reference(
            "legacy-batch-v1-reference",
            artifact=artifact,
            metrics={"result": result, "error": f"{type(exc).__name__}: {exc}"},
            provenance=provenance,
            status="failed",
        )
        raise
    _export_reference(
        "legacy-batch-v1-reference",
        artifact=artifact,
        metrics=result,
        provenance=provenance,
        status="measured",
    )
    try:
        assert result is not None
        _assert_measurement_schema(
            result, protocol="legacy-batch-v1", violations=_VIOLATIONS, n=_N_WINDOWS
        )
        _assert_reference_values(result)
    except Exception as exc:
        _export_reference(
            "legacy-batch-v1-reference",
            artifact=artifact,
            metrics={"result": result, "error": f"{type(exc).__name__}: {exc}"},
            provenance=provenance,
            status="failed",
        )
        raise
    for name in _VIOLATIONS:
        entry = result[name]
        print(
            f"{name}: auroc={entry['auroc']:.8f} "
            f"legacy_distance={entry['auroc_distance_matched']:.8f} "
            f"valid_action={entry['auroc_valid_action']:.8f} n={entry['n']}"
        )
    _export_reference(
        "legacy-batch-v1-reference",
        artifact=artifact,
        metrics=result,
        provenance=provenance,
        status="passed",
    )


@pytest.mark.slow
def test_global_v2_bounded_real_data_smoke_retains_partners_and_diagnostics(
    tmp_path: Path,
) -> None:
    """Run only under the root lease and retain enough evidence to audit the smoke."""
    legacy_outputs = _skip_unless_reference_lease()
    source_manifest = _assert_run_provenance(legacy_outputs)
    dataset_path = legacy_outputs / _DATASET_RELPATH
    run_dir = legacy_outputs / _RUN_RELPATH
    spec = CompositionSpec(
        sources=[SourceSpec(str(dataset_path))], num_steps=_WINDOW_LENGTH, frameskip=_FRAMESKIP
    )
    dataset = load_composition(spec)
    action_mean, action_std = action_stats(dataset, spec)
    frozen_scaler, scaler_identity = _freeze_action_scaler(action_mean, action_std, spec)
    model_identity = _bind_model_identity(scaler_identity)
    device = _resolve_device(default="cpu")
    model = load_lewm_run(
        run_dir,
        checkpoint=legacy_outputs / _CHECKPOINT_RELPATH,
        device=str(device),
    )
    model.action_scaler = (
        frozen_scaler[0].to(device),
        frozen_scaler[1].to(device),
    )
    smoke_limit = 64
    violations = ["freeze", "cross_episode"]
    artifact = produce_surprise(
        store=ArtifactStore(tmp_path),
        model=model,
        model_identity=model_identity,
        dataset=dataset,
        spec=spec,
        split="test",
        limit=smoke_limit,
        seed=_SEED,
        violations=violations,
        protocol="global-v2",
        batch_size=17,
        device=device,
    )
    provenance = _runtime_provenance(
        legacy_outputs=legacy_outputs,
        run_dir=run_dir,
        device=device,
        action_mean=action_mean,
        action_std=action_std,
        spec=spec,
        model_identity=model_identity,
        frozen_scaler=frozen_scaler,
        source_manifest=source_manifest,
    )
    global_provenance = copy.deepcopy(provenance)
    global_protocol = global_provenance["protocol"]
    global_protocol.update(
        {
            "name": "global-v2",
            "historical": False,
            "limit": smoke_limit,
            "batch_size": 17,
            "violations": violations,
            "partner_sampling": "global population stable seed per control",
            "why": "Bounded native smoke before the full legacy reference; descriptive only",
        }
    )
    _export_reference(
        "global-v2-bounded-smoke",
        artifact=artifact,
        metrics=None,
        provenance=global_provenance,
        status="produced",
    )
    try:
        assert _scaler_record(model.action_scaler, frameskip=spec.frameskip) == scaler_identity
    except Exception as exc:
        _export_reference(
            "global-v2-bounded-smoke",
            artifact=artifact,
            metrics={"error": f"{type(exc).__name__}: {exc}"},
            provenance=global_provenance,
            status="failed",
        )
        raise
    metrics: dict[str, Any] | None = None
    try:
        _assert_artifact_schema(
            artifact,
            protocol="global-v2",
            violations=tuple(violations),
            n=smoke_limit,
            model_identity=model_identity,
        )
        _assert_provenance_matches_artifact(
            artifact,
            global_provenance,
            protocol="global-v2",
            violations=violations,
            limit=smoke_limit,
            batch_size=17,
        )
        params = {"meta": {"surprise": {"violations": violations, "protocol": "global-v2"}}}
        metrics = measure(
            surprise_real=artifact.arrays["surprise_real"],
            window_episodes=artifact.arrays["window_episodes"],
            n_resamples=20,
            confidence=_BOOTSTRAP_CONFIDENCE,
            seed=_SEED,
            params=params,
            **{
                key: value
                for key, value in artifact.arrays.items()
                if key not in ("surprise_real", "window_episodes")
            },
        )
    except Exception as exc:
        _export_reference(
            "global-v2-bounded-smoke",
            artifact=artifact,
            metrics={"result": metrics, "error": f"{type(exc).__name__}: {exc}"},
            provenance=global_provenance,
            status="failed",
        )
        raise
    _export_reference(
        "global-v2-bounded-smoke",
        artifact=artifact,
        metrics=metrics,
        provenance=global_provenance,
        status="measured",
    )
    try:
        assert metrics is not None
        _assert_measurement_schema(
            metrics, protocol="global-v2", violations=tuple(violations), n=smoke_limit
        )
    except Exception as exc:
        _export_reference(
            "global-v2-bounded-smoke",
            artifact=artifact,
            metrics={"result": metrics, "error": f"{type(exc).__name__}: {exc}"},
            provenance=global_provenance,
            status="failed",
        )
        raise
    _export_reference(
        "global-v2-bounded-smoke",
        artifact=artifact,
        metrics=metrics,
        provenance=global_provenance,
        status="passed",
    )


def test_round3_legacy_available_diagnostic_uses_native_schema() -> None:
    """The archived available diagnostic has no global-v2 retained-bin fields."""
    from worldmodel_dx.instruments.surprise.voe.measure import _legacy_diagnostics

    diagnostics = _legacy_diagnostics(0.7, n_bins=4, min_per_bin=2)

    assert diagnostics["status"] == "available"
    _assert_distance_diagnostics(diagnostics, protocol="legacy-batch-v1")


def test_round3_global_constant_distance_accepts_collapsed_single_support_bin() -> None:
    """The native global diagnostic represents constant distance with one edge and one bin."""
    from worldmodel_dx.instruments.surprise.voe.measure import distance_matched

    result = distance_matched(
        surprise_real=np.array([0.0, 1.0, 2.0, 3.0]),
        surprise=np.array([1.0, 2.0, 3.0, 4.0]),
        transition_distance_real=np.ones(4),
        transition_distance=np.ones(4),
        protocol="global-v2",
        n_bins=4,
        min_per_bin=1,
    )

    assert isinstance(result, dict)
    assert result["status"] == "available"
    assert result["edges"] == [1.0]
    assert len(result["support"]) == 1
    _assert_distance_diagnostics(result, protocol="global-v2")


def test_round3_measurement_schema_rejects_missing_invalid_and_inconsistent_controls() -> None:
    """Native available and unavailable diagnostics must bind both top-level controls."""
    from worldmodel_dx.instruments.surprise.voe.measure import measure

    common = {
        "surprise_real": np.array([0.0, 1.0, 0.0, 1.0]),
        "window_episodes": np.array([0, 0, 1, 1]),
        "surprise_freeze": np.array([1.0, 0.0, 1.0, 0.0]),
        "valid_action_freeze": np.array([0.2, 0.3, 0.4, 0.5]),
        "transition_distance_latent_real": np.array([0.1, 0.2, 0.3, 0.4]),
        "transition_distance_latent_freeze": np.array([0.1, 0.2, 0.3, 0.4]),
    }
    params = {"meta": {"surprise": {"protocol": "global-v2", "violations": ["freeze"]}}}
    available = measure(
        **common,
        n_resamples=4,
        n_bins=2,
        min_per_bin=1,
        seed=0,
        params=params,
    )
    _assert_measurement_schema(available, protocol="global-v2", violations=("freeze",), n=4)
    assert available["freeze"]["distance_matched"]["status"] == "available"

    malformed_cases = []
    missing_valid_action = copy.deepcopy(available)
    del missing_valid_action["freeze"]["auroc_valid_action"]
    malformed_cases.append(missing_valid_action)
    for value in (float("nan"), -0.1, 1.1, True, False):
        invalid_valid_action = copy.deepcopy(available)
        invalid_valid_action["freeze"]["auroc_valid_action"] = value
        malformed_cases.append(invalid_valid_action)
    for value in (float("nan"), -0.1, 1.1, True, False):
        invalid_distance = copy.deepcopy(available)
        invalid_distance["freeze"]["auroc_distance_matched"] = value
        malformed_cases.append(invalid_distance)
    inconsistent_distance = copy.deepcopy(available)
    inconsistent_distance["freeze"]["auroc_distance_matched"] = 0.123
    malformed_cases.append(inconsistent_distance)
    for malformed in malformed_cases:
        with pytest.raises(AssertionError):
            _assert_measurement_schema(malformed, protocol="global-v2", violations=("freeze",), n=4)

    unavailable = measure(
        **common,
        n_resamples=4,
        n_bins=2,
        min_per_bin=3,
        seed=0,
        params=params,
    )
    _assert_measurement_schema(unavailable, protocol="global-v2", violations=("freeze",), n=4)
    assert unavailable["freeze"]["distance_matched"]["status"] == "unavailable"
    assert unavailable["freeze"]["auroc_distance_matched"] is None
    invalid_unavailable = copy.deepcopy(unavailable)
    invalid_unavailable["freeze"]["auroc_distance_matched"] = 0.5
    with pytest.raises(AssertionError):
        _assert_measurement_schema(
            invalid_unavailable, protocol="global-v2", violations=("freeze",), n=4
        )


def test_round3_artifact_schema_rejects_duplicate_recipient_indices(tmp_path: Path) -> None:
    """Partner replacement is allowed, but the selected recipient population is unique."""
    n = 4
    real_indices = np.array([10, 10, 12, 13], dtype=np.int64)
    real_episodes = np.array([0, 0, 1, 1], dtype=np.int64)
    partner_indices = np.array([12, 13, 10, 10], dtype=np.int64)
    partner_episodes = np.array([1, 1, 0, 0], dtype=np.int64)
    arrays: dict[str, np.ndarray] = {
        "surprise_real": np.ones(n, dtype=np.float32),
        "window_indices": real_indices,
        "window_episodes": real_episodes,
        "transition_distance_pixels_real": np.ones(n, dtype=np.float32),
        "transition_distance_latent_real": np.ones(n, dtype=np.float32),
        "history_distance_pixels_real": np.ones(n, dtype=np.float32),
        "history_distance_latent_real": np.ones(n, dtype=np.float32),
    }
    for control in ("valid_action", "cross_episode"):
        arrays[f"partner_window_indices_{control}"] = partner_indices
        arrays[f"partner_window_episodes_{control}"] = partner_episodes
        arrays[f"partner_episodes_{control}"] = partner_episodes
    for violation in ("freeze", "cross_episode"):
        for field in (
            "surprise",
            "target_distance_pixels",
            "target_distance_latent",
            "valid_action",
            "transition_distance_pixels",
            "transition_distance_latent",
            "history_distance_pixels",
            "history_distance_latent",
        ):
            arrays[f"{field}_{violation}"] = np.ones(n, dtype=np.float32)
    artifact = Artifact(
        hash="round3-duplicate-recipient",
        arrays=arrays,
        meta={
            "protocol": "global-v2",
            "historical": False,
            "batch_size": 2,
            "partner_controls": ["cross_episode", "valid_action"],
            "inputs": {
                "model": _MODEL_IDENTITY,
                "split": "test",
                "limit": n,
                "seed": 0,
                "violations": ["freeze", "cross_episode"],
                "protocol": "global-v2",
                "dataset": {"num_steps": 4, "frameskip": 5},
            },
        },
        path=tmp_path,
    )

    with pytest.raises(AssertionError, match="unique"):
        _assert_artifact_schema(
            artifact,
            protocol="global-v2",
            violations=("freeze", "cross_episode"),
            n=n,
            model_identity=_MODEL_IDENTITY,
        )
