"""Tests for the `inlp` orthogonal-probe-sequence loop and its producer.

Task 2.1's own red phase: `src/worldmodel_dx/core/artifacts/inlp.py` does not exist yet when
this file is written, so every test below fails on import until `run_inlp_sequence` and its
helpers are implemented. Every pure-loop scenario runs on hand-built arrays (no model, no
dataset).

Task 2.2 adds the producer-level tests at the bottom of this file (`produce_inlp`, `output_
schema`): every test resolves `synthetic:layered` through `resolve_model`, the same fixture and
composition pattern `tests/core/test_heads.py` uses.

Each test names the spec.md scenario it covers.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.heads import _reduce_last_position
from worldmodel_dx.core.artifacts.inlp import produce_inlp, project_out, run_inlp_sequence
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.windows import select_windows
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.data import SyntheticDataset

_NEVER_BELOW = {"metric": "r2", "below": -1e9}
_NEVER_ABOVE = {"metric": "circular_mae_deg", "above": 1e9}

_DEVICE = "cpu"
_TRAIN_LIMIT = 220
_TEST_LIMIT = 60


def _orthonormal_columns(rng: np.random.Generator, n_features: int, k: int) -> np.ndarray:
    m = rng.normal(size=(n_features, k))
    q, _ = np.linalg.qr(m)
    return q[:, :k]


def _planted_redundancy(
    *,
    n_train: int = 600,
    n_test: int = 300,
    n_features: int = 48,
    n_planted: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A scalar target written into `n_planted` orthonormal directions of `n_features`-dim
    features, each with independent noise (spec.md scenario "Planted redundancy"). The noise
    per direction (`3.0`, well above the shared background noise of `0.3`) keeps the signal
    spread thinly enough across the 5 directions that no single round's ridge combination can
    average it away in one shot -- the empirical property `test_planted_redundancy_stops_
    near_five` checks."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    directions = _orthonormal_columns(rng, n_features, n_planted)
    target = rng.normal(size=n)
    features = rng.normal(size=(n, n_features)) * 0.3
    for i in range(n_planted):
        per_direction_noise = rng.normal(size=n) * 3.0
        features += np.outer(target + per_direction_noise, directions[:, i])
    return (
        features[:n_train],
        target[:n_train],
        features[n_train:],
        target[n_train:],
    )


def _planted_circular(
    *,
    n_train: int = 1000,
    n_test: int = 300,
    n_features: int = 48,
    n_pairs: int = 3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`(sin, cos)` of a uniform angle written into `n_pairs` orthonormal pairs of directions
    (spec.md scenario "Planted circular pairs")."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    directions = _orthonormal_columns(rng, n_features, 2 * n_pairs)
    theta = rng.uniform(0, 2 * np.pi, size=n)
    labels = np.stack([np.sin(theta), np.cos(theta)], axis=1)
    features = rng.normal(size=(n, n_features)) * 0.3
    for pair in range(n_pairs):
        v_sin = directions[:, 2 * pair]
        v_cos = directions[:, 2 * pair + 1]
        noise_sin = rng.normal(size=n) * 0.5
        noise_cos = rng.normal(size=n) * 0.5
        features += np.outer(np.sin(theta) + noise_sin, v_sin)
        features += np.outer(np.cos(theta) + noise_cos, v_cos)
    return (
        features[:n_train],
        labels[:n_train],
        features[n_train:],
        labels[n_train:],
    )


def _planted_binary(
    *,
    n_train: int = 400,
    n_test: int = 150,
    n_features: int = 48,
    n_planted: int = 4,
    seed: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A balanced binary label shifting features along `n_planted` orthonormal directions
    (spec.md scenario "Planted binary label")."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    directions = _orthonormal_columns(rng, n_features, n_planted)
    labels = rng.integers(0, 2, size=n).astype(np.float64)
    features = rng.normal(size=(n, n_features)) * 0.3
    shift = (2.0 * labels - 1.0) * 0.9  # +-0.9 along each planted direction
    for i in range(n_planted):
        per_direction_noise = rng.normal(size=n) * 0.2
        features += np.outer(shift + per_direction_noise, directions[:, i])
    return (
        features[:n_train],
        labels[:n_train],
        features[n_train:],
        labels[n_train:],
    )


# =====================================================================================
# Requirement: Held-out rounds in raw activation space
# =====================================================================================


def test_orthonormal_basis_and_clean_removal() -> None:
    x_train, y_train, x_test, y_test = _planted_redundancy()
    result = run_inlp_sequence(
        x_train,
        y_train,
        x_test,
        y_test,
        task="regression",
        alpha=1.0,
        stop=_NEVER_BELOW,
        max_rounds=3,
    )
    q = result.basis
    gram = q.T @ q
    assert np.allclose(gram, np.eye(q.shape[1]), atol=1e-5)

    proj_train = project_out(x_train, result.mean, q)
    proj_test = project_out(x_test, result.mean, q)
    train_norms = np.linalg.norm(x_train - result.mean, axis=1)
    test_norms = np.linalg.norm(x_test - result.mean, axis=1)
    along_train = np.linalg.norm(proj_train - result.mean, axis=1)
    along_test = np.linalg.norm(proj_test - result.mean, axis=1)
    # after removal the projected features' component along Q is (near) zero, so their own
    # norm from the mean should not exceed the raw features' norm from the mean.
    assert np.all(along_train <= train_norms + 1e-5)
    assert np.all(along_test <= test_norms + 1e-5)
    residual_along_q = (proj_train - result.mean) @ q
    assert np.max(np.abs(residual_along_q)) < 1e-5 * max(1.0, np.max(train_norms))


def test_scores_are_held_out() -> None:
    x_train, y_train, x_test, y_test = _planted_redundancy()
    rng = np.random.default_rng(99)
    shuffled_test_labels = y_test[rng.permutation(len(y_test))]
    result = run_inlp_sequence(
        x_train,
        y_train,
        x_test,
        shuffled_test_labels,
        task="regression",
        alpha=1.0,
        stop=_NEVER_BELOW,
        max_rounds=0,
    )
    assert result.scores[0, 0] <= 0.05


def test_rank_per_round_scalar_regression() -> None:
    x_train, y_train, x_test, y_test = _planted_redundancy()
    result = run_inlp_sequence(
        x_train,
        y_train,
        x_test,
        y_test,
        task="regression",
        alpha=1.0,
        stop=_NEVER_BELOW,
        max_rounds=1,
    )
    assert list(result.ranks) == [1]


def test_rank_per_round_circular_pair() -> None:
    x_train, y_train, x_test, y_test = _planted_circular()
    result = run_inlp_sequence(
        x_train,
        y_train,
        x_test,
        y_test,
        task="circular",
        alpha=1.0,
        stop=_NEVER_ABOVE,
        max_rounds=1,
    )
    assert list(result.ranks) == [2]


def test_rank_per_round_binary_classification() -> None:
    x_train, y_train, x_test, y_test = _planted_binary()
    result = run_inlp_sequence(
        x_train,
        y_train,
        x_test,
        y_test,
        task="classification",
        alpha=1.0,
        stop={"metric": "auroc", "below": -1e9},
        max_rounds=1,
    )
    assert list(result.ranks) == [1]


def test_rank_per_round_column_ignores_degenerate_dims() -> None:
    rng = np.random.default_rng(3)
    n_train, n_test, n_features = 200, 80, 24
    n = n_train + n_test
    x = rng.normal(size=(n, n_features))
    y_valid = rng.normal(size=(n, 3))
    y_degenerate = np.zeros((n, 1))
    y = np.concatenate([y_valid, y_degenerate], axis=1)
    result = run_inlp_sequence(
        x[:n_train],
        y[:n_train],
        x[n_train:],
        y[n_train:],
        task="regression",
        alpha=1.0,
        stop=_NEVER_BELOW,
        max_rounds=1,
    )
    assert list(result.ranks) == [3]


def test_stored_probe_reads_raw_and_projected_activations_identically() -> None:
    """Failure mode: "raw weights not orthogonalized against the basis, or the bias not
    adjusted, so a stored probe reads raw `x` differently from the projected `x` it was fit
    on"."""
    x_train, y_train, x_test, y_test = _planted_redundancy()
    result = run_inlp_sequence(
        x_train,
        y_train,
        x_test,
        y_test,
        task="regression",
        alpha=1.0,
        stop=_NEVER_BELOW,
        max_rounds=3,
    )
    assert len(result.ranks) >= 2
    cum = int(result.ranks[0])
    rank_1 = int(result.ranks[1])
    basis_before_round_1 = result.basis[:, :cum]
    weight_round_1 = result.weight[cum : cum + rank_1]
    bias_round_1 = result.bias[cum : cum + rank_1]

    proj_test = project_out(x_test, result.mean, basis_before_round_1)
    pred_from_raw = x_test @ weight_round_1.T + bias_round_1
    pred_from_projected = proj_test @ weight_round_1.T + bias_round_1
    assert np.allclose(pred_from_raw, pred_from_projected, atol=1e-6)


# =====================================================================================
# Requirement: Declared stopping rule
# =====================================================================================


def test_planted_redundancy_stops_near_five() -> None:
    x_train, y_train, x_test, y_test = _planted_redundancy()
    result = run_inlp_sequence(
        x_train,
        y_train,
        x_test,
        y_test,
        task="regression",
        alpha=1.0,
        stop={"metric": "r2", "below": 0.1},
        max_rounds=20,
    )
    assert result.reached
    assert result.k_star in (5, 6)


def test_planted_circular_pairs_stops_at_six() -> None:
    x_train, y_train, x_test, y_test = _planted_circular()
    result = run_inlp_sequence(
        x_train,
        y_train,
        x_test,
        y_test,
        task="circular",
        alpha=1.0,
        stop={"metric": "circular_mae_deg", "above": 80},
        max_rounds=20,
    )
    assert result.reached
    assert result.k_star == 6
    assert all(r == 2 for r in result.ranks)


def test_planted_binary_label_stops_near_four() -> None:
    x_train, y_train, x_test, y_test = _planted_binary()
    result = run_inlp_sequence(
        x_train,
        y_train,
        x_test,
        y_test,
        task="classification",
        alpha=1.0,
        stop={"metric": "auroc", "below": 0.55},
        max_rounds=20,
    )
    assert result.reached
    assert result.k_star in (4, 5)
    assert result.scores[0, result.metric_names.index("auroc")] >= 0.95


def test_not_reached_records_no_k_star() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(200, 16))
    y = rng.normal(size=200)
    result = run_inlp_sequence(
        x[:120],
        y[:120],
        x[120:],
        y[120:],
        task="regression",
        alpha=1.0,
        stop=_NEVER_BELOW,
        max_rounds=1,
    )
    assert result.reached is False
    assert result.k_star is None
    assert result.scores.shape[0] == 2


def test_wrong_metric_never_crosses_leaves_reached_false() -> None:
    """A metric the caller declared that this task's `_fit_round` never populates (guarded at
    a higher layer -- runner preflight, task 3.1) would raise a `KeyError` here rather than
    silently reporting success; this only checks the declared-metric lookup itself, not the
    preflight refusal."""
    x_train, y_train, x_test, y_test = _planted_redundancy()
    with pytest.raises(KeyError):
        run_inlp_sequence(
            x_train,
            y_train,
            x_test,
            y_test,
            task="regression",
            alpha=1.0,
            stop={"metric": "auroc", "below": 0.1},
            max_rounds=1,
        )


# =====================================================================================
# Requirement: Control variants
# =====================================================================================


def test_shuffled_labels_stop_at_once() -> None:
    x_train, y_train, x_test, y_test = _planted_redundancy()
    result = run_inlp_sequence(
        x_train,
        y_train,
        x_test,
        y_test,
        task="regression",
        alpha=1.0,
        stop={"metric": "r2", "below": 0.1},
        max_rounds=20,
        label_shuffle_seed=0,
    )
    assert result.reached
    assert result.k_star == 0


def test_random_removal_keeps_the_signal() -> None:
    x_train, y_train, x_test, y_test = _planted_redundancy()
    result = run_inlp_sequence(
        x_train,
        y_train,
        x_test,
        y_test,
        task="regression",
        alpha=1.0,
        stop=_NEVER_BELOW,
        max_rounds=6,
        removal="random",
        removal_seed=0,
    )
    assert result.scores.shape[0] == 7
    round0 = result.scores[0, 0]
    round6 = result.scores[6, 0]
    assert round6 >= 0.9 * round0


# =====================================================================================
# Task 2.2: the `inlp` producer (`produce_inlp`, `output_schema`)
# =====================================================================================

_INLP_SITE = "encoder.blocks.1.resid_post"


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` through `SyntheticSource` (same pattern as
    `tests/core/test_heads.py::_composition`)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-inlp-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _layered_model(tmp_path):
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    return model, identity


def _train_windows(
    dataset: CombinedDataset, *, limit: int = _TRAIN_LIMIT, seed: int = 0
) -> list[int]:
    return select_windows(dataset, "train", limit=limit, rng=np.random.default_rng(seed))


def _test_windows(
    dataset: CombinedDataset, *, limit: int = _TEST_LIMIT, seed: int = 0
) -> list[int]:
    return select_windows(dataset, "test", limit=limit, rng=np.random.default_rng(seed))


def _produce_inlp(
    combined,
    spec,
    model,
    identity,
    tmp_path,
    *,
    store: ArtifactStore | None = None,
    stop,
    max_rounds: int,
    train_windows=None,
    test_windows=None,
    **extra,
):
    store = store if store is not None else ArtifactStore(tmp_path / "store")
    train_windows = train_windows if train_windows is not None else _train_windows(combined)
    test_windows = test_windows if test_windows is not None else _test_windows(combined)
    artifact = produce_inlp(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_INLP_SITE],
        benchmark="column:state",
        tokens="cls",
        alpha=1.0,
        stop=stop,
        max_rounds=max_rounds,
        selected_train_windows=train_windows,
        selected_test_windows=test_windows,
        **extra,
    )
    return artifact, store


# == Requirement: Identity =======================================================================


def test_stopping_rule_changes_the_id(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "Stopping rule changes the id": two requests differing only in the declared
    threshold get different artifact ids."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    store = ArtifactStore(tmp_path / "store")

    loose, _store = _produce_inlp(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        store=store,
        stop={"metric": "r2", "below": 0.5},
        max_rounds=1,
        train_windows=train_windows,
        test_windows=test_windows,
    )
    strict, _store = _produce_inlp(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        store=store,
        stop={"metric": "r2", "below": 0.1},
        max_rounds=1,
        train_windows=train_windows,
        test_windows=test_windows,
    )
    assert loose.hash != strict.hash


# == Requirement: Held-out rounds in raw activation space (producer boundary) ====================


def test_producer_stored_weights_are_raw_units(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Failure mode: "weights or biases stored in centered units instead of raw ones" -- the
    stored `weight · x + bias` for a later round must equal that round's probe prediction on
    raw activations, exactly as `test_stored_probe_reads_raw_and_projected_activations_
    identically` checks for the pure loop, now checked through the real producer arrays."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    store = ArtifactStore(tmp_path / "store")

    artifact, _store = _produce_inlp(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        store=store,
        stop=_NEVER_BELOW,
        max_rounds=2,
        train_windows=train_windows,
        test_windows=test_windows,
    )

    ranks = artifact.arrays[f"rank.{_INLP_SITE}"]
    assert len(ranks) >= 2
    basis = artifact.arrays[f"basis.{_INLP_SITE}"]
    weight = artifact.arrays[f"weight.{_INLP_SITE}"]
    bias = artifact.arrays[f"bias.{_INLP_SITE}"]
    mean = artifact.arrays[f"mean.{_INLP_SITE}"]

    test_activations = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=torch.device(_DEVICE),
        sites=[_INLP_SITE],
        tokens="cls",
        targets=("state",),
        selected_windows=test_windows,
    )
    raw_x = _reduce_last_position(test_activations.arrays[f"act.{_INLP_SITE}"]).astype(np.float64)

    cum0 = int(ranks[0])
    rank_1 = int(ranks[1])
    basis_before_round_1 = basis[:, :cum0].astype(np.float64)
    weight_round_1 = weight[cum0 : cum0 + rank_1].astype(np.float64)
    bias_round_1 = bias[cum0 : cum0 + rank_1].astype(np.float64)

    proj_x = project_out(raw_x, mean.astype(np.float64), basis_before_round_1)
    pred_from_raw = raw_x @ weight_round_1.T + bias_round_1
    pred_from_projected = proj_x @ weight_round_1.T + bias_round_1
    assert np.allclose(pred_from_raw, pred_from_projected, atol=1e-3)
