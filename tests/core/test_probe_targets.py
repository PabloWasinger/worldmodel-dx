"""Tests for `core/artifacts/targets.py` and the standardization it adds to
`produce_latents`/`produce_rollouts`.

Covers the spec's three requirements:

- "State targets are standardized as in the origin": on the fixture, the train split's
  extracted `targets_state` has per-dimension mean within 0.05 of 0 and std within 0.05 of 1,
  and the mean/std actually applied equal an independent recomputation of the origin's rule
  (`test_produce_latents_targets_state_train_split_mean_std_matches_independent_recomputation`).
- "Standardization is recorded in the artifact": the recorded mean/std invert the standardized
  targets back to the raw ones, to float32 precision
  (`test_produce_latents_records_mean_std_that_invert_to_raw_targets`).
- "Raw-target artifacts are not reused": the same `produce_latents`/`produce_rollouts` request
  gets a different artifact id than the pre-change version computed it with (the version
  bump, not any change to `inputs`)
  (`test_produce_latents_targets_hash_differs_from_the_pre_change_id`,
  `test_produce_rollouts_targets_hash_differs_from_the_pre_change_id`).
"""

from __future__ import annotations

import numpy as np
import torch

from worldmodel_dx.core.artifacts.identity import (
    artifact_id,
    dataset_identity_of,
    producer_execution_identity,
)
from worldmodel_dx.core.artifacts.latents import produce_latents
from worldmodel_dx.core.artifacts.rollouts import produce_rollouts
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.targets import (
    column_stats,
    standardize,
    train_split_stats,
)
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel

_DEVICE = torch.device("cpu")
_MODEL_IDENTITY = {"preset": "perfect", "seed": 0}
_LIMIT = 12


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """Same one-source composition `test_producers.py::_composition` builds."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-probe-targets-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _model(dataset: SyntheticDataset) -> SyntheticModelAdapter:
    return SyntheticModelAdapter(SyntheticModel.from_preset("perfect", dataset.config, seed=0))


def _independent_column_stats(
    combined: CombinedDataset, column: str, episodes: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Recomputes the origin's rule from scratch (not through `targets.column_stats`), so a
    test against it is a real cross-check, not a tautology: `column`'s raw rows for `episodes`
    only, drop a row entirely if any of its dims is NaN, sample mean/std
    (`np.std(..., ddof=1)`), floor the std at `1e-8`."""
    raw = np.asarray(combined.get_col_data(column), dtype=np.float64)
    lengths = np.asarray(combined.lengths)
    row_episode = np.repeat(np.arange(len(lengths)), lengths)
    rows = raw[np.isin(row_episode, episodes)]
    rows = rows[~np.isnan(rows).any(axis=1)]
    mean = rows.mean(axis=0, keepdims=True)
    std = np.clip(rows.std(axis=0, ddof=1, keepdims=True), 1e-8, None)
    return mean, std


# ---------------------------------------------------------------------------
# column_stats / train_split_stats: port of `training/transforms.py::column_stats`
# ---------------------------------------------------------------------------


def test_column_stats_matches_an_independent_recomputation_of_the_origin_rule(
    synthetic_dataset: SyntheticDataset,
) -> None:
    combined, _spec = _composition(synthetic_dataset)
    train_episodes = combined.split_episode_indices("train")

    mean, std = column_stats(combined, "state", episodes=train_episodes)

    expected_mean, expected_std = _independent_column_stats(combined, "state", train_episodes)
    np.testing.assert_allclose(mean.numpy(), expected_mean, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(std.numpy(), expected_std, rtol=1e-5, atol=1e-6)


def test_train_split_stats_is_empty_for_no_target_keys(synthetic_dataset: SyntheticDataset) -> None:
    combined, _spec = _composition(synthetic_dataset)
    assert train_split_stats(combined, ()) == {}


def test_standardize_matches_zscorenormalizer_formula() -> None:
    raw = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    mean = torch.tensor([[1.0, 2.0]])
    std = torch.tensor([[2.0, 4.0]])

    result = standardize(raw, mean, std)

    expected = ((raw - mean) / std).to(torch.float32)
    torch.testing.assert_close(result, expected)
    assert result.dtype == torch.float32


# ---------------------------------------------------------------------------
# Requirement: State targets are standardized as in the origin
# (spec.md scenario "Fixture latents")
# ---------------------------------------------------------------------------


def test_produce_latents_targets_state_train_split_mean_std_matches_independent_recomputation(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """On the fixture's train split, `targets_state`'s per-dimension mean is within 0.05 of 0
    and its std within 0.05 of 1 (spec.md), and the mean/std the producer actually applied
    (from the artifact's recorded metadata) equal an independent recomputation of the origin's
    rule -- not merely "close to standard normal by coincidence of scale"."""
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)

    artifact = produce_latents(
        store=store,
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="train",
        limit=None,
        seed=0,
        device=_DEVICE,
        targets=("state",),
    )

    targets_state = artifact.arrays["targets_state"]
    per_dim_mean = targets_state.reshape(-1, targets_state.shape[-1]).mean(axis=0)
    per_dim_std = targets_state.reshape(-1, targets_state.shape[-1]).std(axis=0)
    assert np.all(np.abs(per_dim_mean) < 0.05)
    assert np.all(np.abs(per_dim_std - 1.0) < 0.05)

    recorded = artifact.meta["target_stats"]["state"]
    train_episodes = combined.split_episode_indices("train")
    expected_mean, expected_std = _independent_column_stats(combined, "state", train_episodes)
    np.testing.assert_allclose(recorded["mean"], expected_mean.reshape(-1), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(recorded["std"], expected_std.reshape(-1), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Requirement: Standardization is recorded in the artifact
# (spec.md scenario "Inverse transform")
# ---------------------------------------------------------------------------


def test_produce_latents_records_mean_std_that_invert_to_raw_targets(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)

    artifact = produce_latents(
        store=store,
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        device=_DEVICE,
        targets=("state",),
    )

    from worldmodel_dx.core.artifacts.windows import select_windows

    windows = select_windows(combined, "test", limit=_LIMIT, rng=np.random.default_rng(0))
    raw_expected = torch.stack([combined[w]["state"] for w in windows]).to(torch.float32).numpy()

    stats = artifact.meta["target_stats"]["state"]
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)

    recovered = artifact.arrays["targets_state"] * std + mean
    np.testing.assert_allclose(recovered, raw_expected, atol=1e-4)


def test_produce_rollouts_records_mean_std_that_invert_to_raw_targets(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)

    artifact = produce_rollouts(
        store=store,
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        max_horizon=5,
        device=_DEVICE,
        targets=("state",),
    )

    from worldmodel_dx.core.artifacts.windows import select_windows

    windows = select_windows(combined, "test", limit=_LIMIT, rng=np.random.default_rng(0))
    raw_expected = torch.stack([combined[w]["state"] for w in windows]).to(torch.float32).numpy()

    stats = artifact.meta["target_stats"]["state"]
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)

    recovered = artifact.arrays["targets_state"] * std + mean
    np.testing.assert_allclose(recovered, raw_expected, atol=1e-4)


# ---------------------------------------------------------------------------
# Requirement: Raw-target artifacts are not reused
# (spec.md scenario "Cache after the change")
# ---------------------------------------------------------------------------


def test_produce_latents_targets_hash_differs_from_the_pre_change_id(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """The id `produce_latents` computes today for a `targets`-bearing request differs from
    the id the pre-change producer (`_VERSION = 1`, no standardization) would have computed
    for the exact same `inputs` -- a cached raw-target artifact from before this change can
    never satisfy a post-change request."""
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)

    artifact = produce_latents(
        store=store,
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        device=_DEVICE,
        targets=("state",),
    )

    pre_change_inputs = {
        "model": _MODEL_IDENTITY,
        "dataset": dataset_identity_of(combined, spec),
        "split": "test",
        "limit": _LIMIT,
        "seed": 0,
        "targets": ["state"],
        "pixel_pool": None,
        "execution": producer_execution_identity(
            model, _DEVICE, storage_dtype=np.dtype(np.float16)
        ),
    }
    pre_change_id = artifact_id("latents", 1, pre_change_inputs)

    assert artifact.hash != pre_change_id


def test_produce_rollouts_targets_hash_differs_from_the_pre_change_id(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)

    artifact = produce_rollouts(
        store=store,
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        max_horizon=5,
        device=_DEVICE,
        targets=("state",),
    )

    pre_change_inputs = {
        "model": _MODEL_IDENTITY,
        "dataset": dataset_identity_of(combined, spec),
        "split": "test",
        "limit": _LIMIT,
        "seed": 0,
        "max_horizon": 5,
        "targets": ["state"],
        "execution": producer_execution_identity(
            model, _DEVICE, storage_dtype=np.dtype(np.float32)
        ),
    }
    pre_change_id = artifact_id("rollouts", 2, pre_change_inputs)  # the pre-change _VERSION

    assert artifact.hash != pre_change_id
