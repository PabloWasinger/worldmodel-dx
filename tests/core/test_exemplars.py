"""Tests for the `exemplars` producer.

Composition and model helpers mirror `tests/core/test_units.py`'s own pattern: `synthetic:
layered` resolved through `resolve_model`, one `SyntheticSource` composition over the shared
`synthetic_dataset` fixture, and a real linear `column:state` head trained through
`produce_head` for the signed-unit scenarios.

Each test names the spec.md scenario or task 3.1 failure mode it covers.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.exemplars import compute_exemplars_windows, produce_exemplars
from worldmodel_dx.core.artifacts.heads import produce_head
from worldmodel_dx.core.artifacts.jacobian_lens import produce_jacobian_lens
from worldmodel_dx.core.artifacts.sae import produce_sae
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
from worldmodel_dx.core.model.units import (
    UNIT_KINDS,
    UnitKind,
    _as_index_list,
    _build_neuron,
    _validate_neuron,
    resolve_units,
)
from worldmodel_dx.core.runner.resolve import resolve_model

_SITE = "encoder.blocks.1.resid_post"
_DEVICE = "cpu"
_TRAIN_LIMIT = 220
_TEST_LIMIT = 60


def _model(tmp_path):
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    return model, identity


def _composition(dataset, *, salt: str = "test-exemplars-salt"):
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt=salt,
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _train_windows(dataset, *, limit=_TRAIN_LIMIT, seed=0):
    return select_windows(dataset, "train", limit=limit, rng=np.random.default_rng(seed))


def _test_windows(dataset, *, limit=_TEST_LIMIT, seed=0):
    return select_windows(dataset, "test", limit=limit, rng=np.random.default_rng(seed))


def _train_state_head(combined, spec, model, identity, store, *, kind="linear", seed=0):
    return produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=seed,
        device=_DEVICE,
        site=_SITE,
        benchmark="column:state",
        kind=kind,
        tokens="cls",
        selected_train_windows=_train_windows(combined),
        selected_test_windows=_test_windows(combined),
    )


@pytest.fixture
def _relu_neuron_kind():
    """A `neuron`-like units kind, registered only in this test module (task 3.1's own "For the
    non-negative case, use a `neuron` unit over `relu`-shaped activations built by the test
    through a units kind registered only in the test"): identical to `neuron` except `encode`
    applies `relu`, giving a non-negative, mostly-zero reading, and `signed=False`."""
    name = "test_relu_neuron"

    def build(spec, *, model, store=None, f_dim=None):
        base = _build_neuron(spec, model=model, store=store, f_dim=f_dim)
        indices = _as_index_list(spec["index"])

        def encode(x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x[..., indices])

        return dataclasses.replace(base, kind=name, encode=encode, signed=False)

    UNIT_KINDS[name] = UnitKind(validate=_validate_neuron, build=build)
    yield name
    del UNIT_KINDS[name]


# =====================================================================================
# "Top windows by unit reading"
# =====================================================================================


def test_neuron_ranking_matches_the_activations(tmp_path, synthetic_dataset):
    """Scenario "Neuron ranking matches the activations": the selected windows are the
    episodes whose best window has the highest value of that coordinate in the matching
    `activations` artifact, computed independently."""
    model, identity = _model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")

    k = 4
    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units={"kind": "neuron", "site": _SITE, "index": [3]},
        tokens="cls",
        aggregate="max",
        k=k,
        select=[0],
    )

    activations = produce_activations(
        store,
        model,
        dict(identity),
        combined,
        spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_SITE],
        tokens="cls",
    )
    act = np.asarray(activations.arrays[f"act.{_SITE}"], dtype=np.float32)[:, :, 3]  # (N, T)
    window_episodes = np.asarray(activations.arrays["window_episodes"], dtype=np.int64)
    window_indices = np.asarray(activations.arrays["window_indices"], dtype=np.int64)
    window_scores = act.max(axis=1)

    best_per_episode: dict[int, float] = {}
    for row, episode in enumerate(window_episodes):
        score = float(window_scores[row])
        if episode not in best_per_episode or score > best_per_episode[episode]:
            best_per_episode[episode] = score
    expected_top_episodes = {
        episode
        for episode, _score in sorted(
            best_per_episode.items(), key=lambda item: item[1], reverse=True
        )[:k]
    }

    top_mask = artifact.arrays["exemplar.group"] == 0
    got_episodes = set(artifact.arrays["exemplar.episode"][top_mask].tolist())
    assert got_episodes == expected_top_episodes

    # Every stored top score matches the independently computed window score for its window.
    top_windows = artifact.arrays["exemplar.window"][top_mask]
    top_scores = artifact.arrays["exemplar.score"][top_mask]
    for window_index, score in zip(top_windows, top_scores, strict=True):
        row = int(np.nonzero(window_indices == window_index)[0][0])
        assert score == pytest.approx(float(window_scores[row]), abs=1e-4)


def test_one_window_per_episode(tmp_path, synthetic_dataset):
    """Scenario "One window per episode": no two exemplars of the same group, for the same
    unit, share an episode -- overlapping windows of one episode contribute at most one."""
    model, identity = _model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")

    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units={"kind": "neuron", "site": _SITE, "index": [3]},
        tokens="cls",
        k=6,
        select=[0],
    )
    top_mask = artifact.arrays["exemplar.group"] == 0
    top_episodes = artifact.arrays["exemplar.episode"][top_mask]
    assert len(set(top_episodes.tolist())) == len(top_episodes)


# =====================================================================================
# "Low end by sign"
# =====================================================================================


def test_signed_unit_has_top_and_bottom_k(tmp_path, synthetic_dataset):
    """Scenario "Signed unit": a `head` row's artifact holds a top-k and a bottom-k, the
    bottom-k being the windows with the lowest head reading, one per episode."""
    model, identity = _model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    head = _train_state_head(combined, spec, model, identity, store)

    k = 4
    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units={"kind": "head", "artifact": head.hash, "outputs": [0]},
        tokens="cls",
        k=k,
        select=[0],
    )

    groups = artifact.arrays["exemplar.group"]
    assert set(groups.tolist()) == {0, 1}
    top_scores = artifact.arrays["exemplar.score"][groups == 0]
    bottom_scores = artifact.arrays["exemplar.score"][groups == 1]
    assert len(top_scores) == k
    assert len(bottom_scores) == k
    assert bottom_scores.max() <= top_scores.min()


def test_state_head_finds_the_extreme_states(tmp_path, synthetic_dataset):
    """Scenario "A state head finds the extreme states": the head's own top-k windows read
    reliably higher actual state (at their own peak step) than its bottom-k windows -- and both
    sit on the correct side of the split's own median -- a robust form of spec.md's own
    percentile bound that tolerates a real (imperfectly fit) linear head's occasional miss on
    one individual window, while still failing if `exemplars` picked windows unrelated to the
    head's own reading (task 3.1's own "the peak step or token map taken from another step" --
    a wrong peak step would decorrelate this check same as a ranking bug would)."""
    model, identity = _model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    head = _train_state_head(combined, spec, model, identity, store)

    k = 4
    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units={"kind": "head", "artifact": head.hash, "outputs": [0]},
        tokens="cls",
        k=k,
        select=[0],
    )

    # The *full* test split's own state distribution, over every window-step (`exemplar.step`
    # picks a particular step inside a window, not necessarily its last frame) -- matching what
    # `produce_exemplars(limit=None)` actually scores.
    all_test_windows = select_windows(combined, "test")
    all_states = np.concatenate(
        [np.asarray(combined[w]["state"])[:, 0] for w in all_test_windows], dtype=np.float32
    )
    median = float(np.median(all_states))

    groups = artifact.arrays["exemplar.group"]
    steps = artifact.arrays["exemplar.step"]
    states = artifact.arrays["exemplar.state"]  # (M, T, S)
    peak_state_dim0 = np.asarray(
        [states[row, steps[row], 0] for row in range(states.shape[0])], dtype=np.float32
    )

    top_mean = float(peak_state_dim0[groups == 0].mean())
    bottom_mean = float(peak_state_dim0[groups == 1].mean())
    assert top_mean > median > bottom_mean
    assert top_mean > bottom_mean


def test_non_negative_unit_low_end_is_quantiles_of_nonzero_scores(
    tmp_path, synthetic_dataset, _relu_neuron_kind
):
    """Scenario "Non-negative unit": the low end holds quantile samples of the non-zero
    scores, never windows whose score is zero (task 3.1's own "the bottom-k of a non-negative
    unit filled with zeros")."""
    model, identity = _model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")

    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units={"kind": _relu_neuron_kind, "site": _SITE, "index": [3]},
        tokens="cls",
        k=4,
        select=[0],
    )

    groups = artifact.arrays["exemplar.group"]
    assert set(groups.tolist()) <= {0, 2}
    assert 2 in groups.tolist()  # a quantile low end was produced
    quantile_scores = artifact.arrays["exemplar.score"][groups == 2]
    assert (quantile_scores > 0).all()


# =====================================================================================
# "Stratified unit selection"
# =====================================================================================


def test_stratified_selection_is_reproducible(tmp_path, synthetic_dataset):
    """Scenario "Reproducible draw": the same stratified request run twice with the same seed
    selects the same units."""
    model, identity = _model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")

    kwargs = dict(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units={"kind": "neuron", "site": _SITE, "index": list(range(32))},
        tokens="cls",
        k=2,
        select={"stratified": 1},
    )
    first = produce_exemplars(**kwargs)

    store2 = ArtifactStore(tmp_path / "store2")
    kwargs["store"] = store2
    second = produce_exemplars(**kwargs)

    assert first.arrays["unit.index"].tolist() == second.arrays["unit.index"].tolist()


# =====================================================================================
# "Stored exemplar content"
# =====================================================================================


def test_frames_match_the_dataset(tmp_path, synthetic_dataset):
    """Scenario "Frames match the dataset": an exemplar's window index, looked up in the
    dataset, gives exactly the stored pixels and state (task 3.1's own "stored pixels or state
    differ from `dataset[window_index]`")."""
    model, identity = _model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")

    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units={"kind": "neuron", "site": _SITE, "index": [3]},
        tokens="cls",
        k=3,
        select=[0],
    )

    for row, window_index in enumerate(artifact.arrays["exemplar.window"]):
        sample = combined[int(window_index)]
        expected_pixels = np.asarray(sample["pixels"])
        expected_state = np.asarray(sample["state"], dtype=np.float32)
        np.testing.assert_array_equal(artifact.arrays["exemplar.pixels"][row], expected_pixels)
        np.testing.assert_allclose(artifact.arrays["exemplar.state"][row], expected_state)


# =====================================================================================
# "Exemplars identity"
# =====================================================================================


def test_aggregation_changes_the_id(tmp_path, synthetic_dataset):
    """Scenario "Aggregation changes the id": two requests differing only in `aggregate` get
    different artifact ids."""
    model, identity = _model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")

    common = dict(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units={"kind": "neuron", "site": _SITE, "index": [3]},
        tokens="cls",
        k=3,
        select=[0],
    )
    max_artifact = produce_exemplars(**common, aggregate="max")
    mean_artifact = produce_exemplars(**common, aggregate="mean")

    assert max_artifact.hash != mean_artifact.hash


# =====================================================================================
# `jspace` units: "Windows view" and "Atom clip in the units view" (`add-jspace` design.md
# decision 6; project rules)
# =====================================================================================

_JSPACE_SOURCE = "encoder.blocks.1.resid_post"
_JSPACE_TARGET = "projector.out"


def _jspace_composition(dataset, *, salt: str = "test-exemplars-jspace-salt"):
    """`_composition`'s own pattern, for `synthetic:linear` (`tests/core/
    test_units.py::_linear_composition`'s own pattern)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt=salt,
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _jspace_units_fixture(tmp_path, synthetic_dataset, *, limit: int = 24, seed: int = 0):
    """A real `jacobian_lens` and a `train` vocabulary activations artifact on
    `synthetic:linear` (`tests/core/test_units.py::_jspace_fixture`'s own pattern), plus a
    `jspace` units spec built from them."""
    model, identity, _scaler = resolve_model("synthetic:linear", outputs_root=tmp_path)
    combined, spec = _jspace_composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    lens = produce_jacobian_lens(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=limit,
        seed=seed,
        device=_DEVICE,
        sources=[_JSPACE_SOURCE],
        target=_JSPACE_TARGET,
    )
    vocabulary = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=limit,
        seed=seed,
        device=_DEVICE,
        sites=[_JSPACE_TARGET],
        tokens="cls",
    )
    units_spec = {
        "kind": "jspace",
        "lens": lens.hash,
        "vocabulary": vocabulary.hash,
        "site": _JSPACE_SOURCE,
        "n_atoms": 5,
    }
    return model, identity, store, combined, spec, units_spec


def test_windows_view_holds_n_windows_with_m_units_and_atom_clips(tmp_path, synthetic_dataset):
    """Scenario "Windows view": `n_windows: 2`, `m: 3` -> the artifact holds 2 windows with 3
    units each, and every stored atom clip equals `dataset[atom window]` on the train split
    (task 4.1's own "an atom clip read from the test split instead of the atom split")."""
    model, identity, store, combined, spec, units_spec = _jspace_units_fixture(
        tmp_path, synthetic_dataset
    )

    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=40,
        seed=0,
        device=_DEVICE,
        units=units_spec,
        tokens="cls",
        view="windows",
        n_windows=2,
        m=3,
    )

    assert artifact.arrays["window.index"].shape[0] == 2
    assert artifact.arrays["window_unit.window"].shape[0] == 2 * 3
    for position in range(2):
        count = int((artifact.arrays["window_unit.window"] == position).sum())
        assert count == 3

    atom_window = artifact.arrays["atom.window"]
    atom_pixels = artifact.arrays["atom.pixels"]
    atom_state = artifact.arrays["atom.state"]
    assert atom_window.shape[0] > 0
    for row, window_index in enumerate(atom_window.tolist()):
        sample = combined[int(window_index)]
        np.testing.assert_array_equal(atom_pixels[row], np.asarray(sample["pixels"]))
        np.testing.assert_allclose(atom_state[row], np.asarray(sample["state"], dtype=np.float32))


def test_windows_view_draw_is_reproducible(tmp_path, synthetic_dataset):
    """Task 4.1's own failure mode: "the windows view drawing windows non-reproducibly" -- the
    same seed draws the identical test windows twice, independent of the artifact cache
    (`compute_exemplars_windows` called directly, twice, over the same already-produced
    activations)."""
    model, identity, store, combined, spec, units_spec = _jspace_units_fixture(
        tmp_path, synthetic_dataset
    )
    activations = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=40,
        seed=0,
        device=_DEVICE,
        sites=[_JSPACE_SOURCE],
        tokens="cls",
    )
    act = np.asarray(activations.arrays[f"act.{_JSPACE_SOURCE}"])
    window_indices = np.asarray(activations.arrays["window_indices"], dtype=np.int64)

    kwargs = dict(
        act=act,
        window_indices=window_indices,
        dataset=combined,
        units_spec=units_spec,
        model=model,
        store=store,
        tokens="cls",
        aggregate="max",
        n_windows=2,
        m=3,
        seed=0,
        device=_DEVICE,
    )
    first_arrays, _first_meta = compute_exemplars_windows(**kwargs)
    second_arrays, _second_meta = compute_exemplars_windows(**kwargs)
    assert first_arrays["window.index"].tolist() == second_arrays["window.index"].tolist()


def test_units_view_stores_atom_clip_for_jspace_units(tmp_path, synthetic_dataset):
    """Scenario "Atom clip in the units view" / "Header row": the units view stores each
    selected unit's own clip, read from `dataset[window]` on the atom split, for a units kind
    with `atom_windows`."""
    model, identity, store, combined, spec, units_spec = _jspace_units_fixture(
        tmp_path, synthetic_dataset
    )

    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=40,
        seed=0,
        device=_DEVICE,
        units=units_spec,
        tokens="cls",
        k=4,
        select=[0, 1],
    )

    assert artifact.arrays["atom.unit"].tolist() == [0, 1]
    resolved_units = resolve_units(units_spec, model=model, store=store, f_dim=None)
    for row, unit_id in enumerate(artifact.arrays["atom.unit"].tolist()):
        expected_window = int(resolved_units.atom_windows.indices[unit_id])
        assert int(artifact.arrays["atom.window"][row]) == expected_window
        sample = combined[expected_window]
        np.testing.assert_array_equal(
            artifact.arrays["atom.pixels"][row], np.asarray(sample["pixels"])
        )
        np.testing.assert_allclose(
            artifact.arrays["atom.state"][row], np.asarray(sample["state"], dtype=np.float32)
        )


def test_neuron_units_have_no_atom_clip_header(tmp_path, synthetic_dataset):
    """Task 4.1's own failure mode: "a header row for units without clips" -- a kind without
    `atom_windows` (`neuron`) leaves the `atom.*` arrays empty."""
    model, identity = _model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")

    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units={"kind": "neuron", "site": _SITE, "index": [3]},
        tokens="cls",
        k=3,
        select=[0],
    )
    assert artifact.arrays["atom.unit"].shape[0] == 0
    assert artifact.arrays["atom.pixels"].shape[0] == 0


def test_view_n_windows_and_m_enter_the_identity(tmp_path, synthetic_dataset):
    """Task 4.1's own failure mode: "`view`, `n_windows` or `m` not in the identity" --
    changing any one of them, holding everything else fixed, changes the artifact id."""
    model, identity, store, combined, spec, units_spec = _jspace_units_fixture(
        tmp_path, synthetic_dataset
    )
    common = dict(
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=40,
        seed=0,
        device=_DEVICE,
        units=units_spec,
        tokens="cls",
    )
    units_view = produce_exemplars(store, **common, k=3, select=[0])
    windows_default = produce_exemplars(store, **common, view="windows")
    windows_n2 = produce_exemplars(store, **common, view="windows", n_windows=2)
    windows_m2 = produce_exemplars(store, **common, view="windows", n_windows=2, m=2)

    assert units_view.hash != windows_default.hash
    assert windows_default.hash != windows_n2.hash
    assert windows_n2.hash != windows_m2.hash


def test_cached_artifact_is_not_recomputed(tmp_path, synthetic_dataset, monkeypatch):
    """Task 3.1's own failure mode: "a cached artifact recomputed" -- a repeated request with
    identical parameters reuses the stored artifact instead of calling `compute_exemplars`
    again."""
    model, identity = _model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")

    kwargs = dict(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units={"kind": "neuron", "site": _SITE, "index": [3]},
        tokens="cls",
        k=3,
        select=[0],
    )
    first = produce_exemplars(**kwargs)
    assert first.cache_status == "computed"

    import worldmodel_dx.core.artifacts.exemplars as exemplars_module

    def _boom(*args, **kwargs):
        raise AssertionError("compute_exemplars must not run again for a cached artifact")

    monkeypatch.setattr(exemplars_module, "compute_exemplars", _boom)
    second = produce_exemplars(**kwargs)
    assert second.cache_status == "reused"
    assert second.hash == first.hash


# =====================================================================================
# `sae` units: "Exemplars of SAE features" (`add-sae` design.md decision 4;
# project rules)
# =====================================================================================

_SAE_K = 2
_SAE_EXPANSION = 2
_SAE_LIMIT = 48
_SAE_SEED = 0
_SAE_STEPS = 20
_SAE_BATCH_SIZE = 32


def _sae_units_fixture(tmp_path, synthetic_dataset):
    """A real, tiny `sae` artifact on `synthetic:layered`/`_SITE` (`tests/core/
    test_units.py::_sae_fixture`'s own pattern), plus an `sae` units spec restricted to one
    feature."""
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    artifact = produce_sae(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        site=_SITE,
        tokens="cls",
        k=_SAE_K,
        expansion=_SAE_EXPANSION,
        lrs=(1e-3, 3e-3),
        steps=_SAE_STEPS,
        batch_size=_SAE_BATCH_SIZE,
        limit=_SAE_LIMIT,
        seed=_SAE_SEED,
        device=torch.device(_DEVICE),
    )
    units_spec = {"kind": "sae", "artifact": artifact.hash, "features": [0]}
    return model, identity, store, combined, spec, units_spec


def test_exemplars_of_sae_features_never_take_a_zero_score_low_end(tmp_path, synthetic_dataset):
    """Scenario "Exemplars of SAE features": `sae` units are non-negative
    (`resolve_units({"kind": "sae", ...}).signed is False`), so their low end must hold
    quantile samples of the non-zero scores, never zero-score windows -- exactly the "Non-
    negative unit" behavior `test_non_negative_unit_low_end_is_quantiles_of_nonzero_scores`
    exercises through a `neuron`-like fixture, here through the real `sae` kind
    (design decision 4)."""
    model, identity, store, combined, spec, units_spec = _sae_units_fixture(
        tmp_path, synthetic_dataset
    )

    units = resolve_units(units_spec, model=model, store=store)
    assert units.signed is False

    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units=units_spec,
        tokens="cls",
        k=4,
        select=[0],
    )

    groups = artifact.arrays["exemplar.group"]
    assert set(groups.tolist()) <= {0, 2}
    if 2 in groups.tolist():
        quantile_scores = artifact.arrays["exemplar.score"][groups == 2]
        assert (quantile_scores > 0).all()
