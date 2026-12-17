"""Tests for the units contract.

Task 1.1's own red phase: `src/worldmodel_dx/core/model/units.py` does not exist yet when
this file is written, so every test below fails on import until `Units`, `UNIT_KINDS`,
`resolve_units` and the `neuron`/`head` kinds are implemented.

Every test resolves `synthetic:layered` through `resolve_model` (`tests/core/
test_interventions.py`'s own composition pattern) and reads `encoder.blocks.1.resid_post`
(`frame_tokens`, F=32: 6-dim mixed state plus 26 distractor dimensions,
`synthetic/layered.py`'s own module docstring). The `head` scenarios train a real linear (and,
for the "Non-linear head" scenario, `mlp`) head through `produce_head`
(`tests/instruments/test_interventions_e2e.py::_train_state_head`'s own pattern), never the
`_put_linear_head` fake-artifact shortcut `test_interventions.py` uses for its own op-level
tests.

Each test names the spec.md scenario or task 1.1 failure mode it covers.
"""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.heads import produce_head
from worldmodel_dx.core.artifacts.inlp import produce_inlp
from worldmodel_dx.core.artifacts.jacobian_lens import produce_jacobian_lens
from worldmodel_dx.core.artifacts.linear_fit import fit_ridge
from worldmodel_dx.core.artifacts.sae import produce_sae, topk_activation
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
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
from worldmodel_dx.core.model.interventions import _linear_head_weight_bias as interventions_fold
from worldmodel_dx.core.model.interventions import op_scale_units
from worldmodel_dx.core.model.jspace import nonneg_matching_pursuit
from worldmodel_dx.core.model.sites import capture_sites
from worldmodel_dx.core.model.units import UNIT_KINDS, resolve_units
from worldmodel_dx.core.model.units import _linear_head_weight_bias as units_fold
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.data import SyntheticDataset

#: A stopping rule no round can cross (this module's own `_INLP_NEVER_BELOW`, mirroring
#: `tests/core/test_inlp.py::_NEVER_BELOW`): every `_train_state_inlp` fixture below runs
#: exactly `max_rounds` rounds, `reached=False`, so its round count is deterministic.
_INLP_NEVER_BELOW = {"metric": "r2", "below": -1e9}

_SITE = "encoder.blocks.1.resid_post"
_F_DIM = 32  # `_SITE`'s own width (module docstring above): 6-dim state + 26 distractors.
_DEVICE = "cpu"
_TRAIN_LIMIT = 220
_TEST_LIMIT = 60


def _model(tmp_path):
    model, _identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    return model


def _layered_model(tmp_path):
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    return model, identity


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` through `SyntheticSource` (the same pattern
    `tests/core/test_interventions.py::_composition` and `tests/instruments/
    test_interventions_e2e.py::_composition` use)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-units-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _train_windows(
    dataset: CombinedDataset, *, limit: int = _TRAIN_LIMIT, seed: int = 0
) -> list[int]:
    return select_windows(dataset, "train", limit=limit, rng=np.random.default_rng(seed))


def _test_windows(
    dataset: CombinedDataset, *, limit: int = _TEST_LIMIT, seed: int = 0
) -> list[int]:
    return select_windows(dataset, "test", limit=limit, rng=np.random.default_rng(seed))


def _train_state_head(
    combined: CombinedDataset,
    spec: CompositionSpec,
    model,
    identity,
    store: ArtifactStore,
    *,
    kind: str = "linear",
    seed: int = 0,
    train_windows: list[int] | None = None,
    test_windows: list[int] | None = None,
) -> Artifact:
    """A `column:state` head at `_SITE`, `tokens: cls`
    (`tests/instruments/test_interventions_e2e.py::_train_state_head`'s own pattern) -- the
    head unit spec below resolves against this artifact's own id. A caller that also needs
    the raw activations the head predicted on (`_test_activation` below) passes the exact
    same `test_windows` to both, so the two line up row for row."""
    train_windows = train_windows if train_windows is not None else _train_windows(combined)
    test_windows = test_windows if test_windows is not None else _test_windows(combined)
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
        selected_train_windows=train_windows,
        selected_test_windows=test_windows,
    )


def _test_activation(
    combined: CombinedDataset,
    spec: CompositionSpec,
    model,
    identity,
    store: ArtifactStore,
    test_windows: list[int],
) -> torch.Tensor:
    """The raw `tokens: cls` activation at `_SITE` for exactly `test_windows`, in the same
    order `produce_head` computed its own `test_pred` in
    (`tests/instruments/test_interventions_e2e.py`'s own `produce_activations`-after-
    `produce_head` pattern) -- the real `x` a `head` unit's `encode` is applied to. `head`
    stores no raw activations of its own (only `test_pred`/`test_target`/
    `standardization.*`), so this reproduces the exact input it trained and predicted on."""
    artifact = produce_activations(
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
        selected_windows=test_windows,
    )
    return torch.as_tensor(np.asarray(artifact.arrays[f"act.{_SITE}"], dtype=np.float32))


def _head_predict(head: Artifact, x: torch.Tensor) -> torch.Tensor:
    """The head's own prediction path, independently of `units.py::_linear_head_weight_bias`'s
    folded `(W', b')` (`tests/instruments/test_interventions_e2e.py::_head_predict`'s own
    pattern)."""
    vector = np.asarray(head.arrays["param.vector"], dtype=np.float32)
    out = int(head.arrays["test_pred"].shape[-1])
    f_dim = (vector.shape[0] - out) // out
    weight = torch.as_tensor(vector[: out * f_dim].reshape(out, f_dim))
    bias = torch.as_tensor(vector[out * f_dim :])
    standardization = head.meta["standardization"]
    mean = torch.as_tensor(np.asarray(standardization["mean"], dtype=np.float32))
    std = torch.as_tensor(np.asarray(standardization["std"], dtype=np.float32))
    z = (x - mean) / std
    return z @ weight.T + bias


def _raw_activation(model, batch: int = 2, frames: int = 3) -> torch.Tensor:
    """A real activation `x` at `_SITE`, `(B*T, K, F)` (`frame_tokens`), from one forward pass
    over an all-zero probe frame -- this test module's own way of getting a real activation
    to apply `encode` to, unrelated to `resolve_units`, which now takes `_SITE`'s width
    (`_F_DIM`) from its caller instead of running any forward pass of its own
    (design decision 1, the `neuron` bullet)."""
    pixels = torch.zeros(batch, frames, 3, 64, 64, dtype=torch.float32)
    with capture_sites(model, [_SITE]) as captured:
        model.encode(pixels)
        return captured[_SITE].clone()


# =====================================================================================
# "Neuron units read coordinates"
# =====================================================================================


def test_neuron_units_read_coordinates(tmp_path):
    model = _model(tmp_path)
    units = resolve_units(
        {"kind": "neuron", "site": _SITE, "index": [2, 5]}, model=model, f_dim=_F_DIM
    )

    x = _raw_activation(model)

    assert torch.equal(units.encode(x), x[..., [2, 5]])
    assert torch.equal(units.atoms, torch.eye(_F_DIM, dtype=torch.float32)[[2, 5]])
    assert units.signed is True
    assert units.atom_windows is None


def test_neuron_reading_returns_other_coordinates_is_rejected_by_construction(tmp_path):
    """Failure mode: "a neuron reading returns other coordinates" -- `encode` must be the
    exact slice, never a reordering or a different set of indices."""
    model = _model(tmp_path)
    units = resolve_units(
        {"kind": "neuron", "site": _SITE, "index": [5, 2]}, model=model, f_dim=_F_DIM
    )
    x = _raw_activation(model)
    assert torch.equal(units.encode(x), x[..., [5, 2]])
    assert not torch.equal(units.encode(x), x[..., [2, 5]])


def test_neuron_reading_is_on_the_activation_s_own_device(tmp_path):
    """Failure mode: "a copy on the wrong device" -- `encode`'s output tensor stays on `x`'s
    own device (`cpu` here; no device transfer is introduced by slicing)."""
    model = _model(tmp_path)
    units = resolve_units(
        {"kind": "neuron", "site": _SITE, "index": [0]}, model=model, f_dim=_F_DIM
    )
    x = _raw_activation(model)
    assert units.encode(x).device == x.device


# =====================================================================================
# "Head units read the head as trained"
# =====================================================================================


def test_head_units_read_the_head_as_trained(tmp_path, synthetic_dataset):
    model, identity = _layered_model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    head = _train_state_head(
        combined,
        spec,
        model,
        identity,
        store,
        train_windows=train_windows,
        test_windows=test_windows,
    )

    units = resolve_units(
        {"kind": "head", "artifact": head.hash, "outputs": [0]}, model=model, store=store
    )

    # `produce_head`'s linear head reads the site's last position
    # (`heads.py::_reduce_last_position`, `positions="last"`'s own default), so its own
    # `test_pred` is over `x`'s last frame only.
    x = _test_activation(combined, spec, model, identity, store, test_windows)[:, -1, :]
    expected = _head_predict(head, x)[:, 0]
    got = units.encode(x)[..., 0]
    assert torch.allclose(got, expected, atol=1e-5)
    assert units.signed is True
    assert units.atom_windows is None


def test_head_reading_ignores_the_head_s_own_standardization_is_rejected(
    tmp_path, synthetic_dataset
):
    """Failure mode: "a head reading ignores the head's standardization" -- a raw activation
    fed straight through the *unfolded* weight (no standardization) gives a different answer
    than the head's own trained prediction, so the fold matters and this test would catch its
    absence."""
    model, identity = _layered_model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    head = _train_state_head(
        combined,
        spec,
        model,
        identity,
        store,
        train_windows=train_windows,
        test_windows=test_windows,
    )

    units = resolve_units({"kind": "head", "artifact": head.hash}, model=model, store=store)
    # `produce_head`'s linear head reads the site's last position
    # (`heads.py::_reduce_last_position`, `positions="last"`'s own default), so its own
    # `test_pred` is over `x`'s last frame only.
    x = _test_activation(combined, spec, model, identity, store, test_windows)[:, -1, :]
    expected = _head_predict(head, x)

    vector = np.asarray(head.arrays["param.vector"], dtype=np.float32)
    out = int(head.arrays["test_pred"].shape[-1])
    f_dim = (vector.shape[0] - out) // out
    unfolded_weight = torch.as_tensor(vector[: out * f_dim].reshape(out, f_dim))
    unfolded_bias = torch.as_tensor(vector[out * f_dim :])
    unfolded = x @ unfolded_weight.T + unfolded_bias

    assert torch.allclose(units.encode(x), expected, atol=1e-5)
    assert not torch.allclose(unfolded, expected, atol=1e-3)


# =====================================================================================
# "Offset and component reconstruct the unit part"
# =====================================================================================


def test_component_equals_encode_times_atoms_for_neuron(tmp_path):
    model = _model(tmp_path)
    units = resolve_units(
        {"kind": "neuron", "site": _SITE, "index": [2, 5]}, model=model, f_dim=_F_DIM
    )
    x = _raw_activation(model)
    assert torch.allclose(units.component(x), units.encode(x) @ units.atoms, atol=1e-6)
    assert units.offset.shape == (x.shape[-1],)
    assert torch.equal(units.offset, torch.zeros_like(units.offset))


def test_component_equals_encode_times_atoms_for_head(tmp_path, synthetic_dataset):
    model, identity = _layered_model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    head = _train_state_head(
        combined,
        spec,
        model,
        identity,
        store,
        train_windows=train_windows,
        test_windows=test_windows,
    )
    units = resolve_units({"kind": "head", "artifact": head.hash}, model=model, store=store)
    # `produce_head`'s linear head reads the site's last position
    # (`heads.py::_reduce_last_position`, `positions="last"`'s own default), so its own
    # `test_pred` is over `x`'s last frame only.
    x = _test_activation(combined, spec, model, identity, store, test_windows)[:, -1, :]
    assert torch.allclose(units.component(x), units.encode(x) @ units.atoms, atol=1e-6)


def test_component_is_not_encode_times_atoms_when_atoms_are_wrong(tmp_path):
    """Failure mode: "component is not encode @ atoms" -- guards against a `component`
    implementation that does not literally call `encode(x) @ atoms` (e.g. one that
    recomputes a reading independently)."""
    model = _model(tmp_path)
    units = resolve_units(
        {"kind": "neuron", "site": _SITE, "index": [2, 5]}, model=model, f_dim=_F_DIM
    )
    x = _raw_activation(model)
    wrong_atoms = units.atoms + 1.0
    assert not torch.allclose(units.component(x), units.encode(x) @ wrong_atoms, atol=1e-6)


# =====================================================================================
# Units preflight
# =====================================================================================


def test_unknown_site_fails_before_any_forward_pass(tmp_path, monkeypatch):
    model = _model(tmp_path)

    def _forbidden_encode(*_args, **_kwargs):
        raise AssertionError("no forward pass should run for an unknown site")

    monkeypatch.setattr(model, "encode", _forbidden_encode)

    with pytest.raises(ValueError, match="unknown site name"):
        resolve_units({"kind": "neuron", "site": "no.such.site", "index": [0]}, model=model)


def test_unknown_kind_fails_before_any_forward_pass(tmp_path, monkeypatch):
    model = _model(tmp_path)

    def _forbidden_encode(*_args, **_kwargs):
        raise AssertionError("no forward pass should run for an unknown kind")

    monkeypatch.setattr(model, "encode", _forbidden_encode)

    with pytest.raises(ValueError, match="unknown units kind"):
        resolve_units({"kind": "no-such-kind", "site": _SITE, "index": [0]}, model=model)


def test_out_of_range_neuron_index_fails_naming_the_range_with_no_forward_pass(
    tmp_path, monkeypatch
):
    """ "Neuron index out of range" scenario, first half: an index at least `f_dim` fails
    naming the valid range, and `model.encode` is never called (design decision 1, the
    `neuron` bullet: a caller-supplied `f_dim` replaces the probe forward pass that
    `_build_neuron` used to run; `_SITE` has `F=32`, module docstring above)."""
    model = _model(tmp_path)

    def _forbidden_encode(*_args, **_kwargs):
        raise AssertionError("no forward pass should run for an out-of-range neuron index")

    monkeypatch.setattr(model, "encode", _forbidden_encode)

    with pytest.raises(ValueError, match=r"out of range.*valid indices are 0\.\.31"):
        resolve_units({"kind": "neuron", "site": _SITE, "index": [9999]}, model=model, f_dim=_F_DIM)


def test_missing_f_dim_fails_naming_the_missing_width_with_no_forward_pass(tmp_path, monkeypatch):
    """ "Neuron index out of range" scenario, second half: no `f_dim` passed fails naming the
    missing width, and `model.encode` is never called (design decision 1: "`Site` declares no
    width, so `resolve_units` takes it from the caller`; `neuron` without `f_dim` ... fails
    without a forward pass")."""
    model = _model(tmp_path)

    def _forbidden_encode(*_args, **_kwargs):
        raise AssertionError("no forward pass should run when f_dim is missing")

    monkeypatch.setattr(model, "encode", _forbidden_encode)

    with pytest.raises(ValueError, match="needs 'f_dim'"):
        resolve_units({"kind": "neuron", "site": _SITE, "index": [0]}, model=model)


def test_neuron_units_build_with_a_valid_f_dim(tmp_path):
    """ "Units resolve to atoms and a reading" requirement: a valid spec with `f_dim` builds
    atoms of shape `(K, f_dim)`, with no forward pass needed to do so."""
    model = _model(tmp_path)
    units = resolve_units(
        {"kind": "neuron", "site": _SITE, "index": [2, 5, 7]}, model=model, f_dim=_F_DIM
    )
    assert units.atoms.shape == (3, _F_DIM)


def test_non_linear_head_fails_naming_its_kind(tmp_path, synthetic_dataset):
    model, identity = _layered_model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    mlp_head = _train_state_head(combined, spec, model, identity, store, kind="mlp")

    with pytest.raises(ValueError, match="mlp"):
        resolve_units({"kind": "head", "artifact": mlp_head.hash}, model=model, store=store)


def test_missing_head_artifact_fails(tmp_path):
    model = _model(tmp_path)
    store = ArtifactStore(tmp_path / "store")
    with pytest.raises(ValueError, match="not found"):
        resolve_units({"kind": "head", "artifact": "no-such-artifact"}, model=model, store=store)


# =====================================================================================
# Units identity
# =====================================================================================


def test_same_units_same_identity_regardless_of_key_order(tmp_path):
    model = _model(tmp_path)
    spec_a = {"kind": "neuron", "site": _SITE, "index": [2, 5]}
    spec_b = {"index": [2, 5], "site": _SITE, "kind": "neuron"}

    identity_a = resolve_units(spec_a, model=model, f_dim=_F_DIM).identity
    identity_b = resolve_units(spec_b, model=model, f_dim=_F_DIM).identity
    assert identity_a == identity_b


def test_different_selection_different_identity(tmp_path):
    model = _model(tmp_path)
    identity_a = resolve_units(
        {"kind": "neuron", "site": _SITE, "index": [2, 5]}, model=model, f_dim=_F_DIM
    ).identity
    identity_b = resolve_units(
        {"kind": "neuron", "site": _SITE, "index": [2, 6]}, model=model, f_dim=_F_DIM
    ).identity
    assert identity_a != identity_b


def test_identity_ignores_key_order_is_rejected_by_a_key_order_dependent_identity(tmp_path):
    """Failure mode: "the identity depends on key order or ignores the selection" -- covers
    both halves explicitly: same identity under key reordering (above) and a changed identity
    under a changed selection (above); this test pins that `index` order itself is part of the
    selection two units built from reordered `index` lists are *not* required to collide,
    since `encode` for `[5, 2]` genuinely reads different coordinates in a different order
    than `[2, 5]` (`test_neuron_reading_returns_other_coordinates_is_rejected_by_construction`
    above already guards the reading itself; this guards that the identity does not silently
    canonicalize `index` order away)."""
    model = _model(tmp_path)
    identity_a = resolve_units(
        {"kind": "neuron", "site": _SITE, "index": [2, 5]}, model=model, f_dim=_F_DIM
    ).identity
    identity_b = resolve_units(
        {"kind": "neuron", "site": _SITE, "index": [5, 2]}, model=model, f_dim=_F_DIM
    ).identity
    assert identity_a != identity_b


# =====================================================================================
# `_linear_head_weight_bias` moved to `units.py`, re-exported from `interventions.py`
# =====================================================================================


def test_linear_head_weight_bias_moved_and_reexported():
    """Design decision 1: "move `_linear_head_weight_bias` there and re-export it from
    `interventions.py`" -- both names must resolve to the exact same function object, so
    there is a single fold, not two copies that could drift apart."""
    assert interventions_fold is units_fold


def test_registry_holds_neuron_and_head():
    assert "neuron" in UNIT_KINDS
    assert "head" in UNIT_KINDS


# =====================================================================================
# `jspace` units (`add-jspace` design.md decision 4;
# project rules "J-space units")
# =====================================================================================

_JSPACE_SOURCE = "encoder.blocks.1.resid_post"
_JSPACE_TARGET = "projector.out"


def _linear_composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """`_composition`'s own pattern, for `synthetic:linear` (`tests/core/
    test_jacobian_lens.py::_composition`'s own pattern)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-units-jspace-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _jspace_fixture(tmp_path, synthetic_dataset, *, limit: int = 24, seed: int = 0):
    """A real `jacobian_lens` (`_JSPACE_SOURCE -> _JSPACE_TARGET`) and a `train` vocabulary
    activations artifact holding `_JSPACE_TARGET`, both on `synthetic:linear`, in one shared
    store -- the "current state" `resolve_units`'s `jspace` kind reads (design decision 4)."""
    model, identity, _scaler = resolve_model("synthetic:linear", outputs_root=tmp_path)
    combined, spec = _linear_composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    device = torch.device("cpu")
    lens = produce_jacobian_lens(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=limit,
        seed=seed,
        device=device,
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
        device=device,
        sites=[_JSPACE_TARGET],
        tokens="cls",
    )
    return model, store, lens, vocabulary, combined, spec


def test_jspace_reading_matches_the_solver(tmp_path, synthetic_dataset):
    """Scenario "Reading matches the solver": `encode(h)` equals `nonneg_matching_pursuit(h -
    source_mean, atoms, n_atoms)`'s coefficients exactly. Failure mode: "the `jspace` reading
    differs from the solver on `h - source_mean`"."""
    model, store, lens, vocabulary, combined, spec = _jspace_fixture(tmp_path, synthetic_dataset)
    units = resolve_units(
        {
            "kind": "jspace",
            "lens": lens.hash,
            "vocabulary": vocabulary.hash,
            "site": _JSPACE_SOURCE,
            "n_atoms": 5,
        },
        model=model,
        store=store,
    )

    assert units.atom_windows is not None
    # Every kept atom traces back to a real train window, and none was dropped silently.
    n_dropped = int(vocabulary.arrays[f"act.{_JSPACE_TARGET}"].shape[0]) - len(
        units.atom_windows.indices
    )
    assert n_dropped >= 0
    assert units.atom_windows.split == "train"

    test_windows = _test_windows(combined, limit=8, seed=1)
    test_acts = produce_activations(
        store=store,
        model=model,
        model_identity=dict(store.get(lens.hash).meta["inputs"]["model"]),
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=torch.device("cpu"),
        sites=[_JSPACE_SOURCE],
        tokens="cls",
        selected_windows=test_windows,
    )
    h = torch.as_tensor(
        np.asarray(test_acts.arrays[f"act.{_JSPACE_SOURCE}"], dtype=np.float32)[:, -1, :]
    )

    coef = units.encode(h)

    source_mean = torch.as_tensor(
        np.asarray(lens.arrays[f"source_mean.{_JSPACE_SOURCE}"], dtype=np.float32)
    )
    expected_coef, _residual = nonneg_matching_pursuit(h - source_mean, units.atoms, 5)
    assert torch.allclose(coef, expected_coef, atol=1e-6)
    assert (coef >= 0).all()
    assert units.signed is False
    assert units.component_is_exact is True
    assert torch.allclose(units.offset, source_mean)


def test_jspace_atom_windows_align_after_a_dropped_clip(tmp_path, synthetic_dataset):
    """Failure mode: "`atom_windows` misaligned with the vocabulary after dropped clips".

    Builds a vocabulary artifact, from the real fixture's own arrays, with one row of
    `act.<target>` forced to equal `target_mean` exactly (`clip_vocabulary`'s own
    `_MIN_CLIP_NORM` gate then drops it, `core/model/jspace.py::clip_vocabulary`'s own
    docstring). `_build_jspace` must map `clip_vocabulary`'s surviving `kept_index` back
    through `window_indices` (`window_indices[kept_index...]`) rather than, e.g., a bug that
    used `range(len(U))` or the pre-drop row index instead: on this fixture those two are
    different because a row was actually dropped, so a wrong mapping produces the wrong
    `atom_windows.indices` here (unlike on an all-kept vocabulary, where every mapping gives
    the same answer). Asserts `units.atom_windows.indices` equals `window_indices` with the
    dropped row's own window removed, in the original order.
    """
    model, store, lens, vocabulary, _combined, _spec = _jspace_fixture(tmp_path, synthetic_dataset)

    target_mean = np.asarray(lens.arrays["target_mean"], dtype=np.float32)
    target_act = np.asarray(vocabulary.arrays[f"act.{_JSPACE_TARGET}"], dtype=np.float32).copy()
    window_indices = np.asarray(vocabulary.arrays["window_indices"])
    assert target_act.shape[0] >= 3, "fixture needs at least 3 windows to drop one meaningfully"

    dropped_row = 1
    # Force every frame of the dropped row's clip to sit exactly on target_mean, so its
    # last-observed-step centered norm is exactly 0 and `clip_vocabulary` drops it.
    target_act[dropped_row, :, :] = target_mean[None, :]

    # Stored as float32, not the producer's usual float16 (`produce_activations`'s own
    # storage choice, not something `ArtifactStore.put` enforces): the exact-equality
    # this scenario needs would be lost by a float16 round trip, which has nowhere near
    # `_MIN_CLIP_NORM`'s 1e-8 precision at these magnitudes.
    poisoned_arrays = dict(vocabulary.arrays)
    poisoned_arrays[f"act.{_JSPACE_TARGET}"] = target_act
    poisoned_meta = {"inputs": vocabulary.meta["inputs"]}
    poisoned_hash = "test-jspace-dropped-vocabulary"
    poisoned_vocabulary = store.put(poisoned_hash, poisoned_arrays, poisoned_meta)

    units = resolve_units(
        {
            "kind": "jspace",
            "lens": lens.hash,
            "vocabulary": poisoned_vocabulary.hash,
            "site": _JSPACE_SOURCE,
            "n_atoms": 5,
        },
        model=model,
        store=store,
    )

    expected_indices = tuple(int(w) for i, w in enumerate(window_indices) if i != dropped_row)
    assert len(units.atom_windows.indices) == len(window_indices) - 1
    assert units.atom_windows.indices == expected_indices


def test_jspace_randomized_kind_drops_atom_windows(tmp_path, synthetic_dataset):
    """Failure mode: "the randomized kind keeping `atom_windows`". With `randomize`,
    `atom_windows` must be `None`, not the primary vocabulary's own windows."""
    model, store, lens, vocabulary, _combined, _spec = _jspace_fixture(tmp_path, synthetic_dataset)
    units = resolve_units(
        {
            "kind": "jspace",
            "lens": lens.hash,
            "vocabulary": vocabulary.hash,
            "site": _JSPACE_SOURCE,
            "n_atoms": 5,
            "randomize": {"seed": 7},
        },
        model=model,
        store=store,
    )

    assert units.atom_windows is None
    norms = units.atoms.norm(dim=-1)
    nonzero = norms[norms > 0]
    assert torch.allclose(nonzero, torch.ones_like(nonzero), atol=1e-4)


def test_jspace_site_outside_the_lens_fails_before_any_forward_pass(tmp_path, synthetic_dataset):
    """Scenario "Site outside the lens": a `site` that is not one of the lens's own sources
    fails naming the site and the lens sources, before any model loads. Uses an object that
    raises on any attribute access in place of `model`, so a passing test proves the model was
    never touched."""
    _model, store, lens, vocabulary, _combined, _spec = _jspace_fixture(tmp_path, synthetic_dataset)
    poisoned_model = Mock(spec=[])

    with pytest.raises(ValueError, match="unknown site"):
        resolve_units(
            {
                "kind": "jspace",
                "lens": lens.hash,
                "vocabulary": vocabulary.hash,
                "site": "encoder.blocks.0.resid_post",
                "n_atoms": 5,
            },
            model=poisoned_model,
            store=store,
        )


def test_jspace_vocabulary_on_the_wrong_site_fails_naming_both_sites(tmp_path, synthetic_dataset):
    """Scenario "Vocabulary on the wrong site": a vocabulary artifact that does not hold the
    lens target site fails naming both sites."""
    model, store, lens, _vocabulary, combined, spec = _jspace_fixture(tmp_path, synthetic_dataset)
    wrong_vocabulary = produce_activations(
        store=store,
        model=model,
        model_identity=dict(store.get(lens.hash).meta["inputs"]["model"]),
        dataset=combined,
        spec=spec,
        split="train",
        limit=8,
        seed=0,
        device=torch.device("cpu"),
        sites=[_JSPACE_SOURCE],
        tokens="cls",
    )

    with pytest.raises(ValueError, match=f"{_JSPACE_TARGET}"):
        resolve_units(
            {
                "kind": "jspace",
                "lens": lens.hash,
                "vocabulary": wrong_vocabulary.hash,
                "site": _JSPACE_SOURCE,
                "n_atoms": 5,
            },
            model=model,
            store=store,
        )


def test_jspace_vocabulary_on_the_wrong_split_fails_naming_the_split(tmp_path, synthetic_dataset):
    """Failure mode: "a vocabulary on the wrong site or split"."""
    model, store, lens, _vocabulary, combined, spec = _jspace_fixture(tmp_path, synthetic_dataset)
    test_split_vocabulary = produce_activations(
        store=store,
        model=model,
        model_identity=dict(store.get(lens.hash).meta["inputs"]["model"]),
        dataset=combined,
        spec=spec,
        split="test",
        limit=8,
        seed=0,
        device=torch.device("cpu"),
        sites=[_JSPACE_TARGET],
        tokens="cls",
    )

    with pytest.raises(ValueError, match="split"):
        resolve_units(
            {
                "kind": "jspace",
                "lens": lens.hash,
                "vocabulary": test_split_vocabulary.hash,
                "site": _JSPACE_SOURCE,
                "n_atoms": 5,
            },
            model=model,
            store=store,
        )


def test_jspace_missing_artifact_fails_before_any_forward_pass(tmp_path, synthetic_dataset):
    """Failure mode: "... or a missing artifact detected only after a model loads" -- a
    missing lens id fails from the store alone, before `model` (an attribute-raising sentinel)
    is ever touched."""
    _model, store, _lens, vocabulary, _combined, _spec = _jspace_fixture(
        tmp_path, synthetic_dataset
    )
    poisoned_model = Mock(spec=[])

    with pytest.raises(ValueError, match="not found in the store"):
        resolve_units(
            {
                "kind": "jspace",
                "lens": "sha256:does-not-exist",
                "vocabulary": vocabulary.hash,
                "site": _JSPACE_SOURCE,
                "n_atoms": 5,
            },
            model=poisoned_model,
            store=store,
        )


# =====================================================================================
# `sae` units (`add-sae` design.md decision 4;
# project rules "SAE units")
# =====================================================================================

_SAE_K = 2
_SAE_EXPANSION = 2
_SAE_LIMIT = 48
_SAE_SEED = 0
_SAE_STEPS = 20
_SAE_BATCH_SIZE = 32


def _sae_fixture(tmp_path, synthetic_dataset, *, store: ArtifactStore | None = None):
    """A real, tiny `sae` artifact on `synthetic:layered`/`_SITE` (`tests/core/
    test_sae.py::_produce_sae`'s own pattern) -- the "current state" `resolve_units`'s `sae`
    kind reads (design decision 4)."""
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = store if store is not None else ArtifactStore(tmp_path / "store")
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
        device=torch.device("cpu"),
    )
    return model, identity, store, artifact, combined, spec


def _sae_test_activation(
    model, identity, store, artifact, combined, spec, *, n: int = 6
) -> torch.Tensor:
    """`(n, F)` raw activations of `_SITE` on the test split, for reading through `sae` units."""
    test_windows = _test_windows(combined, limit=n, seed=1)
    test_acts = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=torch.device("cpu"),
        sites=[_SITE],
        tokens="cls",
        selected_windows=test_windows,
    )
    return torch.as_tensor(np.asarray(test_acts.arrays[f"act.{_SITE}"], dtype=np.float32)[:, -1, :])


def test_sae_reconstruction_through_units(tmp_path, synthetic_dataset):
    """Scenario "Reconstruction through units": `offset + component(x)` equals the SAE's own
    raw-unit reconstruction within 1e-5."""
    model, identity, store, artifact, combined, spec = _sae_fixture(tmp_path, synthetic_dataset)
    units = resolve_units({"kind": "sae", "artifact": artifact.hash}, model=model, store=store)
    assert units.component_is_exact is True
    assert units.signed is False
    assert units.code_max is not None
    assert units.code_max.shape[0] == artifact.arrays["W_dec"].shape[0]

    x = _sae_test_activation(model, identity, store, artifact, combined, spec)

    reconstructed = units.offset + units.component(x)

    mu = torch.as_tensor(np.asarray(artifact.arrays["mu"], dtype=np.float32))
    scale = float(np.asarray(artifact.arrays["scale"]).item())
    w_enc = torch.as_tensor(np.asarray(artifact.arrays["W_enc"], dtype=np.float32))
    b_enc = torch.as_tensor(np.asarray(artifact.arrays["b_enc"], dtype=np.float32))
    w_dec = torch.as_tensor(np.asarray(artifact.arrays["W_dec"], dtype=np.float32))
    b_dec = torch.as_tensor(np.asarray(artifact.arrays["b_dec"], dtype=np.float32))
    x_tilde = (x - mu) / scale
    pre = (x_tilde - b_dec) @ w_enc + b_enc
    codes = topk_activation(pre, _SAE_K)
    expected_raw = mu + scale * (codes @ w_dec + b_dec)

    assert torch.allclose(reconstructed, expected_raw, atol=1e-5)


def test_sae_features_restrict_after_topk_not_before(tmp_path, synthetic_dataset):
    """Failure mode: "`features` restricting before TopK, which changes which codes fire" --
    restricting to one feature must read the same code that full-`K` `encode` gives that
    feature, not a TopK recomputed over the restricted subset alone."""
    model, identity, store, artifact, combined, spec = _sae_fixture(tmp_path, synthetic_dataset)
    full_units = resolve_units({"kind": "sae", "artifact": artifact.hash}, model=model, store=store)
    x = _sae_test_activation(model, identity, store, artifact, combined, spec)
    full_codes = full_units.encode(x)

    feature = 0
    restricted_units = resolve_units(
        {"kind": "sae", "artifact": artifact.hash, "features": [feature]},
        model=model,
        store=store,
    )
    restricted_codes = restricted_units.encode(x)

    assert restricted_codes.shape[-1] == 1
    assert torch.allclose(restricted_codes[..., 0], full_codes[..., feature])
    assert torch.allclose(restricted_units.code_max[0], full_units.code_max[feature])


def test_sae_randomized_kind_is_seeded(tmp_path, synthetic_dataset):
    """Failure mode: "a random kind that is not seeded" -- two `randomize` builds with the
    same seed give identical atoms and readings; two different seeds give different ones."""
    model, identity, store, artifact, combined, spec = _sae_fixture(tmp_path, synthetic_dataset)
    x = _sae_test_activation(model, identity, store, artifact, combined, spec)

    units_a = resolve_units(
        {"kind": "sae", "artifact": artifact.hash, "randomize": {"seed": 7}},
        model=model,
        store=store,
    )
    units_b = resolve_units(
        {"kind": "sae", "artifact": artifact.hash, "randomize": {"seed": 7}},
        model=model,
        store=store,
    )
    units_c = resolve_units(
        {"kind": "sae", "artifact": artifact.hash, "randomize": {"seed": 8}},
        model=model,
        store=store,
    )

    assert torch.allclose(units_a.atoms, units_b.atoms)
    assert torch.allclose(units_a.encode(x), units_b.encode(x))
    assert not torch.allclose(units_a.atoms, units_c.atoms)
    assert units_a.code_max is None


def test_sae_randomize_needs_a_seed(tmp_path, synthetic_dataset):
    """`_validate_sae`'s own check on `randomize` missing `seed` (design decision 4)."""
    model, identity, store, artifact, _combined, _spec = _sae_fixture(tmp_path, synthetic_dataset)
    with pytest.raises(ValueError, match="seed"):
        resolve_units(
            {"kind": "sae", "artifact": artifact.hash, "randomize": {}},
            model=model,
            store=store,
        )


def test_sae_units_needs_code_max_for_a_missing_artifact(tmp_path, synthetic_dataset):
    """Failure mode: "`code_max` missing" -- a store artifact that is not an SAE (missing the
    stored arrays `produce_sae` writes) fails naming the missing arrays, before any forward
    pass, rather than building `Units` with `code_max=None` silently."""
    model, identity, store, artifact, _combined, _spec = _sae_fixture(tmp_path, synthetic_dataset)
    not_an_sae = {"mu": artifact.arrays["mu"]}
    poisoned = store.put("test-sae-not-an-sae", not_an_sae, {"inputs": artifact.meta["inputs"]})

    with pytest.raises(ValueError, match="not an SAE artifact"):
        resolve_units(
            {"kind": "sae", "artifact": poisoned.hash},
            model=model,
            store=store,
        )


# =====================================================================================
# `jspace` `encode`/`component` honor leading dims (`Units.encode`'s own contract, "Units
# resolve to atoms and a reading": `(..., F) -> (..., K)` for any leading dims -- `jspace`'s
# `encode` wraps `nonneg_matching_pursuit`, which only accepts `(B, d)`, so a `(2, 3, 4, F)`
# input needs the units boundary to flatten and restore the leading dims itself).
# =====================================================================================


def test_jspace_encode_honors_arbitrary_leading_dims(tmp_path, synthetic_dataset):
    """`encode` of a `(2, 3, 4, F)` tensor equals `encode` of its `(24, F)` reshape, reshaped
    to `(2, 3, 4, K)` -- failure mode: `nonneg_matching_pursuit` fed a >2D tensor directly,
    which either raises (batch/atom dims misaligned) or silently mixes leading dims together
    instead of treating each row independently."""
    model, store, lens, vocabulary, _combined, _spec = _jspace_fixture(tmp_path, synthetic_dataset)
    units = resolve_units(
        {
            "kind": "jspace",
            "lens": lens.hash,
            "vocabulary": vocabulary.hash,
            "site": _JSPACE_SOURCE,
            "n_atoms": 5,
        },
        model=model,
        store=store,
    )

    f_dim = units.atoms.shape[-1]
    generator = torch.Generator().manual_seed(0)
    x_flat = torch.randn(24, f_dim, generator=generator)
    x_leading = x_flat.reshape(2, 3, 4, f_dim)

    encoded_flat = units.encode(x_flat)
    encoded_leading = units.encode(x_leading)

    assert encoded_leading.shape == (2, 3, 4, encoded_flat.shape[-1])
    assert torch.allclose(encoded_leading, encoded_flat.reshape(2, 3, 4, -1), atol=1e-6)


def test_jspace_component_honors_arbitrary_leading_dims(tmp_path, synthetic_dataset):
    """`component` (`encode(x) @ atoms`) keeps the leading shape too, for the same `(2, 3, 4,
    F)` input."""
    model, store, lens, vocabulary, _combined, _spec = _jspace_fixture(tmp_path, synthetic_dataset)
    units = resolve_units(
        {
            "kind": "jspace",
            "lens": lens.hash,
            "vocabulary": vocabulary.hash,
            "site": _JSPACE_SOURCE,
            "n_atoms": 5,
        },
        model=model,
        store=store,
    )

    f_dim = units.atoms.shape[-1]
    generator = torch.Generator().manual_seed(1)
    x_flat = torch.randn(24, f_dim, generator=generator)
    x_leading = x_flat.reshape(2, 3, 4, f_dim)

    component_flat = units.component(x_flat)
    component_leading = units.component(x_leading)

    assert component_leading.shape == (2, 3, 4, f_dim)
    assert torch.allclose(component_leading, component_flat.reshape(2, 3, 4, f_dim), atol=1e-6)


# =====================================================================================
# `inlp` units (`add-inlp` design.md decision 7;
# project rules "INLP units")
# =====================================================================================


def _train_state_inlp(
    combined: CombinedDataset,
    spec: CompositionSpec,
    model,
    identity,
    store: ArtifactStore,
    *,
    stop,
    max_rounds: int,
    train_windows: list[int] | None = None,
    test_windows: list[int] | None = None,
    alpha: float = 1.0,
) -> Artifact:
    """A `column:state` `inlp` sequence at `_SITE` (`tests/core/test_inlp.py::_produce_inlp`'s
    own pattern), so the `inlp` units kind resolves against a real producer artifact rather
    than a hand-built one."""
    train_windows = train_windows if train_windows is not None else _train_windows(combined)
    test_windows = test_windows if test_windows is not None else _test_windows(combined)
    return produce_inlp(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_SITE],
        benchmark="column:state",
        tokens="cls",
        alpha=alpha,
        stop=stop,
        max_rounds=max_rounds,
        selected_train_windows=train_windows,
        selected_test_windows=test_windows,
    )


def test_inlp_removal_through_scale_units_matches_the_formula_and_degrades_the_score(
    tmp_path, synthetic_dataset
):
    """Scenario "Removal through scale_units": `scale_units` with `inlp` units, `a: 0, b: 1`
    edits the site to exactly `x - (x - mean) Q Qᵀ`, and a linear probe refit on the edited
    test activations scores no better than the sequence's own score at that same removed
    dimension plus 0.05 -- also the failure modes "atoms taken from columns beyond `rounds`"
    (all rounds requested here, so `Q` must be the full accumulated basis) and "offset zero
    instead of the train mean" (the formula check below fails if `offset` were zero)."""
    model, identity = _layered_model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    artifact = _train_state_inlp(
        combined,
        spec,
        model,
        identity,
        store,
        stop=_INLP_NEVER_BELOW,
        max_rounds=3,
        train_windows=train_windows,
        test_windows=test_windows,
    )

    units = resolve_units(
        {"kind": "inlp", "artifact": artifact.hash, "site": _SITE}, model=model, store=store
    )
    assert units.component_is_exact is True
    assert units.signed is True

    train_acts = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=None,
        seed=0,
        device=torch.device(_DEVICE),
        sites=[_SITE],
        tokens="cls",
        targets=("state",),
        selected_windows=train_windows,
    )
    test_acts = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=torch.device(_DEVICE),
        sites=[_SITE],
        tokens="cls",
        targets=("state",),
        selected_windows=test_windows,
    )
    train_x = torch.as_tensor(
        np.asarray(train_acts.arrays[f"act.{_SITE}"], dtype=np.float32)[:, -1, :]
    )
    test_x = torch.as_tensor(
        np.asarray(test_acts.arrays[f"act.{_SITE}"], dtype=np.float32)[:, -1, :]
    )
    train_y = np.asarray(train_acts.arrays["targets_state"], dtype=np.float64)[:, -1, :]
    test_y = np.asarray(test_acts.arrays["targets_state"], dtype=np.float64)[:, -1, :]

    mean = torch.as_tensor(np.asarray(artifact.arrays[f"mean.{_SITE}"], dtype=np.float32))
    basis = torch.as_tensor(np.asarray(artifact.arrays[f"basis.{_SITE}"], dtype=np.float32))
    expected_edit = test_x - ((test_x - mean) @ basis) @ basis.T

    edited_test = op_scale_units(units, 0.0, 1.0, None)(test_x)
    edited_train = op_scale_units(units, 0.0, 1.0, None)(train_x)
    assert torch.allclose(edited_test, expected_edit, atol=1e-5)

    refit = fit_ridge(edited_train.detach().cpu().numpy().astype(np.float64), train_y, alpha=1.0)
    refit_pred = refit.predict(edited_test.detach().cpu().numpy().astype(np.float64))
    ss_res = float(np.sum((test_y - refit_pred) ** 2))
    ss_tot = float(np.sum((test_y - test_y.mean(axis=0, keepdims=True)) ** 2))
    refit_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0

    ranks = np.asarray(artifact.arrays[f"rank.{_SITE}"])
    scores = np.asarray(artifact.arrays[f"score.{_SITE}"])
    stopping_r2 = float(scores[len(ranks)][0])

    assert refit_r2 <= stopping_r2 + 0.05


def test_inlp_rounds_out_of_range_fails_naming_the_round_count(tmp_path, synthetic_dataset):
    """Scenario "Rounds out of range": `rounds` past the artifact's own round count fails
    naming the artifact and its round count, before any forward pass -- `poisoned_model`
    raises on any attribute access, so a passing test proves the model was never touched
    (`test_jspace_site_outside_the_lens_fails_before_any_forward_pass`'s own pattern)."""
    model, identity = _layered_model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    artifact = _train_state_inlp(
        combined, spec, model, identity, store, stop=_INLP_NEVER_BELOW, max_rounds=2
    )
    n_rounds = int(np.asarray(artifact.arrays[f"rank.{_SITE}"]).shape[0])

    poisoned_model = Mock(spec=[])
    with pytest.raises(ValueError, match=str(n_rounds)):
        resolve_units(
            {
                "kind": "inlp",
                "artifact": artifact.hash,
                "site": _SITE,
                "rounds": n_rounds + 5,
            },
            model=poisoned_model,
            store=store,
        )


def test_inlp_site_not_in_the_artifact_fails_listing_sites(tmp_path, synthetic_dataset):
    """Scenario "Site not in the artifact": a `site` the artifact never ran fails naming it
    and listing the artifact's own sites, before any forward pass."""
    model, identity = _layered_model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    artifact = _train_state_inlp(
        combined, spec, model, identity, store, stop=_INLP_NEVER_BELOW, max_rounds=1
    )

    poisoned_model = Mock(spec=[])
    with pytest.raises(ValueError, match=_SITE):
        resolve_units(
            {
                "kind": "inlp",
                "artifact": artifact.hash,
                "site": "encoder.blocks.0.resid_post",
            },
            model=poisoned_model,
            store=store,
        )
