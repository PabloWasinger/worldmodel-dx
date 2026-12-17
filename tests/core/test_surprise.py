"""Tests for the surprise producer on the synthetic fixture (design "Contracts":
core/artifacts/surprise.py of the change `port-surprise-instrument`; spec.md "Surprise
artifact" requirement; decisions 1, 2; task 3.1).

Builds a one-source composition of `SyntheticSource(synthetic_dataset, ...)` (the pattern
`tests/core/test_producers.py::_composition` already uses for `latents`/`rollouts`) and a
`SyntheticModelAdapter` over a named preset, then exercises:

- Known answers (spec.md "Perfect and copy presets"):
  - `perfect`: `surprise_real` stays below 1e-6 for every test window (the `exact`
    predictor reproduces the true next latent to float32 precision), and every one of the
    four ported violations raises the surprise it measures -- never below `surprise_real`
    (a floating-point-tolerant floor, since a violation can coincide with the real target
    on a zero-motion step) and strictly higher on aggregate.
  - `copy`: freeze surprise is zero because freeze replaces the target with the last history
    latent. Real surprise is positive on moving targets and zero on stationary targets; the
    old unconditional equality between copy real and freeze surprise is deliberately absent.
- Shapes and flat keys per violation `v`: `surprise_<v>`, `target_distance_pixels_<v>`,
  `target_distance_latent_<v>`, `valid_action_<v>`, all `(N,)` float32 and finite; plus
  `surprise_real` and `window_episodes` `(N,)`, and `meta["violations"]` recording the
  violations requested (design "Contracts": "storing `surprise_real (N,)` and, per
  violation `v`, `surprise_<v> (N,)`, `target_distance_pixels_<v> (N,)`,
  `target_distance_latent_<v> (N,)`, `valid_action_<v> (N,)`, plus `window_episodes` and
  `meta.violations`").
- Distances non-negative, and zero for a violation that keeps the target: the four ported
  violations give non-negative `target_distance_pixels_<v>`/`target_distance_latent_<v>`
  everywhere; a violation that returns its window unchanged (registered here, under a name
  none of the ported violations use, so the property does not depend on a natural fixture
  window happening to tie by chance) gives exactly zero for both, and `surprise` equal to
  `surprise_real` on every window.
- Reuse through the store: producing the same inputs twice through one store returns the
  same path and bitwise equal arrays (mirrors `test_producers.py`'s own reuse tests).
- Refusal without `Predicts`: a model declaring only `Encodes` is refused with a `TypeError`
  naming `Predicts`, before it is ever touched (mirrors `test_producers.py`'s
  `_EncodeOnlyModel`/`produce_rollouts` refusal test -- `produce_surprise` needs the same
  capability, per design "Contracts": `SURPRISE_REQUIRES = frozenset({"Encodes",
  "Predicts"})`).

The producer is exercised here for the moving and stationary copy/freeze contracts fixed by
ADR-0027.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.surprise import _step_latents, produce_surprise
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
from worldmodel_dx.instruments._common.violations import REGISTRY
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel

_DEVICE = torch.device("cpu")

#: The four violations design.md's `requires.yaml` fixes for this port (design "Contracts":
#: instruments/surprise/voe/measure.py's `requires.yaml`).
_VIOLATIONS = ("freeze", "time_reversal", "target_teleport", "cross_episode")

# `synthetic_dataset` has more test windows than this across several test episodes
# (test_producers.py found 276 test windows over 64 episodes/10% split); `cross_episode`
# needs at least two different-episode windows in whatever the producer batches internally,
# and every test below relies on `limit` truncating the pool, not merely matching it
# (mirrors test_producers.py's own `_LIMIT`).
_LIMIT = 24

#: A violation that returns its window unchanged, registered here (under a name none of the
#: four ported violations use) so "distances ... zero for a violation that keeps the target"
#: (tasks.md 3.1) is a property of the producer's own math, not a fixture coincidence.
#:
#: `REGISTRY` is shared, process-global state (`worldmodel_dx.instruments._common.violations`)
#: that `tests/instruments/_common/test_violations.py` asserts holds *exactly* the four
#: ported names (`test_available_lists_the_four_ported_violations`). This name is therefore
#: never registered at import time -- only the one test that needs it installs it, through
#: `monkeypatch.setitem` (restored automatically at teardown), so `available()` is
#: unaffected for every other test in the session regardless of collection order.
_IDENTITY_VIOLATION_NAME = "surprise_test_identity"


@dataclass
class _IdentityViolation:
    name: str = _IDENTITY_VIOLATION_NAME
    tier: int = 0
    requires: tuple[str, ...] = ("pixels",)

    def __call__(self, real, *, magnitude: float = 1.0, rng: torch.Generator | None = None):
        return real


class _EncodeOnlyModel:
    """A model declaring only `Encodes`: no `predict` method at all, so `isinstance(self,
    Predicts)` is structurally `False` -- exactly what `produce_surprise` must refuse before
    it ever calls `encode` (mirrors `test_producers.py::_EncodeOnlyModel`)."""

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        batch, length = pixels.shape[:2]
        return torch.zeros(batch, length, 6)


class _PredictSpyModel:
    history = 2
    action_dim = 2

    def __init__(self) -> None:
        self.predict_calls = 0

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return torch.zeros(pixels.shape[0], pixels.shape[1], 3)

    def predict(self, latent_history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        self.predict_calls += 1
        return torch.zeros(latent_history.shape[0], 1, latent_history.shape[-1])


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` through `SyntheticSource`, the same pattern
    `test_producers.py::_composition` uses (design decision 3: two sources make the seam
    real, but a producer test only needs one).

    Reuses `test_producers.py`'s own `split_salt` rather than a salt of this module's own:
    `cross_episode` (`instruments/_common/violations.py`) needs at least two different
    episodes in the "test" split, and this is the salt `test_producers.py::_composition`
    independently verified gives four test episodes (`[9, 29, 32, 35]`) over the fixture's
    64 episodes -- a salt picked for this file alone (`"test-surprise-salt"`) happened to
    hash to a single-episode "test" split (`DatasetManifest.split_sizes()` -> `{"train": 58,
    "val": 5, "test": 1}`, `episodes("test")` -> `[23]`), which `cross_episode` correctly
    refuses rather than silently reusing one episode as its own partner."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-producers-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _model(dataset: SyntheticDataset, preset: str) -> SyntheticModelAdapter:
    """A `preset`-preset model over the same config `dataset` was collected with, so pixel
    shapes match."""
    return SyntheticModelAdapter(SyntheticModel.from_preset(preset, dataset.config, seed=0))


# ---------------------------------------------------------------------------
# Known answers (spec.md "Surprise artifact" -> "Perfect and copy presets")
# ---------------------------------------------------------------------------


def test_produce_surprise_perfect_preset_real_surprise_is_near_zero_and_violations_raise_it(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset, "perfect")
    store = ArtifactStore(tmp_path)

    artifact = produce_surprise(
        store=store,
        model=model,
        model_identity={"preset": "perfect", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        violations=list(_VIOLATIONS),
        device=_DEVICE,
    )

    real = artifact.arrays["surprise_real"]
    assert real.dtype == np.float32
    assert real.shape == (_LIMIT,)
    assert np.all(real < 1e-6)  # spec.md: "the `perfect` real surprise is below 1e-6"

    for name in _VIOLATIONS:
        violated = artifact.arrays[f"surprise_{name}"]
        # Never below the real surprise, up to float noise: a violation's substituted
        # target coincides with the real one on rare zero-motion transitions, in which case
        # the surprise it measures is unchanged, never lower.
        assert np.all(violated >= real - 1e-5)
        # spec.md: "every target-changing violation raises it" -- on aggregate, since a
        # target-changing violation dominates the handful of zero-motion ties.
        assert violated.mean() > real.mean()


def test_produce_surprise_copy_preset_freeze_is_zero_while_moving_real_targets_are_surprising(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """A moving target is surprising to copy while the frozen target remains exact."""
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset, "copy")
    store = ArtifactStore(tmp_path)

    artifact = produce_surprise(
        store=store,
        model=model,
        model_identity={"preset": "copy", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        violations=["freeze"],
        device=_DEVICE,
    )

    real = artifact.arrays["surprise_real"]
    freeze = artifact.arrays["surprise_freeze"]
    assert np.any(real > 1e-6)
    assert freeze.dtype == np.float32
    assert freeze.shape == (_LIMIT,)
    np.testing.assert_allclose(freeze, 0.0, atol=1e-6)


def test_produce_surprise_copy_preset_is_zero_for_stationary_targets(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """A stationary target is zero for both the copy predictor and the freeze control."""
    stationary = replace(
        synthetic_dataset,
        pixels=np.repeat(synthetic_dataset.pixels[:1], len(synthetic_dataset.pixels), axis=0),
        state=np.repeat(synthetic_dataset.state[:1], len(synthetic_dataset.state), axis=0),
        goal_state=np.repeat(
            synthetic_dataset.goal_state[:1], len(synthetic_dataset.goal_state), axis=0
        ),
        action=np.zeros_like(synthetic_dataset.action),
    )
    combined, spec = _composition(stationary)
    artifact = produce_surprise(
        store=ArtifactStore(tmp_path),
        model=_model(stationary, "copy"),
        model_identity={"preset": "copy", "seed": 0, "stationary": True},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        violations=["freeze"],
        device=_DEVICE,
    )

    np.testing.assert_allclose(artifact.arrays["surprise_real"], 0.0, atol=1e-6)
    np.testing.assert_allclose(artifact.arrays["surprise_freeze"], 0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Shapes and flat keys per violation
# ---------------------------------------------------------------------------


def test_produce_surprise_stores_flat_keys_and_shapes_per_violation(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset, "mixed")
    store = ArtifactStore(tmp_path)

    artifact = produce_surprise(
        store=store,
        model=model,
        model_identity={"preset": "mixed", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        violations=list(_VIOLATIONS),
        device=_DEVICE,
    )

    window_episodes = artifact.arrays["window_episodes"]
    n = len(window_episodes)
    assert n == _LIMIT

    real = artifact.arrays["surprise_real"]
    assert real.shape == (n,)
    assert real.dtype == np.float32

    for name in _VIOLATIONS:
        for prefix in (
            "surprise",
            "target_distance_pixels",
            "target_distance_latent",
            "valid_action",
        ):
            key = f"{prefix}_{name}"
            assert key in artifact.arrays, f"missing flat key {key!r}"
            values = artifact.arrays[key]
            assert values.shape == (n,), f"{key} has shape {values.shape}, expected ({n},)"
            assert values.dtype == np.float32, f"{key} has dtype {values.dtype}, expected float32"
            assert np.all(np.isfinite(values)), f"{key} has non-finite values"

    assert list(artifact.meta["violations"]) == list(_VIOLATIONS)


# ---------------------------------------------------------------------------
# Distances non-negative, zero for a violation that keeps the target
# ---------------------------------------------------------------------------


def test_produce_surprise_distances_are_nonnegative_and_zero_when_the_violation_keeps_the_target(
    synthetic_dataset: SyntheticDataset, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `REGISTRY` is shared, process-global state; install the identity violation only for
    # this test, through `monkeypatch.setitem` -- pytest restores the prior state (deleting
    # the key, since none of the four ported names collide with it) once this test finishes,
    # so `available()` stays exactly the four ported names for every other consumer of the
    # registry (module docstring above; `tests/instruments/_common/test_violations.py`).
    monkeypatch.setitem(REGISTRY, _IDENTITY_VIOLATION_NAME, _IdentityViolation())

    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset, "mixed")
    store = ArtifactStore(tmp_path)

    artifact = produce_surprise(
        store=store,
        model=model,
        model_identity={"preset": "mixed", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        violations=[*_VIOLATIONS, _IDENTITY_VIOLATION_NAME],
        device=_DEVICE,
    )

    for name in _VIOLATIONS:
        pixels_distance = artifact.arrays[f"target_distance_pixels_{name}"]
        latent_distance = artifact.arrays[f"target_distance_latent_{name}"]
        assert np.all(pixels_distance >= 0), f"target_distance_pixels_{name} has a negative value"
        assert np.all(latent_distance >= 0), f"target_distance_latent_{name} has a negative value"

    kept_pixels = artifact.arrays[f"target_distance_pixels_{_IDENTITY_VIOLATION_NAME}"]
    kept_latent = artifact.arrays[f"target_distance_latent_{_IDENTITY_VIOLATION_NAME}"]
    np.testing.assert_allclose(kept_pixels, 0.0, atol=1e-6)
    np.testing.assert_allclose(kept_latent, 0.0, atol=1e-6)
    # An unchanged target is an unchanged comparison: the surprise it measures is the real
    # surprise, exactly.
    np.testing.assert_allclose(
        artifact.arrays[f"surprise_{_IDENTITY_VIOLATION_NAME}"],
        artifact.arrays["surprise_real"],
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# Reuse through the store
# ---------------------------------------------------------------------------


def test_produce_surprise_twice_through_the_store_returns_the_same_path_and_bitwise_equal_arrays(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset, "perfect")
    store = ArtifactStore(tmp_path)
    kwargs = dict(
        model=model,
        model_identity={"preset": "perfect", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        violations=list(_VIOLATIONS),
        device=_DEVICE,
    )

    first = produce_surprise(store=store, **kwargs)
    second = produce_surprise(store=store, **kwargs)

    assert first.hash == second.hash
    assert first.path == second.path
    assert first.arrays.keys() == second.arrays.keys()
    for key, value in first.arrays.items():
        np.testing.assert_array_equal(value, second.arrays[key])


# ---------------------------------------------------------------------------
# Refusal without Predicts
# ---------------------------------------------------------------------------


def test_produce_surprise_refuses_a_model_without_predicts(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path)

    with pytest.raises(TypeError, match="Predicts"):
        produce_surprise(
            store=store,
            model=_EncodeOnlyModel(),
            model_identity={"preset": "encode-only"},
            dataset=combined,
            spec=spec,
            split="test",
            limit=4,
            seed=0,
            violations=["freeze"],
            device=_DEVICE,
        )


@pytest.mark.parametrize(
    "action",
    [
        torch.tensor([[[0.0, 0.0], [0.0, 0.0]]]),
        torch.tensor([[[0.0, float("inf")], [0.0, 0.0], [0.0, 0.0]]]),
    ],
    ids=["misaligned-time", "non-finite"],
)
def test_surprise_rejects_invalid_actions_before_prediction(action: torch.Tensor) -> None:
    model = _PredictSpyModel()
    pixels = torch.zeros(1, 3, 1, 2, 2)

    with pytest.raises(ValueError, match="action"):
        _step_latents(model, pixels, action, history=2)

    assert model.predict_calls == 0


def test_global_v2_partner_identities_ignore_batch_size_and_violation_order(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset, "mixed")
    first = produce_surprise(
        store=ArtifactStore(tmp_path / "first"),
        model=model,
        model_identity={"preset": "mixed", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=5,
        seed=17,
        violations=["cross_episode", "freeze"],
        batch_size=1,
        device=_DEVICE,
    )
    second = produce_surprise(
        store=ArtifactStore(tmp_path / "second"),
        model=model,
        model_identity={"preset": "mixed", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=5,
        seed=17,
        violations=["freeze", "cross_episode"],
        batch_size=3,
        device=_DEVICE,
    )

    assert first.meta["protocol"] == "global-v2"
    assert first.hash != second.hash
    for key in (
        "window_indices",
        "window_episodes",
        "partner_window_indices_cross_episode",
        "partner_window_episodes_cross_episode",
        "partner_window_indices_valid_action",
        "partner_window_episodes_valid_action",
    ):
        np.testing.assert_array_equal(first.arrays[key], second.arrays[key])
    np.testing.assert_array_equal(
        first.arrays["surprise_cross_episode"], second.arrays["surprise_cross_episode"]
    )
    assert np.all(
        first.arrays["partner_window_indices_valid_action"] != first.arrays["window_indices"]
    )
    assert np.all(
        first.arrays["partner_window_episodes_cross_episode"] != first.arrays["window_episodes"]
    )


def test_global_v2_stores_shared_history_distances(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    artifact = produce_surprise(
        store=ArtifactStore(tmp_path),
        model=_model(synthetic_dataset, "perfect"),
        model_identity={"preset": "perfect", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=5,
        seed=3,
        violations=["freeze", "cross_episode"],
        batch_size=2,
        device=_DEVICE,
    )

    for key in (
        "transition_distance_pixels_real",
        "transition_distance_latent_real",
        "transition_distance_pixels_cross_episode",
        "transition_distance_latent_cross_episode",
    ):
        assert artifact.arrays[key].shape == (5,)
        assert artifact.arrays[key].dtype == np.float32
        assert np.all(artifact.arrays[key] >= 0)
    assert not np.array_equal(
        artifact.arrays["transition_distance_latent_real"],
        artifact.arrays["target_distance_latent_cross_episode"],
    )
    np.testing.assert_allclose(artifact.arrays["transition_distance_latent_freeze"], 0.0, atol=1e-7)
    np.testing.assert_allclose(
        artifact.arrays["target_distance_latent_freeze"],
        artifact.arrays["transition_distance_latent_real"],
        atol=1e-7,
    )


def test_unknown_protocol_fails_before_compute(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)

    with pytest.raises(ValueError, match="Unknown surprise protocol"):
        produce_surprise(
            store=ArtifactStore(tmp_path),
            model=_model(synthetic_dataset, "perfect"),
            model_identity={"preset": "perfect", "seed": 0},
            dataset=combined,
            spec=spec,
            split="test",
            limit=5,
            seed=0,
            violations=["freeze"],
            protocol="not-a-protocol",
            device=_DEVICE,
        )


def test_global_v2_and_legacy_protocols_have_distinct_identity(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    kwargs = dict(
        model=_model(synthetic_dataset, "perfect"),
        model_identity={"preset": "perfect", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=5,
        seed=0,
        violations=["freeze"],
        device=_DEVICE,
    )
    global_artifact = produce_surprise(store=ArtifactStore(tmp_path / "global"), **kwargs)
    legacy_artifact = produce_surprise(
        store=ArtifactStore(tmp_path / "legacy"), protocol="legacy-batch-v1", **kwargs
    )

    assert global_artifact.hash != legacy_artifact.hash
    assert global_artifact.meta["protocol"] == "global-v2"
    assert legacy_artifact.meta["protocol"] == "legacy-batch-v1"
    assert legacy_artifact.meta["historical"] is True


def test_legacy_v1_records_ordered_partner_identities_and_history_distances(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Legacy numbers stay batch-local, while the artifact remains fully attributable."""
    combined, spec = _composition(synthetic_dataset)
    artifact = produce_surprise(
        store=ArtifactStore(tmp_path),
        model=_model(synthetic_dataset, "mixed"),
        model_identity={"preset": "mixed", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=65,
        seed=23,
        violations=["freeze"],
        protocol="legacy-batch-v1",
        device=_DEVICE,
    )

    assert artifact.meta["protocol"] == "legacy-batch-v1"
    n_rows = 65
    identity_keys = (
        "window_indices",
        "window_episodes",
        "partner_window_indices_valid_action",
        "partner_window_episodes_valid_action",
    )
    for key in identity_keys:
        assert artifact.arrays[key].shape == (n_rows,)
        assert artifact.arrays[key].dtype == np.int64

    window_indices = artifact.arrays["window_indices"]
    expected_valid = window_indices.copy()
    for start in range(0, n_rows, 64):
        expected_valid[start : start + 64] = np.roll(expected_valid[start : start + 64], 1)
    np.testing.assert_array_equal(
        artifact.arrays["partner_window_indices_valid_action"], expected_valid
    )
    # The archived action roll leaves the singleton final batch self-paired; retain that
    # historical behavior and expose it instead of implying an independent partner.
    assert artifact.arrays["partner_window_indices_valid_action"][-1] == window_indices[-1]
    assert artifact.meta["partner_sampling"] == "batch-local archived fallback"
    for suffix in ("real", "freeze"):
        for space in ("pixels", "latent"):
            key = f"transition_distance_{space}_{suffix}"
            assert artifact.arrays[key].shape == (n_rows,)
            assert artifact.arrays[key].dtype == np.float32
            assert np.all(np.isfinite(artifact.arrays[key]))

    for key in (
        "surprise_real",
        "surprise_freeze",
        "target_distance_pixels_freeze",
        "target_distance_latent_freeze",
        "valid_action_freeze",
    ):
        assert artifact.arrays[key].shape == (n_rows,)
        assert artifact.arrays[key].dtype == np.float32


def test_legacy_v1_records_cross_episode_partner_identities(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    artifact = produce_surprise(
        store=ArtifactStore(tmp_path),
        model=_model(synthetic_dataset, "mixed"),
        model_identity={"preset": "mixed", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=64,
        seed=23,
        violations=["cross_episode"],
        protocol="legacy-batch-v1",
        device=_DEVICE,
    )

    for key in (
        "window_indices",
        "window_episodes",
        "partner_window_indices_valid_action",
        "partner_window_episodes_valid_action",
        "partner_window_indices_cross_episode",
        "partner_window_episodes_cross_episode",
    ):
        assert artifact.arrays[key].shape == (64,)
        assert artifact.arrays[key].dtype == np.int64
    assert np.all(
        artifact.arrays["partner_window_indices_cross_episode"] != artifact.arrays["window_indices"]
    )
    assert np.all(
        artifact.arrays["partner_window_episodes_cross_episode"]
        != artifact.arrays["window_episodes"]
    )


def test_legacy_v1_numeric_arrays_remain_order_stable(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    common = dict(
        model=_model(synthetic_dataset, "mixed"),
        model_identity={"preset": "mixed", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=64,
        seed=23,
        protocol="legacy-batch-v1",
        device=_DEVICE,
    )
    first = produce_surprise(
        store=ArtifactStore(tmp_path / "first"), violations=list(_VIOLATIONS), **common
    )
    second = produce_surprise(
        store=ArtifactStore(tmp_path / "second"),
        violations=list(reversed(_VIOLATIONS)),
        **common,
    )

    for name in _VIOLATIONS:
        for prefix in (
            "surprise",
            "target_distance_pixels",
            "target_distance_latent",
            "valid_action",
            "transition_distance_pixels",
            "transition_distance_latent",
        ):
            np.testing.assert_array_equal(
                first.arrays[f"{prefix}_{name}"], second.arrays[f"{prefix}_{name}"]
            )
    np.testing.assert_array_equal(first.arrays["surprise_real"], second.arrays["surprise_real"])


def test_global_v2_rejects_single_episode_cross_population_before_model_compute(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    source = SyntheticSource(synthetic_dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-producers-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    test_episode = manifest.episodes("test")[0]
    combined = CombinedDataset([LoadedSource(source, manifest, frozenset({test_episode}))])
    spec = CompositionSpec(sources=[SourceSpec("A", [test_episode])])

    with pytest.raises(ValueError, match="at least two represented episodes"):
        produce_surprise(
            store=ArtifactStore(tmp_path),
            model=_model(synthetic_dataset, "perfect"),
            model_identity={"preset": "perfect", "seed": 0},
            dataset=combined,
            spec=spec,
            split="test",
            limit=2,
            seed=0,
            violations=["cross_episode"],
            device=_DEVICE,
        )


def test_global_v2_rejects_single_selected_window_action_population(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)

    with pytest.raises(ValueError, match="valid_action needs at least two selected windows"):
        produce_surprise(
            store=ArtifactStore(tmp_path),
            model=_model(synthetic_dataset, "perfect"),
            model_identity={"preset": "perfect", "seed": 0},
            dataset=combined,
            spec=spec,
            split="test",
            limit=1,
            seed=0,
            violations=["freeze"],
            device=_DEVICE,
        )
