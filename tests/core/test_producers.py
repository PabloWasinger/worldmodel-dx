"""Tests for the latents and rollouts producers on the synthetic fixture (design "Contracts":
latents.py, rollouts.py of the change `add-artifacts-latents-rollouts`; spec.md "Latents
producer", "Rollouts producer" requirements; decisions 4, 6, 8, 9).

Builds a one-source composition of `SyntheticSource(synthetic_dataset, ...)` (the pattern
`tests/core/test_composition.py` already uses) and a `SyntheticModelAdapter` over the
`perfect` preset, then exercises:

- `produce_latents`: the stored array is float16 `(N, T, D)`, `window_episodes` and
  `window_indices` are self-consistent with the composition's own bookkeeping, and casting
  the stored array back to float32 recovers `model.encode` on the same windows within
  float16's own quantization (design decision 4: the float32 computation is checked bit-exact
  through `compute_latents` directly; the store's float16 rounding is checked with a
  tolerance). `SyntheticSource` fixes every window to `T = 4` observations
  (`core/data/adapters/synthetic.py`) and the fixture's own `SyntheticConfig.history` default
  is 3, so `T - history == 1` for every test below -- the one degree of freedom the fixture
  gives a rollout horizon.
- `produce_rollouts`: `predicted`, `real` `(N, H, D)` and `copy_last` `(N, D)` are float32,
  with `H = min(max_horizon, T - history)` truncating a `max_horizon` past what a window can
  support (decision 9: producers do not reduce -- shapes only, `test_rollout_math.py` already
  pins the arithmetic); a model declaring only `Encodes` (no `predict` method, so
  `isinstance(..., Predicts)` is structurally `False`) is refused before it is ever touched,
  with a `TypeError` naming `Predicts` (decision 6).
- Reuse: producing the same inputs twice through one store returns the same path and bitwise
  equal arrays (spec.md "Same inputs, same path", "Three sources agree" -- exercised here
  through the producers themselves, not `ArtifactStore` directly, which
  `test_artifact_store.py` already covers with toy arrays).
- `subsample`: ported verbatim from `extraction.py::subsample` at `2e5abcb` -- a fixed `rng`
  reproduces the exact choice `rng.choice(...)` followed by `np.sort` makes, not merely "some"
  valid subsample.

`identity.py`, `store.py` and `rollout_latents` are implemented (tasks 2.2, 3.2); `windows.py`,
`compute_latents`, `produce_latents` and `produce_rollouts` still raise `NotImplementedError`
(task 1.1's skeleton) -- this file is task 4.1's red phase, made green by task 4.2.

Change `port-probing-instruments` (task 1.2) adds `targets`/`pixel_pool` coverage below
(design "Contracts": latents.py, rollouts.py; decision 1; spec.md "Targets beside latents"):

- `produce_latents(..., targets=("state",), pixel_pool=16)` stores `targets_state (N, T, S)`
  equal to the selected windows' own `state` (every frame of the window, not just the last
  step -- decision 1's departure from the origin's `extract_features`, which kept only
  `batch[key][:, -1]`) and `pixels_pooled (N, P)` equal to `F.adaptive_avg_pool2d` of the
  last frame's raw pixel values flattened over channel and spatial dims (ported from
  `extraction.py::extract_features` at `2e5abcb`, `pixel_pool` branch) -- and the artifact's
  hash differs from one produced without either parameter (spec.md scenario "State beside
  latents": "the hash differs from the artifact without them").
- `produce_rollouts(..., targets=("state",))` stores `targets_state (N, T, S)` the same way,
  over the *long* window (every frame the window actually spans, not truncated to `H`), so a
  probe can read `state_true` at any horizon offset from one array (design "Contracts":
  "the state at every frame of the long window, so `state_true` at each horizon offset is at
  hand").

Neither producer accepts `targets`/`pixel_pool` yet (task 1.1's skeleton signatures, unchanged
by this file) -- every test below fails with a `TypeError` naming the unexpected keyword
argument until task 1.3 implements them; this file is task 1.2's red phase.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.identity import (
    artifact_id,
    dataset_identity_of,
    producer_execution_identity,
)
from worldmodel_dx.core.artifacts.latents import compute_latents, produce_latents
from worldmodel_dx.core.artifacts.rollouts import produce_rollouts, rollout_latents
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.surprise import produce_surprise
from worldmodel_dx.core.artifacts.targets import column_stats
from worldmodel_dx.core.artifacts.transitions import produce_transitions
from worldmodel_dx.core.artifacts.windows import select_windows, subsample, window_loader
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.data.windows import composition_split_indices
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel

_DEVICE = torch.device("cpu")
_MODEL_IDENTITY = {"preset": "perfect", "seed": 0}
# `synthetic_dataset` has more than this many test windows (64 episodes, ~10% test split,
# 69 windows/episode at num_steps=4/frameskip=1); every test below relies on `limit` actually
# truncating the pool, not merely matching it.
_LIMIT = 12


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` through `SyntheticSource`, the same pattern
    `test_composition.py::_source` uses (design decision 3: two sources make the seam real,
    but a producer test only needs one)."""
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


def _model(dataset: SyntheticDataset) -> SyntheticModelAdapter:
    """A `perfect`-preset model over the same config `dataset` was collected with, so pixel
    shapes match."""
    return SyntheticModelAdapter(SyntheticModel.from_preset("perfect", dataset.config, seed=0))


class _EncodeOnlyModel:
    """A model declaring only `Encodes`: it has no `predict` method at all, so
    `isinstance(self, Predicts)` is structurally `False` (`Predicts` is a `runtime_checkable`
    Protocol that checks for the method's presence) -- exactly what `produce_rollouts` must
    refuse before it ever calls `encode`."""

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        batch, length = pixels.shape[:2]
        return torch.zeros(batch, length, 6)


class _PredictSpyModel:
    """Small predictor used to prove invalid actions fail before prediction."""

    history = 2
    action_dim = 2

    def __init__(self) -> None:
        self.predict_calls = 0

    def predict(self, latent_history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        self.predict_calls += 1
        return torch.zeros(latent_history.shape[0], 1, latent_history.shape[-1])


class _DtypeMarkerEncoder:
    """Encoder seam whose parameter dtype is the producer's compute-dtype input."""

    def __init__(self, dtype: torch.dtype) -> None:
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=dtype))

    def parameters(self):
        return iter((self.weight,))

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return torch.zeros(pixels.shape[0], pixels.shape[1], 1)


class _BufferOnlyEncoder(torch.nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.register_buffer("scale", torch.ones(1, dtype=dtype))

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return torch.zeros(pixels.shape[0], pixels.shape[1], 1)


class _MixedDtypeEncoder(torch.nn.Module):
    def __init__(self, first: torch.dtype, second: torch.dtype) -> None:
        super().__init__()
        self.first = torch.nn.Parameter(torch.ones(1, dtype=first))
        self.second = torch.nn.Parameter(torch.ones(1, dtype=second))

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return torch.zeros(pixels.shape[0], pixels.shape[1], 1)


class _DeclaredDtypeEncoder(torch.nn.Module):
    compute_dtype = torch.float16

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=dtype))

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return torch.zeros(pixels.shape[0], pixels.shape[1], 1)


def _execution_identity(model: object) -> dict[str, object]:
    return producer_execution_identity(
        model,
        torch.device("cpu"),
        storage_dtype=torch.float32,
    )


# ---------------------------------------------------------------------------
# subsample: ported verbatim (spec.md references `extraction.py::subsample` at 2e5abcb)
# ---------------------------------------------------------------------------


def test_subsample_matches_the_origins_choice_for_a_fixed_rng() -> None:
    """`rng.choice(len(indices), size=limit, replace=False)` sorted back into `indices`'
    original order -- the origin's exact algorithm, not merely "a" valid subsample of the
    right size."""
    indices = list(range(37))
    limit = 10
    seed = 12345

    result = subsample(indices, limit=limit, rng=np.random.default_rng(seed))

    reference_rng = np.random.default_rng(seed)  # a fresh rng of the same seed: the two
    chosen = reference_rng.choice(len(indices), size=limit, replace=False)  # calls must not
    expected = [indices[i] for i in np.sort(chosen)]  # share state to make this a fair check

    assert result == expected


def test_subsample_returns_indices_unchanged_when_within_limit() -> None:
    indices = [3, 1, 4, 1, 5]
    result = subsample(indices, limit=10, rng=np.random.default_rng(0))
    assert result == indices


def test_subsample_returns_indices_unchanged_when_limit_is_none() -> None:
    indices = [9, 8, 7]
    result = subsample(indices, limit=None, rng=np.random.default_rng(0))
    assert result == indices


# ---------------------------------------------------------------------------
# compute_latents: the float32 computation, bit-exact against model.encode
# (design decision 4: "the reference check compares the float32 computation")
# ---------------------------------------------------------------------------


def test_compute_latents_float32_computation_equals_model_encode_per_window(
    synthetic_dataset: SyntheticDataset,
) -> None:
    combined, _spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)

    pool = composition_split_indices(combined, "test")
    windows = subsample(pool, limit=6, rng=np.random.default_rng(0))
    loader = window_loader(combined, windows, batch_size=4)

    latents, window_episodes, window_indices = compute_latents(model, loader, device=_DEVICE)

    assert latents.dtype == np.float32
    assert list(int(i) for i in window_indices) == windows
    assert list(int(e) for e in window_episodes) == [combined.clip_indices[w][0] for w in windows]

    pixels = torch.stack([combined[w]["pixels"] for w in windows])
    expected = model.encode(pixels).numpy()
    np.testing.assert_array_equal(latents, expected)


# ---------------------------------------------------------------------------
# produce_latents: float16 (N, T, D), window_episodes, window_indices
# (spec.md "Latents producer" scenario "Latents on the fixture")
# ---------------------------------------------------------------------------


def test_produce_latents_stores_float16_with_window_bookkeeping(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)

    pool = composition_split_indices(combined, "test")
    assert len(pool) > _LIMIT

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
    )

    latents = artifact.arrays["latents"]
    window_episodes = artifact.arrays["window_episodes"]
    window_indices = artifact.arrays["window_indices"]

    assert latents.dtype == np.float16
    assert len(window_indices) == _LIMIT  # the pool is larger than _LIMIT: subsampling ran
    assert latents.shape[0] == _LIMIT
    assert len(window_episodes) == _LIMIT

    # Every selected window really is a "test" window, and its recorded episode matches the
    # composition's own bookkeeping (design "Contracts": compute_latents -> window_episodes).
    labels = combined.split_labels()
    uids = combined.window_episode_uids()
    for row, raw_index in enumerate(window_indices):
        index = int(raw_index)
        assert labels[uids[index]] == "test"
        assert int(window_episodes[row]) == combined.clip_indices[index][0]

    # The float16 storage recovers the model's own float32 encode within float16's own
    # quantization (bit-exactness is compute_latents' job, checked above).
    pixels = torch.stack([combined[int(idx)]["pixels"] for idx in window_indices])
    expected = model.encode(pixels).numpy()
    np.testing.assert_allclose(latents.astype(np.float32), expected, atol=1e-2, rtol=1e-2)


def test_produce_latents_twice_through_the_store_returns_the_same_path_and_bitwise_equal_arrays(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)
    kwargs = dict(
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        device=_DEVICE,
    )

    first = produce_latents(store=store, **kwargs)
    second = produce_latents(store=store, **kwargs)

    assert first.hash == second.hash
    assert first.path == second.path
    assert first.arrays.keys() == second.arrays.keys()
    for key, value in first.arrays.items():
        np.testing.assert_array_equal(value, second.arrays[key])


def test_latents_identity_includes_backend_and_compute_storage_dtype(
    synthetic_dataset: SyntheticDataset,
) -> None:
    combined, spec = _composition(synthetic_dataset)

    class _HashOnlyStore:
        def __init__(self) -> None:
            self.hashes: list[str] = []

        def get_or_produce(self, artifact_hash, _produce):
            self.hashes.append(artifact_hash)
            return object()

    store = _HashOnlyStore()
    common = dict(
        model_identity={"model": "dtype-marker"},
        dataset=combined,
        spec=spec,
        split="test",
        limit=1,
        seed=0,
        device=torch.device("cpu"),
    )
    produce_latents(store=store, model=_DtypeMarkerEncoder(torch.float32), **common)
    produce_latents(store=store, model=_DtypeMarkerEncoder(torch.float16), **common)
    produce_latents(
        store=store,
        model=_DtypeMarkerEncoder(torch.float32),
        device=torch.device("cuda:0"),
        **{key: value for key, value in common.items() if key != "device"},
    )

    assert len(set(store.hashes)) == 3


def test_execution_identity_retains_parameter_dtypes_under_active_autocast() -> None:
    float32_model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float32)
    float64_model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        float32_identity = _execution_identity(float32_model)
        float64_identity = _execution_identity(float64_model)

    assert float32_identity != float64_identity
    assert float32_identity["autocast"] == {
        "device_type": "cpu",
        "enabled": True,
        "dtype": "bfloat16",
    }
    assert float32_identity["parameter_signature"] != float64_identity["parameter_signature"]


def test_execution_identity_retains_buffer_dtypes_with_and_without_autocast() -> None:
    float32_model = _BufferOnlyEncoder(torch.float32)
    float64_model = _BufferOnlyEncoder(torch.float64)

    inactive_float32 = _execution_identity(float32_model)
    inactive_float64 = _execution_identity(float64_model)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        active_float32 = _execution_identity(float32_model)
        active_float64 = _execution_identity(float64_model)

    assert inactive_float32 != inactive_float64
    assert active_float32 != active_float64
    assert active_float32 != inactive_float32
    assert inactive_float32["parameter_signature"]["entries"] == []
    assert inactive_float32["buffer_signature"]["entries"] == [["scale", "float32"]]


def test_execution_identity_preserves_mixed_tensor_association() -> None:
    first_float32 = _execution_identity(_MixedDtypeEncoder(torch.float32, torch.float64))
    first_float64 = _execution_identity(_MixedDtypeEncoder(torch.float64, torch.float32))

    assert first_float32 != first_float64
    assert first_float32["parameter_signature"] != first_float64["parameter_signature"]


def test_explicit_compute_dtype_does_not_hide_parameter_state() -> None:
    float32_identity = _execution_identity(_DeclaredDtypeEncoder(torch.float32))
    float64_identity = _execution_identity(_DeclaredDtypeEncoder(torch.float64))

    assert float32_identity != float64_identity
    assert float32_identity["compute_dtype"] == "float16"
    assert float64_identity["compute_dtype"] == "float16"
    assert float32_identity["compute_dtype_declaration"] == "float16"
    assert float64_identity["compute_dtype_declaration"] == "float16"
    assert float32_identity["parameter_signature"] != float64_identity["parameter_signature"]


def test_execution_identity_is_equal_for_unchanged_state() -> None:
    first = _execution_identity(_MixedDtypeEncoder(torch.float32, torch.float64))
    second = _execution_identity(_MixedDtypeEncoder(torch.float32, torch.float64))

    assert first == second


# ---------------------------------------------------------------------------
# produce_rollouts: float32 predicted/real (N, H, D), copy_last (N, D),
# H = min(max_horizon, T - history) (spec.md "Rollouts producer")
# ---------------------------------------------------------------------------


def test_produce_rollouts_stores_float32_arrays_with_truncated_horizon(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)

    pool = composition_split_indices(combined, "test")
    assert len(pool) > _LIMIT
    window_length = combined[pool[0]]["pixels"].shape[0]  # T (SyntheticSource fixes it to 4)
    max_horizon = 5
    expected_h = min(max_horizon, window_length - model.history)
    # Pin that this fixture actually exercises the min()'s truncating branch, not its ceiling:
    # otherwise a future change to the fixture's own geometry could silently stop testing it.
    assert 0 < expected_h < max_horizon

    artifact = produce_rollouts(
        store=store,
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        max_horizon=max_horizon,
        device=_DEVICE,
    )

    predicted = artifact.arrays["predicted"]
    real = artifact.arrays["real"]
    copy_last = artifact.arrays["copy_last"]

    assert predicted.dtype == np.float32
    assert real.dtype == np.float32
    assert copy_last.dtype == np.float32
    assert predicted.shape[0] == _LIMIT  # subsampling ran, same as produce_latents above
    assert predicted.shape[1] == expected_h
    assert real.shape == predicted.shape
    assert copy_last.shape == (_LIMIT, predicted.shape[-1])


@pytest.mark.parametrize(
    ("history", "max_horizon", "is_horizon_capped"),
    [(3, 5, False), (1, 1, True)],
)
def test_produce_rollouts_preserves_episode_identity_and_producer_history_in_a_new_schema(
    synthetic_dataset: SyntheticDataset,
    tmp_path,
    history: int,
    max_horizon: int,
    is_horizon_capped: bool,
) -> None:
    """Each rollout row comes from one selected window, so it must retain that window's
    combined episode id. The producer history is provenance, not recoverable from a capped
    output horizon, and version 2 must not reuse a version-1 cache path."""
    combined, spec = _composition(synthetic_dataset)
    model = SyntheticModelAdapter(
        SyntheticModel.from_preset(
            "perfect", replace(synthetic_dataset.config, history=history), seed=0
        )
    )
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
        max_horizon=max_horizon,
        device=_DEVICE,
    )

    windows = select_windows(combined, "test", limit=_LIMIT, rng=np.random.default_rng(0))
    expected_episodes = np.asarray(
        [combined.clip_indices[window][0] for window in windows], dtype=np.int64
    )
    np.testing.assert_array_equal(artifact.arrays["window_episodes"], expected_episodes)

    expected_horizons = min(max_horizon, combined[windows[0]]["pixels"].shape[0] - model.history)
    assert artifact.meta["rollout_history"] == model.history
    assert artifact.meta["n_horizons"] == expected_horizons
    if is_horizon_capped:
        window_length = combined[windows[0]]["pixels"].shape[0]
        assert expected_horizons < window_length - model.history
        assert window_length - expected_horizons != model.history

    legacy_hash = artifact_id(
        "rollouts",
        1,
        {
            "model": _MODEL_IDENTITY,
            "dataset": dataset_identity_of(combined, spec),
            "split": "test",
            "limit": _LIMIT,
            "seed": 0,
            "max_horizon": max_horizon,
            "targets": [],
        },
    )
    assert artifact.hash != legacy_hash


def test_produce_rollouts_twice_through_the_store_returns_the_same_path_and_bitwise_equal_arrays(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)
    kwargs = dict(
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        max_horizon=5,
        device=_DEVICE,
    )

    first = produce_rollouts(store=store, **kwargs)
    second = produce_rollouts(store=store, **kwargs)

    assert first.hash == second.hash
    assert first.path == second.path
    assert first.arrays.keys() == second.arrays.keys()
    for key, value in first.arrays.items():
        np.testing.assert_array_equal(value, second.arrays[key])


def test_produce_rollouts_refuses_a_model_without_predicts(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path)

    with pytest.raises(TypeError, match="Predicts"):
        produce_rollouts(
            store=store,
            model=_EncodeOnlyModel(),
            model_identity={"preset": "encode-only"},
            dataset=combined,
            spec=spec,
            split="test",
            limit=4,
            seed=0,
            max_horizon=3,
            device=_DEVICE,
        )


@pytest.mark.parametrize(
    "actions",
    [
        torch.tensor([[[0.0], [0.0], [0.0]]]),
        torch.tensor([[[0.0, float("nan")], [0.0, 0.0], [0.0, 0.0]]]),
        torch.zeros(1, 2, 2),
    ],
    ids=["wrong-width", "non-finite", "misaligned-time"],
)
def test_rollout_rejects_invalid_actions_before_prediction(actions: torch.Tensor) -> None:
    model = _PredictSpyModel()
    latents = torch.zeros(1, 3, 4)

    with pytest.raises(ValueError, match="action"):
        rollout_latents(model, latents, actions, history=2, max_horizon=1)

    assert model.predict_calls == 0


# ---------------------------------------------------------------------------
# produce_latents: targets and pixel_pool ride beside the latents, in the hash
# (change `port-probing-instruments`, task 1.2; design "Contracts": latents.py, decision 1;
# spec.md "Targets beside latents" scenario "State beside latents")
# ---------------------------------------------------------------------------


def test_produce_latents_with_targets_and_pixel_pool_stores_state_and_pixels_with_new_hash(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`targets=("state",)` stores `targets_state (N, T, S)` equal to the selected windows'
    own full-window `state` -- every frame, not merely the last step the origin's
    `extract_features` kept (module docstring) -- standardized with the origin's train-split
    z-score rule (change `fix-probe-target-scaling`: `targets.column_stats`/`standardize`,
    recomputed independently here over `combined`'s own train-split episodes, not merely
    "some transform"). `pixel_pool=16` stores `pixels_pooled (N, P)` equal to
    `F.adaptive_avg_pool2d` of the last frame's raw pixel values (no normalization, ported
    unchanged from `extraction.py::extract_features`'s `pixel_pool` branch at `2e5abcb`),
    flattened over channel and spatial dims. Both parameters enter the hash (spec.md: "the
    hash differs from the artifact without them")."""
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)
    common = dict(
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        device=_DEVICE,
    )

    baseline = produce_latents(store=store, **common)
    artifact = produce_latents(store=store, targets=("state",), pixel_pool=16, **common)

    assert artifact.hash != baseline.hash

    # The same deterministic draw `produce_latents`' own `produce()` makes (seed, split,
    # limit) -- independent of whichever bookkeeping keys the artifact itself stores, so this
    # expectation does not lean on a key beyond the two under test.
    windows = select_windows(combined, "test", limit=_LIMIT, rng=np.random.default_rng(0))

    raw_state = torch.stack([combined[w]["state"] for w in windows]).to(torch.float32)
    train_episodes = combined.split_episode_indices("train")
    mean, std = column_stats(combined, "state", episodes=train_episodes)
    expected_state = ((raw_state - mean) / std).to(torch.float32).numpy()
    targets_state = artifact.arrays["targets_state"]
    assert targets_state.dtype == np.float32
    assert targets_state.shape == expected_state.shape  # (N, T, S), the full window
    np.testing.assert_array_equal(targets_state, expected_state)

    expected_last_frame = torch.stack([combined[w]["pixels"][-1] for w in windows]).float()
    expected_pooled = (
        torch.nn.functional.adaptive_avg_pool2d(expected_last_frame, 16).flatten(1).numpy()
    )
    pixels_pooled = artifact.arrays["pixels_pooled"]
    assert pixels_pooled.dtype == np.float32
    assert pixels_pooled.shape == expected_pooled.shape  # (N, P), P = C * 16 * 16
    np.testing.assert_allclose(pixels_pooled, expected_pooled, atol=1e-4)


# ---------------------------------------------------------------------------
# produce_rollouts: targets store the state of every frame of the long window
# (change `port-probing-instruments`, task 1.2; design "Contracts": rollouts.py, decision 1)
# ---------------------------------------------------------------------------


def test_produce_rollouts_with_targets_stores_the_state_of_every_frame_of_the_long_window(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`targets=("state",)` stores `targets_state (N, T, S)` over the *long* window -- every
    frame the window spans -- not truncated to the rollout horizon `H`, so `state_true` at
    any horizon offset is at hand from this one array (design "Contracts": rollouts.py, "the
    state at every frame of the long window"), standardized with the origin's train-split
    z-score rule (change `fix-probe-target-scaling`; see the `produce_latents` targets test
    above for the same check)."""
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

    windows = select_windows(combined, "test", limit=_LIMIT, rng=np.random.default_rng(0))
    raw_state = torch.stack([combined[w]["state"] for w in windows]).to(torch.float32)
    train_episodes = combined.split_episode_indices("train")
    mean, std = column_stats(combined, "state", episodes=train_episodes)
    expected_state = ((raw_state - mean) / std).to(torch.float32).numpy()
    targets_state = artifact.arrays["targets_state"]

    assert targets_state.dtype == np.float32
    # (N, T, S): T is the window's own length (4 for the fixture), never the rollout horizon
    # H = 5 -> min(5, T - history) = 1 this file's other rollout tests exercise.
    assert targets_state.shape == expected_state.shape
    assert targets_state.shape[1] == combined[windows[0]]["pixels"].shape[0]
    np.testing.assert_array_equal(targets_state, expected_state)


def test_produce_rollouts_with_targets_has_a_different_hash_than_without(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`targets` enters `produce_rollouts`' hash the same way it does `produce_latents`'
    (design "Contracts": "Both parameters enter the hash"; spec.md: "the hash differs from
    the artifact without them")."""
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)
    common = dict(
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        max_horizon=5,
        device=_DEVICE,
    )

    baseline = produce_rollouts(store=store, **common)
    artifact = produce_rollouts(store=store, targets=("state",), **common)

    assert artifact.hash != baseline.hash


def test_produce_latents_explicit_windows_validate_split_and_bind_ordered_selection(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    pool = composition_split_indices(combined, "test")
    selected = [pool[-1], pool[1], pool[4]]
    common = dict(
        model=_model(synthetic_dataset),
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
    )
    explicit = produce_latents(store=ArtifactStore(tmp_path), selected_windows=selected, **common)
    same_population = produce_latents(
        store=ArtifactStore(tmp_path),
        selected_windows=selected,
        **{**common, "seed": 42, "limit": len(selected) + 1},
    )
    assert same_population.hash == explicit.hash
    assert same_population.cache_status == "reused"
    default = produce_latents(store=ArtifactStore(tmp_path), **common)

    assert explicit.hash != default.hash
    assert explicit.meta["inputs"]["selected_windows"] == selected
    np.testing.assert_array_equal(explicit.arrays["window_indices"], selected)
    assert default.meta["inputs"].get("selected_windows") is None
    np.testing.assert_array_equal(
        default.arrays["window_indices"],
        select_windows(combined, "test", limit=None, rng=np.random.default_rng(0)),
    )
    with pytest.raises(ValueError, match="unique"):
        produce_latents(
            store=ArtifactStore(tmp_path / "duplicate"),
            selected_windows=[selected[0], selected[0]],
            **common,
        )
    with pytest.raises(ValueError, match="split"):
        produce_latents(
            store=ArtifactStore(tmp_path / "wrong-split"),
            selected_windows=[composition_split_indices(combined, "train")[0]],
            **common,
        )
    with pytest.raises(ValueError, match="limit"):
        produce_latents(
            store=ArtifactStore(tmp_path / "over-limit"),
            selected_windows=selected,
            **{**common, "limit": len(selected) - 1},
        )


def test_produce_rollouts_explicit_windows_validate_split_and_bind_ordered_selection(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    pool = composition_split_indices(combined, "test")
    selected = [pool[-1], pool[1], pool[4]]
    common = dict(
        model=_model(synthetic_dataset),
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        max_horizon=1,
        device=_DEVICE,
    )
    explicit = produce_rollouts(store=ArtifactStore(tmp_path), selected_windows=selected, **common)
    same_population = produce_rollouts(
        store=ArtifactStore(tmp_path),
        selected_windows=selected,
        **{**common, "seed": 42, "limit": len(selected) + 1},
    )
    assert same_population.hash == explicit.hash
    assert same_population.cache_status == "reused"
    default = produce_rollouts(store=ArtifactStore(tmp_path), **common)

    assert explicit.hash != default.hash
    assert explicit.meta["inputs"]["selected_windows"] == selected
    np.testing.assert_array_equal(explicit.arrays["window_indices"], selected)
    assert default.meta["inputs"].get("selected_windows") is None
    expected = select_windows(combined, "test", limit=None, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(default.arrays["window_indices"], expected)
    with pytest.raises(ValueError, match="unique"):
        produce_rollouts(
            store=ArtifactStore(tmp_path / "duplicate"),
            selected_windows=[selected[0], selected[0]],
            **common,
        )
    with pytest.raises(ValueError, match="split"):
        produce_rollouts(
            store=ArtifactStore(tmp_path / "wrong-split"),
            selected_windows=[composition_split_indices(combined, "train")[0]],
            **common,
        )
    with pytest.raises(ValueError, match="limit"):
        produce_rollouts(
            store=ArtifactStore(tmp_path / "over-limit"),
            selected_windows=selected,
            **{**common, "limit": len(selected) - 1},
        )


# ---------------------------------------------------------------------------
# Pinned ids (change `add-interventions`, task 2.1): the ids below are the exact artifact
# hashes `produce_latents`/`produce_transitions`/`produce_rollouts`/`produce_surprise`/
# `produce_plans` computed on the code *before* this change touched these producers, for one
# fixed request each, with no `interventions` argument passed at all. Every one of these
# producers gains an `interventions: Sequence[Mapping[str, Any]] = ()` parameter (design
# decision 5); a request that never mentions it is exactly the request these ids were pinned
# against, so equality here is the "unchanged ids without interventions" failure mode made
# concrete: a producer that starts folding an empty `interventions` into its own identity
# inputs (instead of gating on `if resolved:`) fails this test immediately, without needing a
# second, intervened request to compare against.
# ---------------------------------------------------------------------------

_PINNED_LATENTS_ID = "95a34f6e70a47a8b5674118457d452a945ddd8e0c53c9fba8bedbd23d91b1c36"
_PINNED_TRANSITIONS_ID = "769557a7421bbe9f317d9446f9853404144b6a493971c94ab003ffbe3c253703"
_PINNED_ROLLOUTS_ID = "0a75605f8818b91b53c8b0e47f566183a476a60af97431594f2976c4fe2f8014"
_PINNED_SURPRISE_ID = "ab2091f45ec0ccc730b473aa30f2dd9a74995e2eceb615114240ba1acf5a1ad6"


def test_produce_latents_id_is_unchanged_without_interventions(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)
    artifact = produce_latents(
        store, model, _MODEL_IDENTITY, combined, spec, split="test", limit=6, seed=0, device=_DEVICE
    )
    assert artifact.hash == _PINNED_LATENTS_ID


def test_produce_transitions_id_is_unchanged_without_interventions(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)
    artifact = produce_transitions(
        store,
        model,
        _MODEL_IDENTITY,
        combined,
        spec,
        split="test",
        limit=6,
        seed=0,
        placebo_seed=0,
        device=_DEVICE,
    )
    assert artifact.hash == _PINNED_TRANSITIONS_ID


def test_produce_rollouts_id_is_unchanged_without_interventions(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)
    artifact = produce_rollouts(
        store,
        model,
        _MODEL_IDENTITY,
        combined,
        spec,
        split="test",
        limit=6,
        seed=0,
        max_horizon=1,
        device=_DEVICE,
    )
    assert artifact.hash == _PINNED_ROLLOUTS_ID


def test_produce_surprise_id_is_unchanged_without_interventions(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset)
    store = ArtifactStore(tmp_path)
    artifact = produce_surprise(
        store,
        model,
        _MODEL_IDENTITY,
        combined,
        spec,
        violations=["cross_episode"],
        split="test",
        limit=6,
        seed=0,
        device=_DEVICE,
    )
    assert artifact.hash == _PINNED_SURPRISE_ID


# Plans fixture (change `add-interventions`, task 2.1): reuses `tests/core/plans/test_producer.
# py`'s own `_closed_loop_run` helper, loaded by file path since the test tree carries no
# `__init__.py` packages -- the same already-proven "deliberately small and fast" closed-loop
# request that file's module docstring documents, rather than re-deriving its fixture here.
_PINNED_PLANS_ID = "affa2b21ab966fc4e7dad2250ac4a75740a036f91f59738abceebc2836d6ec66"


def _load_plans_producer_test_helpers():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parent / "plans" / "test_producer.py"
    spec = importlib.util.spec_from_file_location("_plans_test_producer_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_produce_plans_id_is_unchanged_without_interventions(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """A model-backed (`closed_loop`, `latent_mse`) plans request without `interventions`
    keeps the id it had before this change added the parameter (design decision 5: "the
    producers' version numbers stay unchanged, because absent interventions leave identity
    inputs unchanged")."""
    helpers = _load_plans_producer_test_helpers()
    artifact, _contract, _windows = helpers._closed_loop_run(
        synthetic_dataset, ArtifactStore(tmp_path)
    )
    assert artifact.hash == _PINNED_PLANS_ID


# =====================================================================================
# "Existing sites unchanged" (backbone-adapter spec.md, "Token reduction and positions
# respect the declared prefix") -- pinned on the branch base (commit 30baa82, before this
# change touched `_reduce_tokens`/`_reshape_encode_site`), before `Site.prefix`/`cls`/`read`/
# `index` had any effect on activations/latents production.
# =====================================================================================

_PINNED_LAYERED_ACTIVATIONS_ID = "0425edd11eba00d7769b3bfa495f50ec92efddf00a21aa0db27494dfb3f075ba"
_PINNED_LAYERED_LATENTS_ID = "da794dcfeee2f5b49e1ebc6f76ba8c1978544ee2856bd72efde29c7b44fcddb2"
_PINNED_LAYERED_WINDOWS = [2006, 2210, 2244, 2440]


def test_activations_and_latents_ids_unchanged_on_synthetic_layered(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Existing sites unchanged": producing `activations` and `latents` on
    `synthetic:layered` with the same parameters as before this change gives the exact ids
    pinned on the branch base, and the `synthetic:layered` sites it captures still keep one
    CLS token at position 0 (`prefix == 1`, `cls is True`, `read == "output"`, `index is
    None`)."""
    from worldmodel_dx.core.artifacts.activations import produce_activations
    from worldmodel_dx.core.runner.resolve import resolve_model

    combined, spec = _composition(synthetic_dataset)
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    windows = select_windows(combined, "test", limit=4, rng=np.random.default_rng(0))
    assert windows == _PINNED_LAYERED_WINDOWS

    for name, site in model.sites().items():
        assert site.prefix == 1, name
        assert site.cls is True, name
        assert site.read == "output", name
        assert site.index is None, name

    activations = produce_activations(
        store=ArtifactStore(tmp_path / "store-activations"),
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["encoder.blocks.0.resid_post", "projector.out"],
        selected_windows=windows,
    )
    latents = produce_latents(
        store=ArtifactStore(tmp_path / "store-latents"),
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        selected_windows=windows,
    )

    assert activations.hash == _PINNED_LAYERED_ACTIVATIONS_ID
    assert latents.hash == _PINNED_LAYERED_LATENTS_ID
