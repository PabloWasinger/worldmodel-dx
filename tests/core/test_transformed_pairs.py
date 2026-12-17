"""Tests for the `transformed_pairs` producer (change `add-equivariance-encoder`, task 1.1).

Failure modes this file captures (tasks.md 1.1):

- pairs built by re-rendering instead of `Symmetric.transform_obs`, or the turn index off by
  one or rotated the wrong way: "Exact pairs on the perfect preset" compares every row against
  the closed-form quarter-turn rotation of the `perfect` preset's centroid latent;
- the wrong frame of the window: the original latent must equal `produce_latents`' last slot
  for the same selection;
- names diverging from `output_schema`: "Shapes and names";
- the identity ignoring `turns`, `transform`, the env or the model, and a cached artifact
  re-encoding: "Identity";
- a world without `Symmetric` reaching the model: "World without the symmetry".
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.latents import produce_latents
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.transformed_pairs import (
    output_schema,
    produce_transformed_pairs,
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
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.dynamics import rotate_action
from worldmodel_dx.synthetic.model import SyntheticModel

_DEVICE = torch.device("cpu")
_LIMIT = 12


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-transformed-pairs-salt",
        created="2026-10-30T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    return (
        CombinedDataset([LoadedSource(source, manifest, selection)]),
        CompositionSpec(sources=[SourceSpec("A", "all")]),
    )


def _model(dataset: SyntheticDataset, preset: str = "perfect") -> SyntheticModelAdapter:
    return SyntheticModelAdapter(SyntheticModel.from_preset(preset, dataset.config, seed=0))


class _CountingModel:
    """Wraps a model and counts `encode` calls, to prove reuse and early refusal."""

    def __init__(self, inner: SyntheticModelAdapter) -> None:
        self.inner = inner
        self.encode_calls = 0

    def encode(self, pixels: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        self.encode_calls += 1
        return self.inner.encode(pixels, mode)

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


class _NoSymmetryAdapter:
    """An env adapter stub with no quarter-turn group actions."""

    env_id = "stub/no-symmetry"


def _produce(dataset, store, *, model=None, adapter=None, **overrides):
    combined, spec = _composition(dataset)
    kwargs = dict(
        store=store,
        model=model if model is not None else _model(dataset),
        model_identity={"preset": "perfect", "seed": 0},
        dataset=combined,
        spec=spec,
        adapter=adapter if adapter is not None else SyntheticWorldAdapter(),
        split="test",
        limit=_LIMIT,
        seed=0,
        device=_DEVICE,
    )
    kwargs.update(overrides)
    return produce_transformed_pairs(**kwargs)


# Scenario: Exact pairs on the perfect preset


def test_perfect_preset_pairs_are_the_exact_quarter_turn_of_the_centroid_latent(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    artifact = _produce(synthetic_dataset, ArtifactStore(tmp_path), turns=(1, 2, 3))
    z = artifact.arrays["z"].astype(np.float64)
    z_turns = artifact.arrays["z_turns"].astype(np.float64)

    assert artifact.meta["turns"] == [1, 2, 3]
    pairs = z.reshape(len(z), 3, 2)  # [agent, object, goal] canvas (x, y), arena centered at 0
    for index, k in enumerate((1, 2, 3)):
        expected = np.stack([[rotate_action(pair, k) for pair in row] for row in pairs]).reshape(
            z.shape
        )
        scale = np.linalg.norm(expected)
        assert np.linalg.norm(z_turns[index] - expected) / scale < 1e-6, f"turn {k}"


def test_original_latent_is_the_last_slot_of_latents_for_the_same_selection(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    store = ArtifactStore(tmp_path)
    pairs = _produce(synthetic_dataset, store)
    combined, spec = _composition(synthetic_dataset)
    latents = produce_latents(
        store=store,
        model=_model(synthetic_dataset),
        model_identity={"preset": "perfect", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        device=_DEVICE,
    )
    np.testing.assert_allclose(
        pairs.arrays["z"],
        latents.arrays["latents"][:, -1].astype(np.float32),
        atol=1e-2,  # latents stores float16
    )
    np.testing.assert_array_equal(
        pairs.arrays["window_episodes"], latents.arrays["window_episodes"]
    )


# Scenario: Shapes and names


def test_shapes_and_names_match_the_output_schema(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    artifact = _produce(synthetic_dataset, ArtifactStore(tmp_path), turns=(1, 3))
    z = artifact.arrays["z"]
    assert z.shape[0] == _LIMIT
    assert artifact.arrays["z_turns"].shape == (2, _LIMIT, z.shape[1])
    assert artifact.arrays["window_episodes"].shape == (_LIMIT,)
    assert set(artifact.arrays) == set(output_schema(turns=(1, 3)).names)


@pytest.mark.parametrize("turns", [(), (0,), (4,), (1, 1), (2, 1)])
def test_invalid_turns_are_refused(turns, synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    with pytest.raises(ValueError, match="turns"):
        _produce(synthetic_dataset, ArtifactStore(tmp_path), turns=turns)


# Scenario: Identity


def test_identity_tracks_inputs_and_reuses_the_cache(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    store = ArtifactStore(tmp_path)
    counting = _CountingModel(_model(synthetic_dataset))
    first = _produce(synthetic_dataset, store, model=counting)
    calls_after_first = counting.encode_calls
    again = _produce(synthetic_dataset, store, model=counting)

    assert again.hash == first.hash
    assert counting.encode_calls == calls_after_first  # cached: no re-encoding
    for key, value in first.arrays.items():
        np.testing.assert_array_equal(value, again.arrays[key])

    variants = [
        _produce(synthetic_dataset, store, turns=(1,)),
        _produce(synthetic_dataset, store, split="val"),
        _produce(
            synthetic_dataset,
            store,
            model=_model(synthetic_dataset, "mixed"),
            model_identity={"preset": "mixed", "seed": 0},
        ),
    ]
    hashes = {first.hash, *(variant.hash for variant in variants)}
    assert len(hashes) == 1 + len(variants)


def test_identity_includes_the_env(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    class _RenamedWorld(SyntheticWorldAdapter):
        env_id = "synthetic/renamed"

    store = ArtifactStore(tmp_path)
    base = _produce(synthetic_dataset, store)
    renamed = _produce(synthetic_dataset, store, adapter=_RenamedWorld())
    assert base.hash != renamed.hash


# Scenario: World without the symmetry


def test_world_without_symmetric_is_refused_before_encoding(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    counting = _CountingModel(_model(synthetic_dataset))
    with pytest.raises(TypeError, match="Symmetric"):
        _produce(
            synthetic_dataset,
            ArtifactStore(tmp_path),
            model=counting,
            adapter=_NoSymmetryAdapter(),
        )
    assert counting.encode_calls == 0


def test_runner_refuses_a_world_without_symmetric_before_loading_the_model(
    tmp_path, monkeypatch
) -> None:
    """Spec "World without the symmetry", at the runner: a run whose env is a registered world
    lacking `Symmetric` (Reacher) fails in static preflight, before `resolve_model` runs."""
    from worldmodel_dx.core.runner import run as run_module
    from worldmodel_dx.core.runner.schema import parse_run

    def _model_must_not_load(*args, **kwargs):
        raise AssertionError("resolve_model ran before preflight refused the world")

    monkeypatch.setattr(run_module, "resolve_model", _model_must_not_load)
    spec = parse_run(
        {
            "kind": "artifact",
            "name": "transformed_pairs_no_symmetry",
            "why": "preflight must refuse a world without quarter-turn symmetry",
            "artifact": "transformed_pairs",
            "model": "synthetic:perfect",
            "dataset": "synthetic",
            "env": "swm/ReacherDMControl-v0",
            "split": "test",
        }
    )
    with pytest.raises(ValueError, match="Symmetric"):
        run_module.run_resolved(spec, outputs_root=tmp_path)


def test_runner_produces_pairs_on_the_synthetic_world(tmp_path) -> None:
    """The runner builds the env adapter from the dataset's manifest and indexes the run."""
    from worldmodel_dx.core.runner.run import run_resolved
    from worldmodel_dx.core.runner.schema import parse_run
    from worldmodel_dx.core.runs.index import find_run

    spec = parse_run(
        {
            "kind": "artifact",
            "name": "transformed_pairs_synthetic",
            "why": "transformed_pairs through the runner on the fixture",
            "artifact": "transformed_pairs",
            "model": "synthetic:perfect",
            "dataset": "synthetic",
            "split": "test",
            "params": {"turns": [1, 2]},
        }
    )
    record = run_resolved(spec, outputs_root=tmp_path)
    assert find_run(tmp_path, record.run_id) is not None
    assert any(item.startswith("artifact:") for item in record.inputs)


def test_clip_encoders_are_refused_before_encoding(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """A single frame is not a valid input for a clip encoder (native mode `clip`)."""

    class _ClipModel(_CountingModel):
        encode_modes = ("clip", "per_frame")

    counting = _ClipModel(_model(synthetic_dataset))
    with pytest.raises(TypeError, match="per_frame"):
        _produce(synthetic_dataset, ArtifactStore(tmp_path), model=counting)
    assert counting.encode_calls == 0


# Change `add-equivariance-state-support`, task 1.1: paired states and actions (`targets`).
#
# Failure modes: states from the wrong frame, or actions from the wrong block; states
# standardized; a turned state built without `transform_state`, or turned the wrong way;
# blocked actions turned as one vector instead of per raw action; NaN actions stored as zero;
# `targets` off changing the existing artifact; `targets` on and off sharing one id; a dataset
# without states reaching the encoder.

#: The id `transformed_pairs` gave the default `_produce` call (turns 1-3) before `targets`
#: existed, pinned so that "Targets off keeps the artifact" catches any identity drift.
_PRE_TARGETS_ID = "4c8a8208ca41a2d634de25ec945a4063e9eef2dd850ace5369f21e0db35ddcc0"
_TARGET_ARRAYS = ("states", "states_turns", "actions", "actions_turns")


def _selected(dataset: SyntheticDataset) -> list[int]:
    combined, _spec = _composition(dataset)
    from worldmodel_dx.core.artifacts.windows import select_windows

    return select_windows(combined, "test")[:_LIMIT]


# Scenario: Turned states and actions on the fixture


def test_targets_hold_states_and_actions_turned_by_the_adapter(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    adapter = SyntheticWorldAdapter()
    artifact = _produce(synthetic_dataset, ArtifactStore(tmp_path), turns=(1, 2, 3), targets=True)
    states = artifact.arrays["states"].astype(np.float64)
    actions = artifact.arrays["actions"].astype(np.float64)
    assert states.shape == (_LIMIT, len(adapter.state_layout))
    assert actions.ndim == 3 and actions.shape[0] == _LIMIT and actions.shape[2] == 2
    assert artifact.arrays["states_turns"].shape == (3, *states.shape)
    assert artifact.arrays["actions_turns"].shape == (3, *actions.shape)
    for index, k in enumerate((1, 2, 3)):
        expected_states = np.stack([adapter.transform_state(row, k) for row in states])
        expected_actions = np.stack(
            [[adapter.transform_action(raw, k) for raw in block] for block in actions]
        )
        np.testing.assert_allclose(
            artifact.arrays["states_turns"][index], expected_states, atol=1e-9
        )
        np.testing.assert_allclose(
            artifact.arrays["actions_turns"][index], expected_actions, atol=1e-9
        )
    assert artifact.meta["state_layout"] == list(adapter.state_layout)
    assert artifact.meta["state_kinds"] == list(adapter.state_kinds)


# Scenario: Raw units


def test_targets_states_match_the_frame_the_producer_encoded(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Raw units", checked against an independent reference (Pablo's review of #136):
    the `perfect` preset's latent is the channel centroids of the frame the producer encoded,
    in canvas coordinates, so the stored agent and object positions must equal it. A state read
    one frame off moves the agent by about 0.08 and fails."""
    artifact = _produce(synthetic_dataset, ArtifactStore(tmp_path), targets=True)
    states = artifact.arrays["states"]
    latents = artifact.arrays["z"].astype(np.float64)
    np.testing.assert_allclose(states[:, :4], latents[:, :4], atol=1e-5)


def test_targets_actions_are_the_stored_block_after_the_last_frame(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, _spec = _composition(synthetic_dataset)
    windows = _selected(synthetic_dataset)
    artifact = _produce(
        synthetic_dataset, ArtifactStore(tmp_path), targets=True, selected_windows=windows
    )
    for row, window in enumerate(windows):
        np.testing.assert_array_equal(
            artifact.arrays["actions"][row].reshape(-1),
            combined[window]["action"][-1].numpy().reshape(-1),
        )


# Scenario: Actions that do not exist


class _NanActionSource(SyntheticSource):
    """A synthetic source whose every window stores a NaN action after its last frame."""

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = dict(super().__getitem__(index))
        action = sample["action"].clone()
        action[-1] = float("nan")
        sample["action"] = action
        return sample


def test_non_finite_actions_stay_non_finite(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    source = _NanActionSource(synthetic_dataset, dataset_uid="A", name="A")
    combined, spec = _composition(synthetic_dataset)
    combined = CombinedDataset(
        [LoadedSource(source, combined.sources[0].manifest, combined.sources[0].selection)]
    )
    artifact = produce_transformed_pairs(
        store=ArtifactStore(tmp_path),
        model=_model(synthetic_dataset),
        model_identity={"preset": "perfect", "seed": 0},
        dataset=combined,
        spec=spec,
        adapter=SyntheticWorldAdapter(),
        split="test",
        limit=_LIMIT,
        seed=0,
        device=_DEVICE,
        targets=True,
    )
    assert not np.isfinite(artifact.arrays["actions"]).any()
    assert not np.isfinite(artifact.arrays["actions_turns"]).any()
    assert np.isfinite(artifact.arrays["states"]).all()


# Scenario: Targets off keeps the artifact


def test_targets_off_keeps_the_arrays_and_the_id_of_the_existing_producer(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    artifact = _produce(synthetic_dataset, ArtifactStore(tmp_path), turns=(1, 2, 3))
    assert artifact.hash == _PRE_TARGETS_ID
    assert set(artifact.arrays) == {"z", "z_turns", "window_episodes"}


# Scenario: Targets change the identity


def test_targets_on_and_off_have_different_ids(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    store = ArtifactStore(tmp_path)
    off = _produce(synthetic_dataset, store)
    on = _produce(synthetic_dataset, store, targets=True)
    assert on.hash != off.hash
    assert set(_TARGET_ARRAYS) <= set(on.arrays)
    np.testing.assert_array_equal(on.arrays["z"], off.arrays["z"])
    assert output_schema(targets=True) != output_schema()


# Scenario: World without states


class _NoStateSource(SyntheticSource):
    """A synthetic source that exposes no `state` column."""

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = dict(super().__getitem__(index))
        sample.pop("state")
        return sample

    def get_col_data(self, column: str) -> np.ndarray:
        if column == "state":
            raise KeyError(column)
        return super().get_col_data(column)


def test_targets_without_states_are_refused_before_encoding(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    source = _NoStateSource(synthetic_dataset, dataset_uid="A", name="A")
    combined, spec = _composition(synthetic_dataset)
    combined = CombinedDataset(
        [LoadedSource(source, combined.sources[0].manifest, combined.sources[0].selection)]
    )
    model = _CountingModel(_model(synthetic_dataset))
    with pytest.raises(ValueError, match="state"):
        produce_transformed_pairs(
            store=ArtifactStore(tmp_path),
            model=model,
            model_identity={"preset": "perfect", "seed": 0},
            dataset=combined,
            spec=spec,
            adapter=SyntheticWorldAdapter(),
            split="test",
            limit=_LIMIT,
            seed=0,
            device=_DEVICE,
            targets=True,
        )
    assert model.encode_calls == 0
