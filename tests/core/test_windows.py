"""Tests for window and split indices, batching, and action statistics (design "Contracts":
windows.py; spec.md "Window and split indices" and "Action statistics from train episodes"
requirements; decisions 5, 6).

Task 3.1's four behaviors, each with a minimal SWM-style fake dataset (mirroring the origin
`tests/test_composition.py::ToyDataset` and `tests/test_training_data.py::ToySequenceDataset`
at `2e5abcb`, not `SyntheticSource` -- these functions only need `clip_indices`/`lengths`/
`get_col_data`, so a fake with hand-picked numbers keeps the arithmetic checkable by eye):

- `episode_split_indices`: train and val window indices never touch a test episode (decision 6:
  the leakage trap this change does not port is the *window-level* random split, `make_split_
  indices`; episode splits from the manifest are the only kind implemented here).
- `collate_sequence_batch`: stacks a list of window samples into one tensor batch per key.
- `ActionTransformDataset`: zeroes only the NaN entries of `action`, keeping the untouched
  original under `original_action` -- new behavior, not the origin's unconditional `action_
  transform="zero"` (windows.py's own module docstring already commits to this: "zeroes NaN
  actions while keeping the original action tensor").
- `action_stats`: NaN-safe mean/std of the action column over train episodes only (decision 5);
  corrupting every val/test episode's actions must not move the statistics.

Every function under test is still the task-1.1 skeleton (`raise NotImplementedError`) and
`CombinedDataset`/`CompositionSpec` (needed by the `action_stats` test) are still zero-field
stubs: every test below fails until task 3.2 implements `windows.py` and `composition.py` --
task 3.1's red state.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.data.windows import (
    ActionTransformDataset,
    action_stats,
    clip_episode_ids,
    collate_sequence_batch,
    column_stats,
    episode_split_indices,
)


class ToyEpisodeDataset:
    """SWM-style: stride-1 windows inside fixed-length episodes; nothing else `clip_episode_ids`
    or `episode_split_indices` needs."""

    def __init__(self, episode_lengths: list[int], num_steps: int = 4) -> None:
        self.lengths = list(episode_lengths)
        self.clip_indices = [
            (ep, start)
            for ep, length in enumerate(episode_lengths)
            for start in range(length - num_steps + 1)
        ]

    def __len__(self) -> int:
        return len(self.clip_indices)


class ToySequenceDataset:
    """One `(pixels, action, state)` window per index, values keyed to `index` so a batch's
    stacking order is checkable (mirrors the origin's `ToySequenceDataset`)."""

    def __init__(self, steps: int = 4) -> None:
        self.steps = steps

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "pixels": torch.full((self.steps, 3, 8, 8), index, dtype=torch.uint8),
            "action": torch.ones(self.steps, 2, dtype=torch.float32) * index,
            "state": torch.arange(self.steps * 2, dtype=torch.float32).reshape(self.steps, 2),
        }


class ToyNaNActionDataset:
    """A single window whose `action` column carries some NaN entries, so
    `ActionTransformDataset` has something to clean."""

    def __init__(self) -> None:
        self._action = torch.tensor([[1.0, float("nan")], [2.0, 3.0], [float("nan"), float("nan")]])

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"pixels": torch.zeros(3, 3, 4, 4), "action": self._action.clone()}


class ToyActionColumnSource:
    """A single-source, SWM-style dataset exposing what `column_stats`/`action_stats` read
    (per-episode `lengths` and the flat `action` column via `get_col_data`) plus a real
    `__getitem__`: `CombinedDataset.__init__` validates every source's tensor schema eagerly,
    by indexing it once even when it is the composition's only source (see
    `test_composition.py::test_combine_rejects_mismatched_tensor_schema`, which triggers that
    same check with no subsequent indexing of its own), so this cannot stay a stub. Every
    window returns the `action` rows of its own episode, one consistent `(rows_per_episode,
    action_dim)` shape across all windows -- schema-valid, and disjoint in content from what
    `get_col_data` later returns so the test cannot pass by accident. `set_action` lets a test
    mutate rows after computing statistics, without touching `lengths` or `clip_indices`."""

    def __init__(self, action_by_episode: list[np.ndarray]) -> None:
        self._action_by_episode = action_by_episode
        self.lengths = [len(rows) for rows in action_by_episode]
        self.clip_indices = [(ep, 0) for ep in range(len(action_by_episode))]

    def set_action(self, episode: int, value: float) -> None:
        self._action_by_episode[episode][:] = value

    def __len__(self) -> int:
        return len(self.clip_indices)

    def get_col_data(self, column: str) -> np.ndarray:
        assert column == "action"
        return np.concatenate(self._action_by_episode, axis=0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode, _start = self.clip_indices[index]
        return {"action": torch.as_tensor(self._action_by_episode[episode], dtype=torch.float32)}


def _manifest(n_episodes: int, *, salt: str = "test-windows-salt") -> DatasetManifest:
    return DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=n_episodes,
        split_salt=salt,
        created="2026-06-10T00:00:00+00:00",
    )


def test_episode_split_indices_never_include_test_episodes() -> None:
    dataset = ToyEpisodeDataset([8] * 12)
    manifest = _manifest(12)

    train_indices, val_indices = episode_split_indices(dataset, manifest)

    episode_ids = clip_episode_ids(dataset)
    train_episodes = {episode_ids[i] for i in train_indices}
    val_episodes = {episode_ids[i] for i in val_indices}
    test_episodes = set(manifest.episodes("test"))

    assert train_episodes.isdisjoint(test_episodes)
    assert val_episodes.isdisjoint(test_episodes)
    assert train_episodes.isdisjoint(val_episodes)
    assert train_episodes == set(manifest.episodes("train"))
    assert val_episodes == set(manifest.episodes("val"))


def test_collate_sequence_batch_stacks_tensors_per_key() -> None:
    dataset = ToySequenceDataset()

    batch = collate_sequence_batch([dataset[0], dataset[1]])

    assert batch["pixels"].shape == (2, 4, 3, 8, 8)
    assert batch["pixels"].dtype == torch.uint8
    assert batch["action"].shape == (2, 4, 2)
    assert batch["state"].shape == (2, 4, 2)
    assert torch.equal(batch["action"][1], torch.ones(4, 2))


def test_action_transform_dataset_zeroes_nan_actions_and_keeps_original() -> None:
    dataset = ToyNaNActionDataset()
    wrapped = ActionTransformDataset(dataset)

    sample = wrapped[0]

    expected_clean = torch.tensor([[1.0, 0.0], [2.0, 3.0], [0.0, 0.0]])
    assert torch.equal(sample["action"], expected_clean)
    assert not torch.isnan(sample["action"]).any()
    original = dataset[0]["action"]
    assert torch.isnan(original).any()  # the fixture's own action really does carry NaNs
    # torch.equal treats NaN != NaN (it is `(a == b).all()`, never true once either operand
    # carries a NaN), so it can never confirm "kept the original, NaNs included" -- that is
    # exactly the case this test sets up. allclose's equal_nan=True is the comparison that
    # actually expresses the intent: same values, NaNs in the same places (task 3.2 finding).
    assert torch.allclose(sample["original_action"], original, equal_nan=True)


def test_action_stats_ignores_val_and_test_values() -> None:
    n_episodes = 12
    rows_per_episode = 5
    action_by_episode = [
        np.full((rows_per_episode, 2), float(episode), dtype=np.float64)
        for episode in range(n_episodes)
    ]
    source = ToyActionColumnSource(action_by_episode)
    manifest = _manifest(n_episodes)
    combined = CombinedDataset([LoadedSource(source, manifest, frozenset(range(n_episodes)))])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])

    mean_before, std_before = action_stats(combined, spec)

    non_train_episodes = set(manifest.episodes("val")) | set(manifest.episodes("test"))
    for episode in non_train_episodes:
        source.set_action(episode, 1e6)

    mean_after, std_after = action_stats(combined, spec)

    assert torch.equal(mean_before, mean_after)
    assert torch.equal(std_before, std_after)


def test_column_stats_preserves_sample_std_for_multiple_valid_rows() -> None:
    source = ToyActionColumnSource([np.array([[1.0, 10.0], [3.0, 14.0]], dtype=np.float64)])

    mean, std = column_stats(source, "action")

    assert torch.equal(mean, torch.tensor([[2.0, 12.0]], dtype=torch.float64))
    assert torch.allclose(std, torch.tensor([[2**0.5, 8**0.5]], dtype=torch.float64))


def test_column_stats_singleton_valid_row_uses_finite_lower_bound() -> None:
    source = ToyActionColumnSource([np.array([[7.0, 9.0]], dtype=np.float64)])

    mean, std = column_stats(source, "action")

    assert torch.equal(mean, torch.tensor([[7.0, 9.0]], dtype=torch.float64))
    assert torch.isfinite(std).all()
    assert torch.equal(std, torch.full_like(std, 1e-8))


def test_column_stats_rejects_all_invalid_rows() -> None:
    source = ToyActionColumnSource([np.array([[float("nan"), float("nan")]], dtype=np.float64)])

    with pytest.raises(ValueError, match="no valid .* rows"):
        column_stats(source, "action")
