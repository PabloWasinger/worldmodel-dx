"""Window and split indices, batching, and action statistics
(design "Contracts": windows.py; decisions 5, 6).

`clip_episode_ids` reads the episode id of every window of a swm-style dataset from its
`clip_indices`. `episode_split_indices` and `composition_split_indices` turn a manifest's
(or a composition's) episode split into window indices for train and val, excluding test
episodes entirely -- the window-level random split of the origin (`make_split_indices`) is
the leakage trap this change does not port (decision 6). `collate_sequence_batch` stacks a
list of window samples into a batch. `ActionTransformDataset` zeroes NaN actions while
keeping the original action tensor. `column_stats` is the NaN-safe, per-dimension mean and
clamped standard deviation of a dataset column, optionally restricted to given episodes;
`action_stats` calls it for the action column over train episodes only, so the encoder's
input normalization never sees val or test statistics (decision 5).

Ported from `$WMDX_LEGACY_REPO/src/jepa_interp/training/data.py` (`clip_episode_ids`,
`episode_split_indices`, `composition_split_indices`, `collate_sequence_batch`,
`make_split_indices` deliberately dropped, decision 6) and `training/transforms.py`
(`column_stats`, moved here unchanged since it is a property of windows, not of the pixel
pipeline that stays with the model adapter). `ActionTransformDataset` and `action_stats` are
new: the origin's `ActionTransformDataset` took an `action_transform` mode and zeroed the
whole column unconditionally; this one always zeroes only the NaN entries (module docstring),
and `action_stats` (decision 5) did not exist in the origin as a standalone function -- it
was `attach_input_transform`'s per-column loop, restricted here to the `action` column only
so the model adapter can consume `(mean, std)` directly as its `action_scaler`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
from worldmodel_dx.core.data.manifest import DatasetManifest

_MIN_STD = 1e-8


def clip_episode_ids(dataset: Any) -> list[int]:
    """Episode id of every window in a swm-style dataset, read from `clip_indices`."""
    clip_indices = getattr(dataset, "clip_indices", None)
    if clip_indices is None:
        raise TypeError(
            "Dataset does not expose clip_indices; episode-level splits need a "
            "swm-style episode dataset"
        )
    return [ep for ep, _start in clip_indices]


def episode_split_indices(dataset: Any, manifest: DatasetManifest) -> tuple[list[int], list[int]]:
    """Window indices for train and val according to `manifest`'s episode splits; test
    episodes never appear in either."""
    episode_ids = clip_episode_ids(dataset)
    n_episodes = max(episode_ids) + 1 if episode_ids else 0
    if n_episodes > manifest.n_episodes:
        raise ValueError(
            f"Dataset has {n_episodes} episodes but manifest declares "
            f"{manifest.n_episodes}; regenerate the manifest"
        )
    train_eps = manifest.episodes("train")
    val_eps = manifest.episodes("val")
    train_indices = [i for i, ep in enumerate(episode_ids) if ep in train_eps]
    val_indices = [i for i, ep in enumerate(episode_ids) if ep in val_eps]
    if not train_indices or not val_indices:
        raise ValueError(
            "Manifest splits produced an empty train or val partition for this dataset "
            f"(train={len(train_indices)}, val={len(val_indices)} windows)"
        )
    return train_indices, val_indices


def composition_split_indices(dataset: CombinedDataset, split: str) -> list[int]:
    """Window indices of `dataset` that fall in `split`, derived per source from each
    window's stable episode uid."""
    labels = dataset.split_labels()
    return [i for i, uid in enumerate(dataset.window_episode_uids()) if labels[uid] == split]


def _validate_sample(sample: dict[str, Any]) -> None:
    for key in ("pixels", "action"):
        if key not in sample:
            raise KeyError(f"Sample is missing required key {key!r}")
        if not torch.is_tensor(sample[key]):
            raise TypeError(f"Sample key {key!r} must be a torch.Tensor")
    if sample["pixels"].ndim != 4:
        raise ValueError(f"Expected pixels shape (T,C,H,W), got {tuple(sample['pixels'].shape)}")
    if sample["action"].ndim != 2:
        raise ValueError(f"Expected action shape (T,A), got {tuple(sample['action'].shape)}")


def _validate_batch(batch: dict[str, torch.Tensor]) -> None:
    pixels = batch["pixels"]
    action = batch["action"]
    if pixels.ndim != 5:
        raise ValueError(f"Expected batched pixels shape (B,T,C,H,W), got {tuple(pixels.shape)}")
    if action.ndim != 3:
        raise ValueError(f"Expected batched action shape (B,T,A), got {tuple(action.shape)}")
    if pixels.shape[:2] != action.shape[:2]:
        raise ValueError(
            "Pixels and actions must share batch/time dimensions, "
            f"got {tuple(pixels.shape[:2])} and {tuple(action.shape[:2])}"
        )


def collate_sequence_batch(samples: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Stack a non-empty list of window samples into one tensor batch per key."""
    if not samples:
        raise ValueError("Cannot collate an empty batch.")
    _validate_sample(samples[0])
    keys = [key for key, value in samples[0].items() if torch.is_tensor(value)]
    batch = {key: torch.stack([sample[key] for sample in samples], dim=0) for key in keys}
    _validate_batch(batch)
    return batch


class ActionTransformDataset:
    """Wraps a dataset, zeroing NaN entries of its `action` column while keeping the
    original tensor under `original_action`.

    Unlike the origin's `ActionTransformDataset` (an unconditional `action_transform="zero"`
    that replaced the whole column), this always cleans only the NaN entries -- the origin's
    unconditional mode is not ported. Forwards `clip_indices`, `lengths` and `get_col_data` so
    a wrapped source still satisfies the interface `composition.CombinedDataset` needs
    (decision 3).
    """

    def __init__(self, dataset: Any) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = dict(self.dataset[index])
        action = sample.get("action")
        if action is None or not torch.is_tensor(action):
            raise KeyError("ActionTransformDataset requires tensor key 'action'.")
        sample["original_action"] = action
        sample["action"] = torch.nan_to_num(action, nan=0.0)
        return sample

    @property
    def clip_indices(self) -> Any:
        return self.dataset.clip_indices

    @property
    def lengths(self) -> Any:
        return self.dataset.lengths

    def get_col_data(self, column: str) -> Any:
        return self.dataset.get_col_data(column)


def column_stats(
    dataset: Any,
    column: str,
    *,
    episodes: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NaN-safe per-dimension mean and clamped standard deviation of `column`, restricted
    to `episodes` when given."""
    col_data = dataset.get_col_data(column)
    data = torch.from_numpy(np.asarray(col_data))
    if episodes is not None:
        lengths = np.asarray(dataset.lengths)
        if int(lengths.sum()) != len(data):
            raise ValueError(
                f"Column {column!r} has {len(data)} rows but episode lengths sum to "
                f"{int(lengths.sum())}; cannot filter by episode"
            )
        row_episode = np.repeat(np.arange(len(lengths)), lengths)
        data = data[torch.from_numpy(np.isin(row_episode, list(episodes)))]
    data = data[~torch.isnan(data).any(dim=1)]
    if not len(data):
        raise ValueError(f"Column {column!r} has no valid (non-NaN) rows to compute stats")
    mean = data.mean(0, keepdim=True).clone()
    if len(data) == 1:
        std = torch.full_like(mean, _MIN_STD)
    else:
        std = data.std(0, keepdim=True).clamp_min(_MIN_STD).clone()
    return mean, std


def action_stats(dataset: Any, spec: CompositionSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """`column_stats` for the action column over `dataset`'s train episodes only -- the
    action scaler the model adapter consumes (decision 5)."""
    del spec  # reserved for a future column selection; the action column is fixed today
    episodes = dataset.split_episode_indices("train")
    return column_stats(dataset, "action", episodes=episodes)
