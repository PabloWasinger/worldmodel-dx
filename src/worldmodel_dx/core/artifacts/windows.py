"""Window selection and batching over a composition (design "Contracts": windows.py;
decision 8).

`subsample` is ported verbatim from `extraction.py::subsample` at `2e5abcb`: below `limit`
it returns `indices` unchanged, otherwise it draws `limit` of them through `rng` without
replacement and returns them in their original order. `select_windows(dataset, split, *,
limit, rng)` reproduces the origin's draw order -- a reference that replays a probing run
draws the train subset first through the same generator, as `run_probe_experiment.py` did,
so a later draw of the test subset lands on the same windows (decision 8). `window_loader`
yields collated batches over a composition with NaN actions zeroed, as the origin's forward
pass always saw them.

Implemented by task 4.2.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import torch

from worldmodel_dx.core.data.composition import CombinedDataset
from worldmodel_dx.core.data.windows import collate_sequence_batch, composition_split_indices


def subsample(indices: Sequence[int], *, limit: int | None, rng: np.random.Generator) -> list[int]:
    """`indices` unchanged when `len(indices) <= limit` (or `limit is None`), else `limit`
    of them drawn without replacement through `rng`, in their original order (ported
    verbatim from `extraction.py::subsample`)."""
    indices = list(indices)
    if limit is None or len(indices) <= int(limit):
        return indices
    chosen = rng.choice(len(indices), size=int(limit), replace=False)
    return [indices[i] for i in np.sort(chosen)]


def select_windows(
    dataset: CombinedDataset,
    split: str,
    *,
    limit: int | None = None,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Window indices of `split` in `dataset`, subsampled to `limit` through `rng` when
    given (design decision 8)."""
    pool = composition_split_indices(dataset, split)
    if limit is None:
        return pool
    if rng is None:
        raise ValueError("select_windows needs an rng to subsample under a limit")
    return subsample(pool, limit=limit, rng=rng)


def window_loader(
    dataset: CombinedDataset, indices: Sequence[int], *, batch_size: int
) -> Iterator[dict[str, Any]]:
    """Collated batches of `dataset` at `indices`, `batch_size` windows at a time, with
    `action` NaN-free.

    Every batch also carries `window_index` (the original `indices` entry of each row) and
    `window_episode` (that window's combined episode id, `dataset.clip_indices[i][0]`) --
    `compute_latents` has no other way to recover per-window bookkeeping, since it sees only
    the batches this loader yields, never `dataset` or `indices` themselves.
    """
    indices = list(indices)
    for start in range(0, len(indices), int(batch_size)):
        chunk = indices[start : start + int(batch_size)]
        samples = [dataset[i] for i in chunk]
        batch = collate_sequence_batch(samples)
        batch["action"] = torch.nan_to_num(batch["action"], nan=0.0)
        batch["window_index"] = torch.tensor(chunk, dtype=torch.long)
        batch["window_episode"] = torch.tensor(
            [dataset.clip_indices[i][0] for i in chunk], dtype=torch.long
        )
        yield batch


def validate_selected_windows(
    dataset: CombinedDataset, split: str, selected_windows: Sequence[int]
) -> list[int]:
    """Validate and preserve an explicit ordered window population for one split."""
    selected: list[int] = []
    seen: set[int] = set()
    pool = set(composition_split_indices(dataset, split))
    for value in selected_windows:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError("selected_windows must contain integer window indices")
        index = int(value)
        if index in seen:
            raise ValueError("selected_windows must be unique")
        if index not in pool:
            raise ValueError(f"selected window {index} is not in split {split!r}")
        seen.add(index)
        selected.append(index)
    if not selected:
        raise ValueError("selected_windows must not be empty")
    return selected
