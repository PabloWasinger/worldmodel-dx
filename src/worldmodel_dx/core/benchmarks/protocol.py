"""The benchmark adapter contract (design decision 1; proposal "What Changes": "the
`BenchmarkAdapter` protocol").

`BenchmarkAdapter` is a runtime-checkable Protocol an adapter implements to expose a benchmark's
clips, official splits, and per-clip labels and groups, without the repository ever downloading
benchmark data (ADR-0033). `ClipBatch` is what `load` returns: a batch of clips at specific frame
indices, ready for a model's `encode`.

Adapters live outside `core/` (`src/worldmodel_dx/benchmarks/`) because they only read files: no
simulation, no oracle, nothing that certifies. `core/benchmarks/` holds only this contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from worldmodel_dx.core.benchmarks.manifest import BenchmarkManifest


@dataclass
class ClipBatch:
    """A batch of benchmark clips at specific frame indices, ready for `model.encode`.

    `pixels` is uint8 `(B, T, C, H, W)` -- the repository's pixel convention (design decision
    1) -- already indexed to the frame indices the caller requested. `labels` is `(B,)` int64
    for classification or `(B, dim)` float32 for regression. `groups` is `(B,)` int64: the
    group code each clip belongs to (a rollout, for the synthetic benchmark), never the clip
    index itself, so held-out selection can cluster by group.
    """

    pixels: np.ndarray
    labels: np.ndarray
    groups: np.ndarray

    def __post_init__(self) -> None:
        if self.pixels.ndim != 5:
            raise ValueError(f"Expected pixels shaped (B,T,C,H,W), got {tuple(self.pixels.shape)}")
        if self.pixels.dtype != np.uint8:
            raise ValueError(f"Expected pixels dtype uint8, got {self.pixels.dtype}")
        batch_size = self.pixels.shape[0]
        if self.labels.shape[0] != batch_size:
            raise ValueError(
                f"labels must share the batch size {batch_size}, got {self.labels.shape}"
            )
        if self.groups.shape != (batch_size,):
            raise ValueError(f"groups must be ({batch_size},), got {tuple(self.groups.shape)}")

    @property
    def batch_size(self) -> int:
        return int(self.pixels.shape[0])


@runtime_checkable
class BenchmarkAdapter(Protocol):
    """Reads a benchmark's clips, official splits, and per-clip labels and groups.

    `name` is the registry name. `manifest()` returns the benchmark's identity
    (`core/benchmarks/manifest.py`). `clip_ids(split)` returns that split's clip ids in a
    deterministic (adapter-defined, stable across calls) order -- callers rely on this order
    for `limit` selection (design decision 4). `readout_window(clip_id)` returns the clip's own
    `[start, end)` readout window in clip-local frame indices (design decision 3): the window a
    label was planted against, and the range `frames` sampling stays inside. `load` returns the
    pixels, labels and groups for the given clip ids at the given per-clip frame indices, one
    row per clip id in the order given. `group_names()` returns the name of every group code the
    benchmark declares (design decision 1) -- real benchmarks name their groups (scenes,
    scenarios), so a code alone is not descriptive; the synthetic adapter names its groups
    `"rollout-<code>"`.
    """

    name: str

    def manifest(self) -> BenchmarkManifest: ...

    def clip_ids(self, split: str) -> list[str]: ...

    def readout_window(self, clip_id: str) -> tuple[int, int]: ...

    def load(self, clip_ids: list[str], frame_indices: list[list[int]]) -> ClipBatch: ...

    def group_names(self) -> dict[int, str]: ...
