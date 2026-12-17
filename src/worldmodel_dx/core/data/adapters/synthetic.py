"""The synthetic fixture's source for a composition (design "Contracts": decision 3).

Implements `SyntheticSource(dataset, *, dataset_uid, name)` over
`worldmodel_dx.synthetic.data.SyntheticDataset`, presenting the same window interface a
swm dataset gives `composition.py` -- `clip_indices`, `lengths`, `get_col_data` and
`__getitem__` returning swm-shaped windows -- plus `manifest()`, so two synthetic sources
with different `dataset_uid` compose, select and split exactly like two swm datasets would,
without a stored Lance file (decision 3: two sources make the seam real).

`SyntheticSource`'s constructor takes no `num_steps`/`frameskip`: it fixes them to
`_NUM_STEPS = 4` and `_FRAMESKIP = 1`, matching `CompositionSpec`'s own defaults, so a plain
composition of synthetic sources needs no extra load-shape configuration. Windows come from
`SyntheticDataset.windows`, whose `action` field carries a `frameskip` axis of size 1 at this
fixed frameskip; `__getitem__` squeezes it so `action` is `(history, action_dim)`, the same
two-dimensional shape `windows.collate_sequence_batch` and a swm dataset's window both use.

`manifest()` mints a current-version `DatasetManifest` for this in-memory dataset: since there
is no file to hash, `content_hash` hashes the dataset's own arrays instead of
`manifest.compute_content_hash` (which needs a path on disk). Composition tests still build
manifests directly (`tests/core/test_composition.py`'s `_manifest` helper) so a source's
`dataset_uid` can differ from its manifest's without recomputing a real hash each time; the
reference test also verifies that the source's own manifest uses version 3.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import numpy as np
import torch

from worldmodel_dx.core.data.manifest import (
    DEFAULT_SPLIT_SALT,
    MANIFEST_VERSION,
    DatasetManifest,
)
from worldmodel_dx.synthetic.data import SyntheticDataset, SyntheticWindows

# Fixed window shape (design "Contracts": SyntheticSource takes no num_steps/frameskip),
# matching CompositionSpec's own defaults.
_NUM_STEPS = 4
_FRAMESKIP = 1

# The environment id this fixture stands in for (matches core.env.adapters.synthetic's own
# PushWorld adapter, `env_id = "synthetic/PushWorld-v1"`).
_ENV_ID = "synthetic/PushWorld-v1"


def _content_hash(dataset: SyntheticDataset) -> str:
    """A content hash of `dataset`'s own arrays -- there is no file on disk to hash, so
    identity comes from the data itself instead of `manifest.compute_content_hash`."""
    digest = hashlib.sha256()
    for array in (
        dataset.pixels,
        dataset.state,
        dataset.goal_state,
        dataset.action,
        dataset.episode_idx,
        dataset.step_idx,
    ):
        digest.update(np.ascontiguousarray(array).tobytes())
    return f"sha256:{digest.hexdigest()}"


class SyntheticSource:
    """Presents a `SyntheticDataset` with a manifest and a swm-style window interface."""

    def __init__(self, dataset: SyntheticDataset, *, dataset_uid: str, name: str) -> None:
        self._dataset = dataset
        self._dataset_uid = dataset_uid
        self._name = name
        self._windows: SyntheticWindows = dataset.windows(_NUM_STEPS, _FRAMESKIP)

        max_steps = dataset.config.max_steps
        n_rows = dataset.state.shape[0]
        n_episodes = n_rows // max_steps if max_steps else 0
        self.lengths: list[int] = [max_steps] * n_episodes
        self.clip_indices: list[tuple[int, int]] = [
            (int(episode), int(steps[0]))
            for episode, steps in zip(
                self._windows.episode_idx, self._windows.step_idx, strict=True
            )
        ]

    def __len__(self) -> int:
        return len(self.clip_indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        action = np.ascontiguousarray(self._windows.action[index, :, 0, :], dtype=np.float32)
        return {
            "pixels": torch.from_numpy(np.ascontiguousarray(self._windows.pixels[index])),
            "action": torch.from_numpy(action),
            "state": torch.from_numpy(
                np.ascontiguousarray(self._windows.state[index], dtype=np.float32)
            ),
        }

    def get_col_data(self, column: str) -> np.ndarray:
        return np.asarray(getattr(self._dataset, column))

    def manifest(self) -> DatasetManifest:
        """A `DatasetManifest` for this in-memory source (see module docstring)."""
        return DatasetManifest(
            dataset_id=self._name,
            content_hash=_content_hash(self._dataset),
            dataset_uid=self._dataset_uid,
            n_episodes=len(self.lengths),
            split_salt=DEFAULT_SPLIT_SALT,
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            env_id=_ENV_ID,
            collection_config=dict(self._dataset.metadata),
            version=MANIFEST_VERSION,
        )
