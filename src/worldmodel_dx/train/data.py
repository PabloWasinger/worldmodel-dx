"""Datamodule for LeWM training runs (task 5.1 of `port-train`).

`JEPATrainDataModule` loads a `dataset` reference (`"synthetic"` or a dataset uid, the same
strings `configs/data/{synthetic,pusht_weak}.yaml` set) through `core.runner.resolve
.resolve_data` -- the same composition/window layer the evaluation runner uses (`core/data`),
so a training composition and an evaluation composition of the same ref agree. The window
shape is `num_steps = history_size + num_preds` (tasks.md 5.1): one training example is
`history_size` conditioning frames plus `num_preds` predicted ones. Train/val windows are
split per episode through `windows.composition_split_indices` (test episodes never appear in
either), and every window's pixels are put through the same pixel pipeline
`families/lewm/adapter.py::LewmModel` applies at inference (design decision 2: uint8 to float
in `[0, 1]`, ImageNet normalize, resize to `img_size`), so a checkpoint sees the same pixel
statistics whether it is training or being evaluated through `load_lewm_run`.

`action_dim` (measured off a loaded sample, not the collection spec: a source's window loader
may stack actions across skipped frames -- origin `training/run.py::infer_action_dim`) and
`action_stats` (the `(mean, std)` action z-score computed over train episodes only, design
decision 5 of `add-model-protocol`'s own resolve.py) are exposed for `run_training` (task
5.1) to wire into `build_model` and to persist for a future evaluation's `input_norm`.

Task 8.1 (input normalization parity): when `input_norm=True` (the constructor default,
matching `configs/train.yaml`'s new default), `setup` computes `action_stats` once, from the
train split only, and both `train_dataset`/`val_dataset` z-score their `action` column with
those same train-only statistics (never their own) before `JEPALightningModule` ever sees
them -- the origin's `training/transforms.py::attach_input_transform`. `input_norm=False`
leaves `action` raw, unchanged from today's behavior.
"""

from __future__ import annotations

from typing import Any

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.windows import (
    action_stats as _action_stats,
)
from worldmodel_dx.core.data.windows import (
    collate_sequence_batch,
    composition_split_indices,
)
from worldmodel_dx.core.model.families.lewm.adapter import _IMAGENET_MEAN, _IMAGENET_STD
from worldmodel_dx.core.runner.resolve import resolve_data
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset, collect


def infer_action_dim(dataset: Any) -> int:
    """Action dimensionality as the model will actually receive it, measured from a loaded
    sample rather than the collection spec (origin `training/run.py::infer_action_dim`)."""
    action = dataset[0]["action"]
    if not torch.is_tensor(action) or action.ndim != 2:
        raise ValueError("Expected dataset samples to expose action tensors with shape (T,A).")
    return int(action.shape[-1])


def _pixel_pipeline(img_size: int) -> v2.Compose:
    """The training pixel pipeline: the same order `families/lewm/adapter.py::LewmModel`
    applies at inference (design decision 2), built from its own ImageNet constants so the
    two never drift apart."""
    return v2.Compose(
        [
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(_IMAGENET_MEAN), std=list(_IMAGENET_STD)),
            v2.Resize(int(img_size), antialias=True),
        ]
    )


class _WindowDataset(Dataset):
    """A composition restricted to `indices`, with its `pixels` put through the pixel
    pipeline per window (design decision 2). `state` passes through unchanged --
    `JEPALightningModule.compute_losses` (task 3.1) already NaN-zeros `action` itself.
    `action` is z-scored with `action_mean`/`action_std` (task 8.1) when both are given --
    train and val windows alike, always with the same train-only statistics."""

    def __init__(
        self,
        dataset: CombinedDataset,
        indices: list[int],
        transform: v2.Compose,
        *,
        action_mean: torch.Tensor | None = None,
        action_std: torch.Tensor | None = None,
    ) -> None:
        self._dataset = dataset
        self._indices = indices
        self._transform = transform
        self._action_mean = action_mean
        self._action_std = action_std

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = dict(self._dataset[self._indices[index]])
        sample["pixels"] = self._transform(sample["pixels"])
        if self._action_mean is not None and self._action_std is not None:
            sample["action"] = (sample["action"] - self._action_mean) / self._action_std
        return sample


class _SyntheticTrainSource(SyntheticSource):
    """`SyntheticSource` over arbitrary `(num_steps, frameskip)`, flattening each window's
    `frameskip` action block into `(num_steps, frameskip * raw_action_dim)` to match
    collected window shapes."""

    def __init__(
        self,
        dataset: SyntheticDataset,
        *,
        dataset_uid: str,
        name: str,
        num_steps: int,
        frameskip: int,
    ) -> None:
        super().__init__(dataset, dataset_uid=dataset_uid, name=name)
        self._num_steps = num_steps
        self._windows = dataset.windows(num_steps, frameskip)
        self.clip_indices = [
            (int(episode), int(steps[0]))
            for episode, steps in zip(
                self._windows.episode_idx, self._windows.step_idx, strict=True
            )
        ]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        action = np.ascontiguousarray(
            self._windows.action[index].reshape(self._num_steps, -1),
            dtype=np.float32,
        )
        return {
            "pixels": torch.from_numpy(np.ascontiguousarray(self._windows.pixels[index])),
            "action": torch.from_numpy(action),
            "state": torch.from_numpy(
                np.ascontiguousarray(self._windows.state[index], dtype=np.float32)
            ),
        }


def _build_synthetic_train_composition(
    *, num_steps: int, frameskip: int
) -> tuple[CombinedDataset, CompositionSpec]:
    raw = collect(SyntheticConfig(), "mixed", n_episodes=64, seed=0)
    source = _SyntheticTrainSource(
        raw,
        dataset_uid="synthetic",
        name="synthetic",
        num_steps=num_steps,
        frameskip=frameskip,
    )
    manifest = source.manifest()
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    dataset = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(
        sources=[SourceSpec("synthetic", "all")],
        format=None,
        num_steps=num_steps,
        frameskip=frameskip,
    )
    return dataset, spec


class JEPATrainDataModule(L.LightningDataModule):
    """Loads `ref` (design "Contracts": `resolve_data`) into a `CombinedDataset`, splits it
    per episode into train/val windows of `history_size + num_preds` steps, and serves them
    through the shared pixel pipeline. `setup` is idempotent and safe to call before
    `Trainer.fit` (to read `action_dim`/`action_stats` while building the model)."""

    def __init__(
        self,
        ref: str,
        *,
        history_size: int,
        num_preds: int = 1,
        frameskip: int = 1,
        img_size: int,
        batch_size: int = 32,
        num_workers: int = 0,
        input_norm: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(frameskip, bool) or not isinstance(frameskip, int) or frameskip <= 0:
            raise ValueError(f"frameskip must be a positive integer, got {frameskip!r}")
        self.ref = ref
        self.history_size = history_size
        self.num_preds = num_preds
        self.frameskip = frameskip
        self.img_size = img_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.input_norm = input_norm
        self._transform = _pixel_pipeline(img_size)

        self.dataset: CombinedDataset | None = None
        self.spec: CompositionSpec | None = None
        self.train_dataset: _WindowDataset | None = None
        self.val_dataset: _WindowDataset | None = None
        self._action_normalizer: tuple[torch.Tensor, torch.Tensor] | None = None

    def setup(self, stage: str | None = None) -> None:
        del stage
        if self.dataset is not None:
            return
        num_steps = self.history_size + self.num_preds
        if self.ref == "synthetic" and (self.frameskip != 1 or num_steps != 4):
            # `resolve_data("synthetic")` fixes `num_steps=4, frameskip=1`; build the
            # windowed synthetic training composition directly when training overrides them.
            self.dataset, self.spec = _build_synthetic_train_composition(
                num_steps=num_steps, frameskip=self.frameskip
            )
        else:
            composition_spec = CompositionSpec(
                sources=[SourceSpec(self.ref, "all")],
                num_steps=num_steps,
                frameskip=self.frameskip,
            )
            self.dataset, self.spec = resolve_data(self.ref, spec=composition_spec)
        train_indices = composition_split_indices(self.dataset, "train")
        val_indices = composition_split_indices(self.dataset, "val")
        if not train_indices or not val_indices:
            raise ValueError(
                "Composition splits produced an empty train or val partition "
                f"(train={len(train_indices)}, val={len(val_indices)} windows)"
            )
        action_mean: torch.Tensor | None = None
        action_std: torch.Tensor | None = None
        if self.input_norm:
            # Train-only statistics (task 8.1), applied to both splits -- never val/test
            # statistics, and never recomputed per split.
            action_mean, action_std = self.action_stats()
        self.train_dataset = _WindowDataset(
            self.dataset,
            train_indices,
            self._transform,
            action_mean=action_mean,
            action_std=action_std,
        )
        self.val_dataset = _WindowDataset(
            self.dataset,
            val_indices,
            self._transform,
            action_mean=action_mean,
            action_std=action_std,
        )

    @property
    def action_dim(self) -> int:
        self.setup()
        return infer_action_dim(self.dataset)

    def action_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """`(mean, std)` of the action column over train episodes only (design decision 5 of
        `add-model-protocol`'s own resolve.py: never val or test statistics), tiled by
        `frameskip` to match stacked window actions. Cached after the first call so `setup`'s
        own normalization and a later persist step (`train/run.py`, task 8.1) read the exact
        same tensors."""
        self.setup()
        if self._action_normalizer is None:
            mean, std = _action_stats(self.dataset, self.spec)
            frameskip = int(self.spec.frameskip) if self.spec is not None else self.frameskip
            if frameskip > 1:
                mean = mean.repeat(1, frameskip)
                std = std.repeat(1, frameskip)
            self._action_normalizer = (mean, std)
        return self._action_normalizer

    def _worker_kwargs(self) -> dict[str, Any]:
        if self.num_workers <= 0:
            return {"num_workers": 0}
        return {
            "num_workers": self.num_workers,
            "persistent_workers": True,
            "prefetch_factor": 3,
        }

    def train_dataloader(self) -> DataLoader:
        self.setup()
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=collate_sequence_batch,
            **self._worker_kwargs(),
        )

    def val_dataloader(self) -> DataLoader:
        self.setup()
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_sequence_batch,
            **self._worker_kwargs(),
        )
