"""Latents producer: encode every window into per-step latents (design "Contracts":
latents.py; decisions 4, 6, 9).

`LATENTS_REQUIRES` is the capability set the producer checks the model against before
touching it (`Encodes`; decision 6). `compute_latents(model, loader, *, device)` runs
`model.encode` in float32 over every batch a loader yields and concatenates the results --
ported from `extraction.py::extract_features`'s forward pass, without its target, pixel and
transition bookkeeping (that stays with the instruments of Phase 3). `produce_latents`
resolves the artifact's inputs (`identity.py`), asks `store.get_or_produce` for it, and
casts the float32 computation to float16 once before storing (decision 4): the reference
check compares the float32 computation, and the store holds half the bytes.

`produce_latents(..., targets=(), pixel_pool=None)` (change `port-probing-instruments`,
task 1.3; design decision 1) stores `targets_<key> (N, T, S)` float32 -- the requested
dataset columns over the full window, read straight from `dataset` -- and `pixels_pooled
(N, P)` float32 -- an adaptive average pool of each window's raw last frame, unnormalized --
beside the latents, `_extract_targets` doing the reading through a second `window_loader`
pass. Both parameters enter the artifact hash (spec.md "Targets beside latents"). The array
key uses an underscore, not a dot (`targets_<key>`, not `targets.<key>`): the runner's array
dispatch builds keyword names as `f"{alias}_{array_name}"`
(`core/runner/run.py::_named_arrays`, generalize-runner-dispatch decision 5, "array names
must be identifiers"), so a dotted array name could never reach `measure` as a keyword
argument.

Implemented by task 4.2; `targets`/`pixel_pool` by task 1.3.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from worldmodel_dx.core.artifacts.identity import (
    artifact_id,
    dataset_identity_of,
    producer_execution_identity,
)
from worldmodel_dx.core.artifacts.output_schema import OutputSchema
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.artifacts.targets import (
    standardize,
    target_stats_metadata,
    train_split_stats,
)
from worldmodel_dx.core.artifacts.windows import (
    select_windows,
    validate_selected_windows,
    window_loader,
)
from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
from worldmodel_dx.core.model.interventions import apply_interventions, resolve_interventions
from worldmodel_dx.core.model.protocol import capabilities_of
from worldmodel_dx.core.model.views import TRANSFORMS, View, canonical_view, encode_view

#: The capability `produce_latents` requires of a model before touching it (decision 6).
LATENTS_REQUIRES: frozenset[str] = frozenset({"Encodes"})

#: `artifact_id`'s producer version for `produce_latents`. Version 2 standardized
#: `targets_<key>` with the origin's train-split z-score rule. Version 3 binds explicit
#: ordered window populations into identity, preventing a selected native reference from
#: reusing an artifact computed over the default population.
_VERSION = 3

#: Windows per forward pass in `produce_latents`'s own loader (decision 9: producers move
#: results to CPU once per batch; not part of the artifact's identity or public contract).
_BATCH_SIZE = 64


def output_schema(*, targets: tuple[str, ...] = (), pixel_pool: int | None = None) -> OutputSchema:
    """Declare the exact arrays for one bound ``produce_latents`` call."""
    if isinstance(targets, (str, bytes)):
        raise ValueError("latents targets must be a sequence of column names")
    names = ["latents", "window_episodes", "window_indices"]
    for target in targets:
        if not isinstance(target, str) or not target.strip():
            raise ValueError("latents target names must be non-empty strings")
        names.append(f"targets_{target}")
    if pixel_pool is not None:
        names.append("pixels_pooled")
    return OutputSchema.from_names(names)


def compute_latents(
    model: object,
    loader: Iterable[dict[str, Any]],
    *,
    device: torch.device,
    resolved_interventions: Sequence[Any] = (),
    view: View | Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode every window `loader` yields, in float32: `(latents (N, S, D),
    window_episodes, window_indices)` (design "Contracts": latents.py). Every batch is
    encoded through `core/model/views.py::encode_view` under `view` (`add-input-views`
    design decision 4) -- `None`, the default (`raw` transform, the model's native mode),
    reproduces the pre-`add-input-views` path bitwise: `encode_view` applies the identity
    transform and passes the model's own native mode explicitly, which every adapter treats
    the same as no mode at all. This function's return stays a 3-tuple, unchanged from
    before this change (other callers -- `tests/core/test_producers.py`,
    `tests/core/test_artifacts_reference.py`, `tests/instruments/geometry/test_reference.py`
    -- unpack exactly these three); `slot_frames` is computed separately, without running the
    model, by `_slot_frames_for_view` below, since a window's frame count alone (never a
    forward pass) determines it. `resolved_interventions`
    (`core/model/interventions.py::resolve_interventions`'s own return, default empty) is applied
    around the `encode` call through `apply_interventions` (`add-interventions` design decision
    1); empty leaves the model untouched."""
    latents_parts: list[torch.Tensor] = []
    episodes_parts: list[torch.Tensor] = []
    indices_parts: list[torch.Tensor] = []
    with torch.no_grad(), apply_interventions(model, resolved_interventions):
        for batch in loader:
            pixels = batch["pixels"].to(device)
            encoded, _slot_frames = encode_view(model, pixels, view)
            latents_parts.append(encoded.to(torch.float32).cpu())
            episodes_parts.append(batch["window_episode"])
            indices_parts.append(batch["window_index"])
    latents = torch.cat(latents_parts, dim=0).numpy()
    window_episodes = torch.cat(episodes_parts, dim=0).numpy()
    window_indices = torch.cat(indices_parts, dim=0).numpy()
    return latents, window_episodes, window_indices


def _slot_frames_for_view(
    model: object, resolved_transform: str, resolved_mode: str, n_frames: int
) -> tuple[int, ...]:
    """The source frame (`0..n_frames-1`) each output slot ends at, for `resolved_transform`
    and `resolved_mode` over a window of `n_frames` frames -- computed purely from
    `TRANSFORMS[resolved_transform].source_frames` and `model.slot_frames` (both zero-cost,
    the same composition `core/model/views.py::encode_view` performs), never by running the
    model (`add-input-views` design decision 4; failure mode: `slot_frames` computed by a
    forward pass)."""
    transform = TRANSFORMS[resolved_transform]
    source_frames = transform.source_frames(n_frames)
    slot_indices = model.slot_frames(resolved_mode, len(source_frames))
    return tuple(source_frames[index] for index in slot_indices)


def _extract_targets(
    dataset: CombinedDataset,
    windows: list[int],
    targets: tuple[str, ...],
    *,
    pixel_pool: int | None,
    target_stats: dict[str, tuple[torch.Tensor, torch.Tensor]],
    slot_frames: tuple[int, ...] | None = None,
) -> dict[str, np.ndarray]:
    """`targets_<key> (N, S, dim)` float32 for each requested dataset column, standardized
    with `target_stats[key]` (change `fix-probe-target-scaling`: `targets.standardize`, the
    origin's train-split z-score rule -- see `progress.md`'s "Task 1.1") and aligned to
    `slot_frames` -- the source frame each of the `S` returned slots has seen
    (`add-input-views` design decision 4; spec.md "Targets follow slot frames"; under the
    default view, `slot_frames` is every frame `0..T-1`, so this reproduces the pre-change
    `(N, T, dim)` unchanged) -- and `pixels_pooled (N, P)` float32 when `pixel_pool` is given:
    `F.adaptive_avg_pool2d` of the last slot's own frame (`slot_frames[-1]`, not hardcoded to
    the window's last index), unnormalized, flattened over channel and spatial dims (design
    "Contracts": latents.py; decision 1; ported from `extraction.py::extract_features`'s
    target/pixel-pool branch at `2e5abcb`). Read straight from `dataset` through
    `window_loader`, never through the model."""
    target_parts: dict[str, list[torch.Tensor]] = {key: [] for key in targets}
    pooled_parts: list[torch.Tensor] = []
    # `None` is the default view's own alignment, every frame of the window: callers that
    # predate views (the slow geometry reference test) keep calling without it.
    last_slot_frame = -1 if slot_frames is None else slot_frames[-1]
    for batch in window_loader(dataset, windows, batch_size=_BATCH_SIZE):
        for key in targets:
            target_parts[key].append(batch[key].cpu())
        if pixel_pool is not None:
            last_frame = batch["pixels"][:, last_slot_frame].to(torch.float32)
            pooled = torch.nn.functional.adaptive_avg_pool2d(last_frame, pixel_pool)
            pooled_parts.append(pooled.flatten(1).cpu())
    arrays: dict[str, np.ndarray] = {}
    for key, parts in target_parts.items():
        raw = torch.cat(parts, dim=0).to(torch.float32)
        if slot_frames is not None:
            raw = raw[:, list(slot_frames)]
        mean, std = target_stats[key]
        arrays[f"targets_{key}"] = standardize(raw, mean, std).numpy()
    if pixel_pool is not None:
        arrays["pixels_pooled"] = torch.cat(pooled_parts, dim=0).numpy()
    return arrays


def produce_latents(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    split: str,
    limit: int | None,
    seed: int,
    device: torch.device,
    targets: tuple[str, ...] = (),
    pixel_pool: int | None = None,
    selected_windows: Sequence[int] | None = None,
    interventions: Sequence[Mapping[str, Any]] = (),
    view: View | Mapping[str, Any] | None = None,
) -> Artifact:
    """The latents artifact for `dataset`/`spec`/`split`, produced or reused through
    `store`; refuses a model without `LATENTS_REQUIRES` before touching it (decision 6).
    `targets` (dataset columns stored beside the latents, aligned to `slot_frames`) and
    `pixel_pool` (pooled last-slot pixels) are producer parameters that enter the artifact
    hash (design decision 1; spec.md "Targets beside latents"). `interventions`
    (`add-interventions` design decision 5) is applied around every `model.encode` call; its
    resolved identity joins `inputs` only when non-empty, so a request without interventions
    keeps its id. `view` (`add-input-views` design decisions 1, 4, 9) is resolved against the
    model's own `encode_modes` and, only when it is not the default (`raw` transform, the
    model's native mode), joins `inputs` as `canonical_view`'s own mapping -- so a default
    request's id is unchanged from before this change. Metadata always records the resolved
    view and `slot_frames`, default requests included."""
    missing = LATENTS_REQUIRES - capabilities_of(model)
    if missing:
        raise TypeError(f"Model is missing required capability: {', '.join(sorted(missing))}")

    encode_modes: tuple[str, ...] = getattr(model, "encode_modes", ("per_frame",))
    canonical = canonical_view(view, encode_modes)
    metadata_view = (
        canonical
        if canonical is not None
        else {
            "transform": "raw",
            "mode": encode_modes[0],
        }
    )

    resolved = (
        resolve_interventions(
            interventions,
            model=model,
            store=store,
            dataset=dataset,
            composition=spec,
            model_identity=model_identity,
            device=device,
        )
        if interventions
        else []
    )

    inputs: dict[str, Any] = {
        "model": model_identity,
        "dataset": dataset_identity_of(dataset, spec),
        "split": split,
        "targets": list(targets),
        "pixel_pool": pixel_pool,
        "execution": producer_execution_identity(model, device, storage_dtype=np.dtype(np.float16)),
    }
    selected: list[int] | None = None
    if selected_windows is not None:
        selected = validate_selected_windows(dataset, split, selected_windows)
        if limit is not None and len(selected) > limit:
            raise ValueError("selected_windows cannot exceed the declared limit")
        inputs["selected_windows"] = selected
    else:
        inputs.update({"limit": limit, "seed": seed})
    if resolved:
        inputs["interventions"] = [r.identity for r in resolved]
    if canonical is not None:
        inputs["view"] = canonical

    artifact_hash = artifact_id("latents", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        windows = (
            selected
            if selected is not None
            else select_windows(dataset, split, limit=limit, rng=np.random.default_rng(seed))
        )
        loader = window_loader(dataset, windows, batch_size=_BATCH_SIZE)
        latents, window_episodes, window_indices = compute_latents(
            model, loader, device=device, resolved_interventions=resolved, view=view
        )
        n_frames = dataset[windows[0]]["pixels"].shape[0]
        slot_frames = _slot_frames_for_view(
            model, metadata_view["transform"], metadata_view["mode"], n_frames
        )
        arrays = {
            "latents": latents.astype(np.float16),
            "window_episodes": window_episodes,
            "window_indices": window_indices,
        }
        metadata: dict[str, Any] = {
            "inputs": inputs,
            "view": metadata_view,
            "slot_frames": list(slot_frames),
        }
        if targets or pixel_pool is not None:
            target_stats = train_split_stats(dataset, targets)
            arrays.update(
                _extract_targets(
                    dataset,
                    windows,
                    targets,
                    pixel_pool=pixel_pool,
                    target_stats=target_stats,
                    slot_frames=slot_frames,
                )
            )
            if target_stats:
                metadata["target_stats"] = target_stats_metadata(target_stats)
        return arrays, metadata

    return store.get_or_produce(artifact_hash, produce)
