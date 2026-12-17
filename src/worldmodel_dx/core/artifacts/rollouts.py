"""Rollouts producer: free-running latent rollout over `Predicts` (design "Contracts":
rollouts.py; decisions 5, 6, 9).

`ROLLOUTS_REQUIRES` is the capability set the producer checks the model against before
touching it (`Encodes`, `Predicts`; decision 6). `rollout_latents(model, latents, actions,
*, history, max_horizon)` reproduces `checkpoint.py::compute_rollout_embeddings` line by
line, with raw action windows in place of embedded ones (design decision 5): starting from
the first `history` real latents, it predicts one step at a time, feeds each prediction
back in, and keeps the predictor's context fixed at exactly `history` frames. Returns
`{h: {"predicted", "real", "copy_last"}}` for `h` in `1..min(max_horizon, T - history)`, on
the same device as `latents`. `produce_rollouts` resolves the artifact's inputs, asks
`store.get_or_produce` for it, and stores `predicted`, `real` `(N, H, D)`, `copy_last`
`(N, D)`, and row-aligned `window_episodes` `(N,)` in float32/int64 respectively. Metadata
records the producer's true history and stored horizon count, so consumers never infer
history from a horizon-capped array shape (decision 4).

`produce_rollouts(..., targets=())` (change `port-probing-instruments`, task 1.3; design
decision 1) stores `targets_<key> (N, T, S)` float32 beside the rollout arrays -- the
requested dataset columns over the *long* window (every frame the window spans, not
truncated to the rollout horizon `H`), read from the same `window_loader` batch the
predictor already consumes, so `state_true` at any horizon offset is at hand from one
array. `targets` enters the artifact hash the same way `produce_latents`' does. The array
key uses an underscore, not a dot (`targets_<key>`, not `targets.<key>`): the runner's array
dispatch builds keyword names as `f"{alias}_{array_name}"`
(`core/runner/run.py::_named_arrays`, generalize-runner-dispatch decision 5, "array names
must be identifiers"), so a dotted array name could never reach `measure` as a keyword
argument.

Implemented by tasks 3.2 (`rollout_latents`) and 4.2 (`produce_rollouts`); `targets` by 1.3.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
from worldmodel_dx.core.artifacts.validation import declared_action_dim, validate_predict_inputs
from worldmodel_dx.core.artifacts.windows import (
    select_windows,
    validate_selected_windows,
    window_loader,
)
from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
from worldmodel_dx.core.model.interventions import apply_interventions, resolve_interventions
from worldmodel_dx.core.model.protocol import capabilities_of

#: The capabilities `produce_rollouts` requires of a model before touching it (decision 6).
ROLLOUTS_REQUIRES: frozenset[str] = frozenset({"Encodes", "Predicts"})

#: `artifact_id`'s producer version for `produce_rollouts`. Version 2 added row episode
#: identity and provenance. Version 3 standardized `targets_<key>` with the origin's
#: train-split z-score rule. Version 4 adds row window indices and binds explicit ordered
#: window populations into identity.
_VERSION = 4

#: Windows per forward pass in `produce_rollouts`'s own loader (decision 9: producers move
#: results to CPU once per batch; not part of the artifact's identity or public contract).
_BATCH_SIZE = 64


def output_schema(*, targets: tuple[str, ...] = ()) -> OutputSchema:
    """Declare the exact arrays for one bound ``produce_rollouts`` call."""
    if isinstance(targets, (str, bytes)):
        raise ValueError("rollouts targets must be a sequence of column names")
    names = ["predicted", "real", "copy_last", "window_episodes", "window_indices"]
    for target in targets:
        if not isinstance(target, str) or not target.strip():
            raise ValueError("rollouts target names must be non-empty strings")
        names.append(f"targets_{target}")
    return OutputSchema.from_names(names)


def rollout_latents(
    model: object,
    latents: torch.Tensor,
    actions: torch.Tensor,
    *,
    history: int,
    max_horizon: int,
) -> dict[int, dict[str, torch.Tensor]]:
    """Free-running rollout from the first `history` real `latents`, predictions fed back,
    context fixed at `history` frames (design decision 5; ported from
    `checkpoint.py::compute_rollout_embeddings`)."""
    if latents.ndim != 3:
        raise ValueError(f"Expected latents shaped (B,T,D), got {tuple(latents.shape)}")
    hs = int(history)
    validate_predict_inputs(latents, actions, action_dim=declared_action_dim(model))
    horizon = min(int(max_horizon), latents.size(1) - hs)
    if horizon < 1:
        return {}
    buffer = latents[:, :hs].clone()
    last_observed = latents[:, hs - 1]  # persistence anchor
    out: dict[int, dict[str, torch.Tensor]] = {}
    for h in range(1, horizon + 1):
        emb_window = buffer[:, -hs:]
        act_window = actions[:, h - 1 : h - 1 + hs]
        prediction = model.predict(emb_window, act_window)[:, -1]
        out[h] = {
            "predicted": prediction.detach(),
            "real": latents[:, hs - 1 + h].detach(),
            "copy_last": last_observed.detach(),
        }
        buffer = torch.cat([buffer, prediction.unsqueeze(1)], dim=1)
    return out


def produce_rollouts(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    split: str,
    limit: int | None,
    seed: int,
    max_horizon: int,
    device: torch.device,
    targets: tuple[str, ...] = (),
    selected_windows: Sequence[int] | None = None,
    interventions: Sequence[Mapping[str, Any]] = (),
) -> Artifact:
    """The rollouts artifact for `dataset`/`spec`/`split`, produced or reused through
    `store`; refuses a model without `ROLLOUTS_REQUIRES` before touching it (decision 6).
    `targets` (dataset columns stored beside the rollouts, over the long window) is a
    producer parameter that enters the artifact hash (design decision 1; spec.md "Targets
    beside latents"). `interventions` (`add-interventions` design decision 5) is applied
    around every `model.encode`/`model.predict` call; its resolved identity joins `inputs`
    only when non-empty, so a request without interventions keeps its id."""
    missing = ROLLOUTS_REQUIRES - capabilities_of(model)
    if missing:
        raise TypeError(f"Model is missing required capability: {', '.join(sorted(missing))}")
    history = int(model.history)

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
        "max_horizon": max_horizon,
        "targets": list(targets),
        "execution": producer_execution_identity(model, device, storage_dtype=np.dtype(np.float32)),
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

    artifact_hash = artifact_id("rollouts", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        windows = (
            selected
            if selected is not None
            else select_windows(dataset, split, limit=limit, rng=np.random.default_rng(seed))
        )
        predicted_parts: list[torch.Tensor] = []
        real_parts: list[torch.Tensor] = []
        copy_last_parts: list[torch.Tensor] = []
        window_episode_parts: list[torch.Tensor] = []
        target_parts: dict[str, list[torch.Tensor]] = {key: [] for key in targets}
        with torch.no_grad(), apply_interventions(model, resolved):
            for batch in window_loader(dataset, windows, batch_size=_BATCH_SIZE):
                pixels = batch["pixels"].to(device)
                actions = batch["action"].to(device)
                latents = model.encode(pixels).to(torch.float32)
                rollout = rollout_latents(
                    model, latents, actions, history=history, max_horizon=max_horizon
                )
                horizons = sorted(rollout)
                predicted_parts.append(
                    torch.stack([rollout[h]["predicted"] for h in horizons], dim=1).cpu()
                )
                real_parts.append(torch.stack([rollout[h]["real"] for h in horizons], dim=1).cpu())
                copy_last_parts.append(rollout[horizons[0]]["copy_last"].cpu())
                window_episode_parts.append(batch["window_episode"].cpu())
                for key in targets:
                    target_parts[key].append(batch[key].cpu())

        arrays = {
            "predicted": torch.cat(predicted_parts, dim=0).numpy().astype(np.float32),
            "real": torch.cat(real_parts, dim=0).numpy().astype(np.float32),
            "copy_last": torch.cat(copy_last_parts, dim=0).numpy().astype(np.float32),
            "window_episodes": torch.cat(window_episode_parts, dim=0).numpy().astype(np.int64),
            "window_indices": np.asarray(windows, dtype=np.int64),
        }
        target_stats = train_split_stats(dataset, targets)
        for key, parts in target_parts.items():
            raw = torch.cat(parts, dim=0).to(torch.float32)
            mean, std = target_stats[key]
            arrays[f"targets_{key}"] = standardize(raw, mean, std).numpy()
        metadata: dict[str, Any] = {
            "inputs": inputs,
            "rollout_history": history,
            "n_horizons": int(arrays["predicted"].shape[1]),
        }
        if target_stats:
            metadata["target_stats"] = target_stats_metadata(target_stats)
        return arrays, metadata

    return store.get_or_produce(artifact_hash, produce)
