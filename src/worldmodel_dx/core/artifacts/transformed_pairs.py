"""Transformed-pairs producer: latents of a frame and of its quarter turns (change
`add-equivariance-encoder`, design decision 2).

For each selected window, `produce_transformed_pairs` encodes the window's last observed frame
and, for each requested quarter turn `k`, the same frame rotated by the world's own
`Symmetric.transform_obs` -- an exact pixel permutation on a square canvas, never a re-render,
so the two frames differ only by the group action. It stores `z (N, D)`,
`z_turns (K, N, D)` (row `i` of `z_turns[j]` is turn `turns[j]` of row `i` of `z`) and
`window_episodes (N,)`. The window selection is `produce_latents`' own (`select_windows` with
the same `limit` and `seed`), so `z` equals the last slot of the matching `latents` artifact.

Every frame is encoded as a one-frame clip through `views.encode_view`, inside
`apply_interventions`; only models whose native encode mode is `per_frame` are accepted, since
a single frame is not a valid input for a clip encoder. The env adapter is checked for `Symmetric`
before the model is touched. Identity: model, dataset, split, limit/seed (or the explicit
selection), turns, transform, the env reference, execution, interventions.

With `targets=True` (change `add-equivariance-state-support`, design decisions 1-3) it also
stores, for the same windows, the raw state of the last observed frame `states (N, S)` and the
raw actions of the block that follows it `actions (N, F, A)` (the blocked action reshaped to
the env's `action_dim`), with their turns `states_turns (K, N, S)` and `actions_turns
(K, N, F, A)` through `Symmetric.transform_state` and `transform_action`. They are float64
arrays holding the dataset's own values (float32 precision on PushT and the synthetic world), in
the dataset's own units, never standardized, and read through their own collation of the
dataset's samples, so a non-finite stored action stays non-finite instead of being zeroed by
`window_loader`. The metadata records `state_layout` and `state_kinds`. `targets` enters the
identity only when true, so every artifact produced without it keeps its id.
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
from worldmodel_dx.core.artifacts.windows import (
    select_windows,
    validate_selected_windows,
    window_loader,
)
from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
from worldmodel_dx.core.data.windows import collate_sequence_batch
from worldmodel_dx.core.env.protocol import capabilities_of as env_capabilities_of
from worldmodel_dx.core.model.interventions import apply_interventions, resolve_interventions
from worldmodel_dx.core.model.protocol import capabilities_of
from worldmodel_dx.core.model.views import encode_view

#: Producer version for `artifact_id`.
_VERSION = 1

#: Windows per forward pass (not part of identity).
_BATCH_SIZE = 64

#: Model capabilities this producer needs.
TRANSFORMED_PAIRS_REQUIRES = frozenset({"Encodes"})

#: Env capabilities this producer needs, per transform.
TRANSFORM_ENV_REQUIRES: dict[str, frozenset[str]] = {
    "quarter_turn": frozenset({"Symmetric"}),
}


def validate_turns(turns: Sequence[int]) -> tuple[int, ...]:
    """Return `turns` as a tuple, refusing anything but a non-empty, strictly increasing
    subset of `{1, 2, 3}` (design decision 1: turn 0 is the identity, 4 wraps to 0)."""
    values = tuple(int(k) for k in turns)
    if not values:
        raise ValueError("transformed_pairs turns must be a non-empty subset of {1, 2, 3}")
    if any(k not in (1, 2, 3) for k in values):
        raise ValueError(f"transformed_pairs turns must lie in {{1, 2, 3}}, got {list(values)}")
    if list(values) != sorted(set(values)):
        raise ValueError(f"transformed_pairs turns must be strictly increasing, got {list(values)}")
    return values


#: Arrays `targets=True` adds (change `add-equivariance-state-support`).
TARGET_ARRAYS = ("states", "states_turns", "actions", "actions_turns")


def output_schema(*, turns: Sequence[int] = (1, 2, 3), targets: bool = False) -> OutputSchema:
    """Declare the exact arrays for one bound `produce_transformed_pairs` call."""
    validate_turns(turns)
    names = ["z", "z_turns", "window_episodes"]
    if targets:
        names.extend(TARGET_ARRAYS)
    return OutputSchema.from_names(names)


def env_reference_of(adapter: object) -> str:
    """The env's identity for the artifact hash: its `env_id` when it declares one, else its
    class path (two adapters of different worlds must never share an artifact)."""
    env_id = getattr(adapter, "env_id", None)
    if env_id:
        return str(env_id)
    cls = type(adapter)
    return f"{cls.__module__}.{cls.__qualname__}"


def _require_env(adapter: object, transform: str) -> None:
    if transform not in TRANSFORM_ENV_REQUIRES:
        raise ValueError(
            f"transformed_pairs transform must be one of {sorted(TRANSFORM_ENV_REQUIRES)}, "
            f"got {transform!r}"
        )
    missing = TRANSFORM_ENV_REQUIRES[transform] - env_capabilities_of(adapter)
    if missing:
        raise TypeError(
            f"Env {env_reference_of(adapter)!r} is missing required capability: "
            f"{', '.join(sorted(missing))}"
        )


def _rotate_frames(adapter: object, frames: torch.Tensor, k: int) -> torch.Tensor:
    """Apply `adapter.transform_obs(·, k)` to `(B, C, H, W)` frames. `transform_obs` speaks
    the env's image layout `(H, W, C)`, so each frame is moved there and back."""
    rotated = []
    for frame in frames:
        hwc = frame.permute(1, 2, 0).cpu().numpy()
        out = np.ascontiguousarray(adapter.transform_obs(hwc, k))
        rotated.append(torch.from_numpy(out).permute(2, 0, 1))
    return torch.stack(rotated).to(frames.dtype)


def _require_states(dataset: CombinedDataset) -> None:
    """Refuse `targets` on a dataset whose sources do not all expose a `state` column."""
    for source in dataset.sources:
        try:
            source.dataset.get_col_data("state")
        except Exception as error:
            raise ValueError(
                "transformed_pairs targets need the dataset's 'state' column in every source"
            ) from error


def _turn_rows(transform, rows: np.ndarray, k: int) -> np.ndarray:
    """Apply `transform(·, k)` to each row of `rows` along the last axis."""
    flat = rows.reshape(-1, rows.shape[-1])
    turned = np.stack([np.asarray(transform(row, k), dtype=np.float64) for row in flat])
    return turned.reshape(rows.shape)


def _extract_targets(
    dataset: CombinedDataset, windows: Sequence[int], adapter: object, turns: tuple[int, ...]
) -> dict[str, np.ndarray]:
    """The `targets` arrays (module docstring) for `windows`, read straight from the
    dataset's samples, never through `window_loader`'s NaN zeroing."""
    action_dim = int(adapter.action_dim)
    state_parts: list[np.ndarray] = []
    action_parts: list[np.ndarray] = []
    windows = list(windows)
    for start in range(0, len(windows), _BATCH_SIZE):
        batch = collate_sequence_batch([dataset[i] for i in windows[start : start + _BATCH_SIZE]])
        state_parts.append(batch["state"][:, -1].to(torch.float64).numpy())
        last = batch["action"][:, -1].to(torch.float64).numpy()
        action_parts.append(last.reshape(len(last), -1, action_dim))
    states = np.concatenate(state_parts)
    actions = np.concatenate(action_parts)
    return {
        "states": states,
        "states_turns": np.stack([_turn_rows(adapter.transform_state, states, k) for k in turns]),
        "actions": actions,
        "actions_turns": np.stack(
            [_turn_rows(adapter.transform_action, actions, k) for k in turns]
        ),
    }


def _encode_frames(model: object, frames: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Encode `(B, C, H, W)` frames as one-frame clips -> `(B, D)` float32 on CPU."""
    encoded, _ = encode_view(model, frames.unsqueeze(1).to(device), None)
    return encoded[:, -1].to(torch.float32).cpu()


def produce_transformed_pairs(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    adapter: object | None = None,
    split: str,
    limit: int | None,
    seed: int,
    device: torch.device,
    turns: Sequence[int] = (1, 2, 3),
    transform: str = "quarter_turn",
    selected_windows: Sequence[int] | None = None,
    interventions: Sequence[Mapping[str, Any]] = (),
    targets: bool = False,
) -> Artifact:
    """The transformed-pairs artifact (module docstring), produced or reused through
    `store`. Refuses an env without the capabilities `transform` needs, and a model without
    `Encodes`, before touching either."""
    turns = validate_turns(turns)
    if adapter is None:
        raise TypeError(
            "transformed_pairs needs the env adapter whose Symmetric transforms it applies"
        )
    _require_env(adapter, transform)
    if targets:
        _require_states(dataset)
    missing = TRANSFORMED_PAIRS_REQUIRES - capabilities_of(model)
    if missing:
        raise TypeError(f"Model is missing required capability: {', '.join(sorted(missing))}")
    native_mode = tuple(getattr(model, "encode_modes", ("per_frame",)))[0]
    if native_mode != "per_frame":
        raise TypeError(
            f"transformed_pairs encodes single frames and needs a per_frame model; this model's "
            f"native encode mode is {native_mode!r} (transforming whole clips is not supported)"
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
        "turns": list(turns),
        "transform": transform,
        "env": env_reference_of(adapter),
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
    if targets:
        inputs["targets"] = True

    artifact_hash = artifact_id("transformed_pairs", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        windows = (
            selected
            if selected is not None
            else select_windows(dataset, split, limit=limit, rng=np.random.default_rng(seed))
        )
        z_parts: list[torch.Tensor] = []
        turn_parts: list[list[torch.Tensor]] = [[] for _ in turns]
        episode_parts: list[torch.Tensor] = []
        with torch.no_grad(), apply_interventions(model, resolved):
            for batch in window_loader(dataset, windows, batch_size=_BATCH_SIZE):
                frames = batch["pixels"][:, -1]
                z_parts.append(_encode_frames(model, frames, device))
                for index, k in enumerate(turns):
                    rotated = _rotate_frames(adapter, frames, k)
                    turn_parts[index].append(_encode_frames(model, rotated, device))
                episode_parts.append(batch["window_episode"])
        arrays = {
            "z": torch.cat(z_parts).numpy(),
            "z_turns": np.stack([torch.cat(parts).numpy() for parts in turn_parts]),
            "window_episodes": torch.cat(episode_parts).numpy(),
        }
        metadata = {"inputs": inputs, "turns": list(turns), "transform": transform}
        if targets:
            arrays.update(_extract_targets(dataset, windows, adapter, turns))
            metadata["state_layout"] = list(adapter.state_layout)
            metadata["state_kinds"] = list(adapter.state_kinds)
        return arrays, metadata

    return store.get_or_produce(artifact_hash, produce)
