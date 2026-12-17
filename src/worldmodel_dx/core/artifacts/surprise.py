"""Surprise producer: real and violated prediction error per test window, plus the target
distances and action validity each violation needs for its matched controls (design
"Contracts": core/artifacts/surprise.py; decision 2).

`SURPRISE_REQUIRES` is the capability set the producer checks the model against before
touching it (`Encodes`, `Predicts` -- proposal "What Changes"). `produce_surprise(store,
model, model_identity, dataset, spec, *, violations, split, limit, seed, device)` selects
test windows, computes the real surprise (prediction error against the encoded true target)
and, per requested violation in `violations`, the surprise against the encoded violated
target plus the pixel and latent distances between violated and true targets and the
violated action's validity -- ported from the previous repository's PR #40 `voe-first-try`
branch, `src/jepa_interp/voe/protocol.py::{surprise, _compute_errors, _step_latents}`, over
this repository's own `Encodes`/`Predicts` protocols instead of a vendored model. Stores
`surprise_real (N,)` and, per violation `v`, `surprise_<v> (N,)`,
`target_distance_pixels_<v> (N,)`, `target_distance_latent_<v> (N,)`, `valid_action_<v>
(N,)`, plus `window_episodes` and `meta.violations`, float32 (proposal "What Changes").

The matching that pairs violated windows to real transitions of equal target distance stays
out of this module -- a reduction over the stored per-window arrays, and lives in
`instruments/surprise/voe/controls.py` (decision 2: "the matching ... is a reduction and
lives in the instrument, ported from `protocol.py::_distance_matched`").

Implemented by task 3.2, against `tests/core/test_surprise.py` (task 3.1): the `perfect` and
`copy` known answers of spec.md "Surprise artifact", shapes and flat keys per violation,
distances non-negative and zero for a violation that keeps the target, reuse through the
store, and refusal without `Predicts`.

`SURPRISE_REQUIRES` is `{"Encodes", "Predicts"}` -- a real transition's surprise, and every
violated one, needs one `encode`/`predict` pair. `_step_latents` below (ported from
`protocol.py::_step_latents`) encodes the whole window once, then predicts the last
transition from the `history` frames right before the target -- the fixed-length window
`Predicts.predict` needs, in place of the origin's own variable-length attention model.
`surprise` (ported from `protocol.py::surprise`) is the resulting last-transition MSE,
split into its own step since `_step_latents` already produces both the prediction and the
real target here; the same prediction is reused, unrecomputed, against every violated
target (decision 1: "the producer applies them and calls the model once per violation" --
one extra `encode` per violation, never an extra `predict`). `_compute_errors` (ported from
`protocol.py::_compute_errors`) is the per-batch loop: the real surprise, the valid-action
control (predict from the real history under another window's real action, batch-rolled by
one, against the real target -- the origin's own control, computed once per batch and
copied under every violation's `valid_action_<v>` key so the flat, per-violation-keyed array
set stays uniform for `instruments/surprise/voe/measure.py`'s `**arrays`) and, per
violation, the violated surprise plus the pixel and latent distances of its substituted
target against the real one (`_row_mse`, a same-row MSE generalized from
`protocol.py::_mse` to also cover pixel tensors, not only latents).

The default producer protocol is ``global-v2``: it samples controls from the complete
selected population before batching and records recipient/partner identities. The explicit
``legacy-batch-v1`` branch keeps the archived batch-local sequence and target-to-real
diagnostic for descriptive reference work.
"""

from __future__ import annotations

import hashlib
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
from worldmodel_dx.core.artifacts.validation import (
    declared_action_dim,
    validate_actions,
    validate_predict_inputs,
)
from worldmodel_dx.core.artifacts.windows import select_windows, window_loader
from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
from worldmodel_dx.core.model.interventions import apply_interventions, resolve_interventions
from worldmodel_dx.core.model.protocol import capabilities_of
from worldmodel_dx.instruments._common.violations import Violation, Window
from worldmodel_dx.instruments._common.violations import get as get_violation

#: The capabilities `produce_surprise` requires of a model before touching it (proposal
#: "What Changes").
SURPRISE_REQUIRES: frozenset[str] = frozenset({"Encodes", "Predicts"})

#: Explicit partner populations. ``global-v2`` is the current estimand; the legacy name is
#: retained so archived batch-local reference numbers remain reproducible and identifiable.
GLOBAL_PROTOCOL = "global-v2"
LEGACY_PROTOCOL = "legacy-batch-v1"
_PROTOCOLS = frozenset({GLOBAL_PROTOCOL, LEGACY_PROTOCOL})

#: `artifact_id`'s producer version. Version 2 adds protocol and partner identity to the
#: artifact contract, so version-1 batch-local artifacts cannot satisfy a global request.
_VERSION = 2

#: Windows per forward pass in `produce_surprise`'s own loader (matches `latents.py` and
#: `rollouts.py`: producers move results to CPU once per batch; not part of the artifact's
#: identity or public contract).
_BATCH_SIZE = 64


def output_schema(*, violations: Sequence[str], protocol: str = GLOBAL_PROTOCOL) -> OutputSchema:
    """Declare the base, partner-identity and per-violation arrays for one surprise call.

    Both protocols (`global-v2`, `legacy-batch-v1`) produce the same array name set --
    they differ only in how partners are sampled and named, not in which arrays are
    stored (`produce_surprise`'s own `arrays` construction in each branch). The
    `valid_action` partner population is always sampled; `cross_episode` partner arrays
    are only present when a `cross_episode` violation is requested.
    """
    if isinstance(violations, (str, bytes)):
        raise ValueError("surprise violations must be a sequence of names")
    if protocol not in _PROTOCOLS:
        raise ValueError(
            f"Unknown surprise protocol {protocol!r}; expected one of {sorted(_PROTOCOLS)}"
        )
    violation_names = list(violations)
    for violation in violation_names:
        if not isinstance(violation, str) or not violation.strip():
            raise ValueError("surprise violation names must be non-empty strings")

    names = ["surprise_real", "window_indices", "window_episodes"]
    partner_controls = ["valid_action"]
    if "cross_episode" in violation_names:
        partner_controls.append("cross_episode")
    for control in partner_controls:
        names.extend(
            (
                f"partner_window_indices_{control}",
                f"partner_window_episodes_{control}",
                f"partner_episodes_{control}",
            )
        )
    names.extend(
        (
            "transition_distance_pixels_real",
            "transition_distance_latent_real",
            "history_distance_pixels_real",
            "history_distance_latent_real",
        )
    )
    for violation in violation_names:
        names.extend(
            (
                f"surprise_{violation}",
                f"target_distance_pixels_{violation}",
                f"target_distance_latent_{violation}",
                f"valid_action_{violation}",
                f"transition_distance_pixels_{violation}",
                f"transition_distance_latent_{violation}",
                f"history_distance_pixels_{violation}",
                f"history_distance_latent_{violation}",
            )
        )
    return OutputSchema.from_names(names)


def _step_latents(
    model: object, pixels: torch.Tensor, action: torch.Tensor, *, history: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode `pixels` and predict the last transition from the `history` frames right
    before the target (ported from `protocol.py::_step_latents`, over `Encodes`/`Predicts`
    instead of a vendored model's own dict-returning encode/predict pair). Returns
    `(latents (B, T, D), predicted (B, D))`.
    """
    validate_actions(
        action,
        batch_size=pixels.shape[0],
        steps=pixels.shape[1],
        action_dim=declared_action_dim(model),
    )
    latents = model.encode(pixels).to(torch.float32)
    context_latents = latents[:, -(history + 1) : -1]
    context_actions = action[:, -(history + 1) : -1]
    validate_predict_inputs(context_latents, context_actions, action_dim=declared_action_dim(model))
    predicted = model.predict(context_latents, context_actions)[:, -1]
    return latents, predicted


def surprise(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The last-transition prediction error against an encoded target, `(B, D) -> (B,)`
    float32 on CPU (ported from `protocol.py::surprise`'s own last-transition MSE)."""
    return _row_mse(predicted, target)


def _row_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-row mean squared error over every non-batch dimension, `(B, ...) -> (B,)` float32
    on CPU (ported from `protocol.py::_mse`, generalized from latents to also cover pixel
    tensors)."""
    diff = (a.to(torch.float32) - b.to(torch.float32)).flatten(start_dim=1)
    return diff.square().mean(dim=-1).detach().cpu()


def _compute_errors(
    model: object,
    loader: Iterable[dict[str, Any]],
    violation_objs: Sequence[Violation],
    *,
    history: int,
    device: torch.device,
    torch_rng: torch.Generator,
    resolved_interventions: Sequence[Any] = (),
) -> dict[str, Any]:
    """One `encode`/`predict` pass per batch for the real transition and the valid-action
    control, plus one additional `encode` per requested violation (ported from
    `protocol.py::_compute_errors`, over `Encodes`/`Predicts` instead of the vendored
    model's own dict-returning encode/predict pair). Returns real surprises,
    `window_episodes`, and per-violation lists of surprise, pixel/latent target distance
    and the valid-action control, each a list of `(batch,)` CPU tensors to `torch.cat`.
    """
    real: list[torch.Tensor] = []
    window_indices: list[torch.Tensor] = []
    window_episodes: list[torch.Tensor] = []
    history_distance: dict[str, dict[str, list[torch.Tensor]]] = {
        "real": {"pixels": [], "latent": []}
    }
    partner_windows: dict[str, list[torch.Tensor]] = {"valid_action": []}
    partner_episodes: dict[str, list[torch.Tensor]] = {"valid_action": []}
    if any(v.name == "cross_episode" for v in violation_objs):
        partner_windows["cross_episode"] = []
        partner_episodes["cross_episode"] = []
    per_violation: dict[str, dict[str, list[torch.Tensor]]] = {
        v.name: {
            "surprise": [],
            "target_distance_pixels": [],
            "target_distance_latent": [],
            "valid_action": [],
            "history_distance_pixels": [],
            "history_distance_latent": [],
        }
        for v in violation_objs
    }

    with torch.no_grad(), apply_interventions(model, resolved_interventions):
        for batch in loader:
            pixels = batch["pixels"].to(device)
            action = batch["action"].to(device)
            state = batch.get("state")
            if state is not None:
                state = state.to(device)
            episode = batch["window_episode"]
            batch_window_indices = batch["window_index"]

            latents, predicted = _step_latents(model, pixels, action, history=history)
            target = latents[:, -1]
            previous = latents[:, -2]
            real.append(surprise(predicted, target))
            window_indices.append(batch_window_indices.cpu())
            window_episodes.append(episode.cpu())
            history_distance["real"]["latent"].append(_row_mse(target, previous))
            history_distance["real"]["pixels"].append(_row_mse(pixels[:, -1], pixels[:, -2]))

            # Valid-action control: predict from the real history under another selected
            # window's real action, against the real target. The same result is shared across
            # violation's own `valid_action_<v>` key below.
            batch_size = pixels.shape[0]
            perm = torch.roll(torch.arange(batch_size), shifts=1)
            context_latents = latents[:, -(history + 1) : -1]
            context_actions_valid = action[perm][:, -(history + 1) : -1]
            validate_predict_inputs(
                context_latents,
                context_actions_valid,
                action_dim=declared_action_dim(model),
            )
            predicted_valid = model.predict(context_latents, context_actions_valid)[:, -1]
            valid_action_surprise = surprise(predicted_valid, target)
            partner_windows["valid_action"].append(batch_window_indices[perm].cpu())
            partner_episodes["valid_action"].append(episode[perm].cpu())

            window = Window(
                pixels=pixels, action=action, state=state, episode=episode.to(pixels.device)
            )
            for v in violation_objs:
                violated = v(window, rng=torch_rng)
                violated_latents = model.encode(violated.pixels).to(torch.float32)
                violated_target = violated_latents[:, -1]
                bucket = per_violation[v.name]
                bucket["surprise"].append(surprise(predicted, violated_target))
                bucket["target_distance_latent"].append(_row_mse(violated_target, target))
                bucket["target_distance_pixels"].append(
                    _row_mse(violated.pixels[:, -1], pixels[:, -1])
                )
                bucket["valid_action"].append(valid_action_surprise)
                bucket["history_distance_latent"].append(_row_mse(violated_target, previous))
                bucket["history_distance_pixels"].append(
                    _row_mse(violated.pixels[:, -1], pixels[:, -2])
                )
                if v.name == "cross_episode":
                    if violated.partner_rows is None:
                        raise RuntimeError(
                            "legacy cross_episode did not expose its sampled partner rows"
                        )
                    partner_rows = violated.partner_rows.cpu()
                    partner_windows["cross_episode"].append(
                        batch_window_indices[partner_rows].cpu()
                    )
                    partner_episodes["cross_episode"].append(episode[partner_rows].cpu())

    return {
        "surprise_real": real,
        "window_indices": window_indices,
        "window_episodes": window_episodes,
        "partner_windows": partner_windows,
        "partner_episodes": partner_episodes,
        "history_distance": history_distance,
        "per_violation": per_violation,
    }


def _stable_seed(seed: int, protocol: str, control: str) -> int:
    """Derive a process-independent 64-bit seed for one named control stream."""
    payload = f"worldmodel-dx:{int(seed)}:{protocol}:{control}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _global_partner_indices(
    window_episodes: np.ndarray, *, seed: int, protocol: str, control: str
) -> np.ndarray:
    """Sample one partner per recipient from a complete population in ``O(N log N)``.

    The sorted episode blocks let a sampled rank in the complement map directly to a row;
    no per-recipient candidate list is materialized. Sampling is with replacement across
    recipients, as required by the global estimand.
    """
    episodes = np.asarray(window_episodes, dtype=np.int64)
    n_rows = int(episodes.size)
    if n_rows < 2:
        raise ValueError(f"{control} needs at least two selected windows; got {n_rows}")
    order = np.argsort(episodes, kind="stable")
    sorted_episodes = episodes[order]
    unique, starts = np.unique(sorted_episodes, return_index=True)
    stops = np.r_[starts[1:], n_rows]
    block_start = dict(zip(unique.tolist(), starts.tolist(), strict=True))
    block_stop = dict(zip(unique.tolist(), stops.tolist(), strict=True))
    if control == "cross_episode" and unique.size < 2:
        raise ValueError(
            "cross_episode needs at least two represented episodes; "
            f"selected population has {unique.size}"
        )

    rng = np.random.default_rng(_stable_seed(seed, protocol, control))
    partners = np.empty(n_rows, dtype=np.int64)
    for recipient, episode in enumerate(episodes):
        if control == "cross_episode":
            lo = int(block_start[int(episode)])
            hi = int(block_stop[int(episode)])
            complement_size = n_rows - (hi - lo)
            rank = int(rng.integers(complement_size))
            sorted_partner = rank if rank < lo else rank + (hi - lo)
            partners[recipient] = int(order[sorted_partner])
        elif control == "valid_action":
            rank = int(rng.integers(n_rows - 1))
            partners[recipient] = rank if rank < recipient else rank + 1
        else:
            raise ValueError(f"Unknown global partner control {control!r}")
    return partners


def _global_partner_seeded_generators(
    violation_names: Sequence[str], *, seed: int, protocol: str
) -> dict[str, torch.Generator]:
    """One stable torch stream per violation, independent of request order."""
    generators: dict[str, torch.Generator] = {}
    for name in violation_names:
        generators[name] = torch.Generator().manual_seed(
            _stable_seed(seed, protocol, f"violation:{name}")
        )
    return generators


def _batch_from_indices(dataset: CombinedDataset, indices: Sequence[int]) -> dict[str, Any]:
    """Load one partner batch, keeping partner image memory bounded by recipient batch size."""
    batches = list(window_loader(dataset, indices, batch_size=max(1, len(indices))))
    if len(batches) != 1:
        raise RuntimeError("partner batch loader returned an unexpected number of batches")
    return batches[0]


def _compute_errors_global(
    model: object,
    dataset: CombinedDataset,
    windows: Sequence[int],
    partner_indices: dict[str, np.ndarray],
    violation_objs: Sequence[Violation],
    *,
    history: int,
    batch_size: int,
    device: torch.device,
    violation_generators: dict[str, torch.Generator],
    resolved_interventions: Sequence[Any] = (),
) -> dict[str, Any]:
    """Compute global-v2 errors while loading each partner population per recipient batch."""
    real: list[torch.Tensor] = []
    window_episode_parts: list[torch.Tensor] = []
    window_index_parts: list[torch.Tensor] = []
    history_distance: dict[str, dict[str, list[torch.Tensor]]] = {
        "real": {"pixels": [], "latent": []}
    }
    per_violation: dict[str, dict[str, list[torch.Tensor]]] = {
        v.name: {
            "surprise": [],
            "target_distance_pixels": [],
            "target_distance_latent": [],
            "valid_action": [],
            "history_distance_pixels": [],
            "history_distance_latent": [],
        }
        for v in violation_objs
    }

    with torch.no_grad(), apply_interventions(model, resolved_interventions):
        for start in range(0, len(windows), batch_size):
            recipient_indices = list(windows[start : start + batch_size])
            batch = next(
                window_loader(dataset, recipient_indices, batch_size=len(recipient_indices))
            )
            pixels = batch["pixels"].to(device)
            action = batch["action"].to(device)
            state = batch.get("state")
            if state is not None:
                state = state.to(device)
            episode = batch["window_episode"].to(device)

            latents, predicted = _step_latents(model, pixels, action, history=history)
            target = latents[:, -1]
            previous = latents[:, -2]
            real.append(surprise(predicted, target))
            window_episode_parts.append(batch["window_episode"].cpu())
            window_index_parts.append(batch["window_index"].cpu())
            history_distance["real"]["latent"].append(_row_mse(target, previous))
            history_distance["real"]["pixels"].append(_row_mse(pixels[:, -1], pixels[:, -2]))

            valid_partner_indices = partner_indices["valid_action"][
                start : start + len(recipient_indices)
            ]
            valid_partner_batch = _batch_from_indices(dataset, valid_partner_indices.tolist())
            valid_actions = valid_partner_batch["action"].to(device)
            context_latents = latents[:, -(history + 1) : -1]
            context_actions_valid = valid_actions[:, -(history + 1) : -1]
            predicted_valid = model.predict(context_latents, context_actions_valid)[:, -1]
            valid_action_surprise = surprise(predicted_valid, target)

            cross_partner_indices = partner_indices.get("cross_episode")
            cross_batch = None
            if cross_partner_indices is not None:
                cross_ids = cross_partner_indices[start : start + len(recipient_indices)]
                cross_batch = _batch_from_indices(dataset, cross_ids.tolist())
            window = Window(
                pixels=pixels,
                action=action,
                state=state,
                episode=episode,
                partner_pixels=None if cross_batch is None else cross_batch["pixels"].to(device),
                partner_state=(
                    None
                    if cross_batch is None or cross_batch.get("state") is None
                    else cross_batch["state"].to(device)
                ),
                partner_episode=None
                if cross_batch is None
                else cross_batch["window_episode"].to(device),
            )
            for violation in violation_objs:
                violated = violation(
                    window,
                    rng=violation_generators[violation.name],
                )
                violated_latents = model.encode(violated.pixels).to(torch.float32)
                violated_target = violated_latents[:, -1]
                bucket = per_violation[violation.name]
                bucket["surprise"].append(surprise(predicted, violated_target))
                bucket["target_distance_latent"].append(_row_mse(violated_target, target))
                bucket["target_distance_pixels"].append(
                    _row_mse(violated.pixels[:, -1], pixels[:, -1])
                )
                bucket["valid_action"].append(valid_action_surprise)
                bucket["history_distance_latent"].append(_row_mse(violated_target, previous))
                bucket["history_distance_pixels"].append(
                    _row_mse(violated.pixels[:, -1], pixels[:, -2])
                )

    return {
        "surprise_real": real,
        "window_episodes": window_episode_parts,
        "window_indices": window_index_parts,
        "history_distance": history_distance,
        "per_violation": per_violation,
    }


def produce_surprise(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    violations: Sequence[str],
    split: str,
    limit: int | None,
    seed: int,
    device: torch.device,
    protocol: str = GLOBAL_PROTOCOL,
    batch_size: int | None = None,
    interventions: Sequence[Mapping[str, Any]] = (),
) -> Artifact:
    """The surprise artifact for `dataset`/`spec`/`split`, produced or reused through
    `store`; refuses an unknown protocol before model compute and refuses a model without
    `SURPRISE_REQUIRES` before touching it. ``global-v2`` is the default; callers requesting
    the historical branch must name ``legacy-batch-v1`` explicitly. `interventions`
    (`add-interventions` design decision 5) is applied around every `model.encode`/
    `model.predict` call; its resolved identity joins `inputs` only when non-empty, so a
    request without interventions keeps its id."""
    if protocol not in _PROTOCOLS:
        raise ValueError(
            f"Unknown surprise protocol {protocol!r}; expected one of {sorted(_PROTOCOLS)}"
        )
    missing = SURPRISE_REQUIRES - capabilities_of(model)
    if missing:
        raise TypeError(f"Model is missing required capability: {', '.join(sorted(missing))}")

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

    violation_names = list(violations)
    inputs: dict[str, Any] = {
        "model": model_identity,
        "dataset": dataset_identity_of(dataset, spec),
        "split": split,
        "limit": limit,
        "seed": seed,
        "violations": violation_names,
        "protocol": protocol,
        "execution": producer_execution_identity(model, device, storage_dtype=np.dtype(np.float32)),
    }
    if resolved:
        inputs["interventions"] = [r.identity for r in resolved]
    artifact_hash = artifact_id("surprise", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        rng = np.random.default_rng(seed)
        windows = select_windows(dataset, split, limit=limit, rng=rng)
        history = model.history
        violation_objs = [get_violation(name) for name in violation_names]

        if protocol == LEGACY_PROTOCOL:
            # Preserve the archived sequence exactly: selection, one permutation, batch-local
            # action roll, then one shared generator consumed in requested violation order.
            torch_rng = torch.Generator().manual_seed(int(seed))
            order = rng.permutation(len(windows))
            windows = [windows[i] for i in order]
            loader = window_loader(dataset, windows, batch_size=_BATCH_SIZE)
            results = _compute_errors(
                model,
                loader,
                violation_objs,
                history=history,
                device=device,
                torch_rng=torch_rng,
                resolved_interventions=resolved,
            )
            arrays: dict[str, np.ndarray] = {
                "surprise_real": torch.cat(results["surprise_real"]).numpy().astype(np.float32),
                "window_indices": torch.cat(results["window_indices"]).numpy().astype(np.int64),
                "window_episodes": torch.cat(results["window_episodes"]).numpy().astype(np.int64),
            }
            for control, parts in results["partner_windows"].items():
                arrays[f"partner_window_indices_{control}"] = (
                    torch.cat(parts).numpy().astype(np.int64)
                )
                arrays[f"partner_window_episodes_{control}"] = (
                    torch.cat(results["partner_episodes"][control]).numpy().astype(np.int64)
                )
                arrays[f"partner_episodes_{control}"] = arrays[f"partner_window_episodes_{control}"]
            arrays["transition_distance_pixels_real"] = (
                torch.cat(results["history_distance"]["real"]["pixels"]).numpy().astype(np.float32)
            )
            arrays["transition_distance_latent_real"] = (
                torch.cat(results["history_distance"]["real"]["latent"]).numpy().astype(np.float32)
            )
            arrays["history_distance_pixels_real"] = arrays["transition_distance_pixels_real"]
            arrays["history_distance_latent_real"] = arrays["transition_distance_latent_real"]
            for name in violation_names:
                bucket = results["per_violation"][name]
                arrays[f"surprise_{name}"] = (
                    torch.cat(bucket["surprise"]).numpy().astype(np.float32)
                )
                arrays[f"target_distance_pixels_{name}"] = (
                    torch.cat(bucket["target_distance_pixels"]).numpy().astype(np.float32)
                )
                arrays[f"target_distance_latent_{name}"] = (
                    torch.cat(bucket["target_distance_latent"]).numpy().astype(np.float32)
                )
                arrays[f"valid_action_{name}"] = (
                    torch.cat(bucket["valid_action"]).numpy().astype(np.float32)
                )
                arrays[f"transition_distance_pixels_{name}"] = (
                    torch.cat(bucket["history_distance_pixels"]).numpy().astype(np.float32)
                )
                arrays[f"transition_distance_latent_{name}"] = (
                    torch.cat(bucket["history_distance_latent"]).numpy().astype(np.float32)
                )
                arrays[f"history_distance_pixels_{name}"] = arrays[
                    f"transition_distance_pixels_{name}"
                ]
                arrays[f"history_distance_latent_{name}"] = arrays[
                    f"transition_distance_latent_{name}"
                ]
            return arrays, {
                "inputs": inputs,
                "protocol": protocol,
                "producer_version": _VERSION,
                "historical": True,
                "violations": violation_names,
                "batch_size": _BATCH_SIZE,
                "partner_controls": sorted(results["partner_windows"]),
                "partner_sampling": "batch-local archived fallback",
                "window_indices": arrays["window_indices"].tolist(),
                "window_episodes": arrays["window_episodes"].tolist(),
                "partner_window_indices": {
                    control: arrays[f"partner_window_indices_{control}"].tolist()
                    for control in results["partner_windows"]
                },
                "partner_window_episodes": {
                    control: arrays[f"partner_window_episodes_{control}"].tolist()
                    for control in results["partner_windows"]
                },
            }

        selected_episodes = np.asarray(
            [dataset.clip_indices[index][0] for index in windows], dtype=np.int64
        )
        selected_windows = np.asarray(windows, dtype=np.int64)
        selected_partners: dict[str, np.ndarray] = {}
        if "cross_episode" in violation_names:
            selected_partners["cross_episode"] = _global_partner_indices(
                selected_episodes, seed=seed, protocol=protocol, control="cross_episode"
            )
        # The action control is a producer-level population even when no violation requests
        # cross_episode; all public result sets carry it for a consistent downstream schema.
        selected_partners["valid_action"] = _global_partner_indices(
            selected_episodes, seed=seed, protocol=protocol, control="valid_action"
        )
        resolved_batch_size = _BATCH_SIZE if batch_size is None else int(batch_size)
        if resolved_batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {resolved_batch_size}")
        partner_window_ids = {
            control: selected_windows[positions] for control, positions in selected_partners.items()
        }
        results = _compute_errors_global(
            model,
            dataset,
            windows,
            partner_window_ids,
            violation_objs,
            history=history,
            batch_size=resolved_batch_size,
            device=device,
            violation_generators=_global_partner_seeded_generators(
                violation_names, seed=seed, protocol=protocol
            ),
            resolved_interventions=resolved,
        )

        arrays = {
            "surprise_real": torch.cat(results["surprise_real"]).numpy().astype(np.float32),
            "window_indices": torch.cat(results["window_indices"]).numpy().astype(np.int64),
            "window_episodes": torch.cat(results["window_episodes"]).numpy().astype(np.int64),
        }
        for control, partner_positions in selected_partners.items():
            partner_windows = selected_windows[partner_positions]
            partner_episodes = selected_episodes[partner_positions]
            arrays[f"partner_window_indices_{control}"] = partner_windows.astype(np.int64)
            arrays[f"partner_window_episodes_{control}"] = partner_episodes.astype(np.int64)
            # Keep the short episode spelling as a stable convenience alias for consumers that
            # treat partner identities uniformly with ``window_episodes``.
            arrays[f"partner_episodes_{control}"] = partner_episodes.astype(np.int64)

        arrays["transition_distance_pixels_real"] = (
            torch.cat(results["history_distance"]["real"]["pixels"]).numpy().astype(np.float32)
        )
        arrays["transition_distance_latent_real"] = (
            torch.cat(results["history_distance"]["real"]["latent"]).numpy().astype(np.float32)
        )
        # ``history_distance_*`` names describe the same transition magnitudes in the
        # terminology used by the distance-matching instrument. Keep the producer's
        # ``transition_distance_*`` names as the canonical arrays and expose these aliases
        # so consumers can state the shared-history reference directly.
        arrays["history_distance_pixels_real"] = arrays["transition_distance_pixels_real"]
        arrays["history_distance_latent_real"] = arrays["transition_distance_latent_real"]
        for name in violation_names:
            bucket = results["per_violation"][name]
            arrays[f"surprise_{name}"] = torch.cat(bucket["surprise"]).numpy().astype(np.float32)
            arrays[f"target_distance_pixels_{name}"] = (
                torch.cat(bucket["target_distance_pixels"]).numpy().astype(np.float32)
            )
            arrays[f"target_distance_latent_{name}"] = (
                torch.cat(bucket["target_distance_latent"]).numpy().astype(np.float32)
            )
            arrays[f"valid_action_{name}"] = (
                torch.cat(bucket["valid_action"]).numpy().astype(np.float32)
            )
            arrays[f"transition_distance_pixels_{name}"] = (
                torch.cat(bucket["history_distance_pixels"]).numpy().astype(np.float32)
            )
            arrays[f"transition_distance_latent_{name}"] = (
                torch.cat(bucket["history_distance_latent"]).numpy().astype(np.float32)
            )
            arrays[f"history_distance_pixels_{name}"] = arrays[f"transition_distance_pixels_{name}"]
            arrays[f"history_distance_latent_{name}"] = arrays[f"transition_distance_latent_{name}"]

        return arrays, {
            "inputs": inputs,
            "protocol": protocol,
            "producer_version": _VERSION,
            "historical": False,
            "violations": violation_names,
            "batch_size": resolved_batch_size,
            "partner_controls": sorted(selected_partners),
            "window_indices": arrays["window_indices"].tolist(),
            "window_episodes": arrays["window_episodes"].tolist(),
            "partner_window_indices": {
                control: arrays[f"partner_window_indices_{control}"].tolist()
                for control in selected_partners
            },
            "partner_window_episodes": {
                control: arrays[f"partner_window_episodes_{control}"].tolist()
                for control in selected_partners
            },
        }

    return store.get_or_produce(artifact_hash, produce)
