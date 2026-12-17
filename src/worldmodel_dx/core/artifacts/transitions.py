"""Transitions producer: per-transition squared errors of the teacher-forced next-latent
prediction against the real next latent and cross-episode placebos, plus the persistence
anchor (design "Contracts": transitions.py; decisions 1, 2, 3, amended by ADR-0020,
tasks.md "4b"/task 2.4).

`TRANSITIONS_REQUIRES` is the capability set the producer checks the model against before
touching it (`Encodes`, `Predicts`). `per_transition_mse(prediction, target)` is ported
verbatim from `analysis/checkpoint.py::per_transition_mse` at `2e5abcb` (`WMDX_LEGACY_REPO`):
mean squared error over the last (feature) dimension of two `(B, T, D)` tensors, batch and
"transition" axes flattened together (decision 1: "the squared error per transition is
arithmetic on its own outputs"). `placebo_indices(transition_episodes, *, generator)` is
ported verbatim from `analysis/checkpoint.py::_placebo_indices`: for every transition it
draws, with replacement, the index of a row from another episode (falling back to a global
permutation when fewer than two episodes are present), returning the draw plus the protocol
dict that lands in the artifact's `meta` (decision 3).

`compute_transition_errors(model, loader, *, placebo_seed, device)` teacher-forces
`model.predict` over the whole split a loader yields and returns the four float32
per-transition squared-error vectors `real`, `action_shuffle`, `target_shuffle`, `copy_last`
plus `transition_episodes` -- computed from the model's own float32 output, never from the
float16 `latents` artifact (decision 2). The origin fed all `num_steps - 1` positions of a
window to a causal, sequence-to-sequence predictor in *one* call, so position `t` (1-indexed,
`t = 1 .. num_steps - 1`) was predicted from the growing context `0..t` by that call's own
causal masking (`compute_global_transition_errors` at `2e5abcb`). This repository's
`Predicts.predict(latent_history, actions)` reads only the last frame of whatever context it
is given and returns a single next latent (`model/protocol.py`), so the producer instead
makes one `model.predict` call *per position*: position `t`'s context is
`latents[:, max(0, t - history):t]`, truncated to the model's last `history` frames when the
prefix is longer than that (for the source run `num_steps = history + 1`, so no truncation
ever fires and the prefix calls are bit-identical to the origin's causal pass -- the
positional embedding is indexed by the call's own length, `ARPredictor.forward`'s
`pos_embedding[:, :T]`, `module.py`, and causal masking hides nothing from the last
position). A window of `num_steps` frames therefore yields `num_steps - 1` transitions,
window-major (`transition_episodes` repeats each window's episode id that many times); the
context's matching action window is the same slice of the action sequence (its last entry
is the action that produced the transition, exactly as `rollout_latents` slices
`act_window`).

The placebo draw is per flattened transition, over the same `n_windows * (num_steps - 1)`
grid `transition_episodes` itself flattens into: `placebo_indices` draws, for every
`(window, position)` pair, a cross-episode partner `(window', position')`, exactly as
`compute_global_transition_errors` drew one partner per row of its own `(N, num_steps - 1)`
action tensor. `action_shuffle`'s shuffled action sequence for a window replaces *each*
position's own action independently with its own partner's action, assembled once into one
fixed `(n_windows, num_steps - 1, A)` array before any position is predicted; position `t`'s
call then slices a *prefix* of that same fixed, per-window array
(`shuffled_actions[:, start:t]`), exactly as the origin's one causal pass read a growing
prefix of the one shuffled-action tensor it fed the whole window through. The first cut
(task 2.2) swapped one whole `history`-length action block atomically per transition -- a
different random variable, since it let a given action position take a different partner
depending on which later position's context happened to include it (design decision 3,
amended). `target_shuffle` draws independently over the same grid and only ever replaces the
target that `real`'s own (unshuffled) prediction is compared against; `real` and `copy_last`
never touch the placebo draws at all.

Every `model.predict` call -- two per position, real actions and the action-shuffled
placebo -- runs through `_predict_last_in_chunks` at `_BATCH_SIZE` windows per chunk, the
same bound `analysis/checkpoint.py::predict_in_chunks` gives its own `batch_size` parameter
and this codebase's other producers (`rollout_latents`, `compute_latents`) already hold their
`model.encode`/`model.predict` calls to -- the full test split reaches ~540k transitions
(decision 1's reference run), so no call ever runs more than `_BATCH_SIZE` windows through
the model at once.

`produce_transitions` resolves the artifact's inputs (`identity.py`), asks
`store.get_or_produce` for it, and stores the four error vectors plus `transition_episodes`,
with the placebo protocol dict and `steps_per_window` in `meta` (decision 1: this artifact
stores per-transition errors, not predictions; `steps_per_window` is the origin's own name
for a window's frame count, `analysis/extraction.py::steps_per_window = emb.shape[1]` at
`2e5abcb`, not the transition count `steps_per_window - 1`). `compute_transition_errors`'s
own return carries only the four error arrays and `transition_episodes` (its contract,
checked by `tests/core/test_transitions.py`'s exact-key-set assertion); `produce_transitions`
recovers `steps_per_window` from `len(transition_episodes) // len(windows) + 1` and the
placebo protocol with its own call to `placebo_indices` on the produced
`transition_episodes` -- the protocol depends only on how many distinct episodes the
transitions span, never on a generator's draws, so this reproduces exactly the protocol
`compute_transition_errors` used internally, then stamps it with the `placebo_seed` that
produced the arrays (as `extraction.py::extract_features` stamped `protocol["seed"]`).

Implemented by task 2.2; amended by task 2.4 (ADR-0020).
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
from worldmodel_dx.core.artifacts.validation import declared_action_dim, validate_predict_inputs
from worldmodel_dx.core.artifacts.windows import select_windows, window_loader
from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
from worldmodel_dx.core.model.interventions import apply_interventions, resolve_interventions
from worldmodel_dx.core.model.protocol import capabilities_of

#: The capabilities `produce_transitions` requires of a model before touching it (design
#: "Contracts": transitions.py).
TRANSITIONS_REQUIRES: frozenset[str] = frozenset({"Encodes", "Predicts"})

#: `artifact_id`'s producer version for `produce_transitions` (design decision 1).
_VERSION = 1

#: Windows per forward pass in `produce_transitions`'s own loader, and windows per chunk when
#: `_predict_last_in_chunks` calls `model.predict` for one position's whole-split batch
#: (decision 9 of `add-artifacts-latents-rollouts`: producers move results to CPU once per
#: batch; not part of the artifact's identity or public contract). The full test split
#: reaches ~540k transitions (design decision 1's reference run), so `model.predict` is never
#: called on more than `_BATCH_SIZE` windows at a time, the same bound `analysis/checkpoint.py
#: ::predict_in_chunks` gives its own `batch_size` parameter.
_BATCH_SIZE = 64


def output_schema() -> OutputSchema:
    """Declare the exact arrays for one bound ``produce_transitions`` call."""
    return OutputSchema.from_names(
        ("real", "action_shuffle", "target_shuffle", "copy_last", "transition_episodes")
    )


def per_transition_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """One scalar MSE per batch/transition, `(B, T, D)` in, `(B * T,)` out -- ported verbatim
    from `analysis/checkpoint.py::per_transition_mse`."""
    if prediction.shape != target.shape:
        raise ValueError(f"Prediction/target shape mismatch: {prediction.shape} != {target.shape}")
    if prediction.ndim != 3:
        raise ValueError(f"Expected transition tensors shaped (B,T,D), got {prediction.shape}")
    return (prediction - target).square().mean(dim=-1).reshape(-1).detach().cpu()


def placebo_indices(
    transition_episodes: torch.Tensor, *, generator: torch.Generator
) -> tuple[torch.Tensor, dict[str, Any]]:
    """For every transition, the index of a row drawn with replacement from another
    episode (a global permutation when fewer than two episodes are present), plus the
    protocol dict that lands in the artifact's `meta` -- ported verbatim from
    `analysis/checkpoint.py::_placebo_indices` (design decision 3)."""
    n = len(transition_episodes)
    unique = torch.unique(transition_episodes)
    if len(unique) < 2:
        return torch.randperm(n, generator=generator), {
            "scope": "global",
            "cross_episode": False,
            "sampling": "permutation",
            "fallback_reason": "fewer than two test episodes",
            "n_episodes": int(len(unique)),
        }

    out = torch.empty(n, dtype=torch.long)
    for episode in unique.tolist():
        mask = transition_episodes == episode
        candidates = torch.nonzero(~mask, as_tuple=False).flatten()
        draws = torch.randint(len(candidates), (int(mask.sum()),), generator=generator)
        out[mask] = candidates[draws]
    return out, {
        "scope": "global",
        "cross_episode": True,
        "sampling": "with_replacement",
        "fallback_reason": None,
        "n_episodes": int(len(unique)),
    }


def _predict_last_in_chunks(
    model: object,
    contexts: torch.Tensor,
    actions: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """`model.predict(contexts, actions)[:, -1]`, chunked over `batch_size`-sized slices of
    the flattened split -- ported from `analysis/checkpoint.py::predict_in_chunks`, adapted
    to this repository's `Predicts.predict` (`model/protocol.py`), which returns `(B, 1, D)`
    rather than the origin's `(B, D)`, so each chunk still slices `[:, -1]` down to `(B, D)`.
    Each chunk is moved to `device` and back to CPU on its own, as `predict_in_chunks` and
    this codebase's other producers (`rollout_latents`, `compute_latents`) already do, so
    `model.predict` never runs on more than `batch_size` rows of `contexts`/`actions` at
    once regardless of how large the flattened split is (`_BATCH_SIZE`'s docstring)."""
    chunks: list[torch.Tensor] = []
    action_dim = declared_action_dim(model)
    for start in range(0, len(contexts), batch_size):
        stop = start + batch_size
        validate_predict_inputs(contexts[start:stop], actions[start:stop], action_dim=action_dim)
        chunks.append(
            model.predict(contexts[start:stop].to(device), actions[start:stop].to(device))[  # type: ignore[attr-defined]
                :, -1
            ]
            .detach()
            .cpu()
        )
    return torch.cat(chunks, dim=0)


def compute_transition_errors(
    model: object,
    loader: Iterable[dict[str, Any]],
    *,
    placebo_seed: int,
    device: torch.device,
    resolved_interventions: Sequence[Any] = (),
) -> dict[str, np.ndarray]:
    """The four float32 per-transition squared-error vectors `real`, `action_shuffle`,
    `target_shuffle`, `copy_last`, plus `transition_episodes` (design "Contracts":
    transitions.py; decisions 1-3, amended by ADR-0020, tasks.md "4b"/task 2.4).

    Encodes every batch `loader` yields (as `compute_latents` does, decision 2) and
    accumulates the whole split's latents, actions and episode ids in memory before any
    `model.predict` call -- both the growing/truncated prefix per position and the
    cross-episode placebo swap need the full split (every earlier frame of a window for the
    former, the full split's episode labels for the latter), exactly as
    `compute_global_transition_errors` needed the full eval split in memory. Accumulating the
    split is only ever the cheap, non-model bookkeeping below and the two placebo index draws;
    `model.predict` itself runs through `_predict_last_in_chunks` (module docstring), never on
    the whole split in one forward pass.
    """
    history = int(model.history)  # type: ignore[attr-defined]
    latent_parts: list[torch.Tensor] = []
    action_parts: list[torch.Tensor] = []
    episode_parts: list[torch.Tensor] = []
    num_steps: int | None = None

    with torch.no_grad(), apply_interventions(model, resolved_interventions):
        for batch in loader:
            pixels = batch["pixels"].to(device)
            actions = batch["action"].to(device)
            latents = model.encode(pixels).to(torch.float32)  # type: ignore[attr-defined]

            steps = latents.size(1)
            if steps < 2:
                raise ValueError(
                    f"Window has {steps} frame(s); need at least two to compute a "
                    "one-step transition."
                )
            if num_steps is None:
                num_steps = steps
            elif steps != num_steps:
                raise ValueError(
                    "Inconsistent window length across the loader: "
                    f"{steps} frames here, {num_steps} frames in an earlier batch."
                )

            latent_parts.append(latents.cpu())
            action_parts.append(actions.cpu())
            episode_parts.append(batch["window_episode"])

    if num_steps is None:
        raise ValueError("compute_transition_errors received an empty loader")

    latents_all = torch.cat(latent_parts, dim=0)  # (N, num_steps, D)
    actions_all = torch.cat(action_parts, dim=0)  # (N, num_steps, A)
    window_episodes = torch.cat(episode_parts, dim=0)  # (N,)
    validate_predict_inputs(latents_all, actions_all, action_dim=declared_action_dim(model))

    n_windows = latents_all.size(0)
    latent_dim = latents_all.size(-1)
    transitions_per_window = num_steps - 1

    # (N * transitions_per_window,), window-major -- the same grid `placebo_indices` below
    # draws partners over.
    flat_episodes = window_episodes.unsqueeze(1).expand(-1, transitions_per_window).reshape(-1)

    # One action, one target per (window, position); the last action entry of `actions_all`
    # is dropped since no position's context ever reaches it (`t <= transitions_per_window`).
    flat_actions = actions_all[:, :transitions_per_window].reshape(-1, actions_all.size(-1))
    flat_targets = latents_all[:, 1:].reshape(-1, latent_dim)

    generator = torch.Generator().manual_seed(int(placebo_seed))
    action_indices, _ = placebo_indices(flat_episodes, generator=generator)
    target_indices, _ = placebo_indices(flat_episodes, generator=generator)

    # The whole window's shuffled action sequence, assembled once (module docstring):
    # position `t`'s call below slices a prefix of this same fixed array, never re-drawing.
    shuffled_actions = flat_actions.index_select(0, action_indices).reshape(
        n_windows, transitions_per_window, -1
    )
    shuffled_targets = flat_targets.index_select(0, target_indices).reshape(
        n_windows, transitions_per_window, latent_dim
    )

    real_by_position: list[torch.Tensor] = []
    action_shuffle_by_position: list[torch.Tensor] = []
    target_shuffle_by_position: list[torch.Tensor] = []
    copy_last_by_position: list[torch.Tensor] = []

    with torch.no_grad(), apply_interventions(model, resolved_interventions):
        for position in range(transitions_per_window):
            t = position + 1
            start = max(0, t - history)
            context = latents_all[:, start:t]
            real_action_window = actions_all[:, start:t]
            shuffled_action_window = shuffled_actions[:, start:t]
            target = latents_all[:, t]
            copy_last = latents_all[:, t - 1]

            real_prediction = _predict_last_in_chunks(
                model, context, real_action_window, batch_size=_BATCH_SIZE, device=device
            )
            action_prediction = _predict_last_in_chunks(
                model, context, shuffled_action_window, batch_size=_BATCH_SIZE, device=device
            )

            real_by_position.append(
                per_transition_mse(real_prediction.unsqueeze(1), target.unsqueeze(1))
            )
            action_shuffle_by_position.append(
                per_transition_mse(action_prediction.unsqueeze(1), target.unsqueeze(1))
            )
            target_shuffle_by_position.append(
                per_transition_mse(
                    real_prediction.unsqueeze(1), shuffled_targets[:, position].unsqueeze(1)
                )
            )
            copy_last_by_position.append(
                per_transition_mse(copy_last.unsqueeze(1), target.unsqueeze(1))
            )

    def _window_major(by_position: list[torch.Tensor]) -> np.ndarray:
        """`by_position[p]` is `(n_windows,)` for position `p`; stacking on a new axis 1 and
        flattening reshapes to window-major order, matching `flat_episodes` above."""
        return torch.stack(by_position, dim=1).reshape(-1).numpy().astype(np.float32)

    return {
        "real": _window_major(real_by_position),
        "action_shuffle": _window_major(action_shuffle_by_position),
        "target_shuffle": _window_major(target_shuffle_by_position),
        "copy_last": _window_major(copy_last_by_position),
        "transition_episodes": flat_episodes.numpy(),
    }


def produce_transitions(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    split: str,
    limit: int | None,
    seed: int,
    placebo_seed: int,
    device: torch.device,
    interventions: Sequence[Mapping[str, Any]] = (),
) -> Artifact:
    """The transitions artifact for `dataset`/`spec`/`split`, produced or reused through
    `store`; refuses a model without `TRANSITIONS_REQUIRES` before touching it (design
    "Contracts": transitions.py). `interventions` (`add-interventions` design decision 5) is
    applied around every `model.encode`/`model.predict` call; its resolved identity joins
    `inputs` only when non-empty, so a request without interventions keeps its id."""
    missing = TRANSITIONS_REQUIRES - capabilities_of(model)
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

    inputs: dict[str, Any] = {
        "model": model_identity,
        "dataset": dataset_identity_of(dataset, spec),
        "split": split,
        "limit": limit,
        "seed": seed,
        "placebo_seed": placebo_seed,
        "execution": producer_execution_identity(model, device, storage_dtype=np.dtype(np.float32)),
    }
    if resolved:
        inputs["interventions"] = [r.identity for r in resolved]
    artifact_hash = artifact_id("transitions", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        rng = np.random.default_rng(seed)
        windows = select_windows(dataset, split, limit=limit, rng=rng)
        loader = window_loader(dataset, windows, batch_size=_BATCH_SIZE)
        errors = compute_transition_errors(
            model,
            loader,
            placebo_seed=placebo_seed,
            device=device,
            resolved_interventions=resolved,
        )

        # `steps_per_window` (module docstring: the window's own frame count, not the
        # transition count) recovered from the produced arrays' own shape, without
        # `compute_transition_errors` widening its return contract to carry it.
        transitions_per_window = len(errors["transition_episodes"]) // len(windows)
        steps_per_window = transitions_per_window + 1

        # The protocol depends only on how many distinct episodes `transition_episodes`
        # spans, never on the generator's draws (module docstring): this reproduces exactly
        # the protocol `compute_transition_errors` used internally, without threading it
        # through that function's own, narrower return contract.
        protocol_generator = torch.Generator().manual_seed(int(placebo_seed))
        _, protocol = placebo_indices(
            torch.as_tensor(errors["transition_episodes"], dtype=torch.long),
            generator=protocol_generator,
        )
        protocol["seed"] = int(placebo_seed)

        return errors, {
            "inputs": inputs,
            "placebo_protocol": protocol,
            "steps_per_window": steps_per_window,
        }

    return store.get_or_produce(artifact_hash, produce)
