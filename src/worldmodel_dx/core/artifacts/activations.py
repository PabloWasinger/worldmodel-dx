"""Activations producer: named-site tensors over a split's windows (design "Contracts":
`add-model-sites` design.md decision 6; `specs/activations-artifact/spec.md`).

`ACTIVATIONS_REQUIRES` is the base capability set the producer checks the model against
before touching it -- `Encodes` and `Hookable` always; `Predicts` is required only when a
requested site is predict-stage (spec.md "a missing `Predicts` capability surfacing mid-
production" -- checked eagerly here, before any forward pass, never deferred to the
`predict` call itself). Every requested site name is resolved against `model.sites()`
before any forward pass too (spec.md "Site the model does not declare"): an unknown name
raises `ValueError` naming it and listing the declared sites.

`compute_activations(model, loader, *, resolved_sites, tokens, device)` runs one `encode`
over every batch `loader` yields, capturing every requested encode-stage site through
`core/model/sites.py::capture_sites` in the same forward pass that produces the batch's own
latents (reused verbatim from `latents.py`'s own forward-pass shape: `model.encode(pixels)`
concatenated across batches gives the *exact* latents `produce_latents` would store for the
same windows -- the "Consistency with the latents artifact" scenario). When a predict-stage
site is requested, one further `model.predict` call is made after every batch's latents are
assembled: its context is the model's own `history` frames immediately before the window's
last frame (`latents[:, T-1-history:T-1]`), with the matching slice of the window's own
actions -- the same slicing convention `transitions.py::compute_transition_errors` gives
position `t = T - 1`'s context (`start = max(0, t - history)`), so a window shorter than
`history + 1` frames is rejected before the call is made.

`tokens` (`cls` | `mean` | `all`) reduces a `frame_tokens` site's token axis after every
encode-stage site is reshaped from the loader's own `(N*T, ...)` capture back to `(N, T,
...)`; it has no effect on a `frame`, `sequence` or `sequence_flat` site. Every array is
computed in float32 and stored in float16, as `latents.py` already does.

`produce_activations` resolves the artifact's inputs (`identity.py`), asks
`store.get_or_produce` for it. Identity covers the model, dataset, split, window selection,
targets, `sites` (ordered), `tokens`, the resolved `Site` records (so a site whose module
resolution changes -- a vendored-module edit -- changes the id even though the requested
name did not) and execution (spec.md "Identity covers sites and their resolution").

Implemented by task 2.1.

`produce_benchmark_activations` (`add-benchmarks` design.md decision 4) is a sibling of
`produce_activations` over a `BenchmarkAdapter`'s clips instead of dataset windows: encode-
stage sites only (benchmark clips carry no actions, so no `Predicts` site or `model.predict`
call ever applies here -- design.md decision 4 "Encode-stage sites only"). It shares the
per-batch encode capture (`_capture_encode_batch`) and the frame-axis reshape plus `tokens`
reduction (`_reshape_encode_site`) with `compute_activations`, so both sources capture
identically. Each clip contributes `frames` frame indices sampled uniformly inside that
clip's own readout window (`_sample_frame_indices`, design.md decision 3); clip selection
under `limit` is a seeded permutation of the split's own clip-id order, sorted back to that
order afterward (`_select_clip_ids`, design.md decision 4), so the selection never depends on
how clips are grouped into forward-pass batches. Identity covers the benchmark's name,
version and content hash, the split, a hash of the selected clip ids, and `frames`; `limit`
and `seed` stay out of it -- the clip-id hash already records the selection they produce, so
two requests selecting the same clips share an id (design.md decision 4, updated). It never
touches `produce_activations`'s own inputs, so a dataset-window request's artifact id is
unchanged (spec.md "Window artifacts unchanged"). `interventions` (task 2.2, design.md decision
10) is resolved once via `resolve_interventions` with `benchmark_adapter=adapter`/
`benchmark_frames=frames`, so a `mean` source inside it reads this benchmark's train split
rather than any dataset; every encode call is wrapped in `apply_interventions`, and the
resolved identities join `inputs` under `"interventions"` only when the list is non-empty.

Metadata carries `clip_ids`, the manifest's `name`/`version`/`content_hash`/`label`, and
`group_names`: `adapter.group_names()` restricted to the group codes actually present in the
artifact's own `groups` array, with codes stringified since artifact metadata keys must be
JSON strings (design.md decision 1's "group code to name map").
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from worldmodel_dx.core.artifacts.identity import (
    artifact_id,
    canonical_json_bytes,
    dataset_identity_of,
    producer_execution_identity,
)
from worldmodel_dx.core.artifacts.output_schema import OutputSchema
from worldmodel_dx.core.artifacts.plans.cost import rollout_latents as _plans_rollout_latents
from worldmodel_dx.core.artifacts.plans.episodes import ModelContext, blocked_action_history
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
from worldmodel_dx.core.benchmarks.protocol import BenchmarkAdapter
from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
from worldmodel_dx.core.model.interventions import apply_interventions, resolve_interventions
from worldmodel_dx.core.model.protocol import Site, capabilities_of, model_device
from worldmodel_dx.core.model.sites import capture_sites
from worldmodel_dx.core.model.views import View, canonical_view, encode_view

#: The capabilities `produce_activations` always requires of a model before touching it
#: (module docstring). `Predicts` joins this set conditionally, only when a requested site
#: is predict-stage (`_check_capabilities`).
ACTIVATIONS_REQUIRES: frozenset[str] = frozenset({"Encodes", "Hookable"})

#: `Site.layout`s a `frame_tokens` token reduction applies to (`_TOKEN_MODES`'s own values).
_TOKEN_MODES = ("cls", "mean", "all")

#: `artifact_id`'s producer version for `produce_activations`.
_VERSION = 1

#: `artifact_id`'s producer name and version for `produce_benchmark_activations` -- a
#: distinct producer name, never `"activations"`, so the two never collide on an address.
_BENCHMARK_PRODUCER = "benchmark_activations"
_BENCHMARK_VERSION = 1

#: Windows per forward pass in `produce_activations`'s own loader (decision 9 of
#: `add-artifacts-latents-rollouts`: producers move results to CPU once per batch; not part
#: of the artifact's identity or public contract). Reused by `produce_benchmark_activations`
#: for its own per-clip-batch loop.
_BATCH_SIZE = 64


#: `context_order` values `produce_activations` accepts (this change's spec.md "Context
#: order").
_CONTEXT_ORDERS = ("natural", "shuffled")


def output_schema(
    *,
    sites: Sequence[str],
    targets: tuple[str, ...] = (),
    tokens: str = "cls",
    context_order: str = "natural",
    task_windows: Any = None,
    horizon: int = 1,
) -> OutputSchema:
    """Declare the exact arrays for one bound ``produce_activations`` call: ``act.<site>``
    per requested site, in request order, plus ``window_episodes``, ``window_indices``,
    ``targets_<key>`` for each requested target, and ``context_permutation`` when
    ``context_order`` is ``shuffled`` (spec.md "One array per requested site"; this change's
    spec.md "Context order").

    ``task_windows`` (`add-lens-goals` design.md decision 3; a truthy value -- the real
    ``GoalWindow`` sequence at production time, or the runner's own pending marker at static
    declaration time, `runner/preflight.py::with_lens_entry_params` -- is enough to pick the
    right array names, since no dataset is needed here) replaces ``window_episodes``/
    ``window_indices`` with ``goal_latent``, ``rollout_latent``, ``task_episodes`` and
    ``task_starts`` -- the task-window request carries no window-table index at all. Combining
    it with ``targets`` or a non-``natural`` ``context_order`` is refused: neither is
    implemented over a task-window request (module docstring)."""
    if isinstance(sites, (str, bytes)) or not isinstance(sites, Sequence) or not sites:
        raise ValueError("activations sites must be a non-empty sequence of site names")
    for site in sites:
        if not isinstance(site, str) or not site.strip():
            raise ValueError("activations site names must be non-empty strings")
    if tokens not in _TOKEN_MODES:
        raise ValueError(f"activations tokens must be one of {_TOKEN_MODES}, got {tokens!r}")
    if context_order not in _CONTEXT_ORDERS:
        raise ValueError(
            f"activations context_order must be one of {_CONTEXT_ORDERS}, got {context_order!r}"
        )
    if isinstance(targets, (str, bytes)):
        raise ValueError("activations targets must be a sequence of column names")
    if task_windows is not None:
        if targets:
            raise ValueError("activations task_windows does not support targets")
        if context_order != "natural":
            raise ValueError("activations task_windows does not support context_order")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError(f"activations horizon must be a positive integer, got {horizon!r}")
    names = [f"act.{site}" for site in sites]
    if task_windows is not None:
        names += ["goal_latent", "rollout_latent", "task_episodes", "task_starts"]
    else:
        names += ["window_episodes", "window_indices"]
    for target in targets:
        if not isinstance(target, str) or not target.strip():
            raise ValueError("activations target names must be non-empty strings")
        names.append(f"targets_{target}")
    if context_order == "shuffled":
        names.append("context_permutation")
    return OutputSchema.from_names(names)


def _draw_context_permutation(n_windows: int, context_len: int, seed: int) -> np.ndarray:
    """One permutation of ``range(context_len)`` per window, drawn from ``seed``, rejecting
    any draw that keeps the last position fixed (this change's spec.md "Context order": "each
    window's predictor context ... SHALL be permuted by a seeded permutation that moves the
    last context position"). ``context_len`` must be at least 2 for a moving permutation to
    exist."""
    if context_len < 2:
        raise ValueError(
            f"context_order='shuffled' needs a context of at least 2 frames, got {context_len}"
        )
    rng = np.random.default_rng(seed)
    last = context_len - 1
    permutation = np.empty((n_windows, context_len), dtype=np.int64)
    for i in range(n_windows):
        draw = rng.permutation(context_len)
        while draw[last] == last:
            draw = rng.permutation(context_len)
        permutation[i] = draw
    return permutation


def _resolve_requested_sites(
    model: object, sites: Sequence[str], mode: str | None = None
) -> dict[str, Site]:
    """``{name: Site}`` for every name in ``sites``, in request order -- validated against
    ``model.sites(mode)`` before any forward pass (spec.md "Site the model does not declare"):
    an unknown name raises ``ValueError`` naming it and listing every site the model
    declares. ``mode`` (`add-input-views` design.md decision 6, task 3.1) selects which
    mode's site map to resolve against -- a clip-mode request resolves `clip_tokens` sites
    instead of the model's default `frame_tokens` ones -- defaulting to the model's own
    native mode. `mode is None` calls ``model.sites()`` with no argument at all (not
    ``model.sites(None)``), so a `Hookable` double whose `sites()` takes no mode parameter --
    valid before this change added one -- still works when no view is requested."""
    site_map = model.sites(mode) if mode is not None else model.sites()  # type: ignore[attr-defined]
    unknown = [name for name in sites if name not in site_map]
    if unknown:
        raise ValueError(
            f"model does not declare site(s) {unknown!r}; declared sites: {sorted(site_map)}"
        )
    return {name: site_map[name] for name in sites}


def _check_capabilities(model: object, resolved_sites: dict[str, Site]) -> None:
    """Refuse ``model`` before it is touched: ``ACTIVATIONS_REQUIRES`` always, plus
    ``Predicts`` when a requested site is predict-stage (module docstring)."""
    missing = ACTIVATIONS_REQUIRES - capabilities_of(model)
    if missing:
        raise TypeError(f"Model is missing required capability: {', '.join(sorted(missing))}")
    if any(site.stage == "predict" for site in resolved_sites.values()):
        if "Predicts" not in capabilities_of(model):
            raise TypeError("Model is missing required capability: Predicts")


def _reduce_tokens(
    tensor: torch.Tensor, tokens: str, site: Site, *, site_name: str
) -> torch.Tensor:
    """Reduce a ``(N, T, K, F)`` ``frame_tokens`` tensor's token axis, honoring the resolved
    ``site``'s own ``prefix``/``cls`` (backbone-adapter design.md decision 5, "Token reduction
    reads the site"): ``cls`` keeps token 0 and requires ``site.cls`` -- rejected naming
    ``site_name`` and the missing CLS token otherwise (spec.md "CLS requested where none
    exists"); ``mean`` averages tokens ``site.prefix:``; ``all`` keeps every token. With the
    defaults every site declared before this field existed (``prefix=1``, ``cls=True``), this
    is exactly the previous ``0`` and ``1:``."""
    if tokens == "cls":
        if not site.cls:
            raise ValueError(
                f"tokens='cls' requires a CLS token; site {site_name!r} declares none "
                f"(prefix={site.prefix}, cls={site.cls})"
            )
        return tensor[:, :, 0, :]
    if tokens == "mean":
        return tensor[:, :, site.prefix :, :].mean(dim=2)
    return tensor


def _capture_encode_batch(
    model: object,
    pixels: torch.Tensor,
    encode_names: Sequence[str],
    *,
    view: View | Mapping[str, Any] | None = None,
    mode: str | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], tuple[int, ...]]:
    """One ``encode_view`` forward pass over a ``(B, T, ...)`` pixel batch, capturing every
    name in ``encode_names`` in the same pass. Returns ``(encoded, raw, slot_frames)``:
    ``encoded`` is the batch's own latents, float32 on CPU; ``raw`` maps each captured name to
    its site's raw capture, float32 on CPU, not yet reshaped to a frame axis or token-reduced
    (`frame_tokens`: ``(B*T, ...)``; `clip_tokens`: ``(B, prefix + S*P, ...)``, batch already
    preserved); ``slot_frames`` is the source frame each of the batch's own returned slots has
    seen (`add-input-views` design decision 4). ``view`` is applied by
    `core/model/views.py::encode_view` -- `None` reproduces the pre-`add-input-views` bitwise
    path (module docstring; task 1.1); ``mode`` selects the site map `capture_sites` resolves
    names against (task 3.1), and must be the same mode `encode_view` itself resolves from
    `view` (the caller's own responsibility -- both are derived from the same `view`/
    `encode_modes` pair).

    Shared verbatim by ``compute_activations`` and ``compute_benchmark_activations`` (design
    decision 4: "It shares the encode-stage capture ... through one helper, so both sources
    capture identically")."""
    if encode_names:
        with capture_sites(model, list(encode_names), mode) as acts:
            encoded, slot_frames = encode_view(model, pixels, view)
            encoded = encoded.to(torch.float32)
        raw = {name: acts[name].detach().cpu().to(torch.float32) for name in encode_names}
    else:
        encoded, slot_frames = encode_view(model, pixels, view)
        encoded = encoded.to(torch.float32)
        raw = {}
    return encoded.cpu(), raw, slot_frames


def _reduce_clip_tokens(
    raw: torch.Tensor, tokens: str, site: Site, *, site_name: str, n_slots: int
) -> torch.Tensor:
    """Reduce a ``(N, prefix + S*P, F)`` `clip_tokens` capture (design.md decision 6): ``cls``
    gives ``(N, 1, F)`` -- the prefix's own clip token, aligned to the window's last frame --
    and requires ``site.cls`` (spec.md "CLS requested where none exists", raised naming
    ``site_name``, exactly as `_reduce_tokens` does for `frame_tokens`); ``mean`` gives
    ``(N, S, F)``, the per-slot mean of that slot's own ``P`` patch tokens; ``all`` gives
    ``(N, S, P, F)``, per-slot patch tokens -- neither ``mean`` nor ``all`` ever includes the
    prefix's own clip token (failure mode: `tokens: mean` or `all` include the clip token).
    ``site.slot_tokens`` is `P`; required by `Site.__post_init__` for this layout."""
    prefix = site.prefix
    if tokens == "cls":
        if not site.cls:
            raise ValueError(
                f"tokens='cls' requires a CLS token; site {site_name!r} declares none "
                f"(prefix={site.prefix}, cls={site.cls})"
            )
        return raw[:, :1, :]
    width = raw.shape[-1]
    patches = raw[:, prefix:, :].reshape(raw.shape[0], n_slots, site.slot_tokens, width)
    if tokens == "mean":
        return patches.mean(dim=2)
    return patches


def _reshape_encode_site(
    raw: torch.Tensor, site: Site, *, tokens: str, n_windows: int, n_frames: int, site_name: str
) -> torch.Tensor:
    """Reshape one encode-stage site's concatenated raw capture back to a frame/slot axis,
    applying ``tokens``'s reduction -- the same reshape convention for both
    ``compute_activations`` and ``compute_benchmark_activations`` (design decision 4).
    ``n_frames`` is the number of slots the view's mode gives (`S`), not necessarily the
    window's raw frame count. ``site_name`` names the site in a token-reduction refusal.

    `clip_tokens` (`add-input-views` design.md decision 6, task 3.1): the raw capture is
    already batch-shaped ``(N, prefix + S*P, F)`` (failure mode: reshaped as `frame_tokens`,
    i.e. treated as ``(N*T, K, F)``) -- delegates to `_reduce_clip_tokens`, never to the
    `frame_tokens` reshape below. `frame_tokens`: the raw capture is ``(N*T, K, F)`` and is
    reshaped to ``(N, T, K, F)`` before `_reduce_tokens`."""
    if site.layout == "clip_tokens":
        return _reduce_clip_tokens(raw, tokens, site, site_name=site_name, n_slots=n_frames)
    if site.layout == "frame_tokens":
        n_tokens, width = raw.shape[1], raw.shape[2]
        reshaped = raw.reshape(n_windows, n_frames, n_tokens, width)
        return _reduce_tokens(reshaped, tokens, site, site_name=site_name)
    width = raw.shape[-1]
    return raw.reshape(n_windows, n_frames, width)


def compute_activations(
    model: object,
    loader: Iterable[dict[str, Any]],
    *,
    resolved_sites: dict[str, Site],
    tokens: str,
    device: torch.device,
    context_order: str = "natural",
    order_seed: int = 0,
    resolved_interventions: Sequence[Any] = (),
    view: View | Mapping[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray | None, tuple[int, ...]]:
    """The float16 ``act.<site>`` arrays for every site in ``resolved_sites``, plus
    ``window_episodes``/``window_indices`` -- computed in float32 (module docstring). When a
    predict-stage site is requested and ``context_order == "shuffled"``, the predictor context
    (latents and their matching actions) is permuted per window before `model.predict` runs,
    and the drawn permutation is returned as the fourth element; otherwise `None` (this
    change's spec.md "Context order"). `resolved_interventions` (`add-interventions` design
    decision 5, default empty) is applied around both the `encode` and `predict` calls. `view`
    (`add-input-views` design decision 4, task 3.1) is applied through
    `core/model/views.py::encode_view` for every batch's encode-stage forward pass; the fifth
    element returned is ``slot_frames`` -- the source frame each of the encode-stage output's
    own slots has seen -- and every per-frame array this function stores (the predictor
    context's own actions) is aligned to it, so a non-default view's predict-stage site still
    reads the same frames the view's own latents were computed from. `None` (the default)
    reproduces the pre-`add-input-views` path bitwise (module docstring; task 1.1)."""
    encode_names = [name for name, site in resolved_sites.items() if site.stage == "encode"]
    predict_names = [name for name, site in resolved_sites.items() if site.stage == "predict"]

    encode_modes: tuple[str, ...] = getattr(model, "encode_modes", ("per_frame",))
    canonical = canonical_view(view, encode_modes)
    mode = canonical["mode"] if canonical is not None else encode_modes[0]

    latent_parts: list[torch.Tensor] = []
    action_parts: list[torch.Tensor] = []
    episodes_parts: list[torch.Tensor] = []
    indices_parts: list[torch.Tensor] = []
    encode_raw: dict[str, list[torch.Tensor]] = {name: [] for name in encode_names}
    slot_frames: tuple[int, ...] = ()

    with torch.no_grad(), apply_interventions(model, resolved_interventions, mode):
        for batch in loader:
            pixels = batch["pixels"].to(device)
            encoded, raw, slot_frames = _capture_encode_batch(
                model, pixels, encode_names, view=view, mode=mode
            )
            for name in encode_names:
                encode_raw[name].append(raw[name])
            latent_parts.append(encoded)
            action_parts.append(batch["action"].cpu())
            episodes_parts.append(batch["window_episode"])
            indices_parts.append(batch["window_index"])

        if not latent_parts:
            raise ValueError("compute_activations received an empty loader")
        if context_order not in _CONTEXT_ORDERS:
            raise ValueError(
                f"activations context_order must be one of {_CONTEXT_ORDERS}, got {context_order!r}"
            )

        latents_all = torch.cat(latent_parts, dim=0)  # (N, S, D)
        actions_all = torch.cat(
            action_parts, dim=0
        )  # (N, T, A) -- T raw frames, unaffected by view
        window_episodes = torch.cat(episodes_parts, dim=0).numpy()
        window_indices = torch.cat(indices_parts, dim=0).numpy()

        n_windows, n_frames = latents_all.shape[0], latents_all.shape[1]  # n_frames == S
        aligned_actions = actions_all[:, list(slot_frames)]  # (N, S, A)

        arrays: dict[str, np.ndarray] = {}
        for name in encode_names:
            site = resolved_sites[name]
            raw = torch.cat(encode_raw[name], dim=0)
            reduced = _reshape_encode_site(
                raw, site, tokens=tokens, n_windows=n_windows, n_frames=n_frames, site_name=name
            )
            arrays[f"act.{name}"] = reduced.numpy().astype(np.float16)

        permutation: np.ndarray | None = None
        if predict_names:
            history = int(model.history)  # type: ignore[attr-defined]
            if n_frames < history + 1:
                raise ValueError(
                    f"window has {n_frames} frame(s); need at least history + 1 = "
                    f"{history + 1} to build a predictor context"
                )
            start = n_frames - 1 - history
            stop = n_frames - 1
            context = latents_all[:, start:stop].to(device)
            context_actions = aligned_actions[:, start:stop].to(device)
            if context_order == "shuffled":
                permutation = _draw_context_permutation(n_windows, history, order_seed)
                perm_t = torch.from_numpy(permutation).to(device)
                index = perm_t[:, :, None].expand(-1, -1, context.shape[-1])
                context = torch.gather(context, 1, index)
                action_index = perm_t[:, :, None].expand(-1, -1, context_actions.shape[-1])
                context_actions = torch.gather(context_actions, 1, action_index)
            with capture_sites(model, predict_names, mode) as acts:
                model.predict(context, context_actions)  # type: ignore[attr-defined]
            for name in predict_names:
                site = resolved_sites[name]
                raw = acts[name].detach().cpu().to(torch.float32)
                if site.layout == "sequence":
                    reduced = raw
                else:  # "sequence_flat"
                    width = raw.shape[-1]
                    steps = raw.shape[0] // n_windows
                    reduced = raw.reshape(n_windows, steps, width)
                arrays[f"act.{name}"] = reduced.numpy().astype(np.float16)

    return arrays, window_episodes, window_indices, permutation, slot_frames


# == Task-window activations (`add-lens-goals` design.md decisions 1, 3) =========================
#
# For a lens alias reading the planner's own cost (`lens.readout: planning_cost`), the runner
# resolves the plans task windows itself (`runner/resolve.py`) and passes them here as
# `task_windows` -- ordered `(episode, start, offset)` triples, `plans/goals.py::GoalWindow`'s
# own shape -- instead of `select_windows`' window-table indices. This producer never touches
# an environment: every frame comes straight from `dataset`'s own
# stored `pixels`/`action` columns, sliced per episode exactly as `plans/goals.py::
# select_goal_windows` and `plans/execution.py::run_fixed_pool` already read `state`/`action`
# from the same columns. The start context and action history are built the same way
# `plans/policy.py::build_info_dict` builds the planner's own `info_dict` (`plans/episodes.py::
# ModelContext.from_episode`), so the goal encode and the rollout below are byte-for-byte the
# planner's own encode-and-rollout (`plans/cost.py::rollout_latents`), never a second
# implementation of it.


def _row_starts(dataset: CombinedDataset) -> np.ndarray:
    """Cumulative per-episode row offsets into `dataset.get_col_data(...)` (`plans/goals.py::
    select_goal_windows`'s own convention) -- a task window's `episode` indexes this, not the
    window-table index `select_windows`/`window_loader` use."""
    return np.concatenate([[0], np.cumsum(list(dataset.lengths))]).astype(np.int64)


def _forward_action_blocks(
    indices: Sequence[int], actions: np.ndarray, action_block: int
) -> np.ndarray:
    """One `action_block`-wide, zero-padded action block per consecutive pair of `indices`, for
    the *demonstrated* action sequence a horizon rollout takes forward from a task window's own
    start (`add-lens-goals` design.md decision 2: "model-rate action blocks, action_block ==
    frameskip"). `indices` has `horizon + 1` entries and this returns `horizon` blocks.

    Delegates to `plans/episodes.py::blocked_action_history` (review fix, `add-lens-goals`,
    2026-09-27): this function used to duplicate that helper's own body verbatim instead of
    importing it -- consolidated there since both build the same kind of block from the same
    kind of `indices`/`actions` pair, only a `ModelContext`'s own historical blocks and a task
    window's own demonstrated blocks ever needed it before this change added the second
    caller."""
    return np.stack(blocked_action_history(list(indices), actions, action_block))


def build_task_window_batch(
    dataset: CombinedDataset,
    task_windows: Sequence[Any],
    *,
    history: int,
    frameskip: int,
    horizon: int,
) -> dict[str, torch.Tensor | np.ndarray]:
    """The batched `(context_pixels, action_history, goal_pixels, demonstrated_actions,
    task_episodes, task_starts)` `activations.py`/`jacobian_lens.py` both need for
    `task_windows`, read straight from `dataset`'s own stored `pixels`/`action` columns
    (module docstring). `context_pixels` is `(N, history, C, H, W)`, `action_history` is `(N,
    history - 1, block*A)` (empty when `history == 1`), `goal_pixels` is `(N, 1, C, H, W)`, and
    `demonstrated_actions` is `(N, horizon, block*A)` -- `block = frameskip`, the plans
    convention (design.md decision 2). `task_episodes`/`task_starts` are `(N,)` int64, in
    `task_windows` order."""
    pixels_col = np.asarray(dataset.get_col_data("pixels"))
    actions_col = np.asarray(dataset.get_col_data("action"), dtype=np.float32)
    row_starts = _row_starts(dataset)

    context_frames: list[np.ndarray] = []
    action_history_blocks: list[np.ndarray] = []
    goal_frames: list[np.ndarray] = []
    demonstrated_blocks: list[np.ndarray] = []
    task_episodes: list[int] = []
    task_starts: list[int] = []

    for window in task_windows:
        episode = int(window.episode)
        start = int(window.start)
        offset = int(window.offset)
        row0, row1 = int(row_starts[episode]), int(row_starts[episode + 1])
        episode_pixels = pixels_col[row0:row1]
        episode_actions = actions_col[row0:row1]

        context = ModelContext.from_episode(
            {"pixels": episode_pixels, "action": episode_actions},
            start=start,
            history_size=history,
            action_block=frameskip,
        )
        frames, action_history = context.info()
        context_frames.append(frames)
        action_history_blocks.append(action_history)

        goal_row = start + offset
        goal_frames.append(np.asarray(episode_pixels[goal_row]).transpose(1, 2, 0))

        if horizon * frameskip > offset:
            # Defensive guard (review fix, `add-lens-goals`, 2026-09-27; design.md decision 5):
            # `runner/preflight.py::_validate_planning_cost_horizon` checks this same invariant
            # statically, off the model reference's own metadata, before any model loads --
            # but that check cannot always know the *actual* composition frameskip a
            # non-`run:` model reference ends up loaded against (design.md decision 5's own
            # "1 for a synthetic:/random:/backbone: reference"). This window's own `offset` is
            # the plans task set's own `goal_offset` for that window, so this catches any case
            # where a window would otherwise demand demonstrated actions past its own goal,
            # naming the exact numbers involved rather than reading a truncated/zero-padded
            # action sequence silently.
            raise ValueError(
                f"task window (episode={episode}, start={start}) needs horizon*frameskip "
                f"({horizon}*{frameskip}={horizon * frameskip}) demonstrated model steps, "
                f"exceeding its own goal_offset ({offset})"
            )

        demo_indices = [start + step * frameskip for step in range(horizon + 1)]
        demonstrated_blocks.append(_forward_action_blocks(demo_indices, episode_actions, frameskip))

        task_episodes.append(episode)
        task_starts.append(start)

    context_pixels = torch.from_numpy(np.stack(context_frames)).permute(0, 1, 4, 2, 3).contiguous()
    goal_pixels = (
        torch.from_numpy(np.stack(goal_frames)).permute(0, 3, 1, 2).contiguous().unsqueeze(1)
    )
    action_history_t = torch.from_numpy(np.stack(action_history_blocks)).to(torch.float32)
    demonstrated_actions = torch.from_numpy(np.stack(demonstrated_blocks)).to(torch.float32)
    return {
        "context_pixels": context_pixels,
        "action_history": action_history_t,
        "goal_pixels": goal_pixels,
        "demonstrated_actions": demonstrated_actions,
        "task_episodes": np.asarray(task_episodes, dtype=np.int64),
        "task_starts": np.asarray(task_starts, dtype=np.int64),
    }


def compute_task_window_activations(
    model: object,
    dataset: CombinedDataset,
    task_windows: Sequence[Any],
    *,
    resolved_sites: dict[str, Site],
    tokens: str,
    frameskip: int,
    horizon: int,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], int]:
    """The float16 ``act.<site>`` arrays for every site in ``resolved_sites``, plus
    ``goal_latent``, ``rollout_latent``, ``task_episodes`` and ``task_starts`` (module
    docstring, `add-lens-goals` design.md decision 3): encode-stage sites are captured on the
    start context (every history frame; the CLS/mean/all reduction downstream is
    `tokens`-driven, identical to the window path); predict-stage sites are captured across the
    whole rollout, and `hooks.capture`'s own "last output wins" already gives the last rollout
    step with no extra code here (`sites.py::site_jacobians`'s own docstring notes the same
    property). The goal is encoded in a separate, uncaptured ``model.encode`` call, so encoder
    sites never fire for it.

    ``device`` is the run's own selected device, used for nothing here: the start context,
    action history and demonstrated actions instead land on ``model``'s own device
    (`core/model/protocol.py::model_device`, review fix, `add-lens-goals`, 2026-09-27). The
    runner moves a `run:<id>` model onto its own selected device (`resolve.py::resolve_model`
    -> `load_lewm_run(..., device=str(_select_device()))`), so `model_device` and `device`
    agree there; a `synthetic:`/`random:`/`backbone:` reference is never moved off the device
    its buffers were created on (CPU), so `device` alone would place these tensors somewhere
    `model.predict`'s own returned latents never land, mixing devices inside
    `plans/cost.py::rollout_latents`'s own `torch.stack` (that helper itself no longer
    coerces a returned latent's device, `add-lens-goals` design.md decision 2's own "pure code
    motion" -- a caller must already agree with the model, not lean on it to paper over a
    mismatch)."""
    encode_names = [name for name, site in resolved_sites.items() if site.stage == "encode"]
    predict_names = [name for name, site in resolved_sites.items() if site.stage == "predict"]
    history = int(getattr(model, "history", 1))
    target_device = model_device(model)

    batch = build_task_window_batch(
        dataset, task_windows, history=history, frameskip=frameskip, horizon=horizon
    )
    context_pixels = batch["context_pixels"].to(target_device)
    action_history = batch["action_history"].to(target_device)
    goal_pixels = batch["goal_pixels"].to(target_device)
    demonstrated_actions = batch["demonstrated_actions"].to(target_device)
    n_windows = context_pixels.shape[0]

    with torch.no_grad():
        goal_latent = model.encode(goal_pixels)[:, -1].to(torch.float32)  # type: ignore[attr-defined]

        encoded, encode_raw, _slot_frames = _capture_encode_batch(
            model, context_pixels, encode_names
        )
        start_latents = encoded.to(target_device)

        validate_predict_inputs(
            start_latents[:, :history].cpu(),
            torch.cat([action_history, demonstrated_actions], dim=1)[:, :history].cpu(),
            action_dim=declared_action_dim(model),
        )

        if predict_names:
            with capture_sites(model, predict_names) as acts:
                rollout = _plans_rollout_latents(
                    model,
                    start_latents,
                    demonstrated_actions,
                    history=history,
                    action_history=action_history,
                )
            predict_raw = {
                name: acts[name].detach().cpu().to(torch.float32) for name in predict_names
            }
        else:
            rollout = _plans_rollout_latents(
                model,
                start_latents,
                demonstrated_actions,
                history=history,
                action_history=action_history,
            )
            predict_raw = {}
        rollout_latent = rollout[:, -1].to(torch.float32)

    arrays: dict[str, np.ndarray] = {}
    for name in encode_names:
        site = resolved_sites[name]
        raw = encode_raw[name]
        reduced = _reshape_encode_site(
            raw, site, tokens=tokens, n_windows=n_windows, n_frames=history, site_name=name
        )
        arrays[f"act.{name}"] = reduced.numpy().astype(np.float16)
    for name in predict_names:
        site = resolved_sites[name]
        raw = predict_raw[name]
        if site.layout == "sequence":
            reduced = raw
        else:  # "sequence_flat"
            width = raw.shape[-1]
            steps = raw.shape[0] // n_windows
            reduced = raw.reshape(n_windows, steps, width)
        arrays[f"act.{name}"] = reduced.numpy().astype(np.float16)

    arrays["goal_latent"] = goal_latent.cpu().numpy().astype(np.float32)
    arrays["rollout_latent"] = rollout_latent.cpu().numpy().astype(np.float32)
    arrays["task_episodes"] = np.asarray(batch["task_episodes"])
    arrays["task_starts"] = np.asarray(batch["task_starts"])
    return arrays, n_windows


def _resolve_activation_request(
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    split: str,
    limit: int | None,
    seed: int,
    device: torch.device,
    sites: Sequence[str],
    tokens: str,
    targets: tuple[str, ...],
    selected_windows: Sequence[int] | None,
    context_order: str,
    order_seed: int,
    interventions: Sequence[Mapping[str, Any]],
    view: View | Mapping[str, Any] | None,
    store: ArtifactStore | None,
) -> tuple[dict[str, Site], dict[str, Any], list[int] | None, list[Any], dict[str, Any] | None]:
    """Shared resolution for `produce_activations`'s natural (non-`task_windows`) path and
    `activation_identity` (`unify-probes` design.md decision 4): resolved sites, the
    artifact's own `inputs` (before hashing), the selected window list (`None` when
    `selected_windows` is `None`), resolved interventions, and the canonical view (`None` for
    the default). One function computes `inputs` for both callers so a request's hash can
    never drift between the artifact `produce_activations` actually stores and the id
    `activation_identity` reports for the same request without running it -- the single
    source of truth `unify-probes` design.md decision 4 needs ("computed through the
    activations identity function"). `resolve_interventions` needs `store` only to produce a
    `mean` source's own activations; `activation_identity` passes the same `store` its own
    caller already has, so a `mean` intervention resolves to the identical artifact whichever
    call resolves it first."""
    encode_modes: tuple[str, ...] = getattr(model, "encode_modes", ("per_frame",))
    canonical = canonical_view(view, encode_modes)
    # `None` (not the resolved mode string) for every call that only needs a model's *own*
    # `sites()`/`sites(mode)` when a genuinely non-default view is in play: `canonical is
    # None` (the default view) calls `model.sites()`/no `mode` kwarg at all, exactly as
    # before this change, so a `Hookable` double without a `mode` parameter -- valid before
    # views existed -- still works when no view is requested.
    sites_mode = canonical["mode"] if canonical is not None else None

    resolved_sites = _resolve_requested_sites(model, sites, sites_mode)

    resolved = (
        resolve_interventions(
            interventions,
            model=model,
            store=store,
            dataset=dataset,
            composition=spec,
            model_identity=model_identity,
            device=device,
            mode=sites_mode,
        )
        if interventions
        else []
    )

    site_records = [
        {
            "name": name,
            "module": resolved_sites[name].module,
            "stage": resolved_sites[name].stage,
            "layout": resolved_sites[name].layout,
        }
        for name in sites
    ]

    inputs: dict[str, Any] = {
        "model": model_identity,
        "dataset": dataset_identity_of(dataset, spec),
        "split": split,
        "sites": list(sites),
        "tokens": tokens,
        "site_records": site_records,
        "targets": list(targets),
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
    if context_order == "shuffled":
        inputs["context_order"] = context_order
        inputs["order_seed"] = order_seed
    if resolved:
        inputs["interventions"] = [r.identity for r in resolved]
    if canonical is not None:
        inputs["view"] = canonical

    return resolved_sites, inputs, selected, resolved, canonical


def activation_identity(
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
    sites: Sequence[str],
    tokens: str = "cls",
    targets: tuple[str, ...] = (),
    selected_windows: Sequence[int] | None = None,
    context_order: str = "natural",
    order_seed: int = 0,
    interventions: Sequence[Mapping[str, Any]] = (),
    view: View | Mapping[str, Any] | None = None,
) -> str:
    """The artifact id `produce_activations` would compute for this exact request, without
    running any forward pass (`unify-probes` design.md decision 4: "the identity the request
    would have with `sites=[site]` ... computed through the `activations` identity function,
    never produced"). `produce_head` calls this with `sites=[site]` to record a
    sibling-independent identity for a head trained from a shared multi-site `activations`
    artifact: the head's own `activation_hashes` cite this function's result, never the
    shared artifact's real hash, so a head's id (and, since the id is unchanged, its arrays)
    does not depend on which sibling sites shared its forward pass."""
    output_schema(sites=sites, targets=targets, tokens=tokens, context_order=context_order)
    _resolved_sites, inputs, _selected, _resolved, _canonical = _resolve_activation_request(
        model,
        model_identity,
        dataset,
        spec,
        split=split,
        limit=limit,
        seed=seed,
        device=device,
        sites=sites,
        tokens=tokens,
        targets=targets,
        selected_windows=selected_windows,
        context_order=context_order,
        order_seed=order_seed,
        interventions=interventions,
        view=view,
        store=store,
    )
    return artifact_id("activations", _VERSION, inputs)


def produce_activations(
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
    sites: Sequence[str],
    tokens: str = "cls",
    targets: tuple[str, ...] = (),
    selected_windows: Sequence[int] | None = None,
    context_order: str = "natural",
    order_seed: int = 0,
    interventions: Sequence[Mapping[str, Any]] = (),
    view: View | Mapping[str, Any] | None = None,
    task_windows: Sequence[Any] | None = None,
    horizon: int = 1,
) -> Artifact:
    """The activations artifact for `dataset`/`spec`/`split`, produced or reused through
    `store`; refuses a model missing `ACTIVATIONS_REQUIRES` (plus `Predicts` when a requested
    site is predict-stage) before touching it, and refuses an undeclared site name before any
    forward pass (module docstring). `context_order`/`order_seed` enter the artifact's identity
    only when `context_order == "shuffled"`, so a natural request keeps the id it had before
    `context_order` existed (this change's design.md decision 5). `interventions`
    (`add-interventions` design decision 5) is applied around both the `encode` and `predict`
    calls; its resolved identity joins `inputs` only when non-empty, so a request without
    interventions keeps its id. `view` (`add-input-views` design decisions 1, 4, 6, 9, task
    3.1) resolves the requested sites against the view's own mode (so a clip-mode request
    resolves `clip_tokens` sites), and, only when it is not the default (`raw` transform, the
    model's native mode), joins `inputs` as `canonical_view`'s own mapping -- a default
    request's id is unchanged from before this change. Metadata always records the resolved
    view and `slot_frames`, and every `targets_<key>` array is aligned to `slot_frames`
    (spec.md "Targets follow slot frames"), default requests included.

    `task_windows` and `horizon` (`add-lens-goals` design.md decisions 1, 3; default `None`/`1`,
    identity unchanged when both are at their defaults) replace `select_windows`: an ordered
    sequence of `GoalWindow`-like `(episode, start, offset)` objects -- the plans task set the
    runner resolves under a run's own `contract` (`runner/resolve.py`) -- read straight from
    `dataset`'s own stored columns, never an environment. `interventions`/`view`/`targets`/
    `context_order`/`selected_windows` are not supported together with `task_windows`; `sites`
    may still mix encode- and predict-stage names, and `Predicts` is always required (the
    rollout runs regardless of which sites are requested)."""
    output_schema(
        sites=sites,
        targets=targets,
        tokens=tokens,
        context_order=context_order,
        task_windows=task_windows,
        horizon=horizon,
    )  # validates shape eagerly

    if task_windows is not None:
        if selected_windows is not None:
            raise ValueError("activations cannot combine task_windows with selected_windows")
        if interventions:
            raise ValueError("activations task_windows does not support interventions")
        if view is not None:
            raise ValueError("activations task_windows does not support view")

        resolved_sites = _resolve_requested_sites(model, sites)
        missing = (ACTIVATIONS_REQUIRES | {"Predicts"}) - capabilities_of(model)
        if missing:
            raise TypeError(f"Model is missing required capability: {', '.join(sorted(missing))}")

        site_records = [
            {
                "name": name,
                "module": resolved_sites[name].module,
                "stage": resolved_sites[name].stage,
                "layout": resolved_sites[name].layout,
            }
            for name in sites
        ]
        inputs = {
            "model": model_identity,
            "dataset": dataset_identity_of(dataset, spec),
            "split": split,
            "sites": list(sites),
            "tokens": tokens,
            "site_records": site_records,
            "targets": list(targets),
            "execution": producer_execution_identity(
                model, device, storage_dtype=np.dtype(np.float16)
            ),
            "task_windows": [
                {
                    "episode": int(window.episode),
                    "start": int(window.start),
                    "offset": int(window.offset),
                }
                for window in task_windows
            ],
            "horizon": int(horizon),
        }
        artifact_hash = artifact_id("activations", _VERSION, inputs)

        def produce_task_window() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
            arrays, n_windows = compute_task_window_activations(
                model,
                dataset,
                task_windows,
                resolved_sites=resolved_sites,
                tokens=tokens,
                frameskip=int(spec.frameskip),
                horizon=int(horizon),
                device=device,
            )
            metadata: dict[str, Any] = {"inputs": inputs, "n_windows": n_windows}
            return arrays, metadata

        return store.get_or_produce(artifact_hash, produce_task_window)

    resolved_sites, inputs, selected, resolved, canonical = _resolve_activation_request(
        model,
        model_identity,
        dataset,
        spec,
        split=split,
        limit=limit,
        seed=seed,
        device=device,
        sites=sites,
        tokens=tokens,
        targets=targets,
        selected_windows=selected_windows,
        context_order=context_order,
        order_seed=order_seed,
        interventions=interventions,
        view=view,
        store=store,
    )
    _check_capabilities(model, resolved_sites)
    encode_modes: tuple[str, ...] = getattr(model, "encode_modes", ("per_frame",))
    metadata_view = (
        canonical if canonical is not None else {"transform": "raw", "mode": encode_modes[0]}
    )

    artifact_hash = artifact_id("activations", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        windows = (
            selected
            if selected is not None
            else select_windows(dataset, split, limit=limit, rng=np.random.default_rng(seed))
        )
        loader = window_loader(dataset, windows, batch_size=_BATCH_SIZE)
        arrays, window_episodes, window_indices, permutation, slot_frames = compute_activations(
            model,
            loader,
            resolved_sites=resolved_sites,
            tokens=tokens,
            device=device,
            context_order=context_order,
            order_seed=order_seed,
            resolved_interventions=resolved,
            view=view,
        )
        arrays["window_episodes"] = window_episodes
        arrays["window_indices"] = window_indices
        if permutation is not None:
            arrays["context_permutation"] = permutation

        metadata: dict[str, Any] = {
            "inputs": inputs,
            "view": metadata_view,
            "slot_frames": list(slot_frames),
        }
        if targets:
            target_stats = train_split_stats(dataset, targets)
            target_parts: dict[str, list[torch.Tensor]] = {key: [] for key in targets}
            for batch in window_loader(dataset, windows, batch_size=_BATCH_SIZE):
                for key in targets:
                    target_parts[key].append(batch[key].cpu())
            slot_list = list(slot_frames)
            for key, parts in target_parts.items():
                raw = torch.cat(parts, dim=0).to(torch.float32)[:, slot_list]
                mean, std = target_stats[key]
                arrays[f"targets_{key}"] = standardize(raw, mean, std).numpy()
            if target_stats:
                metadata["target_stats"] = target_stats_metadata(target_stats)
        return arrays, metadata

    return store.get_or_produce(artifact_hash, produce)


# == Benchmark activations (`add-benchmarks` design.md decision 4) ===============================


def benchmark_output_schema(*, sites: Sequence[str], tokens: str = "cls") -> OutputSchema:
    """Declare the exact arrays for one bound ``produce_benchmark_activations`` call:
    ``act.<site>`` per requested site, in request order, plus ``clip_index``, ``groups``,
    ``labels`` and ``frame_indices`` (design.md decision 4, "Arrays")."""
    if isinstance(sites, (str, bytes)) or not isinstance(sites, Sequence) or not sites:
        raise ValueError("benchmark activations sites must be a non-empty sequence of site names")
    for site in sites:
        if not isinstance(site, str) or not site.strip():
            raise ValueError("benchmark activations site names must be non-empty strings")
    if tokens not in _TOKEN_MODES:
        raise ValueError(f"activations tokens must be one of {_TOKEN_MODES}, got {tokens!r}")
    names = [f"act.{site}" for site in sites]
    names += ["clip_index", "groups", "labels", "frame_indices"]
    return OutputSchema.from_names(names)


def _sample_frame_indices(start: int, end: int, frames: int) -> list[int]:
    """``frames`` strictly increasing indices inside a clip's own readout window ``[start,
    end)`` (design.md decision 3: ``round(linspace(start, end - 1, frames))``). Raises when
    ``frames`` cannot fit inside the window, or -- defensively -- when the rounded draw is
    not strictly increasing or steps outside the window (spec.md failure modes: "frame indices
    fall outside the clip's own readout window, or repeat")."""
    if frames < 1:
        raise ValueError(f"frames must be at least 1, got {frames}")
    window_length = end - start
    if frames > window_length:
        raise ValueError(
            f"frames ({frames}) exceeds the clip's readout window length ({window_length}) "
            f"for window [{start}, {end})"
        )
    if frames == 1:
        indices = [end - 1]
    else:
        raw = np.linspace(start, end - 1, frames)
        indices = [int(value) for value in np.round(raw)]
    if indices != sorted(set(indices)):
        raise ValueError(
            f"sampled frame indices {indices} are not strictly increasing for window "
            f"[{start}, {end})"
        )
    if indices[0] < start or indices[-1] >= end:
        raise ValueError(f"sampled frame indices {indices} fall outside window [{start}, {end})")
    return indices


def _select_clip_ids(
    adapter: BenchmarkAdapter, split: str, *, limit: int | None, seed: int
) -> list[str]:
    """The split's clip ids in adapter order; under ``limit``, the first ``limit`` clips of a
    permutation seeded by ``seed``, sorted back to adapter order (design.md decision 4:
    "Clip selection") -- independent of how those clips are later grouped into forward-pass
    batches (spec.md failure mode "`limit` selection depending on batch order")."""
    clip_ids = adapter.clip_ids(split)
    if limit is None or len(clip_ids) <= int(limit):
        return clip_ids
    rng = np.random.default_rng(seed)
    permuted_positions = rng.permutation(len(clip_ids))
    chosen_positions = sorted(int(position) for position in permuted_positions[: int(limit)])
    return [clip_ids[position] for position in chosen_positions]


def compute_benchmark_activations(
    model: object,
    adapter: BenchmarkAdapter,
    clip_ids: Sequence[str],
    frame_indices: Sequence[Sequence[int]],
    *,
    resolved_sites: dict[str, Site],
    tokens: str,
    device: torch.device,
    batch_size: int = _BATCH_SIZE,
    resolved_interventions: Sequence[Any] = (),
    view: View | Mapping[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, tuple[int, ...]]:
    """The float16 ``act.<site>`` arrays for every (encode-stage) site in ``resolved_sites``,
    plus ``labels`` and ``groups``, over ``clip_ids`` at their own ``frame_indices`` -- one row
    per clip, in the given order (module docstring). Reads clips through ``adapter.load`` in
    batches of ``batch_size``, sharing ``_capture_encode_batch``/``_reshape_encode_site`` with
    ``compute_activations`` so both sources capture identically (design.md decision 4).
    ``resolved_interventions`` (`add-benchmarks` design decision 10, default empty) is applied
    around every ``encode`` call, exactly as ``compute_activations`` applies it. ``view``
    (`add-input-views` design decision 4, task 3.1) is applied through ``encode_view``; the
    fourth element returned is ``slot_frames`` -- the source frame (an index into each clip's
    own ``frame_indices`` row) each of the encode-stage output's own slots has seen. `None`
    (the default) reproduces the pre-`add-input-views` path bitwise (module docstring; task
    1.1)."""
    if len(clip_ids) != len(frame_indices):
        raise ValueError(
            f"clip_ids ({len(clip_ids)}) and frame_indices ({len(frame_indices)}) must have "
            "the same length"
        )
    if not clip_ids:
        raise ValueError("compute_benchmark_activations received no clips")

    encode_modes: tuple[str, ...] = getattr(model, "encode_modes", ("per_frame",))
    canonical = canonical_view(view, encode_modes)
    mode = canonical["mode"] if canonical is not None else encode_modes[0]

    encode_names = list(resolved_sites)
    raw_parts: dict[str, list[torch.Tensor]] = {name: [] for name in encode_names}
    labels_parts: list[np.ndarray] = []
    groups_parts: list[np.ndarray] = []

    n_clips = len(clip_ids)
    n_raw_frames = len(frame_indices[0])
    slot_frames: tuple[int, ...] = tuple(range(n_raw_frames))

    with torch.no_grad(), apply_interventions(model, resolved_interventions, mode):
        for start in range(0, n_clips, batch_size):
            batch_clip_ids = list(clip_ids[start : start + batch_size])
            batch_frame_indices = [list(row) for row in frame_indices[start : start + batch_size]]
            clip_batch = adapter.load(batch_clip_ids, batch_frame_indices)
            pixels = torch.from_numpy(clip_batch.pixels).to(device)
            _, raw, slot_frames = _capture_encode_batch(
                model, pixels, encode_names, view=view, mode=mode
            )
            for name in encode_names:
                raw_parts[name].append(raw[name])
            labels_parts.append(clip_batch.labels)
            groups_parts.append(clip_batch.groups)

    n_slots = len(slot_frames)
    arrays: dict[str, np.ndarray] = {}
    for name in encode_names:
        site = resolved_sites[name]
        raw = torch.cat(raw_parts[name], dim=0)
        reduced = _reshape_encode_site(
            raw, site, tokens=tokens, n_windows=n_clips, n_frames=n_slots, site_name=name
        )
        arrays[f"act.{name}"] = reduced.numpy().astype(np.float16)

    labels = np.concatenate(labels_parts, axis=0)
    groups = np.concatenate(groups_parts, axis=0)
    return arrays, labels, groups, slot_frames


def produce_benchmark_activations(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    adapter: BenchmarkAdapter,
    *,
    split: str,
    frames: int,
    limit: int | None,
    seed: int,
    device: torch.device,
    sites: Sequence[str],
    tokens: str = "cls",
    interventions: Sequence[Mapping[str, Any]] = (),
    view: View | Mapping[str, Any] | None = None,
) -> Artifact:
    """The benchmark activations artifact for ``adapter``/``split``, produced or reused
    through ``store``; a sibling of ``produce_activations`` over a ``BenchmarkAdapter``'s
    clips instead of dataset windows (module docstring, design.md decision 4). Refuses a
    model missing ``ACTIVATIONS_REQUIRES`` before touching it, and refuses a predict-stage
    site outright -- benchmark clips carry no actions, so only encode-stage sites are ever
    valid here (design.md decision 4: "Encode-stage sites only"). Each clip contributes
    ``frames`` frame indices sampled uniformly inside its own readout window
    (``_sample_frame_indices``). ``limit`` selects clips through a seeded permutation of the
    split's own clip-id order, sorted back to that order (``_select_clip_ids``). Identity
    covers the benchmark's name, version and content hash, the split, a hash of the selected
    clip ids, and ``frames``; ``limit`` and ``seed`` are excluded, since the clip-id hash
    already records the selection they produce -- two requests selecting the same clips share
    an id (design.md decision 4, updated). It never contributes to ``produce_activations``'s
    own inputs, so a dataset-window request's artifact id is unchanged.

    ``interventions`` (`add-benchmarks` design decision 10) is resolved once, with
    ``benchmark_adapter=adapter``/``benchmark_frames=frames`` so a ``mean`` source inside it
    reads this benchmark's train split, never a dataset -- even one a caller of
    ``resolve_interventions`` also names (spec.md "Mean source ignores the run's dataset").
    Every encode call is wrapped in ``apply_interventions``, and the resolved identities join
    ``inputs`` under ``"interventions"`` only when the list is non-empty, exactly as
    ``produce_activations`` does, so a request without interventions keeps its id.

    ``view`` (`add-input-views` design decisions 4, 6, 9, task 3.1) resolves the requested
    sites against the view's own mode, and, only when non-default, joins ``inputs``. Metadata
    always records the resolved view and ``slot_frames``; the stored ``frame_indices`` array
    is realigned to ``slot_frames`` (spec.md "Targets follow slot frames": "benchmark labels
    and frame indices" -- failure mode "benchmark `frame_indices` ... ignore `slot_frames`"),
    so a clip's stored frame indices are those of its own output slots, not its full raw
    sample.
    """
    benchmark_output_schema(sites=sites, tokens=tokens)  # validates shape eagerly

    encode_modes: tuple[str, ...] = getattr(model, "encode_modes", ("per_frame",))
    canonical = canonical_view(view, encode_modes)
    metadata_view = (
        canonical if canonical is not None else {"transform": "raw", "mode": encode_modes[0]}
    )
    sites_mode = canonical["mode"] if canonical is not None else None

    resolved_sites = _resolve_requested_sites(model, sites, sites_mode)
    predict_stage = [name for name, site in resolved_sites.items() if site.stage == "predict"]
    if predict_stage:
        raise ValueError(
            f"benchmark activations only accept encode-stage sites; benchmark clips carry no "
            f"actions, so predict-stage site(s) {predict_stage!r} are rejected"
        )
    _check_capabilities(model, resolved_sites)

    resolved = (
        resolve_interventions(
            interventions,
            model=model,
            store=store,
            model_identity=model_identity,
            device=device,
            benchmark_adapter=adapter,
            benchmark_frames=frames,
            mode=sites_mode,
        )
        if interventions
        else []
    )

    manifest = adapter.manifest()
    clip_ids = _select_clip_ids(adapter, split, limit=limit, seed=seed)
    frame_indices = [
        _sample_frame_indices(*adapter.readout_window(clip_id), frames) for clip_id in clip_ids
    ]

    site_records = [
        {
            "name": name,
            "module": resolved_sites[name].module,
            "stage": resolved_sites[name].stage,
            "layout": resolved_sites[name].layout,
        }
        for name in sites
    ]

    clip_ids_hash = hashlib.sha256(canonical_json_bytes(list(clip_ids))).hexdigest()

    inputs: dict[str, Any] = {
        "model": model_identity,
        "benchmark": {
            "name": manifest.name,
            "version": manifest.version,
            "content_hash": manifest.content_hash,
            "split": split,
        },
        "clip_ids_hash": clip_ids_hash,
        "frames": frames,
        "sites": list(sites),
        "tokens": tokens,
        "site_records": site_records,
        "execution": producer_execution_identity(model, device, storage_dtype=np.dtype(np.float16)),
    }
    if resolved:
        inputs["interventions"] = [r.identity for r in resolved]
    if canonical is not None:
        inputs["view"] = canonical

    artifact_hash = artifact_id(_BENCHMARK_PRODUCER, _BENCHMARK_VERSION, inputs)

    full_clip_ids = adapter.clip_ids(split)
    clip_position = {clip_id: position for position, clip_id in enumerate(full_clip_ids)}

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        arrays, labels, groups, slot_frames = compute_benchmark_activations(
            model,
            adapter,
            clip_ids,
            frame_indices,
            resolved_sites=resolved_sites,
            tokens=tokens,
            device=device,
            resolved_interventions=resolved,
            view=view,
        )
        arrays["clip_index"] = np.asarray(
            [clip_position[clip_id] for clip_id in clip_ids], dtype=np.int64
        )
        arrays["groups"] = groups
        arrays["labels"] = labels
        # Realigned to `slot_frames` (spec.md "Targets follow slot frames"; failure mode
        # "benchmark `frame_indices` ... ignore `slot_frames`"): each clip's stored frame
        # indices are those of its own output slots -- `raw_frame_indices[:, slot_frames]` --
        # not its full raw sample. Under the default view, `slot_frames` is every raw index,
        # so this is bitwise the previous array.
        raw_frame_indices = np.asarray(frame_indices, dtype=np.int64)
        arrays["frame_indices"] = raw_frame_indices[:, list(slot_frames)]

        present_groups = {int(code) for code in groups.tolist()}
        all_group_names = adapter.group_names()
        # Metadata keys must be JSON strings (`ArtifactStore`'s own metadata contract); the
        # map is restricted to the group codes actually present in this artifact's `groups`.
        group_names = {
            str(code): name for code, name in all_group_names.items() if code in present_groups
        }

        metadata: dict[str, Any] = {
            "inputs": inputs,
            "clip_ids": list(clip_ids),
            "group_names": group_names,
            "view": metadata_view,
            "slot_frames": list(slot_frames),
            "benchmark": {
                "name": manifest.name,
                "version": manifest.version,
                "content_hash": manifest.content_hash,
                "label": dict(manifest.label),
            },
        }
        return arrays, metadata

    return store.get_or_produce(artifact_hash, produce)
