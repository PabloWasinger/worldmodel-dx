"""Jacobian lens producer: the average Jacobian from named source sites to one target site,
plus their train means.

`produce_jacobian_lens` follows the `activations` producer contract (`core/artifacts/
activations.py`'s own module docstring): window selection through `select_windows`/
`window_loader`, capabilities checked eagerly (`_REQUIRES`, plus `Predicts` when a source or
the target is predict-stage), every requested site name resolved against `model.sites()`
before any forward pass, and an identity that covers the model, dataset, split, window
selection, the ordered sites and their resolved records, and execution.

`compute_jacobian_lens` batches windows the same way `compute_activations` does and, for each
batch, builds the one `call()` `core/model/sites.py::site_jacobians` differentiates through.
Both branches re-encode a *fresh* slice of the window's own pixels under grad -- never a slice
of an already-computed, no-grad `latents_all` the way `compute_activations` builds its own
predictor context -- because `site_jacobians` needs the encode (and, for a predict-stage
target, the predict) call itself to run under its own hooks so a source's delta reaches the
target's autograd graph:

- When the target is encode-stage, `call()` is `model.encode(pixels[:, -1:])`, the window's own
  *single last frame* -- `sites.py::_reduce_layout` treats a `frame`/`sequence_flat` capture as
  already one row per window (design.md decision 2: "`sequence_flat` target as-is"), so
  encoding more than one frame there would leave `site_jacobians` folding the wrong axis. This
  fixture's (and every `per_frame` encoder's) own frame-wise independence makes this bitwise
  equal to encoding the full window and keeping its own last frame -- the same position
  `activations` (`tokens: cls`) stores at `act.<site>[:, -1]` (design.md decision 2, "Train
  means beside the Jacobians": "the same positions the Jacobian uses"). This equivalence holds
  only when encoding is frame-independent: a model whose native mode is not `per_frame` (`add-
  input-views` design.md decision 3's `clip`, the only other mode any adapter declares) mixes
  frames causally, so encoding a slice would not equal encoding the full window and keeping the
  same slice. `_check_per_frame_encode` refuses such a model before any forward pass (design.md
  "Non-Goals": "lenses for `clip` encode mode").
- When the target is predict-stage, `call()` re-encodes only the `history` context frames
  immediately before the window's own last frame -- the same `start`/`stop` slice
  `compute_activations` cuts from an already-computed `latents_all` -- and then predicts from
  that fresh, grad-carrying encode. A source's own last position then falls on the *last
  context frame*, not the window's raw last frame (design.md decision 2: "the source is the
  CLS of the last context frame").

Per-window Jacobians and source/target values (`SiteJacobians`) are accumulated across
batches and divided by the total window count once, giving the mean over every selected
window (spec.md "Closed-form Jacobians on the linear fixture": "averaged over the selected
windows"). Connectivity is a property of the model's own graph, not of a particular batch's
data, so every batch agrees: a source is disconnected for the whole artifact only when
`site_jacobians` reports it disconnected in *every* batch (`disconnected_all`'s intersection,
never a union) -- a source `site_jacobians` finds connected in even one batch is connected for
the artifact, matching `SiteJacobians.disconnected`'s own per-batch semantics instead of
letting one batch's report override another's.

Arrays are stored float32, never float16 like `activations`' own `act.<site>` (design.md
decision 3: "the lens is a matrix product over hundreds of dims").
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from worldmodel_dx.core.artifacts.activations import build_task_window_batch
from worldmodel_dx.core.artifacts.identity import (
    artifact_id,
    dataset_identity_of,
    producer_execution_identity,
)
from worldmodel_dx.core.artifacts.output_schema import OutputSchema
from worldmodel_dx.core.artifacts.plans.cost import rollout_latents as _plans_rollout_latents
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.artifacts.windows import (
    select_windows,
    validate_selected_windows,
    window_loader,
)
from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
from worldmodel_dx.core.model.protocol import Site, capabilities_of, model_device
from worldmodel_dx.core.model.sites import site_jacobians

#: The capabilities `produce_jacobian_lens` always requires of a model before touching it
#: (module docstring; `activations.py::ACTIVATIONS_REQUIRES`'s own sibling). `Predicts` joins
#: this set conditionally, only when a source or the target is predict-stage
#: (`_check_capabilities`).
_REQUIRES: frozenset[str] = frozenset({"Encodes", "Hookable"})

#: `artifact_id`'s producer version for `produce_jacobian_lens`.
_VERSION = 1

#: Windows per forward pass (`activations.py::_BATCH_SIZE`'s own sibling; not part of the
#: artifact's identity or public contract).
_BATCH_SIZE = 64


def output_schema(*, sources: Sequence[str], target: str) -> OutputSchema:
    """Declare the exact arrays for one bound ``produce_jacobian_lens`` call: ``jacobian.
    <source>`` and ``source_mean.<source>`` per requested source, in request order, plus
    ``target_mean`` and ``window_episodes`` (design.md decision 3, "Arrays")."""
    if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence) or not sources:
        raise ValueError("jacobian_lens sources must be a non-empty sequence of site names")
    for source in sources:
        if not isinstance(source, str) or not source.strip():
            raise ValueError("jacobian_lens source names must be non-empty strings")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("jacobian_lens target must be a non-empty site name")
    names = [f"jacobian.{source}" for source in sources]
    names += [f"source_mean.{source}" for source in sources]
    names += ["target_mean", "window_episodes"]
    return OutputSchema.from_names(names)


def _resolve_lens_sites(model: object, sources: Sequence[str], target: str) -> dict[str, Site]:
    """``{name: Site}`` for every source and the target, in ``[*sources, target]`` order --
    validated against ``model.sites()`` before any forward pass (`activations.py::
    _resolve_requested_sites`'s own sibling): an unknown name raises ``ValueError`` naming it
    and listing every site the model declares."""
    names = [*sources, target]
    site_map = model.sites()  # type: ignore[attr-defined]
    unknown = [name for name in names if name not in site_map]
    if unknown:
        raise ValueError(
            f"model does not declare site(s) {unknown!r}; declared sites: {sorted(site_map)}"
        )
    return {name: site_map[name] for name in names}


def _check_capabilities(model: object, resolved_sites: dict[str, Site]) -> None:
    """Refuse ``model`` before it is touched: ``_REQUIRES`` always, plus ``Predicts`` when a
    source or the target is predict-stage (module docstring; `activations.py::
    _check_capabilities`'s own sibling)."""
    missing = _REQUIRES - capabilities_of(model)
    if missing:
        raise TypeError(f"Model is missing required capability: {', '.join(sorted(missing))}")
    if any(site.stage == "predict" for site in resolved_sites.values()):
        if "Predicts" not in capabilities_of(model):
            raise TypeError("Model is missing required capability: Predicts")


def _check_per_frame_encode(model: object) -> None:
    """Refuse a model whose native encode mode is not ``per_frame``, before any forward pass
    (module docstring: both the encode-stage shortcut ``model.encode(pixels[:, -1:])`` and the
    predict-stage context slice re-encode less than the full window, which equals encoding the
    full window only when encoding is frame-independent). ``core/model/views.py`` resolves a
    run's own requested mode against ``ModelDeclaration.encode_modes``, native mode first
    (``encode_modes[0]``); this producer never threads a ``mode`` through at all, so it always
    runs under the model's native mode -- refusing here is exactly refusing a model whose
    *native* mode is not ``per_frame`` (design.md "Non-Goals": "lenses for `clip` encode
    mode"), naming the model's own declared ``encode_modes``."""
    encode_modes: tuple[str, ...] = getattr(model, "encode_modes", ("per_frame",))
    native = encode_modes[0] if encode_modes else None
    if native != "per_frame":
        raise ValueError(
            "jacobian_lens only supports a model whose native encode mode is 'per_frame' "
            f"(the encode-stage and predict-stage shortcuts both assume frame-independent "
            f"encoding); got encode_modes={encode_modes!r}"
        )


def compute_jacobian_lens(
    model: object,
    loader: Any,
    *,
    resolved_sites: dict[str, Site],
    sources: Sequence[str],
    target: str,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], np.ndarray, int, frozenset[str]]:
    """The float32 ``jacobian.<source>``/``source_mean.<source>``/``target_mean`` arrays, plus
    ``window_episodes`` and the disconnected source names, over every batch ``loader`` yields
    (module docstring). ``call()`` is built per batch from the target's own stage, mirroring
    ``activations.py::compute_activations``'s own context/action slicing for a predict-stage
    site (module docstring)."""
    target_site = resolved_sites[target]
    predict_target = target_site.stage == "predict"

    jac_sum: dict[str, torch.Tensor] = {}
    source_sum: dict[str, torch.Tensor] = {}
    target_sum: torch.Tensor | None = None
    episodes_parts: list[torch.Tensor] = []
    disconnected_all: set[str] | None = None
    n_windows = 0

    for batch in loader:
        pixels = batch["pixels"].to(device)
        actions = batch["action"].to(device)
        episodes_parts.append(batch["window_episode"])
        n_windows += pixels.shape[0]

        if predict_target:
            history = int(model.history)  # type: ignore[attr-defined]
            n_frames = pixels.shape[1]
            if n_frames < history + 1:
                raise ValueError(
                    f"window has {n_frames} frame(s); need at least history + 1 = "
                    f"{history + 1} to build a predictor context"
                )
            start = n_frames - 1 - history
            stop = n_frames - 1
            context_pixels = pixels[:, start:stop]
            context_actions = actions[:, start:stop]

            def call(
                context_pixels: torch.Tensor = context_pixels,
                context_actions: torch.Tensor = context_actions,
            ) -> None:
                latents = model.encode(context_pixels)  # type: ignore[attr-defined]
                model.predict(latents, context_actions)  # type: ignore[attr-defined]
        else:
            last_frame_pixels = pixels[:, -1:]

            def call(last_frame_pixels: torch.Tensor = last_frame_pixels) -> None:
                model.encode(last_frame_pixels)  # type: ignore[attr-defined]

        result = site_jacobians(model, list(sources), target, call)

        for name in sources:
            jac = result.jacobian[name].sum(dim=0).detach().cpu()
            jac_sum[name] = jac if name not in jac_sum else jac_sum[name] + jac
            src = result.source_value[name].sum(dim=0).detach().cpu()
            source_sum[name] = src if name not in source_sum else source_sum[name] + src
        batch_target_sum = result.target_value.sum(dim=0).detach().cpu()
        target_sum = batch_target_sum if target_sum is None else target_sum + batch_target_sum
        batch_disconnected = set(result.disconnected)
        disconnected_all = (
            batch_disconnected
            if disconnected_all is None
            else disconnected_all & batch_disconnected
        )

    if n_windows == 0:
        raise ValueError("compute_jacobian_lens received an empty loader")

    arrays: dict[str, np.ndarray] = {}
    for name in sources:
        arrays[f"jacobian.{name}"] = (jac_sum[name] / n_windows).numpy().astype(np.float32)
        arrays[f"source_mean.{name}"] = (source_sum[name] / n_windows).numpy().astype(np.float32)
    assert target_sum is not None
    arrays["target_mean"] = (target_sum / n_windows).numpy().astype(np.float32)

    window_episodes = torch.cat(episodes_parts, dim=0).numpy()
    return arrays, window_episodes, n_windows, frozenset(disconnected_all or set())


def compute_task_window_jacobian_lens(
    model: object,
    dataset: CombinedDataset,
    task_windows: Sequence[Any],
    *,
    resolved_sites: dict[str, Site],
    sources: Sequence[str],
    target: str,
    frameskip: int,
    horizon: int,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], np.ndarray, int, frozenset[str]]:
    """The horizon-rollout analogue of `compute_jacobian_lens` (`add-lens-goals` design.md
    decision 3): `call()` encodes `task_windows`' own start context and rolls `horizon` model
    steps forward with their demonstrated actions -- `activations.py::build_task_window_batch`,
    the same reader `compute_task_window_activations` uses, never an environment (module
    docstring) -- and `site_jacobians` runs with `firings="sum"`, since a predict-stage source
    fires once per rollout step (design.md decision 3: "this equals the effect of an `add`
    intervention, which applies at every call"). Per-window Jacobians and source/target values
    are averaged over `task_windows`, the same reduction `compute_jacobian_lens` gives its own
    window-loader batches. No batching: task-window populations are bounded by a run's own
    budget, and the model is frame-independent, so one batch changes nothing numerically.

    ``device`` is unused for tensor placement here, the same review fix
    `activations.py::compute_task_window_activations` documents (`add-lens-goals`, 2026-09-27):
    the start context and demonstrated actions land on ``model``'s own device
    (`core/model/protocol.py::model_device`) instead, since a `synthetic:`/`random:`/
    `backbone:` reference is never moved onto the run's own selected device the way a
    `run:<id>` model is (`resolve.py::resolve_model`)."""
    history = int(getattr(model, "history", 1))
    target_device = model_device(model)
    batch = build_task_window_batch(
        dataset, task_windows, history=history, frameskip=frameskip, horizon=horizon
    )
    context_pixels = batch["context_pixels"].to(target_device)
    action_history = batch["action_history"].to(target_device)
    demonstrated_actions = batch["demonstrated_actions"].to(target_device)
    n_windows = context_pixels.shape[0]

    def call(
        context_pixels: torch.Tensor = context_pixels,
        action_history: torch.Tensor = action_history,
        demonstrated_actions: torch.Tensor = demonstrated_actions,
    ) -> None:
        latents = model.encode(context_pixels)  # type: ignore[attr-defined]
        _plans_rollout_latents(
            model, latents, demonstrated_actions, history=history, action_history=action_history
        )

    result = site_jacobians(model, list(sources), target, call, firings="sum")

    arrays: dict[str, np.ndarray] = {}
    for name in sources:
        jac = result.jacobian[name].sum(dim=0).div(n_windows).detach().cpu()
        arrays[f"jacobian.{name}"] = jac.numpy().astype(np.float32)
        src = result.source_value[name].sum(dim=0).div(n_windows).detach().cpu()
        arrays[f"source_mean.{name}"] = src.numpy().astype(np.float32)
    target_mean = result.target_value.sum(dim=0).div(n_windows).detach().cpu()
    arrays["target_mean"] = target_mean.numpy().astype(np.float32)
    window_episodes = np.asarray(batch["task_episodes"])
    return arrays, window_episodes, n_windows, result.disconnected


def produce_jacobian_lens(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    split: str = "train",
    limit: int | None,
    seed: int,
    device: torch.device,
    sources: Sequence[str],
    target: str,
    selected_windows: Sequence[int] | None = None,
    task_windows: Sequence[Any] | None = None,
    horizon: int = 1,
) -> Artifact:
    """The jacobian lens artifact for ``dataset``/``spec``/``split``, produced or reused
    through ``store``; refuses a model missing ``_REQUIRES`` (plus ``Predicts`` when a source
    or the target is predict-stage), a model whose native encode mode is not ``per_frame``
    (``_check_per_frame_encode``), before touching it, and refuses an undeclared site name
    before any forward pass (module docstring; design.md decision 3).

    Identity covers the model, dataset, split, window selection (``{limit, seed}`` or
    ``selected_windows``), the ordered ``sources``, ``target``, the resolved site records and
    execution (float32 storage) -- a repeated request returns the cached artifact, and a
    different ``target`` changes the id (spec.md "Lens identity").

    ``task_windows`` and ``horizon`` (`add-lens-goals` design.md decisions 1, 3; default
    ``None``/``1``, identity unchanged when both are at their defaults) replace ``select_windows``:
    the Jacobian of the latent predicted after ``horizon`` model steps with respect to each
    source, over an `H`-step rollout built from `task_windows`' own stored start context and
    demonstrated actions (never an environment) -- a source that fires at every rollout step is
    summed over firings (`site_jacobians(..., firings="sum")`). Mutually exclusive with
    ``selected_windows``."""
    output_schema(sources=sources, target=target)  # validates shape eagerly

    resolved_sites = _resolve_lens_sites(model, sources, target)
    _check_capabilities(model, resolved_sites)
    _check_per_frame_encode(model)

    site_records = [
        {
            "name": name,
            "module": resolved_sites[name].module,
            "stage": resolved_sites[name].stage,
            "layout": resolved_sites[name].layout,
        }
        for name in [*sources, target]
    ]

    inputs: dict[str, Any] = {
        "model": model_identity,
        "dataset": dataset_identity_of(dataset, spec),
        "split": split,
        "sources": list(sources),
        "target": target,
        "site_records": site_records,
        "execution": producer_execution_identity(model, device, storage_dtype=np.dtype(np.float32)),
    }

    if task_windows is not None:
        if selected_windows is not None:
            raise ValueError("jacobian_lens cannot combine task_windows with selected_windows")
        inputs["task_windows"] = [
            {
                "episode": int(window.episode),
                "start": int(window.start),
                "offset": int(window.offset),
            }
            for window in task_windows
        ]
        inputs["horizon"] = int(horizon)
        artifact_hash = artifact_id("jacobian_lens", _VERSION, inputs)

        def produce_task_window() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
            arrays, window_episodes, n_windows, disconnected = compute_task_window_jacobian_lens(
                model,
                dataset,
                task_windows,
                resolved_sites=resolved_sites,
                sources=sources,
                target=target,
                frameskip=int(spec.frameskip),
                horizon=int(horizon),
                device=device,
            )
            arrays["window_episodes"] = window_episodes
            metadata: dict[str, Any] = {
                "inputs": inputs,
                "n_windows": n_windows,
                "disconnected": sorted(disconnected),
            }
            return arrays, metadata

        return store.get_or_produce(artifact_hash, produce_task_window)

    selected: list[int] | None = None
    if selected_windows is not None:
        selected = validate_selected_windows(dataset, split, selected_windows)
        if limit is not None and len(selected) > limit:
            raise ValueError("selected_windows cannot exceed the declared limit")
        inputs["selected_windows"] = selected
    else:
        inputs.update({"limit": limit, "seed": seed})

    artifact_hash = artifact_id("jacobian_lens", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        windows = (
            selected
            if selected is not None
            else select_windows(dataset, split, limit=limit, rng=np.random.default_rng(seed))
        )
        loader = window_loader(dataset, windows, batch_size=_BATCH_SIZE)
        arrays, window_episodes, n_windows, disconnected = compute_jacobian_lens(
            model,
            loader,
            resolved_sites=resolved_sites,
            sources=sources,
            target=target,
            device=device,
        )
        arrays["window_episodes"] = window_episodes
        metadata: dict[str, Any] = {
            "inputs": inputs,
            "n_windows": n_windows,
            "disconnected": sorted(disconnected),
        }
        return arrays, metadata

    return store.get_or_produce(artifact_hash, produce)
