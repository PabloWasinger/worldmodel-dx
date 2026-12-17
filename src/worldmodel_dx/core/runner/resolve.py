"""Reference resolution: model, dataset and artifacts loaded from a resolved YAML's
references, producers discovered by name, requirements checked (design "Contracts":
resolve.py; decisions 1-3, 5-9).

`resolve_model` and `resolve_data` turn a `ModelRef`/`DataRef` into a loaded model or
dataset through `core.model`, `core.env` and `core.data` only -- this module never touches
`stable_worldmodel` or a checkpoint directly. `producer_for(name)`
finds `produce_<name>` in `worldmodel_dx.core.artifacts.<name>` (decision 1): no registry
dict, a new producer is just a new file under `core/artifacts/`. `resolve_artifacts`
produces or reuses, through the store, every artifact an instrument's `requires.yaml`
names, keyed by the entry's alias (decision 2: `artifact:` names the producer when it
differs from the alias); each producer receives the common arguments its own signature
accepts -- `store, model, model_identity, dataset, spec, split, limit, seed, device, env`
(`env` added by `port-planning-instruments` task 4.2: the run's own `env_id` reference,
sourced from `run.py`'s own `spec.env`) -- plus the entry's own parameters, matched by
`inspect.signature` (decision 3); a required parameter neither source can supply raises
naming it. A `plans`-producer alias whose entry names a `contract` is bridged first
(`_build_plans_kwargs`): `env` and the entry's `contract`/`stride` become the
`adapter`/`windows`/`planner`/`cost`/`oracle`/`solver` objects `produce_plans` itself
declares by name, never plain by-name common arguments (`port-planning-instruments` design
decision 8). `labels_available(dataset)` is true when every source's `get_col_data("state")`
succeeds (decision 8). `check_requirements` returns the skip reason -- a simulator required
in `mode: logs`, a missing model capability, absent labels -- or `None` when the instrument
can run (decision 5).

`resolve_model("synthetic:<preset>", ...)` builds a `SyntheticModelAdapter` from
`SyntheticModel.from_preset` over a one-frame `SyntheticConfig` (`_SYNTHETIC_MODEL_HISTORY`'s
own docstring: exact, not merely convenient, for this model family -- `predict` reads only
the last frame regardless of window size), with an identity `action_scaler` (decision 9).
`resolve_model("run:<id>", ...)` builds a `LewmModel` through
`load_lewm_run`, with `action_scaler` from `action_stats` of the selected source run's
training composition (read from its resolved `config.yaml`, tiled by `frameskip` to the
model's blocked window action width) when `input_norm: true`; `input_norm: false` is an
explicit identity scaler. Missing required normalization inputs fail closed.
`resolve_model("random:<seed>@run:<id>", ...)` (change
`port-probing-instruments`, task 1.3; design decision 4) is the random-encoder baseline: it
resolves `run:<id>` to a run directory the same way `"run:<id>"` does, then builds the same
`LewmModel` graph from that run's own `config.yaml` (`_build_weightless_lewm`: the vendored
`remap_targets` plus `hydra.utils.instantiate`, the graph `load_lewm_run` would load
checkpoint weights into) but under `torch.manual_seed(seed)` and with no checkpoint loaded
at all -- an untrained encoder with the run's own architecture. Its identity includes the
effective graph, normalization and explicit initialization seed; a `ref` naming anything other than
`run:<id>` after the seed (the fixture's own `synthetic:<preset>` included) is refused,
naming `"run:"`, rather than silently resolving a different model. `resolve_data("synthetic",
...)` builds the one dataset a `DataRef` of `"synthetic"` names: `SyntheticConfig()`'s
default world, collected deterministically into a single `SyntheticSource` (the pattern
`tests/core/test_producers.py` already uses); any other ref is loaded as a `kind: collected`
composition through `core.data.composition.load_composition`.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import huggingface_hub
import hydra.utils
import numpy as np
import torch
import yaml
from gymnasium.spaces import Box
from omegaconf import OmegaConf
from stable_worldmodel.policy import PlanConfig

from worldmodel_dx.core.artifacts.activations import (
    benchmark_output_schema,
    produce_benchmark_activations,
)
from worldmodel_dx.core.artifacts.identity import (
    EFFECTIVE_MODEL_IDENTITY_VERSION,
    bytes_identity,
    canonical_json_bytes,
    content_snapshot,
    tensor_identity,
)
from worldmodel_dx.core.artifacts.output_schema import OutputSchema
from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.plans.cost import LatentMSECost, SimulatorCost
from worldmodel_dx.core.artifacts.plans.goals import GoalSelectionResult, select_goal_windows
from worldmodel_dx.core.artifacts.plans.policy import Planner
from worldmodel_dx.core.artifacts.plans.solver import BoundedCEMSolver
from worldmodel_dx.core.artifacts.plans.worlds import WorldSpec, build_adapter
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    default_keys_to_load,
    load_composition,
    parse_selection,
)
from worldmodel_dx.core.data.windows import action_stats
from worldmodel_dx.core.env.adapters import ADAPTERS
from worldmodel_dx.core.model.adapters.synthetic import (
    LayeredSyntheticModelAdapter,
    LinearSyntheticModelAdapter,
    SyntheticModelAdapter,
)
from worldmodel_dx.core.model.backbones import (
    BackboneAdapter,
    available_recipes,
    load_recipe,
    static_backbone_modes,
)
from worldmodel_dx.core.model.backbones.adapter import ROOT as _BACKBONE_ROOT
from worldmodel_dx.core.model.backbones.recipe import BackboneRecipe
from worldmodel_dx.core.model.families.lewm.adapter import LewmModel
from worldmodel_dx.core.model.families.lewm.loading import (
    fetch_hf_lewm_files,
    load_lewm_hf_files,
    load_lewm_run,
    parse_hf_model_ref,
    remap_targets,
    resolve_checkpoint,
)
from worldmodel_dx.core.model.protocol import capabilities_of
from worldmodel_dx.core.runner.schema import Budget, Mode
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.core.runs.spec import CONFIG_FILENAME
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import collect
from worldmodel_dx.synthetic.layered import LayeredSyntheticModel
from worldmodel_dx.synthetic.linear import LinearSyntheticModel
from worldmodel_dx.synthetic.model import SyntheticModel

#: `resolve_data("synthetic", ...)`'s own fixed dataset (design decision 9's DataRef
#: analogue): `SyntheticConfig()`'s default world, 64 episodes of the "mixed" policy, seed 0
#: -- the same numbers `tests/conftest.py::synthetic_dataset` collects, reproduced here
#: (rather than imported from a test file) so production code depends on nothing under
#: `tests/`.
_SYNTHETIC_DATASET_N_EPISODES = 64
_SYNTHETIC_DATASET_SEED = 0
_SYNTHETIC_DATASET_POLICY = "mixed"
_SYNTHETIC_SOURCE_NAME = "synthetic"

#: `resolve_model("synthetic:<preset>", ...)`'s fixed model seed (design decision 9).
_SYNTHETIC_MODEL_SEED = 0

#: `resolve_model("synthetic:<preset>", ...)`'s model context size (`port-planning-
#: instruments` task 4.2): `synthetic/model.py::SyntheticModel.predict`'s own docstring --
#: "Only the last frame and the last action are read (the world's dynamics is Markovian in
#: state)" -- holds for every predictor branch (`copy`, `drift`, `exact`) this fixture ships,
#: so a one-frame window is exact, not merely convenient, for this model family regardless of
#: preset; `tests/core/plans/test_producer.py`'s own `_MODEL_CONFIG = SyntheticConfig(history=1)`
#: already establishes this as the fixture's own convention for `plans`/MPC work ("design
#: 'Risks': the origin's own history_len: 1"). This is what lets a `mode: fixed_pool` cell run
#: against a `"synthetic:<preset>"` model: `execution.py::run_fixed_pool` renders exactly one
#: context frame and refuses a `solver.model.history` other than 1 (its own round-2 finding:
#: "not silently under-fed a shorter context than it was configured for") -- narrowed to the
#: synthetic path only, never the `run:<id>` LEWM path just below, whose own trained context
#: size is real and must not be silently truncated.
_SYNTHETIC_MODEL_HISTORY = 1

#: `resolve_model("synthetic:layered", ...)`'s fixed history (`add-model-sites` design.md
#: decision 5: "wraps a SyntheticModel built like the mixed preset ... and history 3") --
#: unlike every other `synthetic:<preset>` model, the layered fixture's own `predict` reads a
#: real multi-frame context (`predictor.blocks.0.resid_post`'s own `(B, C, D)` layout), so it
#: keeps the fixture's own default history rather than the single-frame override above.
_LAYERED_SYNTHETIC_MODEL_HISTORY = 3

#: `resolve_model("synthetic:linear", ...)`'s fixed history (`add-jacobian-lens` design.md
#: decision 7): `predictor.blocks.0.resid_post`'s own causal mix reads a real multi-frame
#: context the same way the layered fixture's own predictor does, so it shares the same
#: history rather than `_SYNTHETIC_MODEL_HISTORY`'s single-frame override.
_LINEAR_SYNTHETIC_MODEL_HISTORY = 3

#: `_build_plans_kwargs`'s fixed render resolution (`port-planning-instruments` task 4.2,
#: design decision 8): every plans-bridge run renders through `EnvAdapter.render_from_state`
#: at this size, the repository's own established fixture convention (`RENDER_SIZE = 64`
#: throughout `tests/core/plans/test_worlds.py`; `_IMAGE_SIZE` in
#: `tests/core/test_plans_reference.py`) -- the runner has no other source for the pixel
#: resolution a checkpoint trained at (design.md carries no such field), so this is a
#: documented, fixed default rather than a silent guess.
_PLANS_RENDER_SIZE = 64

#: The normalized `[-bound, bound]` raw action box every plans-bridge solver plans in, per
#: dimension (task 4.2): `tests/core/test_plans_reference.py`'s own PushT smoke contract uses
#: exactly this box with `action_scaler=None` (`swm/PushT-v1`'s own action space is already
#: normalized to `[-1, 1]`). The synthetic fixture's own raw bound is narrower
#: (`SyntheticConfig.max_speed`), but `dynamics.step_state` clips every commanded velocity to
#: it regardless of what a wider CEM search box proposes (`synthetic/dynamics.py`'s own
#: docstring: "clipped to config.max_speed before it moves the agent"), so this one generic
#: bound is safe for both registered worlds without an adapter-specific escape hatch.
_PLANS_ACTION_BOUND = 1.0


def _parse_evaluation_contract(payload: dict[str, Any]) -> EvaluationContract:
    """`EvaluationContract` from the JSON-safe nested mapping an instrument run's own
    `contract` entry parameter carries -- the inverse of `EvaluationContract.to_dict()`
    (`plans/contracts.py`), validated immediately: a malformed contract refuses here, not
    three effects later inside `produce_plans`."""
    planner = PlannerContract(**payload["planner"])
    task = TaskContract(**payload["task"])
    contract = EvaluationContract(
        protocol=payload["protocol"],
        mode=payload["mode"],
        selector=payload["selector"],
        seed=payload["seed"],
        planner=planner,
        task=task,
    )
    contract.validate()
    return contract


def _plans_action_box(action_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """`(action_low, action_high)`, `_PLANS_ACTION_BOUND` wide, `action_dim` long (module
    constants' own docstring)."""
    action_low = np.full(action_dim, -_PLANS_ACTION_BOUND, dtype=np.float32)
    action_high = np.full(action_dim, _PLANS_ACTION_BOUND, dtype=np.float32)
    return action_low, action_high


def _select_task_windows(
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    contract: EvaluationContract,
    stride: int,
    split: str,
) -> tuple[Any, GoalSelectionResult]:
    """The plans goal-window builder, factored out of `_build_plans_kwargs` (`add-lens-goals`
    design.md decision 1: "the runner calls the same builder `plans` uses"), so a lens alias
    reading the planner's own cost (`lens.readout: planning_cost`) selects windows with the
    exact same builder and seed `plans` uses -- never a second implementation, and identical
    windows whenever `contract`/`stride`/`split` agree (spec.md "Same episodes as planning").
    Returns `(adapter, windows)`: `_build_plans_kwargs` still needs the adapter for its own
    `action_low`/`action_high`/`oracle`; `_build_lens_task_window_kwargs` only needs the
    windows."""
    if len(dataset.sources) != 1:
        raise ValueError(
            "resolving task windows needs a single-source dataset to screen goal windows "
            f"from, got {len(dataset.sources)} sources"
        )
    manifest = dataset.sources[0].manifest

    world_spec = WorldSpec.from_manifest(manifest)
    adapter = build_adapter(world_spec, render_size=_PLANS_RENDER_SIZE, frameskip=spec.frameskip)
    # `EnvAdapter.set_state` (`episodes.py::replay_to_start`, called with no prior `reset()`)
    # is gymnasium's own contract for every adapter this bridge builds (`_build_plans_kwargs`'s
    # own comment, kept there): one reset here, before `select_goal_windows` (which only reads
    # `adapter.success` over stored state vectors, never the live env) touches the adapter, is
    # enough.
    adapter.reset(seed=contract.seed)
    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split=split,
        stride=stride,
        rng=np.random.default_rng(contract.seed),
    )
    return adapter, windows[: contract.task.episodes]


def _build_transformed_pairs_adapter(
    env: str | None, *, dataset: CombinedDataset, spec: CompositionSpec
) -> Any:
    """The env adapter whose `Symmetric.transform_obs` the `transformed_pairs` producer
    rotates frames with (`add-equivariance-encoder` design decision 2): built from the world
    every composition source's manifest records (`worlds.py::WorldSpec.from_manifest`), at the
    dataset's own frame size. The run's `env`, when it names a registered adapter, must agree
    with the manifests."""
    manifests = [source.manifest for source in dataset.sources]
    env_ids = {manifest.env_id for manifest in manifests}
    if len(env_ids) != 1:
        raise ValueError(
            f"transformed_pairs needs every composition source to share one env_id, got "
            f"{sorted(str(env_id) for env_id in env_ids)}"
        )
    world_spec = WorldSpec.from_manifest(manifests[0])
    if env in ADAPTERS and env != world_spec.env_id:
        raise ValueError(
            f"transformed_pairs: run env {env!r} disagrees with the dataset's recorded env_id "
            f"{world_spec.env_id!r}"
        )
    render_size = int(dataset[0]["pixels"].shape[-1])
    return build_adapter(world_spec, render_size=render_size, frameskip=spec.frameskip)


def _build_plans_kwargs(
    env: str | None,
    entry_params: dict[str, Any],
    *,
    dataset: CombinedDataset,
    spec: CompositionSpec,
    model: Any,
    split: str,
    budget: Budget,
) -> dict[str, Any]:
    """The `adapter`/`windows`/`contract`/`planner`/`cost`/`oracle`/`solver`/`action_low`/
    `action_high` keyword arguments `produce_plans` already accepts (`port-planning-
    instruments` design.md decision 8: "produce_plans(..., env, mode, selector, ...) builds
    the world through worlds.py from that reference and the entry's parameters";
    `tests/instruments/planning/test_runner_integration.py`'s own module docstring, judgment
    call 2: "resolve_artifacts ... is the one place that turns env and that dict into the
    objects produce_plans already accepts"), built from `env` (the run's own `env_id`
    reference) and `entry_params`'s own `contract` (a nested mapping shaped like
    `EvaluationContract.to_dict()`) and `stride` (the goal-window screening stride,
    `plans/goals.py::select_goal_windows`, defaulting to 1 -- every candidate start).

    A static `mode` the alias's own `requires.yaml` entry names (e.g. `certified_success`'s
    `artifacts: {plans: {mode: closed_loop}}`) is checked against the dynamic contract's own
    `mode` and discarded: an instrument that only ever reads `episodes.*`/`adaptive.*`/
    `fixed_pool.*` under one mode refuses a run that names another, rather than silently
    producing (and reporting on) the wrong array group.

    `mode == "control"` needs only `adapter`/`windows`/`contract`/`action_low`/`action_high`
    (`producer.py::_produce_control`); `"closed_loop"` and `"fixed_pool"` also need the
    deployed cost (`cost.py::LatentMSECost`, `history` read off `model.history` when the model
    declares one) and the oracle (`cost.py::SimulatorCost`) -- `"closed_loop"` wraps them in a
    receding-horizon `Planner`, `"fixed_pool"` in a bare `solver.py::BoundedCEMSolver`
    configured with `n_steps=1` (`execution.py::run_fixed_pool`'s own contract: "one sampling
    pass, no CEM refinement"). Every action scaler here is `None` (this repository's own
    `(mean, std)` convention, `cost.py`'s module docstring): the deployed model's own action
    scaler is not threaded through `resolve_artifacts` yet, so a `run:<id>` model trained on
    normalized actions is not correctly supported by this bridge today -- `resolve_model`'s
    own synthetic path already returns the equivalent `"identity"` scaler, so this is exact
    (not merely harmless) for every model `tests/instruments/planning/
    test_runner_integration.py` exercises.
    """
    from worldmodel_dx.core.runner.preflight import validate_plans_declaration

    declaration = validate_plans_declaration(
        env=env,
        entry_params={key: value for key, value in entry_params.items() if key != "selector"},
        static_mode=entry_params.get("mode"),
        budget=budget,
    )
    effective_contract = declaration.contract
    contract = effective_contract

    stride = declaration.stride
    adapter, windows = _select_task_windows(
        dataset, spec, contract=effective_contract, stride=stride, split=split
    )
    # `EnvAdapter.set_state` (`episodes.py::replay_to_start`, called with no prior `reset()`)
    # is gymnasium's own contract for every adapter this bridge builds: PushT's live bodies
    # (`core/env/adapters/pusht.py::restore`'s `agent`/`block`) exist only after the wrapped
    # env's `reset()` has run at least once (`stable_worldmodel.envs.pusht.env.PushT._setup`,
    # called from `reset`, never from `__init__`/`gym.make`) -- without this, the first
    # `replay_to_start` in `ClosedLoopEvaluator.run` raises `AttributeError: 'PushT' object
    # has no attribute 'agent'`. `_select_task_windows` already resets and screens before the
    # evaluator loop (which overwrites this reset's state via `set_state` before ever reading
    # it) touches the adapter, so neither depends on what this reset's own initial state was.
    action_block = int(spec.frameskip)

    action_low, action_high = _plans_action_box(int(adapter.action_dim))
    # The `oracle` selector's `OraclePolicy` requirement (and every other mode/selector's
    # environment capability requirement) is checked in `preflight.py::
    # validate_plans_declaration`, from the registered adapter class, before this function
    # ever builds one (design decision 2; `add-env-capabilities` task 2.3).

    if contract.mode == "control":
        return {
            "adapter": adapter,
            "windows": windows,
            "contract": effective_contract,
            "certification": declaration.certification,
            "action_low": action_low,
            "action_high": action_high,
            "screening_stride": stride,
        }

    history = int(getattr(model, "history", 1))
    cost = LatentMSECost(model, history=history, action_scaler=None)
    oracle = SimulatorCost(adapter, action_scaler=None, action_block=action_block)
    action_space = Box(
        -_PLANS_ACTION_BOUND,
        _PLANS_ACTION_BOUND,
        shape=(1, int(adapter.action_dim)),
        dtype=np.float32,
    )

    if contract.mode == "closed_loop":
        solver = BoundedCEMSolver(
            cost,
            action_low=action_low,
            action_high=action_high,
            action_scaler=None,
            num_samples=contract.planner.num_samples,
            n_steps=contract.planner.n_steps,
            topk=contract.planner.topk,
            var_scale=contract.planner.var_scale,
            seed=contract.seed,
            device=_select_device(),
        )
        solver.configure(
            action_space=action_space,
            n_envs=1,
            config=PlanConfig(
                horizon=contract.planner.horizon,
                receding_horizon=contract.planner.receding_horizon,
                action_block=action_block,
            ),
        )
        planner = Planner(
            solver,
            horizon=contract.planner.horizon,
            receding_horizon=contract.planner.receding_horizon,
            warm_start=contract.planner.warm_start,
            action_block=action_block,
        )
        return {
            "adapter": adapter,
            "windows": windows,
            "contract": effective_contract,
            "certification": declaration.certification,
            "planner": planner,
            "cost": cost,
            "oracle": oracle,
            "screening_stride": stride,
            "interventions": entry_params.get("interventions", ()),
        }

    if contract.mode == "fixed_pool":
        solver = BoundedCEMSolver(
            cost,
            action_low=action_low,
            action_high=action_high,
            action_scaler=None,
            num_samples=contract.planner.num_samples,
            n_steps=1,  # `run_fixed_pool`'s own contract: one sampling pass, no refinement.
            topk=contract.planner.topk,
            var_scale=contract.planner.var_scale,
            seed=contract.seed,
            device=_select_device(),
        )
        solver.configure(
            action_space=action_space,
            n_envs=1,
            config=PlanConfig(
                horizon=contract.planner.horizon,
                receding_horizon=contract.planner.receding_horizon,
                action_block=action_block,
            ),
        )
        return {
            "adapter": adapter,
            "windows": windows,
            "contract": effective_contract,
            "certification": declaration.certification,
            "solver": solver,
            "oracle": oracle,
            "screening_stride": stride,
            "interventions": entry_params.get("interventions", ()),
        }

    raise ValueError(f"the plans bridge does not support mode {contract.mode!r}")


def _build_lens_task_window_kwargs(
    env: str | None,
    entry_params: dict[str, Any],
    *,
    dataset: CombinedDataset,
    spec: CompositionSpec,
    split: str,
    budget: Budget,
) -> dict[str, Any]:
    """The real `task_windows` for a `jacobian_lens`/`activations` alias whose `lens.readout:
    planning_cost` projection (`runner/preflight.py::with_lens_entry_params`) marked pending
    (`add-lens-goals` design.md decision 1): built with `_select_task_windows`, the exact same
    builder and seed `_build_plans_kwargs` gives the `plans` alias, under this alias's own
    declared split -- `train` for the `lens`/`train` aliases, the alias's own `test` split for
    `test` (both already set by the instrument's own `requires.yaml`, read here from
    `entry_params.get("split", split)`, the same precedence `_producer_kwargs` gives every
    other by-name common argument). `contract`/`stride` are consumed here (never forwarded to
    the producer, which does not declare them); every other entry parameter (`sites`, `tokens`,
    `sources`, `target`, `horizon`, ...) passes through unchanged."""
    from worldmodel_dx.core.runner.preflight import validate_plans_declaration

    contract_payload = entry_params.get("contract")
    if not isinstance(contract_payload, dict):
        raise ValueError("resolving lens task windows needs a run-level contract mapping")
    declaration = validate_plans_declaration(
        env=env,
        entry_params={
            key: value for key, value in entry_params.items() if key in {"contract", "stride"}
        },
        budget=budget,
    )
    window_split = entry_params.get("split", split)
    _adapter, windows = _select_task_windows(
        dataset,
        spec,
        contract=declaration.contract,
        stride=declaration.stride,
        split=window_split,
    )
    translated = {
        key: value for key, value in entry_params.items() if key not in {"contract", "stride"}
    }
    translated["task_windows"] = list(windows)
    return translated


def _select_device() -> torch.device:
    """MPS on a Mac when available, else CUDA, else CPU -- compute stays off the CPU
    whenever a faster device is present. Harmless for the synthetic fixture's model, whose
    own computation runs in `numpy` regardless of the tensor device it is handed
    (`synthetic/model.py`'s own docstring)."""
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _producer_from_module(module_name: str, attribute_name: str) -> Callable[..., Artifact] | None:
    """`attribute_name` from `module_name`, or `None` when the module cannot be imported or
    does not expose a callable by that name -- `producer_for`'s own two candidate modules
    share this lookup."""
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    producer = getattr(module, attribute_name, None)
    return producer if callable(producer) else None


def producer_for(name: str) -> Callable[..., Artifact]:
    """The producer for artifact type `name`: `produce_<name>` in
    `worldmodel_dx.core.artifacts.<name>` (design decision 1). A package-shaped artifact type
    (`core/artifacts/plans/`, `port-planning-instruments`) keeps its own producer in a
    `producer` submodule instead of re-exporting it from `__init__.py` (`plans/__init__.py`'s
    own docstring: "nothing here is re-exported yet, only imported"), so
    `worldmodel_dx.core.artifacts.<name>.producer` is tried next when the first import
    resolves to a module without `produce_<name>`. Raises naming both the outer module and
    the attribute when neither candidate has it, so a typo or an unported producer is legible
    without opening `core/artifacts/`."""
    module_name = f"worldmodel_dx.core.artifacts.{name}"
    attribute_name = f"produce_{name}"
    producer = _producer_from_module(module_name, attribute_name) or _producer_from_module(
        f"{module_name}.producer", attribute_name
    )
    if producer is None:
        raise ValueError(
            f"no producer for artifact {name!r}: neither {module_name!r} nor "
            f"{module_name + '.producer'!r} exposes a callable {attribute_name!r}"
        )
    return producer


def _build_synthetic_composition() -> tuple[CombinedDataset, CompositionSpec]:
    """The one dataset `resolve_data("synthetic", ...)` returns: a `SyntheticSource` over a
    freshly collected `SyntheticDataset`, wrapped in a one-source `CombinedDataset` the same
    way `tests/core/test_producers.py::_composition` builds one for the producer tests."""
    config = SyntheticConfig()
    raw = collect(
        config,
        _SYNTHETIC_DATASET_POLICY,
        n_episodes=_SYNTHETIC_DATASET_N_EPISODES,
        seed=_SYNTHETIC_DATASET_SEED,
    )
    source = SyntheticSource(raw, dataset_uid=_SYNTHETIC_SOURCE_NAME, name=_SYNTHETIC_SOURCE_NAME)
    manifest = source.manifest()
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    dataset = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(
        sources=[SourceSpec(_SYNTHETIC_SOURCE_NAME, "all")],
        format=None,
        num_steps=4,
        frameskip=1,
    )
    return dataset, spec


#: `resolve_model("backbone:<name>", ...)`'s `adapter_semantic_version` (design.md decision 7).
_BACKBONE_ADAPTER_SEMANTIC_VERSION = "backbone-adapter-v1"


def _backbone_configs_root() -> Path | None:
    """`WMDX_CONFIGS_ROOT` when set, else `None` -- `load_recipe`'s own default (the
    repository's `configs/`) applies then (design.md decision 7: "the recipe root comes from
    WMDX_CONFIGS_ROOT when set, else the repository's configs/"), so `resolve_model` keeps
    its own two-argument signature and a test points this at a temporary directory through
    the environment rather than a new parameter."""
    value = os.environ.get("WMDX_CONFIGS_ROOT")
    return Path(value) if value else None


def _available_backbone_recipes(configs_root: Path | None) -> list[str]:
    """The recipe names an unknown `backbone:<name>` error can list (failure mode: "an unknown
    recipe fails without listing the available ones"), including plugin-provided recipes."""
    return available_recipes(configs_root=configs_root)


def _backbone_recipe_identity(recipe: BackboneRecipe) -> dict[str, Any]:
    """The canonical dump of a validated recipe (design.md decision 7: "recipe (the canonical
    dump)") -- `model_dump(mode="json")` is already the strict, JSON-safe mapping this
    module's identities are built from."""
    return recipe.model_dump(mode="json")


def _backbone_preprocessing(recipe: BackboneRecipe) -> dict[str, Any]:
    return {
        "pixels": {
            "input_dtype": "uint8",
            "scale": "1/255",
            "size": recipe.input.size,
            "mean": list(recipe.input.mean),
            "std": list(recipe.input.std),
        }
    }


def _backbone_identity(
    recipe: BackboneRecipe, *, weights: dict[str, Any] | None, seed: int | None
) -> dict[str, Any]:
    """`identity_version` (the existing constant, shared by every model kind's identity),
    `kind: "backbone"`, the canonical recipe, either the weight files' content snapshots or
    the initialization seed, and the preprocessing this recipe declares (design.md decision
    7)."""
    identity: dict[str, Any] = {
        "identity_version": EFFECTIVE_MODEL_IDENTITY_VERSION,
        "kind": "backbone",
        "recipe": _backbone_recipe_identity(recipe),
        "adapter_semantic_version": _BACKBONE_ADAPTER_SEMANTIC_VERSION,
        "preprocessing": _backbone_preprocessing(recipe),
    }
    if seed is not None:
        identity["initialization"] = {"seed": seed, "algorithm": "torch.manual_seed"}
    else:
        identity["weights"] = weights
    return identity


def _backbone_weights_identity(weights_dir: Path) -> dict[str, Any]:
    """Every weight file's own content snapshot, by path relative to `weights_dir` (design.md
    decision 7: "hashes every file in the directory with the existing content-snapshot
    helper") -- keyed by relative path, so a byte changed in one file stays legible in the
    identity rather than folded into the single directory-level digest
    `content_snapshot(weights_dir)` itself would report (spec.md "Weight bytes enter
    identity")."""
    files = sorted(child for child in weights_dir.rglob("*") if child.is_file())
    return {child.relative_to(weights_dir).as_posix(): content_snapshot(child) for child in files}


def _check_backbone_weights_config(weights_dir: Path, architecture_config: dict[str, Any]) -> None:
    """Fail naming the differing key when a recipe's local weights hold a `config.json` that
    disagrees with the declared `architecture.config` (spec.md "Weights disagree with the
    architecture") -- checked before `from_pretrained` loads a single weight byte."""
    config_path = weights_dir / "config.json"
    if not config_path.is_file():
        raise ValueError(f"backbone weights at {weights_dir} have no config.json")
    saved = json.loads(config_path.read_text())
    for key, expected in architecture_config.items():
        if key in saved and saved[key] != expected:
            raise ValueError(
                "backbone weights config.json disagrees with the declared architecture: "
                f"{key}={saved[key]!r} but the recipe declares {key}={expected!r}"
            )


def _resolve_hub_weights_dir(hub: Any) -> Path:
    """Fetch a `weights.hub` recipe's weight files into the Hugging Face cache and return the
    directory holding them (dinov2-backbone design.md decision 1): only `config.json` and
    `*.safetensors` for `hub.repo` at `hub.revision`, so resolution never reads more than the
    declared revision names, and identity's `_backbone_weights_identity` can hash exactly what
    was fetched the same way it hashes a `local` directory. Honors `HF_HUB_OFFLINE` through
    `huggingface_hub.snapshot_download` itself."""
    directory = huggingface_hub.snapshot_download(
        repo_id=hub.repo,
        revision=hub.revision,
        allow_patterns=["config.json", "*.safetensors"],
    )
    return Path(directory)


def _resolve_backbone_model(name: str, *, seed: int | None) -> tuple[Any, dict[str, Any], Any]:
    """Build a `BackboneAdapter` for `backbone:<name>` (`seed=None`) or
    `random:<seed>@backbone:<name>` (design.md decision 7). `backbone:` requires `weights`
    (spec.md "No weights to load") and loads them with `from_pretrained`, after checking the
    directory's `config.json` against the declared architecture;
    `random:<seed>@backbone:<name>` builds the same architecture under
    `torch.manual_seed(seed)` and never reads a weight, whether or not the recipe names any
    (spec.md "Seeded construction")."""
    configs_root = _backbone_configs_root()
    try:
        recipe = load_recipe(name, configs_root=configs_root)
    except FileNotFoundError as exc:
        raise ValueError(str(exc)) from exc

    if seed is not None:
        rng_state = torch.random.get_rng_state()
        try:
            torch.manual_seed(seed)
            adapter = BackboneAdapter(recipe)
        finally:
            torch.random.set_rng_state(rng_state)
        identity = _backbone_identity(recipe, weights=None, seed=seed)
        return adapter, identity, "identity"

    if recipe.weights is None:
        raise ValueError(
            f"backbone:{name} declares no weights to load; use "
            f"random:<seed>@backbone:{name} for an untrained encoder"
        )
    if recipe.weights.hub is not None:
        hub = recipe.weights.hub
        weights_dir = _resolve_hub_weights_dir(hub)
        _check_backbone_weights_config(weights_dir, recipe.architecture.config)
        weights_identity: dict[str, Any] = {
            "source": "hub",
            "repo": hub.repo,
            "revision": hub.revision,
            "files": _backbone_weights_identity(weights_dir),
        }
    else:
        weights_dir = Path(recipe.weights.local).expanduser().resolve()
        if not weights_dir.is_dir():
            raise FileNotFoundError(
                f"backbone {name!r} weights directory does not exist: {weights_dir}"
            )
        _check_backbone_weights_config(weights_dir, recipe.architecture.config)
        weights_identity = _backbone_weights_identity(weights_dir)

    adapter = BackboneAdapter(recipe)
    module = adapter.get_submodule(_BACKBONE_ROOT)
    pretrained_state = type(module).from_pretrained(str(weights_dir)).state_dict()
    # `from_pretrained` builds its own default module (e.g. `add_pooling_layer=True`'s
    # pooler), which can carry parameters `module` itself never declared (design.md decision
    # 1: the skeleton, not this generic loader, owns which submodules exist) -- filtered to
    # `module`'s own keys before `strict=True` catches anything actually missing.
    own_keys = set(module.state_dict().keys())
    filtered_state = {key: value for key, value in pretrained_state.items() if key in own_keys}
    module.load_state_dict(filtered_state, strict=True)
    adapter.eval()
    adapter.requires_grad_(False)

    identity = _backbone_identity(recipe, weights=weights_identity, seed=None)
    return adapter, identity, "identity"


_LEWM_ADAPTER_SEMANTIC_VERSION = "lewm-adapter-v1"
_LEWM_PREPROCESSING = {
    "pixels": {
        "input_dtype": "uint8",
        "scale": "1/255",
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
        "resize": "antialias",
    },
    "actions": {"representation": "raw-or-zscore-by-training-composition"},
}


def _selected_model_source(record: Any) -> Path:
    """Return the only source directory allowed by a run record's provenance."""
    if record.source == "legacy":
        if not record.legacy_dir:
            raise FileNotFoundError(
                f"Imported run {record.run_id!r} has no recorded legacy_dir; "
                "original source is required"
            )
        source = Path(record.legacy_dir).expanduser().resolve()
        label = "legacy_dir"
    elif record.source == "native":
        source = Path(record.run_dir).expanduser().resolve()
        label = "run_dir"
    else:
        raise ValueError(
            f"Run {record.run_id!r} has unsupported model source {record.source!r}; "
            "expected 'native' or 'legacy'"
        )
    if not source.is_dir():
        raise FileNotFoundError(f"Run {record.run_id!r} {label} does not exist: {source}")
    return source


def _read_effective_model_config(
    source: Path,
) -> tuple[dict[str, Any], Any, str, dict[str, Any], bytes]:
    """Read one config snapshot and return payload, model config, and stable digests."""
    config_bytes = (source / CONFIG_FILENAME).read_bytes()
    payload = yaml.safe_load(config_bytes) or {}
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"{source / CONFIG_FILENAME} must contain a model mapping")
    model_cfg = OmegaConf.create(config_bytes.decode("utf-8"))["model"]
    effective = OmegaConf.to_container(remap_targets(model_cfg), resolve=True)
    if not isinstance(effective, dict):
        raise ValueError(f"{source / CONFIG_FILENAME} model must resolve to a mapping")
    canonical = canonical_json_bytes(effective)
    return payload, model_cfg, hashlib.sha256(config_bytes).hexdigest(), effective, canonical


def _input_norm_enabled(payload: dict[str, Any]) -> bool:
    value = payload.get("input_norm", False)
    if not isinstance(value, bool):
        raise ValueError(f"input_norm must be a boolean, got {value!r}")
    return value


def _source_path_for_run(source: Path, name: str) -> Path:
    """Resolve a relative data name against the record's fixed output layout.

    Imported and native records both use ``<repository>/outputs/{train,runs}/<id>``.
    This bounded rule is intentionally the only relative path resolution here; it does
    not search the filesystem for a dataset with a matching basename.
    """
    path = Path(name).expanduser()
    if path.is_absolute():
        return path.resolve()
    output_dir = source.parents[1]
    if path.parts and path.parts[0] == "outputs":
        if output_dir.name == "outputs":
            return (output_dir.parent / path).resolve()
        return (output_dir / Path(*path.parts[1:])).resolve()
    return (output_dir / path).resolve()


def _effective_action_width(effective_config: dict[str, Any]) -> int:
    action_encoder = effective_config.get("action_encoder")
    if not isinstance(action_encoder, dict):
        raise ValueError("effective model config must contain an action_encoder mapping")
    width = action_encoder.get("input_dim")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError("effective model action_encoder.input_dim must be a positive integer")
    return width


def _validate_normalizer(
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    expected_width: int | None,
    context: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mean.ndim == 1:
        mean = mean.unsqueeze(0)
    if std.ndim == 1:
        std = std.unsqueeze(0)
    if (
        mean.shape != std.shape
        or mean.ndim != 2
        or not torch.isfinite(mean).all()
        or not torch.isfinite(std).all()
    ):
        raise ValueError(f"{context} normalizer has invalid mean/std values")
    if expected_width is not None and mean.shape != (1, expected_width):
        raise ValueError(
            f"{context} normalizer action input width {mean.shape[-1]} does not match "
            f"effective model action width {expected_width}"
        )
    if torch.any(std <= 0):
        raise ValueError(f"{context} normalizer requires positive std")
    return mean, std


def _normalizer_from_config(
    payload: dict[str, Any], *, action_width: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Read an explicitly persisted supported z-score pair, when present."""
    candidate = payload.get("action_scaler", payload.get("normalizer"))
    if candidate is None and isinstance(payload.get("data"), dict):
        data_cfg = payload["data"]
        candidate = data_cfg.get("action_scaler", data_cfg.get("normalizer"))
    if not isinstance(candidate, dict):
        return None
    method = candidate.get("method", candidate.get("kind", "zscore"))
    if method != "zscore" or "mean" not in candidate or "std" not in candidate:
        raise ValueError(
            "input_norm=true persisted normalizer must be a supported zscore with mean and std"
        )
    try:
        mean = torch.as_tensor(candidate["mean"], dtype=torch.float32)
        std = torch.as_tensor(candidate["std"], dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(
            "input_norm=true persisted normalizer has invalid mean/std values"
        ) from exc
    return _validate_normalizer(
        mean,
        std,
        expected_width=action_width,
        context="input_norm=true persisted",
    )


def _verify_normalizer_source_snapshots(sources: list[dict[str, Any]]) -> None:
    for item in sources:
        path = Path(item["path"])
        try:
            current = content_snapshot(path)
        except FileNotFoundError:
            current = None
        if current != item["snapshot"]:
            raise RuntimeError(f"normalizer source changed during model resolution: {path}")


def _resolve_lewm_action_scaler_details(
    source: Path,
    payload: dict[str, Any],
    *,
    action_width: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor] | str, dict[str, Any]]:
    """Resolve action normalization with an explicit policy and source context."""
    if not _input_norm_enabled(payload):
        return "identity", {"policy": "identity"}

    persisted = _normalizer_from_config(payload, action_width=action_width)
    if persisted is not None:
        return persisted, {"policy": "persisted", "source": "config.yaml"}

    try:
        data_cfg = payload["data"]
        source_specs = []
        for raw_source in data_cfg["sources"]:
            if not isinstance(raw_source, dict) or "name" not in raw_source:
                raise ValueError("data.sources entries must be mappings with a name")
            source_specs.append(
                SourceSpec(
                    name=str(_source_path_for_run(source, raw_source["name"])),
                    episodes=raw_source.get("episodes", "all"),
                    kind=raw_source.get("kind", "collected"),
                )
            )
        spec = CompositionSpec(
            sources=source_specs,
            format=data_cfg.get("format", "lance"),
            num_steps=data_cfg.get("num_steps", 4),
            frameskip=data_cfg.get("frameskip", 1),
            keys_to_load=data_cfg.get("keys_to_load", ("pixels", "action", "state", "proprio")),
        )
        source_paths = [Path(item.name) for item in spec.sources]
        source_snapshots = [
            {"path": str(path), "snapshot": content_snapshot(path)} for path in source_paths
        ]
        dataset = load_composition(spec)
        mean, std = action_stats(dataset, spec)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "input_norm=true requires effective training statistics or a persisted supported "
            f"scaler for {source}: {exc}"
        ) from exc
    mean, std = _validate_normalizer(
        mean,
        std,
        expected_width=None,
        context="input_norm=true computed raw statistics",
    )
    frameskip = int(spec.frameskip)
    effective = (mean.repeat(1, frameskip), std.repeat(1, frameskip))
    effective = _validate_normalizer(
        *effective,
        expected_width=action_width,
        context="input_norm=true computed effective",
    )
    _verify_normalizer_source_snapshots(source_snapshots)
    return effective, {
        "policy": "computed",
        "composition": {
            "format": spec.format,
            "num_steps": int(spec.num_steps),
            "frameskip": frameskip,
            "sources": [
                {
                    "episodes": item.episodes,
                    "kind": item.kind,
                }
                for item in spec.sources
            ],
        },
        "sources": [
            {"path": item["path"], "snapshot": item["snapshot"]} for item in source_snapshots
        ],
    }


def _resolve_lewm_action_scaler(
    run_dir: Path,
    *,
    action_width: int,
    return_details: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | str | tuple[Any, dict[str, Any]]:
    """Resolve the model's explicit action normalization policy.

    ``input_norm: false`` is an intentional identity scaler.  ``true`` is fail-closed:
    missing data or malformed statistics are errors, never a silent identity fallback.
    """
    source = Path(run_dir).expanduser().resolve()
    payload, _model_cfg, _config_sha, _effective, _canonical = _read_effective_model_config(source)
    scaler, details = _resolve_lewm_action_scaler_details(
        source, payload, action_width=action_width
    )
    if return_details:
        return scaler, details
    return scaler


def _normalizer_identity(scaler: tuple[torch.Tensor, torch.Tensor] | str) -> dict[str, Any]:
    if scaler == "identity":
        return {"kind": "identity"}
    mean, std = scaler
    return {"kind": "zscore", "mean": tensor_identity(mean), "std": tensor_identity(std)}


def _effective_lewm_identity(
    *,
    effective_config: dict[str, Any],
    config_sha256: str,
    checkpoint: Path | None,
    scaler: tuple[torch.Tensor, torch.Tensor] | str,
    scaler_details: dict[str, Any] | None = None,
    checkpoint_bytes: bytes | None = None,
    initialization: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checkpoint_identity = (
        {"kind": "random"}
        if checkpoint is None
        else bytes_identity(
            checkpoint.read_bytes() if checkpoint_bytes is None else checkpoint_bytes,
            shape=[
                checkpoint.stat().st_size if checkpoint_bytes is None else len(checkpoint_bytes)
            ],
            dtype="uint8",
        )
    )
    identity: dict[str, Any] = {
        "identity_version": EFFECTIVE_MODEL_IDENTITY_VERSION,
        "kind": "lewm",
        "model_config": effective_config,
        "model_config_sha256": config_sha256,
        "checkpoint": checkpoint_identity,
        "normalizer": _normalizer_identity(scaler),
        "preprocessing": {
            **_LEWM_PREPROCESSING,
            "input_norm": scaler != "identity",
            "normalizer_source": (
                {key: value for key, value in (scaler_details or {}).items() if key != "sources"}
                if scaler_details
                else {"policy": "identity"}
            ),
        },
        "adapter_semantic_version": _LEWM_ADAPTER_SEMANTIC_VERSION,
    }
    if initialization is not None:
        identity["initialization"] = initialization
    return identity


def _verify_source_stability(
    source: Path,
    *,
    config_sha256: str,
    checkpoint: Path | None,
    checkpoint_sha256: str | None,
    scaler_details: dict[str, Any],
) -> None:
    current_config_sha = hashlib.sha256((source / CONFIG_FILENAME).read_bytes()).hexdigest()
    if current_config_sha != config_sha256:
        raise RuntimeError(
            f"config.yaml changed during model resolution: {source / CONFIG_FILENAME}"
        )
    if checkpoint is not None and checkpoint_sha256 is not None:
        current_checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if current_checkpoint_sha != checkpoint_sha256:
            raise RuntimeError(f"checkpoint changed during model resolution: {checkpoint}")
    for item in scaler_details.get("sources", []):
        path = Path(item["path"])
        try:
            current = content_snapshot(path)
        except FileNotFoundError:
            current = None
        if current != item["snapshot"]:
            raise RuntimeError(f"normalizer source changed during model resolution: {path}")


#: `static_encode_modes`'s own answer for every model kind this repository resolves that
#: never varies by recipe (design decision 3): `synthetic:layered` is the one fixture that
#: declares `clip` alongside its native `per_frame` (`add-input-views` design.md decision 7);
#: every other `synthetic:`, `run:` and `random:...@run:` reference declares only
#: `per_frame`. A `backbone:`/`random:...@backbone:` reference instead reads its modes from
#: its recipe's skeleton (`static_backbone_modes`, vjepa2-backbone design.md decision 3), so a
#: recipe built on a multi-mode skeleton (`hf_vjepa2`) is classified correctly; this constant
#: is only its fallback when the recipe cannot be read here (`static_backbone_recipe`'s own
#: contract), matching every skeleton before `hf_vjepa2`, which declares only `per_frame`.
_LAYERED_ENCODE_MODES: tuple[str, ...] = ("per_frame", "clip")
_PER_FRAME_ONLY_ENCODE_MODES: tuple[str, ...] = ("per_frame",)


def static_encode_modes(model_ref: str) -> tuple[str, ...] | None:
    """The `encode_modes` `model_ref` declares (native mode first), answered without loading a
    model or checkpoint (design decision 3). For a `backbone:`/`random:...@backbone:`
    reference this reads the recipe's own skeleton (`static_backbone_modes`, vjepa2-backbone
    design.md decision 3) -- a small YAML read and validation, not a model build or a weights
    read -- falling back to `per_frame` only when the recipe cannot be found. Returns `None`
    for a reference this classifier does not recognize at all, so a caller falls back to the
    model's own runtime declaration once it is actually resolved (`resolve_model` is the one
    place that raises on an unknown reference)."""
    if not isinstance(model_ref, str):
        return None
    if model_ref == "synthetic:layered":
        return _LAYERED_ENCODE_MODES
    if model_ref.startswith("synthetic:"):
        return _PER_FRAME_ONLY_ENCODE_MODES
    if model_ref.startswith("run:"):
        return _PER_FRAME_ONLY_ENCODE_MODES
    if model_ref.startswith("hf:"):
        return _PER_FRAME_ONLY_ENCODE_MODES
    if model_ref.startswith("random:") and "@run:" in model_ref:
        return _PER_FRAME_ONLY_ENCODE_MODES
    if model_ref.startswith("backbone:") or (
        model_ref.startswith("random:") and "@backbone:" in model_ref
    ):
        modes = static_backbone_modes(model_ref, configs_root=_backbone_configs_root())
        return modes if modes is not None else _PER_FRAME_ONLY_ENCODE_MODES
    return None


def resolve_model(ref: str, *, outputs_root: str | Path) -> tuple[Any, dict[str, Any], Any]:
    """Load the model named by `ref` (`run:<id>`, `synthetic:<preset>` or
    `random:<seed>@run:<id>`); returns `(model, identity, action_scaler)` (design decision 9:
    `run:<id>` builds `LewmModel` through `load_lewm_run`, with `action_scaler` from the
    training composition's `action_stats`; `synthetic:<preset>` builds
    `SyntheticModelAdapter`; decision 4: `random:<seed>@run:<id>` builds the same `LewmModel`
    graph without loading a checkpoint)."""
    if ref == "synthetic:layered":
        layered_config = SyntheticConfig(history=_LAYERED_SYNTHETIC_MODEL_HISTORY)
        model = LayeredSyntheticModelAdapter(
            LayeredSyntheticModel(layered_config, seed=_SYNTHETIC_MODEL_SEED)
        )
        identity = {
            "identity_version": EFFECTIVE_MODEL_IDENTITY_VERSION,
            "kind": "synthetic",
            "model_config": {
                "family": "synthetic",
                "config": asdict(layered_config),
                "preset": {
                    "encoder": "centroid",
                    "mixing": "orthogonal",
                    "predictor": "exact",
                    "n_distractors": 26,
                    "layered": True,
                },
            },
            "preprocessing": {"pixels": {"input_dtype": "uint8", "scale": "1/255"}},
            "adapter_semantic_version": "synthetic-layered-adapter-v1",
            "initialization": {"seed": _SYNTHETIC_MODEL_SEED, "algorithm": "fixed-preset"},
        }
        return model, identity, "identity"

    if ref == "synthetic:linear":
        linear_config = SyntheticConfig(history=_LINEAR_SYNTHETIC_MODEL_HISTORY)
        model = LinearSyntheticModelAdapter(
            LinearSyntheticModel(linear_config, seed=_SYNTHETIC_MODEL_SEED)
        )
        identity = {
            "identity_version": EFFECTIVE_MODEL_IDENTITY_VERSION,
            "kind": "synthetic",
            "model_config": {
                "family": "synthetic",
                "config": asdict(linear_config),
                "preset": {"linear": True},
            },
            "preprocessing": {"pixels": {"input_dtype": "uint8", "scale": "1/255"}},
            "adapter_semantic_version": "synthetic-linear-adapter-v1",
            "initialization": {"seed": _SYNTHETIC_MODEL_SEED, "algorithm": "fixed-preset"},
        }
        return model, identity, "identity"

    if ref.startswith("synthetic:"):
        preset = ref.removeprefix("synthetic:")
        model = SyntheticModelAdapter(
            SyntheticModel.from_preset(
                preset,
                SyntheticConfig(history=_SYNTHETIC_MODEL_HISTORY),
                seed=_SYNTHETIC_MODEL_SEED,
            )
        )
        identity = {
            "identity_version": EFFECTIVE_MODEL_IDENTITY_VERSION,
            "kind": "synthetic",
            "model_config": {
                "family": "synthetic",
                "config": asdict(SyntheticConfig(history=_SYNTHETIC_MODEL_HISTORY)),
                "preset": dict(SyntheticModel.PRESETS[preset]),
            },
            "preprocessing": {"pixels": {"input_dtype": "uint8", "scale": "1/255"}},
            "adapter_semantic_version": "synthetic-adapter-v1",
            "initialization": {"seed": _SYNTHETIC_MODEL_SEED, "algorithm": "fixed-preset"},
        }
        return model, identity, "identity"

    if ref.startswith("backbone:"):
        return _resolve_backbone_model(ref.removeprefix("backbone:"), seed=None)

    if ref.startswith("random:") and "@backbone:" in ref:
        seed_text, _, backbone_name = ref.removeprefix("random:").partition("@backbone:")
        try:
            seed = int(seed_text)
        except ValueError as exc:
            raise ValueError(
                f"random-encoder reference must be random:<seed>@backbone:<name>, got {ref!r}"
            ) from exc
        return _resolve_backbone_model(backbone_name, seed=seed)

    if ref.startswith("random:"):
        remainder = ref.removeprefix("random:")
        seed_text, separator, run_ref = remainder.partition("@")
        if not separator or not run_ref.startswith("run:"):
            raise ValueError(
                f"random-encoder reference must be random:<seed>@run:<id>, got {ref!r}"
            )
        seed = int(seed_text)
        run_id = run_ref.removeprefix("run:")
        record = find_run(outputs_root, run_id)
        if record is None:
            raise ValueError(f"model reference names an unknown run: {ref!r}")
        source = _selected_model_source(record)
        (
            payload,
            _model_cfg,
            source_config_sha,
            effective_config,
            canonical_config,
        ) = _read_effective_model_config(source)
        model_config_sha = hashlib.sha256(canonical_config).hexdigest()
        model = _build_weightless_lewm(source, seed=seed)
        if _input_norm_enabled(payload):
            action_scaler_result = _resolve_lewm_action_scaler(
                source,
                action_width=_effective_action_width(effective_config),
                return_details=True,
            )
            if (
                isinstance(action_scaler_result, tuple)
                and len(action_scaler_result) == 2
                and isinstance(action_scaler_result[1], dict)
            ):
                action_scaler, scaler_details = action_scaler_result
            else:
                action_scaler, scaler_details = action_scaler_result, {}
            if action_scaler == "identity":
                raise ValueError("input_norm=true requires effective training statistics")
        else:
            action_scaler, scaler_details = "identity", {}
        model.resolution_provenance = {
            "source_dir": str(source),
            "normalizer": scaler_details,
        }
        _verify_source_stability(
            source,
            config_sha256=source_config_sha,
            checkpoint=None,
            checkpoint_sha256=None,
            scaler_details=scaler_details,
        )
        model.action_scaler = None if action_scaler == "identity" else action_scaler
        identity = _effective_lewm_identity(
            effective_config=effective_config,
            config_sha256=model_config_sha,
            checkpoint=None,
            scaler=action_scaler,
            scaler_details=scaler_details,
            initialization={
                "seed": seed,
                "algorithm": "torch.manual_seed",
                "weights": "randomly_initialized",
            },
        )
        return model, identity, model.action_scaler

    if ref.startswith("run:"):
        run_id = ref.removeprefix("run:")
        record = find_run(outputs_root, run_id)
        if record is None:
            raise ValueError(f"model reference names an unknown run: {ref!r}")
        source = _selected_model_source(record)
        (
            payload,
            _model_cfg,
            source_config_sha,
            effective_config,
            canonical_config,
        ) = _read_effective_model_config(source)
        model_config_sha = hashlib.sha256(canonical_config).hexdigest()
        checkpoint = resolve_checkpoint(source).resolve()
        checkpoint_bytes = checkpoint.read_bytes()
        checkpoint_sha = hashlib.sha256(checkpoint_bytes).hexdigest()
        if _input_norm_enabled(payload):
            action_scaler_result = _resolve_lewm_action_scaler(
                source,
                action_width=_effective_action_width(effective_config),
                return_details=True,
            )
            if (
                isinstance(action_scaler_result, tuple)
                and len(action_scaler_result) == 2
                and isinstance(action_scaler_result[1], dict)
            ):
                action_scaler, scaler_details = action_scaler_result
            else:
                action_scaler, scaler_details = action_scaler_result, {}
            if action_scaler == "identity":
                raise ValueError("input_norm=true requires effective training statistics")
        else:
            action_scaler, scaler_details = "identity", {}
        model_resolution_provenance = {
            "source_dir": str(source),
            "normalizer": scaler_details,
        }
        model = load_lewm_run(
            source,
            checkpoint=checkpoint,
            device=str(_select_device()),
            expected_config_sha256=source_config_sha,
            expected_checkpoint_sha256=checkpoint_sha,
        )
        model.resolution_provenance = model_resolution_provenance
        _verify_source_stability(
            source,
            config_sha256=source_config_sha,
            checkpoint=checkpoint,
            checkpoint_sha256=checkpoint_sha,
            scaler_details=scaler_details,
        )
        model.action_scaler = (
            None
            if action_scaler == "identity"
            else tuple(tensor.to(_select_device()) for tensor in action_scaler)
        )
        identity = _effective_lewm_identity(
            effective_config=effective_config,
            config_sha256=model_config_sha,
            checkpoint=checkpoint,
            scaler=action_scaler,
            scaler_details=scaler_details,
            checkpoint_bytes=checkpoint_bytes,
        )
        return model, identity, model.action_scaler

    if ref.startswith("hf:"):
        parsed = parse_hf_model_ref(ref)
        files = fetch_hf_lewm_files(parsed)
        model, canonical_config, config_sha256, weights_bytes, scaler_details = load_lewm_hf_files(
            files,
            device=str(_select_device()),
        )
        scaler_for_identity: tuple[torch.Tensor, torch.Tensor] | str = (
            "identity" if model.action_scaler is None else model.action_scaler
        )
        identity = _effective_lewm_identity(
            effective_config=canonical_config,
            config_sha256=config_sha256,
            checkpoint=files.weights_path,
            scaler=scaler_for_identity,
            scaler_details=scaler_details,
            checkpoint_bytes=weights_bytes,
        )
        identity["hf"] = {
            "repo_id": files.repo_id,
            "requested_revision": files.requested_revision,
            "resolved_revision": files.resolved_revision,
            "config_filename": files.config_filename,
            "weights_filename": files.weights_filename,
        }
        return model, identity, model.action_scaler

    raise ValueError(f"unknown model reference: {ref!r}")


def _build_weightless_lewm(run_dir: Path, *, seed: int) -> LewmModel:
    """The `LewmModel` graph `load_lewm_run(run_dir)` would build -- `run_dir`'s resolved
    `config.yaml` `model:` section, remapped through `remap_targets` and instantiated via
    `hydra.utils.instantiate` -- but randomly initialized under a scoped
    `torch.manual_seed(seed)` and never loaded from a checkpoint (design decision 4: the
    random-encoder baseline is "the run's model graph without its weights"). Reuses
    `loading.py`'s own public `remap_targets`
    rather than duplicating the `_target_` rewrite; duplicates only the instantiation shape
    `load_lewm_run` already reads off the same config, since that function always loads a
    checkpoint and cannot be asked to skip it."""
    config_path = Path(run_dir).resolve() / CONFIG_FILENAME
    config_before = config_path.read_bytes()
    model_cfg = OmegaConf.create(config_before.decode("utf-8"))["model"]
    remapped_cfg = remap_targets(model_cfg)
    rng_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        jepa = hydra.utils.instantiate(remapped_cfg)
    finally:
        torch.random.set_rng_state(rng_state)
    config_after = config_path.read_bytes()
    if hashlib.sha256(config_after).digest() != hashlib.sha256(config_before).digest():
        raise RuntimeError(f"config.yaml changed during random model initialization: {config_path}")
    return LewmModel(
        jepa,
        img_size=int(model_cfg["encoder"]["image_size"]),
        history=int(model_cfg["predictor"]["num_frames"]),
        action_dim=int(model_cfg["action_encoder"]["input_dim"]),
    )


def resolve_model_data_frameskip(ref: str, *, outputs_root: str | Path) -> int | None:
    """Return the `data.frameskip` a `run:` model's training composition used, read from its
    resolved `config.yaml` the same way `_resolve_lewm_action_scaler_details` already does
    for the action scaler (design.md decision 8). `None` for `synthetic:`/`random:` models,
    which name no training composition to follow."""
    if not ref.startswith("run:"):
        return None
    run_id = ref.removeprefix("run:")
    record = find_run(outputs_root, run_id)
    if record is None:
        raise ValueError(f"model reference names an unknown run: {ref!r}")
    source = _selected_model_source(record)
    payload, *_ = _read_effective_model_config(source)
    data_cfg = payload.get("data")
    if not isinstance(data_cfg, dict):
        return 1
    frameskip = data_cfg.get("frameskip", 1)
    if isinstance(frameskip, bool) or not isinstance(frameskip, int) or frameskip <= 0:
        raise ValueError(
            f"model {ref!r} config data.frameskip must be a positive integer, got {frameskip!r}"
        )
    return frameskip


def resolve_data(
    ref: str, *, spec: CompositionSpec | None = None, model_frameskip: int | None = None
) -> tuple[CombinedDataset, CompositionSpec]:
    """Load the dataset named by `ref` (a dataset uid or `synthetic`); returns
    `(dataset, spec)` (design "Contracts": resolve.py). `ref == "synthetic"` builds the
    fixed synthetic composition regardless of `spec`/`model_frameskip` (there is nothing on
    disk to name); any other `ref` is loaded as a `kind: collected` source through
    `load_composition`, using `spec` when given or a single-source default composition over
    `ref` otherwise. `model_frameskip` (from `resolve_model_data_frameskip`, design.md
    decision 8) is the composing `run:` model's own training frameskip: when `spec` is
    omitted, the default composition uses it (falling back to 1, the previous unconditional
    default, when there is no model or it is a `synthetic:`/`random:` one); when `spec` is
    given and its `frameskip` contradicts `model_frameskip`, resolution fails before any
    producer runs, naming both values. The default composition's own `keys_to_load` is
    trimmed to `ref`'s actually-stored columns (`composition.default_keys_to_load`,
    `add-env-capabilities` task 5.1): a world whose swm wrapper emits no `proprio` (every
    DMControl world) is not refused a key nothing asked for by name; an explicit `spec` is
    never touched by this.
    """
    if ref == "synthetic":
        return _build_synthetic_composition()

    if spec is not None:
        if model_frameskip is not None and int(spec.frameskip) != model_frameskip:
            raise ValueError(
                f"explicit frameskip {int(spec.frameskip)} for {ref!r} contradicts the "
                f"model's training frameskip {model_frameskip}"
            )
        resolved_spec = spec
    else:
        resolved_spec = CompositionSpec(
            sources=[SourceSpec(ref, "all")],
            frameskip=model_frameskip if model_frameskip is not None else 1,
            keys_to_load=default_keys_to_load(ref),
        )
    dataset = load_composition(resolved_spec)
    return dataset, resolved_spec


def _producer_kwargs(
    producer: Callable[..., Artifact],
    common_args: dict[str, Any],
    entry_params: dict[str, Any],
    *,
    alias: str,
    budget: Budget,
) -> dict[str, Any]:
    """The keyword arguments `producer` is actually called with (design decision 3):
    `common_args` filtered to the names its own signature declares (or all of them, for a
    producer taking `**kwargs`), overridden by `entry_params` (an entry's own parameters,
    e.g. `train`'s own `split: train` overriding the call's default split). A required
    parameter present in neither raises naming it and the alias; an `entry_params` key the
    producer's signature does not declare (and no `**kwargs` catches) raises naming it too --
    mirroring decision 6's sibling rule for `measure`'s own entry parameters ("an unknown one
    raises"). `entry_params` is the suite/instrument author's explicit, deliberate input, so a
    typo there (or a stale name after a rename) must fail loudly rather than silently fall
    back to whatever `common_args` would have supplied."""
    parameters = inspect.signature(producer).parameters
    ceilings = {
        "limit": ("n_windows", budget.n_windows),
        "train_limit": ("n_windows", budget.n_windows),
        "test_limit": ("n_windows", budget.n_windows),
        "max_horizon": ("max(horizons)", max(budget.horizons)),
        "n_episodes": ("n_episodes", budget.n_episodes),
    }
    for name, value in entry_params.items():
        if name not in ceilings:
            continue
        label, ceiling = ceilings[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"artifact alias {alias!r} {name} must be a positive integer")
        if value > ceiling:
            raise ValueError(
                f"artifact alias {alias!r} {name}={value} exceeds effective budget "
                f"{label}={ceiling}"
            )
    accepts_var_keyword = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    kwargs = {
        name: value
        for name, value in common_args.items()
        if accepts_var_keyword or name in parameters
    }
    kwargs.update(entry_params)

    if not accepts_var_keyword:
        unrecognized = sorted(set(entry_params) - set(parameters))
        if unrecognized:
            raise ValueError(
                f"artifact alias {alias!r} names parameter(s) its producer does not accept: "
                f"{', '.join(unrecognized)}"
            )

    missing = [
        name
        for name, parameter in parameters.items()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and name not in kwargs
    ]
    if missing:
        raise ValueError(
            f"producer for artifact alias {alias!r} is missing required parameter(s): "
            f"{', '.join(missing)}"
        )

    if not accepts_var_keyword:
        kwargs = {name: value for name, value in kwargs.items() if name in parameters}
    return kwargs


def _output_schema_for_producer(
    producer: Callable[..., Artifact],
    entry_params: dict[str, Any],
    *,
    producer_name: str,
) -> OutputSchema:
    """Resolve and call a producer-owned pure descriptor with its bound parameters. A
    `source`-bearing `activations` alias (`add-benchmarks` design.md decision 6) uses
    `benchmark_output_schema` directly: its producer, `produce_benchmark_activations`, is
    looked up under the same `producer_name` ("activations") the window producer uses, so the
    generic module search below would otherwise find the window producer's own `output_schema`
    -- the wrong descriptor for a benchmark's `clip_index`/`groups`/`labels`/`frame_indices`
    arrays."""
    if producer_name == "activations" and "source" in entry_params:
        descriptor: Callable[..., OutputSchema] | None = benchmark_output_schema
    else:
        descriptor = getattr(producer, "output_schema", None)
    imported_modules: list[Any] = []
    if not callable(descriptor):
        module_names = (
            f"worldmodel_dx.core.artifacts.{producer_name}",
            f"worldmodel_dx.core.artifacts.{producer_name}.producer",
            producer.__module__,
        )
        for module_name in dict.fromkeys(module_names):
            try:
                module = importlib.import_module(module_name)
            except ModuleNotFoundError:
                continue
            imported_modules.append(module)
            candidate = getattr(module, "output_schema", None)
            if callable(candidate):
                descriptor = candidate
                break
    if not callable(descriptor):
        raise ValueError(
            f"producer {producer_name!r} must expose a callable output_schema declaration"
        )

    descriptor_params = dict(entry_params)
    if producer_name == "plans":
        contract = descriptor_params.get("contract")
        if isinstance(contract, dict):
            descriptor_params.setdefault("mode", contract.get("mode"))
            descriptor_params.setdefault("selector", contract.get("selector"))
        else:
            descriptor_params.setdefault("mode", getattr(contract, "mode", None))
            descriptor_params.setdefault("selector", getattr(contract, "selector", None))
    parameters = inspect.signature(descriptor).parameters
    accepts_var_keyword = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    kwargs = (
        descriptor_params
        if accepts_var_keyword
        else {name: descriptor_params[name] for name in parameters if name in descriptor_params}
    )
    try:
        schema = descriptor(**kwargs)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"invalid output schema for producer {producer_name!r}: {exc}") from exc
    if not isinstance(schema, OutputSchema):
        raise ValueError(f"producer {producer_name!r} output_schema must return OutputSchema")
    return schema


def _iter_producer_entries(
    requires: dict[str, Any], *, budget: Budget, env: str | None
) -> list[tuple[str, Callable[..., Artifact], str, dict[str, Any]]]:
    if not isinstance(requires, dict):
        raise ValueError("instrument artifact requirements must be a mapping")
    declarations: list[tuple[str, Callable[..., Artifact], str, dict[str, Any]]] = []
    aliases: set[str] = set()
    for raw_alias, raw_entry in requires.items():
        if not isinstance(raw_alias, str) or not raw_alias.strip():
            raise ValueError("artifact requirement alias must be a non-empty string")
        if raw_alias in aliases:
            raise ValueError(f"artifact alias {raw_alias!r} is duplicated")
        aliases.add(raw_alias)
        if raw_entry is None:
            raw_entry = {}
        if not isinstance(raw_entry, dict):
            raise ValueError(f"artifact alias {raw_alias!r} must declare a mapping")
        entry_params = dict(raw_entry)
        producer_name = entry_params.pop("artifact", raw_alias)
        if not isinstance(producer_name, str) or not producer_name.strip():
            raise ValueError(f"artifact alias {raw_alias!r} must name a non-empty producer")
        # A `source`-bearing `activations` alias dispatches to `produce_benchmark_activations`
        # (`add-benchmarks` design.md decision 6) instead of the window producer
        # `producer_for("activations")` would otherwise return: the two share the
        # `producer_name` "activations" (so the alias's own declared array names, controls and
        # measure dispatch are unaffected) but not a call signature.
        if producer_name == "activations" and "source" in entry_params:
            producer = produce_benchmark_activations
        else:
            producer = producer_for(producer_name)
        declarations.append((raw_alias, producer, producer_name, entry_params))
    return declarations


def prepare_artifact_declarations(
    requires: dict[str, Any], *, budget: Budget, env: str | None = None
) -> list[tuple[str, Callable[..., Artifact], OutputSchema]]:
    """Return pure producer declarations without building resources or invoking producers."""
    return [
        (
            alias,
            producer,
            _output_schema_for_producer(producer, entry_params, producer_name=producer_name),
        )
        for alias, producer, producer_name, entry_params in _iter_producer_entries(
            requires, budget=budget, env=env
        )
    ]


def _translate_source_entry(
    entry_params: dict[str, Any], *, producer_name: str, model: Any
) -> dict[str, Any]:
    """The declared `source` mapping (`{benchmark, frames?, limit?}`), translated into the
    real keyword arguments `produce_benchmark_activations`/`produce_head`/`produce_inlp` accept
    (`add-benchmarks` design.md decision 6; `add-inlp` design.md decision 1): `adapter`/
    `benchmark_adapter` (`_resolve_benchmark_adapter`, the same cheap, verified resolution
    preflight already performed) and `frames` (`source['frames']`, or the model's own `history`
    when omitted). `limit`, when named, overrides whatever the producer's own common-argument
    default would otherwise supply; when absent, that default (`budget.n_windows`) is left
    untouched, the same way a dataset-window alias's own `limit` already works.

    `model` is `None` only for the static structural check `prepare_artifact_calls` performs
    with `bridge_plans=False` (no model or dataset exists yet, design decision 6's own
    preflight boundary): `frames` then falls back to a placeholder of `1`, good only for
    satisfying `produce_benchmark_activations`/`produce_head`/`produce_inlp`'s required
    parameter, never for an actual computation -- a real run always supplies a loaded `model`,
    whose `history` supplies the true default.

    Imports `_resolve_benchmark_adapter` lazily to avoid the runner's own preflight/resolve
    module cycle, the same technique `_build_plans_kwargs` already uses for
    `validate_plans_declaration`."""
    from worldmodel_dx.core.runner.preflight import _resolve_benchmark_adapter

    source = entry_params["source"]
    translated = {key: value for key, value in entry_params.items() if key != "source"}
    adapter = _resolve_benchmark_adapter(source["benchmark"])
    frames = source.get("frames")
    if frames is None:
        frames = int(getattr(model, "history", 1)) if model is not None else 1
    if producer_name == "activations":
        translated["adapter"] = adapter
        translated["frames"] = frames
    elif producer_name in ("head", "inlp"):
        translated["benchmark_adapter"] = adapter
        translated["frames"] = frames
    if "limit" in source:
        translated["limit"] = source["limit"]
    return translated


def _sae_splice_marker_used(entry_params: dict[str, Any]) -> bool:
    """Whether `entry_params["interventions"]` names `SAE_SPLICE_ARTIFACT_MARKER` in any op's
    `units.artifact` (`add-sae` design.md decision 7) -- imported lazily, the same
    `preflight`/`resolve` cycle-avoiding technique `LENS_TASK_WINDOWS_MARKER`'s own lookups
    already use in this module."""
    from worldmodel_dx.core.runner.preflight import SAE_SPLICE_ARTIFACT_MARKER

    interventions = entry_params.get("interventions")
    if not isinstance(interventions, (list, tuple)):
        return False
    for op_spec in interventions:
        units = op_spec.get("units") if isinstance(op_spec, dict) else None
        if isinstance(units, dict) and units.get("artifact") == SAE_SPLICE_ARTIFACT_MARKER:
            return True
    return False


def _substitute_sae_splice_marker(
    entry_params: dict[str, Any], *, artifact_hash: str
) -> dict[str, Any]:
    """`entry_params` with every `units.artifact == SAE_SPLICE_ARTIFACT_MARKER` (design
    decision 7) replaced by `artifact_hash` -- the `sae` alias's own real artifact id, once
    known (`_resolve_sae_splice_artifact_hash` below). Leaves `entry_params` untouched (same
    object) when the marker is absent, so every other alias's dict identity is unaffected."""
    from worldmodel_dx.core.runner.preflight import SAE_SPLICE_ARTIFACT_MARKER

    interventions = entry_params.get("interventions")
    if not isinstance(interventions, (list, tuple)):
        return entry_params
    resolved: list[Any] = []
    changed = False
    for op_spec in interventions:
        units = op_spec.get("units") if isinstance(op_spec, dict) else None
        if isinstance(units, dict) and units.get("artifact") == SAE_SPLICE_ARTIFACT_MARKER:
            new_units = dict(units)
            new_units["artifact"] = artifact_hash
            new_op_spec = dict(op_spec)
            new_op_spec["units"] = new_units
            resolved.append(new_op_spec)
            changed = True
        else:
            resolved.append(op_spec)
    if not changed:
        return entry_params
    updated = dict(entry_params)
    updated["interventions"] = resolved
    return updated


def _resolve_sae_splice_artifact_hash(
    declarations: list[tuple[str, Callable[..., Artifact], str, dict[str, Any]]],
    *,
    common_args: dict[str, Any],
    budget: Budget,
    bridge_plans: bool,
) -> str | None:
    """`features/sae_splice`'s own deferred artifact reference (`add-sae` design.md decision
    7; `core/runner/preflight.py::with_sae_splice_entry_params`): that static projection
    cannot know the `sae` alias's real artifact id at declaration time (no model or store
    exists yet), so every `scale_units` op it writes carries `SAE_SPLICE_ARTIFACT_MARKER`
    instead of a real id. Once a model and store exist (`bridge_plans=True`, the same boundary
    `LENS_TASK_WINDOWS_MARKER` resolution already uses in this function), this produces the
    `sae` alias eagerly -- through the same content-addressed `store` every other alias uses,
    so the ordinary production of that same alias later in this same call is a cache hit, never
    a second real computation -- and returns its artifact hash for the caller to substitute
    into every alias naming the marker. Returns `None` when no declaration's `interventions`
    names the marker at all (every instrument except `features/sae_splice`), so this is a
    no-op there, and also under `bridge_plans=False` (static preflight, no model yet)."""
    if not bridge_plans:
        return None
    if not any(_sae_splice_marker_used(entry_params) for *_rest, entry_params in declarations):
        return None
    for raw_alias, producer, producer_name, entry_params in declarations:
        if producer_name != "sae":
            continue
        kwargs = _producer_kwargs(
            producer, common_args, entry_params, alias=raw_alias, budget=budget
        )
        return producer(**kwargs).hash
    raise ValueError(
        "sae_splice interventions reference the sae artifact, but no 'sae' alias is declared"
    )


def prepare_artifact_calls(
    requires: dict[str, Any],
    *,
    store: ArtifactStore | None,
    model: Any,
    identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    budget: Budget,
    split: str,
    seed: int = 0,
    device: torch.device | None = None,
    env: str | None = None,
    bridge_plans: bool = True,
) -> list[tuple[str, Callable[..., Artifact], dict[str, Any], OutputSchema]]:
    """Prepare the exact producer calls used by :func:`resolve_artifacts`.

    Preparation performs producer lookup, alias validation, parameter validation, and the
    plans bridge without invoking a producer.  The native runner uses this function during
    preflight and the execution path uses the same prepared calls, so validation cannot drift
    from the call that will perform the computation.

    ``bridge_plans=False`` is used by static preflight, before a model or dataset exists.  A
    plans declaration needs those objects to build its adapter and is therefore deferred to
    the post-load phase; all ordinary producers remain fully checked here.
    """
    device = device or _select_device()
    common_args: dict[str, Any] = {
        "store": store,
        "model": model,
        "model_identity": identity,
        "dataset": dataset,
        "spec": spec,
        "split": split,
        "limit": budget.n_windows,
        "train_limit": budget.n_windows,
        "test_limit": budget.n_windows,
        "n_episodes": budget.n_episodes,
        "max_horizon": max(budget.horizons),
        "seed": seed,
        "device": device,
        "env": env,
    }
    prepared: list[tuple[str, Callable[..., Artifact], dict[str, Any], OutputSchema]] = []
    declarations = _iter_producer_entries(requires, budget=budget, env=env)
    sae_splice_artifact_hash = _resolve_sae_splice_artifact_hash(
        declarations, common_args=common_args, budget=budget, bridge_plans=bridge_plans
    )
    for raw_alias, producer, producer_name, entry_params in declarations:
        if sae_splice_artifact_hash is not None:
            entry_params = _substitute_sae_splice_marker(
                entry_params, artifact_hash=sae_splice_artifact_hash
            )
        output_schema = _output_schema_for_producer(
            producer, entry_params, producer_name=producer_name
        )
        if producer_name == "plans" and not bridge_plans:
            # Resource materialization is deferred; the pure schema was already validated.
            continue
        if producer_name == "plans" and "contract" in entry_params:
            entry_params = _build_plans_kwargs(
                env,
                entry_params,
                dataset=dataset,
                spec=spec,
                model=model,
                split=split,
                budget=budget,
            )
        if producer_name in ("activations", "jacobian_lens"):
            from worldmodel_dx.core.runner.preflight import LENS_TASK_WINDOWS_MARKER

            if entry_params.get("task_windows") == LENS_TASK_WINDOWS_MARKER:
                if bridge_plans:
                    entry_params = _build_lens_task_window_kwargs(
                        env,
                        entry_params,
                        dataset=dataset,
                        spec=spec,
                        split=split,
                        budget=budget,
                    )
                else:
                    # Static preflight: no dataset/spec to build real windows from yet (the
                    # same `bridge_plans=False` boundary `plans` itself defers to). `contract`/
                    # `stride` are never producer parameters (`_build_lens_task_window_kwargs`
                    # consumes them once real windows exist), so they are dropped here too --
                    # `task_windows` stays the marker string, which is enough for
                    # `_output_schema_for_producer` (already called above) and is never
                    # actually invoked in the static path.
                    entry_params = {
                        key: value
                        for key, value in entry_params.items()
                        if key not in {"contract", "stride"}
                    }
        if producer_name == "transformed_pairs" and bridge_plans:
            entry_params = {
                **entry_params,
                "adapter": _build_transformed_pairs_adapter(env, dataset=dataset, spec=spec),
            }
        if "source" in entry_params:
            entry_params = _translate_source_entry(
                entry_params, producer_name=producer_name, model=model
            )
        kwargs = _producer_kwargs(
            producer, common_args, entry_params, alias=raw_alias, budget=budget
        )
        prepared.append((raw_alias, producer, kwargs, output_schema))
    return prepared


def resolve_artifacts(
    requires: dict[str, Any],
    *,
    store: ArtifactStore,
    model: Any,
    identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    budget: Budget,
    split: str,
    seed: int = 0,
    device: torch.device | None = None,
    env: str | None = None,
    prepared_calls: list[tuple[str, Callable[..., Artifact], dict[str, Any], OutputSchema]]
    | None = None,
) -> dict[str, Artifact]:
    """Produce or reuse, through `store`, every artifact `requires` names -- an instrument's
    `requires.yaml["artifacts"]`, or a suite entry's own artifact list -- keyed by the
    entry's alias (design decision 2): `train: {artifact: latents, split: train}` and
    `test: {artifact: latents}` both call `producer_for("latents")` but are stored under
    `"train"`/`"test"`; an entry without `artifact:` uses its own key as the producer name.
    Each producer receives the common arguments its signature accepts -- `budget.n_windows`
    as `limit`, never the budget itself (decision 2 of `add-runner-and-suite-schema`) -- plus
    the entry's own parameters (decision 3). `env` (the run's own `env_id` reference,
    `port-planning-instruments` design decision 8: "the runner forwards env to producers that
    accept it") joins the common arguments too, for a future producer that declares it by
    name; the `plans` producer specifically is bridged here instead (its own object-shaped
    parameters -- `adapter`, `windows`, `contract`, `planner`, `cost`, `oracle`, `solver` --
    are never plain by-name common arguments): an alias whose producer is `plans` and whose
    entry names a `contract` has that entry replaced, before the by-name match below, by
    `_build_plans_kwargs`'s own translation of `env` and the entry's `contract`/`stride` into
    those objects (`tests/instruments/planning/test_runner_integration.py`'s own module
    docstring, judgment call 2)."""
    produced: dict[str, Artifact] = {}
    calls = prepared_calls
    if calls is None:
        calls = prepare_artifact_calls(
            requires,
            store=store,
            model=model,
            identity=identity,
            dataset=dataset,
            spec=spec,
            budget=budget,
            split=split,
            seed=seed,
            device=device,
            env=env,
        )
    for alias, producer, kwargs, output_schema in calls:
        artifact = producer(**kwargs)
        output_schema.validate_actual_names(artifact.arrays)
        produced[alias] = artifact
    return produced


def labels_available(dataset: CombinedDataset) -> bool:
    """True when every source of `dataset` exposes a `state` column (design decision 8):
    `LoadedSource.dataset.get_col_data("state")` succeeds for each of `dataset.sources`. A
    source whose column lookup raises (a missing column, most commonly) makes the whole
    dataset unlabelled -- an instrument with `labels: true` needs `state` from every source
    it might report on."""
    for source in dataset.sources:
        try:
            source.dataset.get_col_data("state")
        except Exception:
            return False
    return True


def check_requirements(
    spec: dict[str, Any], *, model: Any, mode: Mode, labels_available: bool
) -> str | None:
    """The skip reason for an instrument's `requires.yaml` (`spec`) under `mode` and the
    model's declared capabilities -- a simulator in `mode: logs`, a missing model
    capability, absent labels -- or `None` when the instrument can run (design decision 5:
    "Skips are results")."""
    if spec.get("simulator") and mode == "logs":
        return "requires a simulator, unavailable in mode: logs"

    required_methods = spec.get("model_methods") or []
    if required_methods:
        available = capabilities_of(model) if model is not None else frozenset()
        missing = [name for name in required_methods if name not in available]
        if missing:
            return f"model is missing required capability: {', '.join(sorted(missing))}"

    if spec.get("labels") and not labels_available:
        return "requires labels, unavailable for this run"

    return None
