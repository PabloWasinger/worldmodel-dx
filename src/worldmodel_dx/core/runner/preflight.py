"""Static and post-load checks for native runner execution.

The runner has two validation boundaries.  Static checks inspect the resolved declaration,
registry and producer signatures before loading a model or dataset.  Once those references
are loaded, the runner checks capabilities and all member bindings before invoking the first
producer.  This module owns the declaration side of that boundary; actual keyword binding is
performed by ``run._dispatch_kwargs`` so validation and execution share one dispatcher.
"""

from __future__ import annotations

import inspect
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

# Importing this package registers every benchmark adapter it defines (`benchmarks/__init__.py`
# docstring), so `_resolve_benchmark_adapter` below can look one up by name without the caller
# having imported it first.
import worldmodel_dx.benchmarks  # noqa: F401
from worldmodel_dx.core.artifacts.plans.contracts import (
    CertificationContract,
    EvaluationContract,
    PlannerContract,
    TaskContract,
    certification_contract_from_mapping,
)
from worldmodel_dx.core.artifacts.plans.producer import plans_env_requires
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.targets import DerivedTarget, resolve_derived_targets
from worldmodel_dx.core.artifacts.transformed_pairs import TRANSFORM_ENV_REQUIRES
from worldmodel_dx.core.benchmarks import available as available_benchmarks
from worldmodel_dx.core.benchmarks import get as get_benchmark
from worldmodel_dx.core.benchmarks import verify as verify_benchmark
from worldmodel_dx.core.benchmarks.manifest import MANIFEST_FILENAME
from worldmodel_dx.core.benchmarks.protocol import BenchmarkAdapter
from worldmodel_dx.core.data.manifest import find_manifest
from worldmodel_dx.core.env.adapters import ADAPTERS
from worldmodel_dx.core.env.protocol import (
    GoalCriterion,
    OraclePolicy,
    RendersState,
    Simulates,
    Symmetric,
)
from worldmodel_dx.core.model.backbones import static_backbone_recipe, static_site_map
from worldmodel_dx.core.model.families.lewm.loading import parse_hf_model_ref
from worldmodel_dx.core.model.interventions import OPS as INTERVENTION_OPS
from worldmodel_dx.core.model.views import TRANSFORMS
from worldmodel_dx.core.runner.registry import InstrumentSpec
from worldmodel_dx.core.runner.resolve import (
    prepare_artifact_calls,
    prepare_artifact_declarations,
    resolve_model_data_frameskip,
    static_encode_modes,
)
from worldmodel_dx.core.runner.schema import Budget, EvalSuiteRun, InterpSuiteRun, RunModel


#: `backbone-adapter` design.md decision 7: the same `WMDX_CONFIGS_ROOT` override
#: `core/runner/resolve.py::_backbone_configs_root` reads, duplicated here rather than
#: imported -- `resolve.py` imports this module lazily, inside function bodies, to avoid the
#: top-level import cycle that would otherwise result, so this module keeps its own reading of
#: the same environment variable instead of depending on that lazy import at collection time.
def _backbone_configs_root() -> Path | None:
    value = os.environ.get("WMDX_CONFIGS_ROOT")
    return Path(value) if value else None


def _model_static_site_map(model_ref: Any) -> dict[str, Any] | None:
    """The backbone site map `model_ref` declares (design decision 6: "Static site maps"),
    or `None` for a non-string reference or one that names no backbone -- in which case every
    existing prefix-family check in this module keeps applying unchanged (spec.md "The site
    map derives from the recipe"). Never builds a model or reads weights."""
    if not isinstance(model_ref, str):
        return None
    return static_site_map(model_ref, configs_root=_backbone_configs_root())


#: The capability protocol each name `plans_env_requires` returns checks against, so the
#: registered adapter *class* in `ADAPTERS` can be checked without constructing it (design
#: decision 2, `add-env-capabilities` task 2.3).
_PLANS_CAPABILITY_PROTOCOLS: dict[str, type] = {
    "Symmetric": Symmetric,
    "GoalCriterion": GoalCriterion,
    "Simulates": Simulates,
    "RendersState": RendersState,
    "OraclePolicy": OraclePolicy,
}


def _protocol_member_names(protocol: type) -> tuple[str, ...]:
    """Every member a capability `Protocol` declares: its methods (plain functions in the
    protocol's own class body) plus any purely-annotated class attribute (`Simulates.
    exact_continuation`) -- so a class can be checked against it without being constructed.
    """
    methods = tuple(name for name in vars(protocol) if not name.startswith("_"))
    annotated = tuple(getattr(protocol, "__annotations__", {}))
    return tuple(dict.fromkeys(methods + annotated))


def _adapter_class_declares(adapter_cls: type, capability: str) -> bool:
    """Whether `adapter_cls` itself (not an instance) implements `capability`'s members."""
    protocol = _PLANS_CAPABILITY_PROTOCOLS[capability]
    return all(hasattr(adapter_cls, name) for name in _protocol_member_names(protocol))


#: `WMDX_BENCHMARKS` (`add-benchmarks` design.md decision 6; spec.md "Benchmark resolution
#: fails before the model loads"): the root directory under which every registered benchmark
#: keeps its own `<name>/benchmark.json`.
_BENCHMARKS_ENV_VAR = "WMDX_BENCHMARKS"

#: `head`'s own benchmark value that reads a benchmark `source` (`heads.py::EXTERNAL_BENCHMARK`,
#: duplicated here rather than imported: `core/artifacts/heads.py` is a producer, and
# : project rules keeps the runner's static declarations free of producer imports, the
#: same way `validate_interventions_declaration` never imports `activations.py`).
_EXTERNAL_HEAD_BENCHMARK = "external"


def _resolve_benchmark_adapter(name: str) -> BenchmarkAdapter:
    """The registered adapter for `name`, rooted at `WMDX_BENCHMARKS/<name>/`, with cheap
    verification (design decision 6; spec.md "Benchmark resolution fails before the model
    loads"). Every failure names what is missing, before any model or benchmark clip is read:
    an unset `WMDX_BENCHMARKS` names the variable and the expected path; an unregistered name
    lists the registered ones (checked before touching the filesystem, so an unknown name fails
    the same way whether or not a directory happens to exist for it); a missing manifest names
    the variable and the expected path; a mutated benchmark names the mismatch the manifest's
    own cheap `verify` reports."""
    raw_root = os.environ.get(_BENCHMARKS_ENV_VAR)
    if not raw_root:
        raise ValueError(
            f"benchmark {name!r} needs {_BENCHMARKS_ENV_VAR} set to the benchmarks root "
            f"directory; expected a manifest at ${_BENCHMARKS_ENV_VAR}/{name}/{MANIFEST_FILENAME}"
        )
    if name not in available_benchmarks():
        raise ValueError(
            f"unknown benchmark {name!r}; registered benchmarks: {available_benchmarks()}"
        )
    root = Path(raw_root) / name
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ValueError(
            f"benchmark {name!r} manifest not found at {manifest_path} "
            f"({_BENCHMARKS_ENV_VAR}={raw_root})"
        )
    adapter = get_benchmark(name, root)
    problems = verify_benchmark(root, adapter.manifest())
    if problems:
        raise ValueError(f"benchmark {name!r} failed verification: {'; '.join(problems)}")
    return adapter


def _site_is_predict_stage(site: Any) -> bool:
    """`True` when `site` is a name whose prefix classifies as predict-stage
    (`_INTERVENTIONS_SEQUENCE_PREFIXES`, defined below near `_interventions_prefix_family`).
    Guards with `isinstance(site, str)`, the same guard `validate_interventions_declaration`
    already applies before calling `_interventions_prefix_family` -- a `site` that is absent
    (`None`) or otherwise not a string is simply not predict-stage here; a missing or malformed
    `site` is reported by the producer's own required-parameter check downstream, not by this
    classification."""
    return isinstance(site, str) and _interventions_prefix_family(site) == "sequence"


#: `source` (`add-benchmarks` design.md decision 6): a run's own top-level parameter
#: `{benchmark, frames?, limit?}` projected into every alias whose producer is `activations`
#: or `head`, the same way `sites`/`tokens` reach every `activations` alias
#: (`with_activations_entry_params`). Each alias keeps its own `split`
#: (design decision 6: "each alias keeps its own split"), which this projection never touches.
_SOURCE_ENTRY_PARAM_KEY = "source"
_SOURCE_PRODUCERS: frozenset[str] = frozenset({"activations", "head"})


def with_source_entry_params(
    requires_artifacts: dict[str, Any], entry_params: dict[str, Any]
) -> dict[str, Any]:
    """Copy the run's own `source` mapping into every alias whose producer is `activations` or
    `head` (design decision 6), the same precedence `with_activations_entry_params` gives
    `sites`/`tokens`: an alias's own `source` entry, if any, is overridden by the run-level
    value."""
    if _SOURCE_ENTRY_PARAM_KEY not in entry_params:
        return requires_artifacts
    source = entry_params[_SOURCE_ENTRY_PARAM_KEY]
    merged: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        if entry.get("artifact", alias) in _SOURCE_PRODUCERS:
            entry["source"] = source
        merged[alias] = entry
    return merged


#: `view` (`add-input-views` design.md decisions 1, 8): a run's own top-level parameter
#: `{transform?, mode?}` projected into every alias whose producer is `latents`,
#: `activations` or `head` -- the encode-stage producers (spec.md "Views only on
#: encode-stage producers") -- the same way `source` reaches `activations`/`head` above.
#: `transitions`, `rollouts`, `surprise` and `plans` never accept a `view` parameter at all
#: (design.md "Non-goals": "any change to predictor-calling producers beyond refusing a
#: view"), so a non-default view naming one of them is rejected by `validate_view_declaration`
#: instead of ever being projected into that alias's own producer call -- projecting it there
#: would itself raise the generic "producer does not accept parameter" error from
#: `resolve.py::_producer_kwargs`, not this module's own named rejection.
_VIEW_ENTRY_PARAM_KEY = "view"
_VIEW_PRODUCERS: frozenset[str] = frozenset({"latents", "activations", "head"})
_VIEW_REFUSED_PRODUCERS: frozenset[str] = frozenset(
    {"transitions", "rollouts", "surprise", "plans"}
)
_VIEW_ALLOWED_KEYS: frozenset[str] = frozenset({"transform", "mode"})


def with_view_entry_params(
    requires_artifacts: dict[str, Any], entry_params: dict[str, Any]
) -> dict[str, Any]:
    """Copy the run's own `view` mapping into every alias whose producer is `latents`,
    `activations` or `head` (design decision 8): an alias's own `view` entry, if any, is
    overridden by the run-level value, the same precedence `with_source_entry_params` gives
    `source`. Every other alias is left untouched -- `validate_view_declaration` rejects a
    non-default view there directly from the run-level parameter, never from a projected
    per-alias entry."""
    if _VIEW_ENTRY_PARAM_KEY not in entry_params:
        return requires_artifacts
    view = entry_params[_VIEW_ENTRY_PARAM_KEY]
    merged: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        if entry.get("artifact", alias) in _VIEW_PRODUCERS:
            entry["view"] = view
        merged[alias] = entry
    return merged


def _view_is_default(view: Any, *, encode_modes: tuple[str, ...] | None) -> bool:
    """Whether `view` canonicalizes to the model's default (design decision 1: `raw`
    transform, the native mode) -- mirrors `core/model/views.py::canonical_view`'s own
    collapse, without ever loading a model: an explicit `mode` only counts as native when
    `encode_modes` is statically known and names it first."""
    if not isinstance(view, dict):
        return False
    transform_name = view.get("transform", "raw")
    mode = view.get("mode")
    if transform_name != "raw":
        return False
    if mode is None:
        return True
    return encode_modes is not None and mode == encode_modes[0]


def validate_view_declaration(
    requires_artifacts: dict[str, Any], *, view: Any, model_ref: Any
) -> None:
    """Static checks for a run's own top-level `view` parameter (design decision 8; spec.md
    "Frame differences" second scenario, "Models declare their encoding modes", "Views only
    on encode-stage producers"): an unknown key in the `view` mapping or an unknown
    transform; a `mode` the model does not declare (`static_encode_modes`, when the reference
    is one this module can classify without loading a model); a non-default view on any alias
    whose producer calls the predictor (`transitions`, `rollouts`, `surprise`, `plans`); and,
    for every alias whose producer accepts a view, a window shorter than the transform's
    `min_frames`, read from that alias's own benchmark `source.frames`
    (`with_source_entry_params` has already merged it into `requires_artifacts` by the time
    this runs) -- the one window length known this early without reading a dataset or a
    benchmark clip. For a backbone reference, that same window length -- after the
    transform -- is also checked against the recipe's own skeleton
    (`Skeleton.slot_frames(config, mode, T')`, vjepa2-backbone design.md decision 3): a window
    a mode cannot take (e.g. one a tubelet does not divide) is rejected here, naming the
    skeleton's own violated constraint, rather than reaching model loading. Every rejection
    raises before any model or dataset loads. A no-op when `view` is `None` (no top-level
    `view` was declared)."""
    if view is None:
        return
    if not isinstance(view, dict):
        raise ValueError(f"run parameter 'view' must be a mapping, got {view!r}")
    unknown_keys = sorted(set(view) - _VIEW_ALLOWED_KEYS)
    if unknown_keys:
        raise ValueError(
            f"view has unknown key(s) {unknown_keys}; choose from {sorted(_VIEW_ALLOWED_KEYS)}"
        )
    transform_name = view.get("transform", "raw")
    if transform_name not in TRANSFORMS:
        raise ValueError(
            f"unknown view transform {transform_name!r}; choose one of {tuple(TRANSFORMS)}"
        )
    encode_modes = static_encode_modes(model_ref) if isinstance(model_ref, str) else None
    mode = view.get("mode")
    if mode is not None and encode_modes is not None and mode not in encode_modes:
        raise ValueError(f"view requests mode {mode!r}; model declares {encode_modes}")
    is_default = _view_is_default(view, encode_modes=encode_modes)
    transform = TRANSFORMS[transform_name]
    backbone_recipe_and_skeleton = (
        static_backbone_recipe(model_ref, configs_root=_backbone_configs_root())
        if isinstance(model_ref, str)
        else None
    )
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        producer_name = entry.get("artifact", alias)
        if producer_name in _VIEW_REFUSED_PRODUCERS and not is_default:
            raise ValueError(
                f"alias {alias!r} names a non-default view but producer {producer_name!r} "
                "calls the predictor; a view only reaches latents, activations and head"
            )
        if producer_name not in _VIEW_PRODUCERS:
            continue
        source = entry.get("source")
        frames = source.get("frames") if isinstance(source, dict) else None
        if not isinstance(frames, int) or isinstance(frames, bool):
            continue
        if frames < transform.min_frames:
            raise ValueError(
                f"alias {alias!r} view {transform_name!r} needs at least "
                f"{transform.min_frames} frames, got {frames}"
            )
        if backbone_recipe_and_skeleton is not None:
            recipe, skeleton = backbone_recipe_and_skeleton
            resolved_mode = mode if mode is not None else skeleton.modes[0]
            transformed_frames = len(transform.source_frames(frames))
            try:
                skeleton.slot_frames(recipe.architecture.config, resolved_mode, transformed_frames)
            except ValueError as exc:
                raise ValueError(
                    f"alias {alias!r} requests mode {resolved_mode!r} over a window of "
                    f"{transformed_frames} frame(s) after view {transform_name!r}: {exc}"
                ) from exc


def validate_source_declaration(requires_artifacts: dict[str, Any], *, default_split: str) -> None:
    """Preflight checks for a benchmark `source` and for `head`'s own benchmark/`positions`
    declarations, all before any model or benchmark clip is read (design decision 6; spec.md
    "Benchmark resolution fails before the model loads", the preflight scenarios of "Encode-
    stage activations over benchmark clips", and "Frames on a predict-stage site" of "A head
    can read every sampled frame"). A site's stage is inferred from its name prefix
    (`_site_is_predict_stage`), the same static trick `validate_interventions_declaration`
    already uses for a site the model has not resolved yet.

    Checked per alias: a `head` alias's `benchmark: external` needs a `source` (and no other
    `benchmark` value accepts one); a `head` alias's `positions: frames` is rejected at a
    predict-stage `site`, and so is any benchmark source at a predict-stage `site` (a produced
    head trains on benchmark activations, which carry no actions either). An alias carrying a
    `source` needs the named benchmark resolved (`_resolve_benchmark_adapter`); an `activations`
    alias's own `split` must be one the manifest declares, and none of its `sites` may be
    predict-stage; `source`'s own `frames`, when given, must not exceed the manifest's
    `min_readout_length`."""
    adapters: dict[str, BenchmarkAdapter] = {}

    def _adapter_for(name: str) -> BenchmarkAdapter:
        if name not in adapters:
            adapters[name] = _resolve_benchmark_adapter(name)
        return adapters[name]

    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        producer_name = entry.get("artifact", alias)
        source = entry.get("source")

        if producer_name == "head":
            benchmark = entry.get("benchmark")
            site = entry.get("site")
            positions = entry.get("positions", "last")
            site_is_predict_stage = _site_is_predict_stage(site)
            if benchmark == _EXTERNAL_HEAD_BENCHMARK and source is None:
                raise ValueError(
                    f"head alias {alias!r} names benchmark {benchmark!r} without a 'source'; "
                    "benchmark 'external' needs a run-level source"
                )
            if benchmark not in (None, _EXTERNAL_HEAD_BENCHMARK) and source is not None:
                raise ValueError(
                    f"head alias {alias!r} names benchmark {benchmark!r} together with a "
                    f"'source'; only benchmark {_EXTERNAL_HEAD_BENCHMARK!r} accepts one"
                )
            if positions == "frames" and site_is_predict_stage:
                raise ValueError(
                    f"head alias {alias!r} names positions='frames' at predict-stage site "
                    f"{site!r}, which already exposes its context positions"
                )
            if benchmark == _EXTERNAL_HEAD_BENCHMARK and site_is_predict_stage:
                raise ValueError(
                    f"head alias {alias!r} names benchmark 'external' at predict-stage site "
                    f"{site!r}; benchmark clips carry no actions"
                )
            if entry.get("kind") == "linear":
                # `unify-probes` design.md decision 2: "no longer `grid` or `epochs`, which
                # preflight refuses for `linear`" -- the run-level rejection, before any
                # model loads; `produce_head`'s own defense (`core/artifacts/heads.py`)
                # covers a direct call.
                if entry.get("grid") is not None:
                    raise ValueError(
                        f"head alias {alias!r} names kind 'linear' together with 'grid'; "
                        "a linear head selects its regularization through 'alpha'/"
                        "'alpha_grid' instead"
                    )
                if entry.get("epochs") is not None:
                    raise ValueError(
                        f"head alias {alias!r} names kind 'linear' together with 'epochs'; "
                        "a linear head has no training epochs, its fit is closed-form"
                    )

        if source is None:
            continue
        if not isinstance(source, dict) or not isinstance(source.get("benchmark"), str):
            raise ValueError(
                f"alias {alias!r} source must be a mapping naming a 'benchmark', got {source!r}"
            )
        benchmark_name = source["benchmark"]
        manifest = _adapter_for(benchmark_name).manifest()

        if producer_name == "activations":
            split = entry.get("split", default_split)
            if split not in manifest.splits:
                raise ValueError(
                    f"alias {alias!r} names split {split!r}; benchmark {benchmark_name!r} "
                    f"declares {sorted(manifest.splits)}"
                )
            predict_sites = [
                requested
                for requested in entry.get("sites") or []
                if _site_is_predict_stage(requested)
            ]
            if predict_sites:
                raise ValueError(
                    f"alias {alias!r} requests predict-stage site(s) {predict_sites!r} with a "
                    "benchmark source; benchmark clips carry no actions"
                )

        frames = source.get("frames")
        if frames is not None:
            if isinstance(frames, bool) or not isinstance(frames, int) or frames <= 0:
                raise ValueError(f"alias {alias!r} source 'frames' must be a positive integer")
            if frames > manifest.min_readout_length:
                raise ValueError(
                    f"alias {alias!r} requests frames={frames}, exceeding benchmark "
                    f"{benchmark_name!r}'s min_readout_length={manifest.min_readout_length}"
                )


#: `inlp`'s own benchmark-name prefixes that classify to a plain regression or a classification
#: task (`add-inlp` design.md decision 4's table; `core/artifacts/heads.py::_BENCHMARKS`'s own
#: `task` per name, duplicated here rather than imported -- `heads.py` and `core/artifacts/
# : inlp.py` are producer modules, project rules keeps the runner's static
#: declarations free of producer imports, the same precedent `_EXTERNAL_HEAD_BENCHMARK` above
#: already sets). `external`'s task instead comes from the resolved benchmark's own label
#: schema (`_inlp_task` below), and `derived`'s from the run's own resolved `derived_target`
#: (its `op`, attached by `with_derived_targets_entry_params` before this runs).
_INLP_REGRESSION_BENCHMARKS: frozenset[str] = frozenset({"column"})
_INLP_CLASSIFICATION_BENCHMARKS: frozenset[str] = frozenset({"frame_order"})
_INLP_DERIVED_BENCHMARK_NAME = "derived"

#: Per-task metric names an `inlp` `stop` rule may declare (design decision 4's table),
#: duplicated the same way as `_INLP_REGRESSION_BENCHMARKS` above.
_INLP_METRICS: dict[str, tuple[str, ...]] = {
    "regression": ("r2",),
    "circular": ("r2", "circular_mae_deg"),
    "classification": ("accuracy", "auroc"),
}


def _inlp_task(entry: dict[str, Any], *, adapter_for: Callable[[str], BenchmarkAdapter]) -> str:
    """`inlp`'s resolved task (`"regression"`/`"circular"`/`"classification"`) for one alias's
    own `benchmark`, with no forward pass -- mirrors `core/artifacts/inlp.py::_resolve_inlp_
    task` (design decision 4's table), duplicated per project rules. Raises naming
    the benchmark and its class count for a multiclass `external` benchmark (design.md
    non-goals: "Multiclass targets"; spec.md "Multiclass refused")."""
    benchmark = entry.get("benchmark")
    if not isinstance(benchmark, str):
        return "regression"
    name = benchmark.split(":", 1)[0]
    if name in _INLP_CLASSIFICATION_BENCHMARKS:
        return "classification"
    if name in _INLP_REGRESSION_BENCHMARKS:
        return "regression"
    if name == _EXTERNAL_HEAD_BENCHMARK:
        source = entry.get("source")
        if not isinstance(source, dict) or not isinstance(source.get("benchmark"), str):
            return "classification"
        label = adapter_for(source["benchmark"]).manifest().label
        if label.get("kind") != "classification":
            return "regression"
        n_classes = label.get("n_classes")
        if isinstance(n_classes, int) and n_classes > 2:
            raise ValueError(
                "inlp does not support multiclass benchmarks (design.md non-goals: "
                f"'Multiclass targets'); benchmark {source['benchmark']!r} has "
                f"{n_classes} classes"
            )
        return "classification"
    if name == _INLP_DERIVED_BENCHMARK_NAME:
        derived_target = entry.get("derived_target")
        op = getattr(derived_target, "op", None)
        if op is not None and op != "norm":
            return "circular"
        return "regression"
    return "regression"


def validate_inlp_declaration(requires_artifacts: dict[str, Any]) -> None:
    """Static checks for every alias whose producer is `inlp` (design decision 4's table;
    spec.md "Declared stopping rule"): a `stop` metric that does not apply to the resolved
    task, or a multiclass `external` benchmark (`_inlp_task` above), both fail before any
    model loads. Call once `with_source_entry_params`/`with_derived_targets_entry_params` have
    already merged each alias's own `source`/`derived_target`, whichever the benchmark needs."""
    adapters: dict[str, BenchmarkAdapter] = {}

    def _adapter_for(name: str) -> BenchmarkAdapter:
        if name not in adapters:
            adapters[name] = _resolve_benchmark_adapter(name)
        return adapters[name]

    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        if entry.get("artifact", alias) != "inlp":
            continue
        task = _inlp_task(entry, adapter_for=_adapter_for)
        stop = entry.get("stop")
        if not isinstance(stop, Mapping) or "metric" not in stop:
            raise ValueError(f"inlp alias {alias!r} 'stop' must be a mapping with a 'metric'")
        if ("below" in stop) == ("above" in stop):
            raise ValueError(f"inlp alias {alias!r} 'stop' needs exactly one of 'below' or 'above'")
        metric = stop["metric"]
        if metric not in _INLP_METRICS[task]:
            raise ValueError(
                f"inlp alias {alias!r} stop metric {metric!r} does not apply to task {task!r}; "
                f"expected one of {_INLP_METRICS[task]}"
            )


def aliases_needing_dataset(requires_artifacts: dict[str, Any]) -> list[str]:
    """Alias names whose producer needs dataset windows (design decision 6: "Dataset-free
    resolution"; spec.md "Benchmark runs need no dataset or environment"): every producer
    except a benchmark-sourced `activations`/`head` alias, which reads a benchmark's clips
    instead. A run whose every alias is benchmark-sourced needs no `dataset`; a run with any
    other alias -- `latents`, `transitions`, `plans`, a dataset-window `activations`/`head`
    alias, ... -- still does."""
    needing: list[str] = []
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        producer_name = entry.get("artifact", alias)
        if producer_name in ("activations", "head") and entry.get("source") is not None:
            continue
        needing.append(alias)
    return needing


_CERTIFIED_SUCCESS = "planning/certified_success"
_CONTROL_RESOLUTION = "planning/control_resolution"
#: `planning/goal_error_attribution` (tasks.md 2.1; design.md decisions 2, 3): the one
#: instrument whose `readout` head reads a fixed site of its own (`projector.out`, design
#: decision 2), independent of `lens.readout`/`lens.target` -- unlike `probing/jacobian_lens`
#: (the only other `jacobian_lens` consumer today), whose `readout` head *is* the lens's own
#: readout and is dropped entirely under `prediction_loss`/`planning_cost` (no head trained,
#: `add-jacobian-lens` task 4.3). Keyed on the instrument name here, the same precedent
#: `_CERTIFIED_SUCCESS`/`_CONTROL_RESOLUTION` already set above, rather than a new declarative
#: `requires.yaml` marker: this is the only instrument with this shape today, so one constant
#: read by `with_lens_entry_params`'s caller is simpler than teaching `registry.py` a new
#: schema field only one instrument would ever set.
_GOAL_ERROR_ATTRIBUTION = "planning/goal_error_attribution"
_CONTROL_ALIASES = {"oracle": "oracle_plans", "random_policy": "random_plans"}
_ALIAS_CONTROL_KINDS = {alias: kind for kind, alias in _CONTROL_ALIASES.items()}
_CERTIFICATION_PROFILE_DEFAULT = {
    "evidence_target": "certification",
    "required_control_kinds": ["oracle", "random_policy"],
    "intentionally_unavailable": [],
}
_UNAVAILABLE_PREREQUISITES = {
    "native_execution",
    "matched_controls",
    "screening",
    "validity_gate",
    "uncertainty",
}

#: Selector -> capability name for a `plans` control alias whose absence must not abort a
#: suite or instrument run, only its own certification member (design decision 2, spec.md
#: "Explicit unsupported oracle": "a planning member ... SHALL NOT abort the run"). Only the
#: analytic oracle is ever unavailable this way: `random_policy` needs nothing beyond
#: `plans_env_requires`'s base set, which every registered adapter already satisfies.
_UNSUPPORTED_CONTROL_CAPABILITY: dict[str, str] = {"oracle": "OraclePolicy"}


def prune_unsupported_oracle_control(
    requires: dict[str, Any], *, env: str | None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Drop a `plans` control alias (`mode: control`) whose declared `selector` needs a
    capability the registered adapter *class* for `env` does not declare, returning the
    pruned requirements and `{alias: capability}` for each alias dropped (design decision 2:
    "the alias is removed from the prepared declarations and recorded as
    unmet_requirements"). Suite and instrument runs call this so an unsupported oracle is an
    unmet requirement, not an abort; a direct `ArtifactRun` never calls it, so
    `validate_plans_declaration` keeps refusing it in preflight (spec.md "Direct oracle
    request still refused")."""
    if not isinstance(env, str):
        return requires, {}
    adapter_cls = ADAPTERS.get(env)
    if adapter_cls is None:
        return requires, {}
    pruned: dict[str, Any] = {}
    unmet: dict[str, str] = {}
    for alias, raw_entry in requires.items():
        entry = raw_entry if isinstance(raw_entry, dict) else {}
        capability = _UNSUPPORTED_CONTROL_CAPABILITY.get(entry.get("selector"))
        if (
            capability is not None
            and entry.get("artifact", alias) == "plans"
            and entry.get("mode") == "control"
            and not _adapter_class_declares(adapter_cls, capability)
        ):
            unmet[alias] = capability
            continue
        pruned[alias] = raw_entry
    return pruned, unmet


def certification_profile(params: dict[str, Any]) -> dict[str, Any]:
    """Materialize the typed target and gate contract before any producer work."""
    raw = params.get("certification")
    if raw is None:
        evaluation_contract = params.get("contract", {})
        uncertainty_seed = (
            evaluation_contract.get("seed", 0) if isinstance(evaluation_contract, dict) else 0
        )
        return CertificationContract(uncertainty_seed=uncertainty_seed).to_dict()
    if isinstance(raw, dict) and set(raw) == {
        "evidence_target",
        "required_control_kinds",
        "intentionally_unavailable",
    }:
        evaluation_contract = params.get("contract", {})
        uncertainty_seed = (
            evaluation_contract.get("seed", 0) if isinstance(evaluation_contract, dict) else 0
        )
        raw = {
            **raw,
            "required_control_kinds": tuple(raw["required_control_kinds"]),
            "intentionally_unavailable": tuple(raw["intentionally_unavailable"]),
            "uncertainty_seed": uncertainty_seed,
        }
        contract = CertificationContract(**raw)
    else:
        contract = certification_contract_from_mapping(raw)
    contract.validate()
    return contract.to_dict()


def _validate_control_alias(alias: str, entry: dict[str, Any], *, kind: str) -> None:
    selector = kind.removesuffix("_policy")
    if set(entry) - {"artifact", "mode", "selector"}:
        raise ValueError(f"control alias {alias!r} may override only mode and selector")
    if entry.get("artifact", alias) != "plans":
        raise ValueError(f"control alias {alias!r} must use the plans producer")
    if entry.get("mode") != "control" or entry.get("selector") != selector:
        raise ValueError(
            f"control alias {alias!r} must declare mode='control' and selector={selector!r}"
        )


def prepare_instrument_scope(instrument: InstrumentSpec, params: dict[str, Any]) -> InstrumentSpec:
    """Project declared planning aliases and pure controls for the preregistered profile."""
    instrument_key = f"{instrument.family}/{instrument.name}"
    if instrument_key != _CERTIFIED_SUCCESS and "certification" in params:
        raise ValueError(
            "certification declaration is supported only by planning/certified_success"
        )
    if instrument_key == _CERTIFIED_SUCCESS:
        profile = certification_profile(params)
        requirements = dict(instrument.requires.get("artifacts", {}))
        primary = requirements.get("plans")
        if not isinstance(primary, dict) or primary.get("artifact", "plans") != "plans":
            raise ValueError("certification instrument needs the primary plans alias")
        aliases = {"plans"}
        for kind in profile["required_control_kinds"]:
            alias = _CONTROL_ALIASES[kind]
            entry = requirements.get(alias)
            if not isinstance(entry, dict):
                raise ValueError(f"certification profile requires undeclared alias {alias!r}")
            _validate_control_alias(alias, entry, kind=kind)
            aliases.add(alias)
        projected = {alias: entry for alias, entry in requirements.items() if alias in aliases}
        controls = {
            name: function
            for name, function in (instrument.controls or {}).items()
            if name in profile["required_control_kinds"]
        }
        control_results = {
            name: path
            for name, path in instrument.control_results.items()
            if name in profile["required_control_kinds"]
        }
        requires = dict(instrument.requires)
        requires["artifacts"] = projected
        return replace(
            instrument,
            requires=requires,
            controls=controls,
            control_results=control_results,
        )
    if instrument_key == _CONTROL_RESOLUTION:
        requirements = instrument.requires.get("artifacts", {})
        primary = requirements.get("plans")
        random_entry = requirements.get("random_plans")
        if not isinstance(primary, dict) or primary.get("artifact", "plans") != "plans":
            raise ValueError("control_resolution needs the primary plans alias")
        if not isinstance(random_entry, dict):
            raise ValueError("control_resolution needs the random_plans alias")
        _validate_control_alias("random_plans", random_entry, kind="random_policy")
    return instrument


def with_plans_entry_params(
    requires_artifacts: dict[str, Any], entry_params: dict[str, Any]
) -> dict[str, Any]:
    """Merge the primary contract and derive control contracts by changing mode/selector only."""
    producer_params = {
        key: value
        for key, value in entry_params.items()
        if key in {"contract", "stride", "certification"}
    }
    if not producer_params:
        return requires_artifacts
    primary_contract = producer_params.get("contract")
    merged: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        if entry.get("artifact", alias) == "plans":
            alias_params = dict(producer_params)
            if alias != "plans" and entry.get("mode") == "control":
                if not isinstance(primary_contract, dict):
                    raise ValueError(f"control alias {alias!r} needs a primary contract mapping")
                contract = dict(primary_contract)
                contract["mode"] = "control"
                selector = entry.get("selector")
                expected_kind = _ALIAS_CONTROL_KINDS.get(alias)
                expected_selector = (
                    expected_kind.removesuffix("_policy") if expected_kind is not None else None
                )
                if selector != expected_selector:
                    raise ValueError(f"control alias {alias!r} has an invalid selector declaration")
                contract["selector"] = selector
                alias_params["contract"] = contract
            entry.update(alias_params)
        merged[alias] = entry
    return merged


#: `sites`/`tokens` (`add-model-sites` design.md decision 7): a run's own top-level
#: parameters projected into every alias whose producer is `activations`, the same way
#: `with_plans_entry_params` projects `contract`/`stride`/`certification` into every `plans`
#: alias. `targets` is not projected here: unlike `sites`/`tokens`, each alias already names
#: its own `targets` directly (`tests/core/test_activations.py`'s own convention).
_ACTIVATIONS_ENTRY_PARAM_KEYS = frozenset({"sites", "tokens"})

#: `add-inlp` design.md decision 1: "`sites`/`tokens` are projected from the run's top level as
#: they are for `activations`" -- `inlp` joins `activations` as a target of the projection
#: below, sharing its own run-level `sites`/`tokens` keys rather than declaring a second pair.
_SITES_TOKENS_PRODUCERS: frozenset[str] = frozenset({"activations", "inlp"})


def with_activations_entry_params(
    requires_artifacts: dict[str, Any], entry_params: dict[str, Any]
) -> dict[str, Any]:
    """Copy the run's own `sites`/`tokens` into every alias whose producer is `activations` or
    `inlp` (design decision 7; `add-inlp` design decision 1). An alias's own `sites`/`tokens`
    entry, if any, is overridden by the run-level value -- the same precedence
    `with_plans_entry_params` gives `contract`."""
    producer_params = {
        key: value for key, value in entry_params.items() if key in _ACTIVATIONS_ENTRY_PARAM_KEYS
    }
    if not producer_params:
        return requires_artifacts
    merged: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        if entry.get("artifact", alias) in _SITES_TOKENS_PRODUCERS:
            entry.update(producer_params)
        merged[alias] = entry
    return merged


#: `head` (`add-site-heads` design.md decision 7): a run's own top-level parameter, a mapping
#: `{site, tokens, benchmark, kind, hidden?, grid?, epochs?, seed?}` projected into every
#: alias whose producer is `head`, the same way `sites`/`tokens` reach every `activations`
#: alias above. Unlike `sites`/`tokens` (two flat top-level keys), `head`'s own run-level
#: shape is a single mapping; each of its own keys becomes one projected entry parameter.
#: `label_shuffle_seed` is deliberately not one of those keys -- it is the `control` alias's
#: own parameter (decision 7's own "The `control` alias keeps its own `label_shuffle_seed`"),
#: so the projected mapping never carries it and `entry.update` below can only ever add or
#: override the keys the mapping itself declares.
_HEAD_ENTRY_PARAM_KEY = "head"


def with_head_entry_params(
    requires_artifacts: dict[str, Any], entry_params: dict[str, Any]
) -> dict[str, Any]:
    """Copy the run's own `head` mapping into every alias whose producer is `head` (design
    decision 7). An alias's own entry, if any, is overridden key-by-key by the run-level
    mapping -- the same precedence `with_activations_entry_params` gives `sites`/`tokens` --
    except for a key the mapping does not declare, such as the `control` alias's own
    `label_shuffle_seed`, which is left untouched.

    `sites` (`unify-probes` design.md decisions 3, 4, in place of `site`) expands every
    `head`-producer alias into one alias per site, named `<alias>[<site>]` (e.g.
    `head[projector.out]`, `control[projector.out]`), in `sites`' own request order: each
    gets the run-level mapping's own keys (minus `sites` itself) plus its own `site` and the
    *full* `sites` list, so `produce_head` requests one shared multi-site `activations`
    artifact per split for every sibling while still recording each head's identity as if it
    alone had been requested (`core/artifacts/heads.py::produce_head`'s own `sites`
    parameter). Declaring `site` and `sites` together fails naming both keys (scenario
    "`site` and `sites` together"); a mapping with neither key expands nothing and keeps
    today's single-alias shape exactly."""
    if _HEAD_ENTRY_PARAM_KEY not in entry_params:
        return requires_artifacts
    head_params = entry_params[_HEAD_ENTRY_PARAM_KEY]
    if not isinstance(head_params, dict) or not head_params:
        raise ValueError("run parameter 'head' must be a non-empty mapping")
    if "site" in head_params and "sites" in head_params:
        raise ValueError("run parameter 'head' cannot declare both 'site' and 'sites'")
    sites = head_params.get("sites")
    if sites is None:
        merged: dict[str, Any] = {}
        for alias, raw_entry in requires_artifacts.items():
            entry = dict(raw_entry or {})
            if entry.get("artifact", alias) == "head":
                entry.update(head_params)
            merged[alias] = entry
        return merged

    if (
        isinstance(sites, (str, bytes))
        or not isinstance(sites, (list, tuple))
        or not sites
        or not all(isinstance(one_site, str) and one_site.strip() for one_site in sites)
    ):
        raise ValueError("run parameter 'head''s 'sites' must be a non-empty list of site names")
    shared_params = {key: value for key, value in head_params.items() if key != "sites"}
    expanded: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        if entry.get("artifact", alias) != "head":
            expanded[alias] = entry
            continue
        for one_site in sites:
            site_entry = dict(entry)
            site_entry.update(shared_params)
            site_entry["site"] = one_site
            site_entry["sites"] = list(sites)
            expanded[f"{alias}[{one_site}]"] = site_entry
    return expanded


#: `derived_targets` (`add-derived-targets` design.md decision 3): a run's own top-level
#: mapping `{name: {op, of, min_norm?}}`, resolved once against the shared state layout of
#: the run's own dataset composition, then projected as the parameter `derived_target` onto
#: every `head` alias whose own `benchmark` names it `derived:<name>` (decision 5). Resolved
#: from manifests alone, never from a loaded dataset or model (spec.md "Declared by name over
#: the state layout": every scenario below fails before any model loads).
_DERIVED_TARGETS_ENTRY_PARAM_KEY = "derived_targets"
#: `head`'s own benchmark value naming a resolved derived target by name (design decision 5).
_DERIVED_BENCHMARK_PREFIX = "derived:"
#: `resolve_data("synthetic", ...)`'s one fixed source (`core/runner/resolve.py::
#: _build_synthetic_composition`, `core/data/adapters/synthetic.py::SyntheticSource`) always
#: carries this `env_id` (`core/env/adapters/synthetic.py::SyntheticWorldAdapter.env_id`), so
#: a static peek never needs to build it to learn that.
_SYNTHETIC_DATASET_ENV_ID = "synthetic/PushWorld-v1"


def peek_dataset_env_ids(dataset_ref: str | None) -> tuple[tuple[str, str | None], ...]:
    """`(dataset_id, env_id)` for every source `dataset_ref` composes into, read from its
    manifest(s) alone -- the same cheap read `core/data/composition.py::load_composition`
    performs before loading any data (a local path resolved to absolute when it exists on
    disk, else left as a hub identifier the manifest sits beside), never `resolve_data`
    itself (design decision 3: "after the composition's manifests load and before any model
    loads"). `"synthetic"` resolves to its one fixed source without touching disk at all.  A
    manifest that cannot be found this way resolves to `env_id=None` -- spec.md's "a source
    without one" -- rather than raising here: `resolve_run_derived_targets` is the one place
    that raises, so every source can be named together (scenario "Mixed environments").
    `None` (no dataset declared) resolves to no sources at all."""
    if dataset_ref is None:
        return ()
    if dataset_ref == "synthetic":
        return ((dataset_ref, _SYNTHETIC_DATASET_ENV_ID),)
    local_path = Path(dataset_ref).expanduser()
    resolved = str(local_path.resolve()) if local_path.exists() else dataset_ref
    manifest = find_manifest(resolved)
    if manifest is None:
        return ((dataset_ref, None),)
    return ((manifest.dataset_id, manifest.env_id),)


def resolve_run_derived_targets(
    derived_targets_spec: Any, sources: tuple[tuple[str, str | None], ...]
) -> tuple[DerivedTarget, ...]:
    """Resolve a run's own `derived_targets` mapping (design decision 3), or `()` when the
    run declares none -- a run without `derived_targets` never changes behavior. Every entry
    of `sources` (`peek_dataset_env_ids`'s own `(dataset_id, env_id)` shape) must share one
    non-`None` `env_id`, registered in `core.env.adapters.ADAPTERS`, whose class declares a
    static `state_layout` (spec.md "Mixed environments"); declared names then resolve
    against it (`core/artifacts/targets.py::resolve_derived_targets`)."""
    if not derived_targets_spec:
        return ()
    if not isinstance(derived_targets_spec, dict):
        raise ValueError("run parameter 'derived_targets' must be a mapping")
    if not sources:
        raise ValueError("derived_targets needs a dataset to resolve its columns against")
    env_ids = {env_id for _dataset_id, env_id in sources}
    if len(env_ids) != 1 or None in env_ids:
        described = dict(sources)
        raise ValueError(
            "derived_targets needs every composition source to share one env_id; sources: "
            f"{described}"
        )
    (env_id,) = env_ids
    adapter_cls = ADAPTERS.get(env_id)
    state_layout = getattr(adapter_cls, "state_layout", None) if adapter_cls is not None else None
    if not state_layout:
        raise ValueError(
            f"derived_targets: env_id {env_id!r} declares no statically known state_layout; "
            f"registered env_ids: {sorted(ADAPTERS)}"
        )
    return resolve_derived_targets(derived_targets_spec, state_layout)


def with_derived_targets_entry_params(
    requires_artifacts: dict[str, Any],
    entry_params: dict[str, Any],
    *,
    dataset_ref: str | None,
) -> dict[str, Any]:
    """Project each of the run's own resolved `derived_targets` onto every `head` or `inlp`
    alias whose `benchmark` names it `derived:<name>` (design decisions 3, 5; `add-inlp`
    design decision 1: "`derived_targets` reaches it resolved, as it reaches heads"), as the
    producer parameter `derived_target`. Resolution runs when the run declares
    `derived_targets`, or when any alias references one, so a bare `derived:<name>` benchmark
    is always checked rather than silently unresolved (spec.md "Undeclared target") -- and
    never runs otherwise, keeping a run without either a no-op. A name no resolved target
    carries raises, listing every declared name."""
    derived_targets_spec = entry_params.get(_DERIVED_TARGETS_ENTRY_PARAM_KEY)
    referenced = any(
        entry.get("artifact", alias) in ("head", "inlp")
        and isinstance(entry.get("benchmark"), str)
        and entry["benchmark"].startswith(_DERIVED_BENCHMARK_PREFIX)
        for alias, entry in requires_artifacts.items()
        if isinstance(entry, dict)
    )
    if not derived_targets_spec and not referenced:
        return requires_artifacts
    resolved = resolve_run_derived_targets(derived_targets_spec, peek_dataset_env_ids(dataset_ref))
    by_name = {target.name: target for target in resolved}
    merged: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        benchmark = entry.get("benchmark")
        producer_name = entry.get("artifact", alias)
        if (
            producer_name in ("head", "inlp")
            and isinstance(benchmark, str)
            and benchmark.startswith(_DERIVED_BENCHMARK_PREFIX)
        ):
            name = benchmark[len(_DERIVED_BENCHMARK_PREFIX) :]
            if name not in by_name:
                raise ValueError(
                    f"{producer_name} alias {alias!r} names benchmark {benchmark!r}; declared "
                    f"derived targets: {sorted(by_name)}"
                )
            entry["derived_target"] = by_name[name]
        merged[alias] = entry
    return merged


#: `sae` (`add-sae` design.md decision 3): a run's own top-level parameter, a mapping
#: `{site, tokens?, k, expansion, lrs?, steps?, batch_size?, k_aux?, alpha?, limit?, seed?}`
#: projected into every alias whose producer is `sae`, the exact `with_head_entry_params`
#: pattern above (failure mode "the run-level `sae` mapping not reaching the alias").
_SAE_ENTRY_PARAM_KEY = "sae"


def with_sae_entry_params(
    requires_artifacts: dict[str, Any], entry_params: dict[str, Any]
) -> dict[str, Any]:
    """Copy the run's own `sae` mapping into every alias whose producer is `sae` (design
    decision 3). An alias's own entry, if any, is overridden key-by-key by the run-level
    mapping, the same precedence `with_head_entry_params` gives `head`."""
    if _SAE_ENTRY_PARAM_KEY not in entry_params:
        return requires_artifacts
    sae_params = entry_params[_SAE_ENTRY_PARAM_KEY]
    if not isinstance(sae_params, dict) or not sae_params:
        raise ValueError("run parameter 'sae' must be a non-empty mapping")
    merged: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        if entry.get("artifact", alias) == "sae":
            entry.update(sae_params)
        merged[alias] = entry
    return merged


#: `inlp` (`add-inlp` design.md decision 1): a run's own top-level parameter, a mapping
#: `{benchmark, alpha?, stop, max_rounds, removal?, removal_seed?, label_shuffle_seed?}`
#: projected into every alias whose producer is `inlp`, the exact `with_head_entry_params`
#: pattern above (failure mode "`inlp` parameters reaching `measure`" -- guarded by joining
#: `_PRODUCER_ONLY_PARAM_KEYS` in `core/runner/run.py`, not by anything in this module).
_INLP_ENTRY_PARAM_KEY = "inlp"


def with_inlp_entry_params(
    requires_artifacts: dict[str, Any], entry_params: dict[str, Any]
) -> dict[str, Any]:
    """Copy the run's own `inlp` mapping into every alias whose producer is `inlp` (design
    decision 1). An alias's own entry, if any, is overridden key-by-key by the run-level
    mapping, the same precedence `with_head_entry_params` gives `head` and `with_sae_entry_
    params` gives `sae`."""
    if _INLP_ENTRY_PARAM_KEY not in entry_params:
        return requires_artifacts
    inlp_params = entry_params[_INLP_ENTRY_PARAM_KEY]
    if not isinstance(inlp_params, dict) or not inlp_params:
        raise ValueError("run parameter 'inlp' must be a non-empty mapping")
    merged: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        if entry.get("artifact", alias) == "inlp":
            entry.update(inlp_params)
        merged[alias] = entry
    return merged


#: `sae_splice` (`add-sae` design.md decision 7): a run's own top-level mapping `{sae, where}`
#: projected into `features/sae_splice`'s own four `transitions` aliases -- `base`, `splice`,
#: `mean_ablation`, `random_splice` -- as their own, alias-specific `interventions` list, and
#: `sae_splice["sae"]` (the same shape as the run's top-level `sae` mapping, design decision 3)
#: onto the `sae` alias, `with_sae_entry_params`'s own precedence.
_SAE_SPLICE_ENTRY_PARAM_KEY = "sae_splice"
#: The four aliases `features/sae_splice/requires.yaml` declares (design decision 7); an
#: alias outside this set (or one of these names bound to a different producer) is never
#: touched, guarding the failure mode "the aliases receiving the wrong interventions" by
#: keeping the mapping literal rather than "every `transitions` alias".
_SAE_SPLICE_TRANSITIONS_ALIASES: frozenset[str] = frozenset(
    {"base", "splice", "mean_ablation", "random_splice"}
)
#: Public (no leading underscore): `resolve.py::prepare_artifact_calls` reads it across the
#: module boundary, the same way it reads `LENS_TASK_WINDOWS_MARKER` -- static preflight has
#: no model or store yet to produce the `sae` alias and learn its real artifact id, so every
#: `units.artifact` below is this sentinel until a model and store exist.
SAE_SPLICE_ARTIFACT_MARKER = "pending-sae-splice-artifact"
#: `random_splice`'s own random-dictionary control seed (design decision 4): literal, not a
#: run parameter, so the control alias's artifact id depends only on the SAE it edits against,
#: never on an unstated seed the run happened to omit.
_SAE_SPLICE_RANDOM_SEED = 0


def with_sae_splice_entry_params(
    requires_artifacts: dict[str, Any], entry_params: dict[str, Any]
) -> dict[str, Any]:
    """Copy the run's own `sae_splice` mapping (`{sae, where}`, design decision 7) into
    `features/sae_splice`'s own aliases.

    `sae_splice["sae"]` (the same shape as the run's top-level `sae` mapping -- design
    decision 3) is merged key-by-key onto the `sae` alias, `with_sae_entry_params`'s own
    precedence, so `sae_splice` is self-contained: a run needs no separate top-level `sae`
    mapping to train the SAE these four aliases splice.

    Each of `base`, `splice`, `mean_ablation`, `random_splice` gets its own literal
    `interventions` list (never a shared default, guarding the failure mode "the aliases
    receiving the wrong interventions"):

    - `base`: none (`L_base`, design decision 7);
    - `splice`: `scale_units` with the SAE's own units, `a: 1, b: 0` (`L_splice`);
    - `mean_ablation`: `ablate` with `mode: mean` (`L_mean`);
    - `random_splice`: the same `scale_units` as `splice`, but with `units.randomize` set --
      the SAE's own random-dictionary control (design decision 4) -- the one structural
      difference between the two op dicts, guarding the failure mode "the control not using
      the random dictionary".

    Every `units.artifact` here is `SAE_SPLICE_ARTIFACT_MARKER`: the `sae` alias's real
    artifact id is not known at this static stage (no model or store), and is substituted by
    `resolve.py::prepare_artifact_calls` once both exist."""
    if _SAE_SPLICE_ENTRY_PARAM_KEY not in entry_params:
        return requires_artifacts
    sae_splice = entry_params[_SAE_SPLICE_ENTRY_PARAM_KEY]
    if not isinstance(sae_splice, dict) or "sae" not in sae_splice or "where" not in sae_splice:
        raise ValueError("run parameter 'sae_splice' must be a mapping with 'sae' and 'where'")
    sae_params = sae_splice["sae"]
    if not isinstance(sae_params, dict) or "site" not in sae_params:
        raise ValueError("run parameter 'sae_splice.sae' must be a mapping with 'site'")
    site = sae_params["site"]
    where = sae_splice["where"]

    splice_units = {"kind": "sae", "artifact": SAE_SPLICE_ARTIFACT_MARKER}
    random_units = {
        "kind": "sae",
        "artifact": SAE_SPLICE_ARTIFACT_MARKER,
        "randomize": {"seed": _SAE_SPLICE_RANDOM_SEED},
    }
    interventions_by_alias: dict[str, list[dict[str, Any]]] = {
        "base": [],
        "splice": [
            {
                "op": "scale_units",
                "site": site,
                "where": where,
                "units": splice_units,
                "a": 1.0,
                "b": 0.0,
            }
        ],
        "mean_ablation": [
            {"op": "ablate", "site": site, "where": where, "params": {"mode": "mean"}}
        ],
        "random_splice": [
            {
                "op": "scale_units",
                "site": site,
                "where": where,
                "units": random_units,
                "a": 1.0,
                "b": 0.0,
            }
        ],
    }

    merged: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        producer_name = entry.get("artifact", alias)
        if producer_name == "sae":
            entry.update(sae_params)
        elif alias in _SAE_SPLICE_TRANSITIONS_ALIASES and producer_name == "transitions":
            entry["interventions"] = interventions_by_alias[alias]
        merged[alias] = entry
    return merged


#: `exemplars` (`add-unit-exemplars` design.md decision 3): a run's own top-level `exemplars`
#: mapping (`{units, tokens?, aggregate?, k?, select?}`), projected into every alias whose
#: producer is `exemplars` -- `with_head_entry_params`'s own sibling, same precedence.
_EXEMPLARS_ENTRY_PARAM_KEY = "exemplars"


def with_exemplars_entry_params(
    requires_artifacts: dict[str, Any], entry_params: dict[str, Any]
) -> dict[str, Any]:
    """Copy the run's own `exemplars` mapping into every alias whose producer is `exemplars`
    (design decision 3), the same precedence `with_head_entry_params` gives its own `head`
    mapping: an alias's own entry, if any, is overridden key-by-key by the run-level mapping."""
    if _EXEMPLARS_ENTRY_PARAM_KEY not in entry_params:
        return requires_artifacts
    exemplars_params = entry_params[_EXEMPLARS_ENTRY_PARAM_KEY]
    if not isinstance(exemplars_params, dict) or not exemplars_params:
        raise ValueError("run parameter 'exemplars' must be a non-empty mapping")
    merged: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        if entry.get("artifact", alias) == "exemplars":
            entry.update(exemplars_params)
        merged[alias] = entry
    return merged


#: `interventions` (`add-interventions` design.md decision 6): a run's own top-level
#: parameter projected into every alias whose producer calls the model directly, the same way
#: `sites`/`tokens` reach every `activations` alias above. Ops and sources of the vocabulary
#: `core/model/interventions.py` implements; the model-calling producers of design decision 5.
_INTERVENTIONS_ENTRY_PARAM_KEY = "interventions"
_INTERVENTIONS_MODEL_CALLING_PRODUCERS: frozenset[str] = frozenset(
    {"latents", "activations", "transitions", "rollouts", "surprise", "head"}
)
_INTERVENTIONS_MODEL_BACKED_PLANS_MODES: frozenset[str] = frozenset({"closed_loop", "fixed_pool"})

#: Site-name prefixes preflight can classify without a model instance (design decision 3:
#: "Preflight infers the layout family from the name prefix"). `frame` here covers both
#: `frame_tokens` and `frame` layouts (the union of their allowed `where` values); `sequence`
#: covers both `sequence` and `sequence_flat` -- production (`core/model/interventions.py::
#: resolve_interventions`) re-checks against the model's own exact `Site.layout`.
_INTERVENTIONS_FRAME_PREFIXES: tuple[str, ...] = ("encoder.", "projector.")
_INTERVENTIONS_SEQUENCE_PREFIXES: tuple[str, ...] = ("predictor.", "action_encoder.")
_INTERVENTIONS_WHERE_BY_PREFIX_FAMILY: dict[str, frozenset[str]] = {
    "frame": frozenset({"all", "cls", "patches"}),
    "sequence": frozenset({"all", "last"}),
}

#: `jlens`'s own, narrower `where` restriction (`add-jacobian-lens` design.md decision 5;
#: spec.md "Jacobian lens source preflight"): `cls` on a token site, `last` on a sequence site
#: -- the single position `site_jacobians` itself reads (design.md decision 2), unlike a plain
#: `head`/`vector`/`random` source, which may edit `all`/`patches` too
#: (`_INTERVENTIONS_WHERE_BY_PREFIX_FAMILY` above).
_JLENS_WHERE_BY_PREFIX_FAMILY: dict[str, frozenset[str]] = {
    "frame": frozenset({"cls"}),
    "sequence": frozenset({"last"}),
}


def with_interventions_entry_params(
    requires_artifacts: dict[str, Any], entry_params: dict[str, Any]
) -> dict[str, Any]:
    """Copy the run's own `interventions` list into every alias whose producer calls the model
    directly -- `latents`, `activations`, `transitions`, `rollouts`, `surprise`, `head` -- and
    into a `plans` alias only when its own (already-merged) contract is model-backed (`mode`
    `closed_loop`/`fixed_pool`); a `plans` alias in `control` mode (the `oracle`/`random_policy`
    selectors) is left untouched, so its artifact id never changes (design decision 5: "Plans
    controls that never call the model are unaffected"). Call after `with_plans_entry_params`
    has merged each `plans` alias's own contract."""
    if _INTERVENTIONS_ENTRY_PARAM_KEY not in entry_params:
        return requires_artifacts
    interventions = entry_params[_INTERVENTIONS_ENTRY_PARAM_KEY]
    merged: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        producer_name = entry.get("artifact", alias)
        if producer_name in _INTERVENTIONS_MODEL_CALLING_PRODUCERS:
            entry["interventions"] = interventions
        elif producer_name == "plans":
            contract = entry.get("contract")
            mode = contract.get("mode") if isinstance(contract, dict) else None
            if mode in _INTERVENTIONS_MODEL_BACKED_PLANS_MODES:
                entry["interventions"] = interventions
        merged[alias] = entry
    return merged


def _interventions_prefix_family(site: str) -> str | None:
    if site.startswith(_INTERVENTIONS_FRAME_PREFIXES):
        return "frame"
    if site.startswith(_INTERVENTIONS_SEQUENCE_PREFIXES):
        return "sequence"
    return None


#: `lens` (`add-jacobian-lens` design.md decision 8): a run's own top-level parameter
#: `{sources, target}` projected into every `jacobian_lens` alias, and, when the run declares
#: no `sites`, into every `activations` alias too (`sites: sources + [target]`, `tokens:
#: cls`) -- the same precedence `with_source_entry_params` gives `source`, but conditioned on
#: `sites`' own absence rather than unconditional (spec.md "Lens parameters reach the
#: producers": "When the run declares `sites`, they SHALL contain every lens site").
_LENS_ENTRY_PARAM_KEY = "lens"
_LENS_PRODUCER = "jacobian_lens"

#: `lens.readout` (`add-jacobian-lens` design.md decision 4; `add-lens-goals` design.md
#: decision 5): `head` (the default) reads the target through a linear `head` artifact;
#: `prediction_loss` (target `predictor.out` only, task 4.3) reads the squared error against
#: the predicted frame's own actual latent and needs no head at all; `planning_cost` (also
#: `predictor.out` only) reads the planner's own cost, over `activations`/`jacobian_lens`
#: aliases running an `H`-step rollout under the plans task windows -- also no head.
_LENS_READOUTS: frozenset[str] = frozenset({"head", "prediction_loss", "planning_cost"})
_LENS_PREDICTION_LOSS_TARGET = "predictor.out"

#: `runner/resolve.py::prepare_artifact_calls` replaces this sentinel, on a `jacobian_lens`/
#: `activations` alias's own `task_windows` entry parameter, with the real plans task windows
#: (`_build_lens_task_window_kwargs`) -- `with_lens_entry_params`'s own marker for "resolve
#: this alias's task windows the same way `plans` resolves its own" (`add-lens-goals` design.md
#: decision 1), mirroring how a `plans` alias's own `contract` dict is replaced by real
#: objects in `_build_plans_kwargs`. Public (no leading underscore): `resolve.py` reads it
#: across the module boundary.
LENS_TASK_WINDOWS_MARKER = "pending"
#: The alias name every lens instrument's own `requires.yaml` gives its `head` artifact
#: (design.md decision 4: "Each instrument's requires.yaml declares readout: {artifact:
#: head}") -- dropped entirely from the resolved requirements under `readout:
#: prediction_loss`, so no head is trained (task 4.3).
_LENS_READOUT_ALIAS = "readout"
#: The activation site the `prediction_loss` readout needs beside the lens's own sources and
#: target (task 4.3: "the lens projection adds `projector.out` to activation sites") --
#: `instruments/_common/lenses.py::split_sources_and_target`'s own sibling constant.
_LENS_PREDICTION_LOSS_LATENT_SITE = "projector.out"

#: `head` defaults the `lens` projection sets on its own `readout` alias when the run declares
#: no `head` of its own (design.md decision 4: "With no run-level head, the lens projection
#: sets site: <target>, tokens: cls, benchmark: column:state, kind: linear; a run-level head
#: overrides it"). `with_head_entry_params` runs after this projection and overrides these
#: key-by-key with the run's own `head` mapping, so a partial `head` declaration still gets
#: whichever of these four keys it omits.
_LENS_HEAD_DEFAULT_TOKENS = "cls"
_LENS_HEAD_DEFAULT_BENCHMARK = "column:state"
_LENS_HEAD_DEFAULT_KIND = "linear"

#: `planning/goal_error_attribution`'s own `readout` head defaults (design.md decision 2: "By
#: default the projection sets the head alias to `site: projector.out`, `benchmark:
#: column:state` and `kind: linear`") -- set on its `readout` alias by `with_lens_entry_params`
#: (`own_head=True`, `_GOAL_ERROR_ATTRIBUTION` above) *regardless* of `lens.readout`, since this
#: head is never the lens's own readout head and must survive `planning_cost`'s "no head is
#: trained" branch, which this instrument's run always takes (design.md decision 3). Only the
#: site differs from `_LENS_HEAD_DEFAULT_*` above (`projector.out`, the space `ẑ_H`/`z_goal`
#: share, not the lens target `predictor.out`); `tokens`/`benchmark`/`kind` reuse the same
#: values as every other lens instrument's own head default.
_GOAL_ERROR_ATTRIBUTION_HEAD_SITE = "projector.out"


def _insert_before(sites: list[str], target: str, extra: str) -> list[str]:
    """`sites` with `extra` inserted immediately before `target` (or appended, when `target`
    is absent) -- keeps `target` the last entry, the convention
    `instruments/_common/lenses.py::split_sources_and_target` reads (task 4.3: adding
    `projector.out` must never be mistaken for adding another source)."""
    if extra in sites:
        return sites
    if target in sites:
        index = sites.index(target)
        return [*sites[:index], extra, *sites[index:]]
    return [*sites, extra]


def with_lens_entry_params(
    requires_artifacts: dict[str, Any],
    entry_params: dict[str, Any],
    *,
    own_head: bool = False,
) -> dict[str, Any]:
    """Copy the run's own `lens` mapping (`{sources, target, readout?}`) into every alias whose
    producer is `jacobian_lens`, as `sources`/`target`; and, only when the run declares no
    `sites` of its own, into every `activations` alias as `sites: sources + [target]`,
    `tokens: cls` (design.md decision 8). An alias's own `sources`/`target` entry, if any, is
    overridden by the run-level value, the same precedence every other `with_*_entry_params`
    projection gives its own parameter.

    `own_head` (task 2.1, design.md decision 2) is true for exactly one instrument today,
    `planning/goal_error_attribution` (`_GOAL_ERROR_ATTRIBUTION`, set by this function's one
    caller in `validate_static` below): its `readout` head is its *own*, reading a fixed site
    (`projector.out`, `_GOAL_ERROR_ATTRIBUTION_HEAD_SITE`) independent of `lens.target`, never
    the lens's own readout head `probing/jacobian_lens` trains. Under `own_head=True`, the
    `readout` alias is never dropped and always gets this instrument's own defaults
    (`site`/`tokens`/`benchmark`/`kind`), regardless of `lens.readout` -- this instrument's run
    always sets `readout: planning_cost` (design.md decision 3), the one value that otherwise
    drops the alias entirely below.

    `lens.readout` (default `"head"`, design.md decision 4; `add-lens-goals` design.md
    decision 5) additionally:

    - under `"head"`, sets `site`/`tokens`/`benchmark`/`kind` defaults on the alias whose
      producer is `head` (every lens instrument names it `readout`) when the run declares no
      overriding value of its own -- `with_head_entry_params`, called after this function,
      still overrides any of these four keys the run's own top-level `head` mapping names;
    - under `"prediction_loss"`, drops the `readout` alias entirely (no head is trained, task
      4.3) and adds `projector.out` to the activations `sites` -- inserted before `target`
      (`_insert_before`) whether `sites` is auto-projected here or was already declared by the
      run, so `target` stays the last requested site;
    - under `"planning_cost"`, also drops the `readout` alias (no head is trained, unless
      `own_head` is true) and, on every `jacobian_lens`/`activations` alias, sets `horizon`
      (the run's own `lens.horizon`, or `lens.contract`'s own `planner.horizon`) and
      `task_windows` to `LENS_TASK_WINDOWS_MARKER` -- `runner/resolve.py::
      prepare_artifact_calls` resolves the marker into the real plans task windows once
      `dataset`/`spec` exist (design.md decision 1), under this alias's own declared split.
      This never touches the `readout` alias itself (only `jacobian_lens`/`activations`
      producers), so an `own_head` instrument's own head activations stay ordinary dataset
      windows -- the lens projection never pushes `task_windows`/`horizon` into them."""
    if _LENS_ENTRY_PARAM_KEY not in entry_params:
        return requires_artifacts
    lens = entry_params[_LENS_ENTRY_PARAM_KEY]
    if not isinstance(lens, dict) or "sources" not in lens or "target" not in lens:
        raise ValueError("run parameter 'lens' must be a mapping with 'sources' and 'target'")
    sources = lens["sources"]
    target = lens["target"]
    readout = lens.get("readout", "head")
    prediction_loss = readout == "prediction_loss"
    planning_cost = readout == "planning_cost"
    project_activation_sites = "sites" not in entry_params

    activation_sites = [*sources, target] if isinstance(sources, (list, tuple)) else sources
    if prediction_loss and project_activation_sites and isinstance(activation_sites, list):
        activation_sites = _insert_before(
            activation_sites, target, _LENS_PREDICTION_LOSS_LATENT_SITE
        )
    elif prediction_loss and not project_activation_sites:
        declared_sites = list(entry_params["sites"])
        updated_sites = _insert_before(declared_sites, target, _LENS_PREDICTION_LOSS_LATENT_SITE)
        if updated_sites != declared_sites:
            entry_params["sites"] = updated_sites

    lens_horizon: Any = None
    lens_contract: Any = None
    lens_stride: Any = None
    if planning_cost:
        lens_contract = entry_params.get("contract")
        lens_stride = entry_params.get("stride", 1)
        contract_horizon = None
        if isinstance(lens_contract, dict):
            contract_horizon = lens_contract.get("planner", {}).get("horizon")
        lens_horizon = lens.get("horizon", contract_horizon)

    merged: dict[str, Any] = {}
    for alias, raw_entry in requires_artifacts.items():
        entry = dict(raw_entry or {})
        producer_name = entry.get("artifact", alias)
        if (
            (prediction_loss or planning_cost)
            and not own_head
            and alias == _LENS_READOUT_ALIAS
            and producer_name == "head"
        ):
            continue  # no head is trained under prediction_loss/planning_cost (task 4.3)
        if producer_name == _LENS_PRODUCER:
            entry["sources"] = list(sources) if isinstance(sources, (list, tuple)) else sources
            entry["target"] = target
        if producer_name == "activations" and project_activation_sites:
            entry["sites"] = activation_sites
            entry["tokens"] = "cls"
        if producer_name == "head" and readout == "head" and not own_head:
            entry.setdefault("site", target)
            entry.setdefault("tokens", _LENS_HEAD_DEFAULT_TOKENS)
            entry.setdefault("benchmark", _LENS_HEAD_DEFAULT_BENCHMARK)
            entry.setdefault("kind", _LENS_HEAD_DEFAULT_KIND)
        if own_head and producer_name == "head":
            # This instrument's own head (design.md decision 2): a fixed site of its own,
            # independent of `lens.target`/`lens.readout` -- set unconditionally, not only
            # under `readout: "head"`, since this instrument's run always declares `readout:
            # planning_cost` (design.md decision 3).
            entry.setdefault("site", _GOAL_ERROR_ATTRIBUTION_HEAD_SITE)
            entry.setdefault("tokens", _LENS_HEAD_DEFAULT_TOKENS)
            entry.setdefault("benchmark", _LENS_HEAD_DEFAULT_BENCHMARK)
            entry.setdefault("kind", _LENS_HEAD_DEFAULT_KIND)
        if planning_cost and producer_name in (_LENS_PRODUCER, "activations"):
            entry["horizon"] = lens_horizon
            entry["task_windows"] = LENS_TASK_WINDOWS_MARKER
            entry["contract"] = lens_contract
            entry["stride"] = lens_stride
            if producer_name == "activations":
                # `activations` under `task_windows` stores `goal_latent`/`rollout_latent`
                # instead of a benchmark/dataset-label `targets` column (design.md decision 3;
                # `activations.py::output_schema`'s own "activations task_windows does not
                # support targets") -- every lens instrument's own `requires.yaml` declares
                # `targets: [state]` unconditionally on its `train`/`test` aliases, so this drops
                # it here rather than asking three requires.yaml files to special-case
                # `planning_cost` themselves.
                entry.pop("targets", None)
        merged[alias] = entry
    return merged


#: `resolve.py::resolve_data`'s own special-case `DataRef` (design decision 9's own
#: `_SYNTHETIC_SOURCE_NAME`, a coincidentally identical but distinct string: this one is the
#: *reference* a run's own `dataset` field carries, not the composition source name
#: `_build_synthetic_composition` gives it internally). `resolve_data("synthetic", ...)`
#: always returns a `frameskip: 1` composition (`_build_synthetic_composition`'s own hardcoded
#: value), *regardless* of `model_frameskip` -- unlike every other `ref`, whose default
#: composition frameskip follows the composing model (`resolve_data`'s own docstring: "the
#: default composition uses it"). Duplicated here rather than imported, the same
#: `resolve.py` avoids importing back from `preflight.py`'s own convention.
_SYNTHETIC_DATASET_REF = "synthetic"


def _resolve_lens_frameskip(
    model_ref: Any, dataset_ref: Any, *, outputs_root: str | Path | None
) -> int:
    """The frameskip `_validate_planning_cost_horizon` checks `horizon` against (preflight
    fix, `add-lens-goals`, revised 2026-09-27 review fix): the *actual* composition frameskip
    `resolve_data` gives the pair `(model_ref, dataset_ref)`, exactly reproducing its own
    static branches without loading either:

    - `dataset_ref == "synthetic"` always composes at `frameskip: 1` (`_SYNTHETIC_DATASET_REF`),
      regardless of `model_ref` -- `resolve_data`'s own `_build_synthetic_composition` ignores
      `model_frameskip` entirely, so a `run:<id>` model's own training frameskip must not gate
      this check when the run's own dataset is the `synthetic` fixture (the mismatch a prior
      version of this function had: it read the model's own frameskip unconditionally, which a
      `run:<id>` model paired with `dataset: synthetic` could fail preflight against a bound the
      real composition would never hit).
    - Otherwise, a `run:<id>` model's own recorded training frameskip
      (`resolve_model_data_frameskip`, read from its `config.yaml` without loading weights --
      still before `resolve_model` loads the model itself) -- `resolve_data`'s own default
      composition follows it exactly when no explicit `spec` is given, which every real caller
      in this codebase does.
    - `1` for every other reference (`synthetic:...`, `random:...`, `backbone:...`) paired with
      any dataset other than `synthetic`: `resolve_data`'s own default composition falls back to
      `1` there too (no `model_frameskip` to follow), the one case this function cannot improve
      on without a schema for an explicit per-run composition frameskip, which does not exist
      today -- `core/artifacts/activations.py::build_task_window_batch`'s own per-window
      `horizon * frameskip <= offset` guard is the enforcement of last resort for that case
      (design.md decision 5).

    A `run:<id>` reference with no `outputs_root` to resolve against raises naming both, rather
    than silently falling back to `1` and passing a checkpoint trained at a higher frameskip."""
    if dataset_ref == _SYNTHETIC_DATASET_REF:
        return 1
    if not isinstance(model_ref, str) or not model_ref.startswith("run:"):
        return 1
    if outputs_root is None:
        raise ValueError(
            "lens readout 'planning_cost' needs 'outputs_root' to resolve model "
            f"{model_ref!r}'s own training frameskip"
        )
    frameskip = resolve_model_data_frameskip(model_ref, outputs_root=outputs_root)
    return frameskip if frameskip is not None else 1


def _validate_planning_cost_horizon(
    lens: dict[str, Any],
    entry_params: dict[str, Any],
    *,
    model_ref: Any = None,
    dataset_ref: Any = None,
    outputs_root: str | Path | None = None,
) -> None:
    """`lens.readout: planning_cost`'s own numeric preflight (`add-lens-goals` design.md
    decision 5; spec.md "Planning-cost preflight"), before any model loads: a run-level
    `contract` mapping (spec.md "Missing contract", naming `contract`) and `horizon *
    frameskip <= contract.task.goal_offset` (spec.md "Horizon past the goal", naming both
    values) -- `horizon` defaults to `contract.planner.horizon` (design.md decision 5).
    `frameskip` is the *actual composition's own* data frameskip (`_resolve_lens_frameskip`),
    mirroring `resolve_data`'s own static branches over `(model_ref, dataset_ref)` -- not a
    run-level `frameskip` parameter, which is not part of the run schema and previously
    defaulted to `1` unconditionally, silently passing a `run:<id>` model trained at a higher
    frameskip."""
    contract = entry_params.get("contract")
    if not isinstance(contract, dict):
        raise ValueError("lens readout 'planning_cost' needs a run-level 'contract'")
    try:
        contract_horizon = int(contract["planner"]["horizon"])
        goal_offset = int(contract["task"]["goal_offset"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"lens readout 'planning_cost' needs a valid contract: {exc}") from exc

    horizon = lens.get("horizon", contract_horizon)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError(f"lens 'horizon' must be a positive integer, got {horizon!r}")

    frameskip = _resolve_lens_frameskip(model_ref, dataset_ref, outputs_root=outputs_root)

    if horizon * frameskip > goal_offset:
        raise ValueError(
            f"lens horizon*frameskip ({horizon}*{frameskip}={horizon * frameskip}) exceeds "
            f"the contract's goal_offset ({goal_offset})"
        )


def validate_lens_declaration(
    entry_params: dict[str, Any],
    *,
    model_ref: Any = None,
    dataset_ref: Any = None,
    outputs_root: str | Path | None = None,
) -> None:
    """Static checks for a run's own top-level `lens` parameter (design.md decision 8; spec.md
    "Lens preflight"): a predict-stage source into an encode-stage target -- classified from
    each site's own name prefix, the same static trick `_interventions_prefix_family` already
    gives `validate_interventions_declaration`, so this raises before any model resolves
    (spec.md "Predictor source into an encoder target": "no model is resolved") -- and, when
    the run also declares `sites`, a lens site `sites` omits (spec.md "Inconsistent sites").
    An unknown `lens.readout`, and (spec.md "Wrong target", task 4.3) `readout:
    prediction_loss` naming a target other than `predictor.out`, both raise here too, before
    any model loads. A site this module cannot classify (neither prefix family) is left to the
    producer's own exact check against the resolved model's sites, exactly as an
    unclassifiable `interventions` site is. A no-op when no `lens` is declared."""
    if _LENS_ENTRY_PARAM_KEY not in entry_params:
        return
    lens = entry_params[_LENS_ENTRY_PARAM_KEY]
    if not isinstance(lens, dict):
        raise ValueError("run parameter 'lens' must be a mapping")
    sources = lens.get("sources")
    target = lens.get("target")
    if (
        not isinstance(sources, (list, tuple))
        or not sources
        or not all(isinstance(name, str) for name in sources)
    ):
        raise ValueError("lens 'sources' must be a non-empty list of site names")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("lens 'target' must be a non-empty site name")

    readout = lens.get("readout", "head")
    if readout not in _LENS_READOUTS:
        raise ValueError(f"lens 'readout' must be one of {sorted(_LENS_READOUTS)}, got {readout!r}")
    if readout in ("prediction_loss", "planning_cost") and target != _LENS_PREDICTION_LOSS_TARGET:
        raise ValueError(
            f"lens readout {readout!r} needs target {_LENS_PREDICTION_LOSS_TARGET!r}, "
            f"got {target!r}"
        )

    if readout == "planning_cost":
        _validate_planning_cost_horizon(
            lens,
            entry_params,
            model_ref=model_ref,
            dataset_ref=dataset_ref,
            outputs_root=outputs_root,
        )

    target_family = _interventions_prefix_family(target)
    if target_family == "frame":
        predict_sources = [
            name for name in sources if _interventions_prefix_family(name) == "sequence"
        ]
        if predict_sources:
            raise ValueError(
                f"lens target {target!r} is encode-stage but source(s) {predict_sources!r} "
                "are predict-stage"
            )

    sites = entry_params.get("sites")
    if sites is not None:
        missing = [name for name in (*sources, target) if name not in sites]
        if missing:
            raise ValueError(
                f"run declares 'sites' but it omits lens site(s) {missing!r}; sites must "
                "contain every lens site"
            )


def validate_lens_head_declaration(
    requires_artifacts: dict[str, Any], entry_params: dict[str, Any]
) -> None:
    """Past `with_lens_entry_params`'s own defaults and any run-level `head` override applied
    by `with_head_entry_params`: under `lens.readout: "head"` (the default), the resolved
    `head`-producer alias must declare `kind: linear` and `site` equal to the lens target
    (design.md decision 4: "Preflight requires kind: linear and site equal to the target") --
    both checked here, after every projection, before any model loads. A no-op when no `lens`
    is declared, or when `lens.readout` is `prediction_loss` (no head is trained then)."""
    if _LENS_ENTRY_PARAM_KEY not in entry_params:
        return
    lens = entry_params[_LENS_ENTRY_PARAM_KEY]
    if not isinstance(lens, dict) or lens.get("readout", "head") != "head":
        return
    target = lens.get("target")
    for alias, entry in requires_artifacts.items():
        if not isinstance(entry, dict) or entry.get("artifact", alias) != "head":
            continue
        kind = entry.get("kind")
        if kind is not None and kind != "linear":
            raise ValueError(f"lens head readout requires kind 'linear', got {kind!r}")
        site = entry.get("site")
        if site is not None and target is not None and site != target:
            raise ValueError(
                f"lens head readout requires site {target!r} (the lens target), got {site!r}"
            )


def validate_goal_error_attribution_declaration(
    instrument_key: str, entry_params: dict[str, Any]
) -> None:
    """`planning/goal_error_attribution`'s own run-level preflight (tasks.md 2.1, design.md
    decision 3): a run-level `contract` and `lens.readout: 'planning_cost'` are both required
    for this instrument specifically, before any model loads. `validate_lens_declaration`
    already requires a `contract` when `lens.readout` happens to be `planning_cost`
    (`_validate_planning_cost_horizon`), but a run that omits `lens` entirely, or gives it
    another readout, would otherwise pass that generic check silently -- this instrument's own
    `requires.yaml` needs `planning_cost` unconditionally (design.md decision 3: "The `lens`
    parameter (with `readout: planning_cost`) reaches `lens` and `test`"), so it is checked
    here regardless of what the run declares. A no-op for every other instrument."""
    if instrument_key != _GOAL_ERROR_ATTRIBUTION:
        return
    lens = entry_params.get(_LENS_ENTRY_PARAM_KEY)
    if not isinstance(lens, dict) or lens.get("readout") != "planning_cost":
        raise ValueError(
            f"{instrument_key} needs a run-level 'lens' with readout: 'planning_cost', "
            f"got {(lens.get('readout') if isinstance(lens, dict) else lens)!r}"
        )
    if not isinstance(entry_params.get("contract"), dict):
        raise ValueError(f"{instrument_key} needs a run-level 'contract'")


def validate_goal_error_attribution_head_declaration(
    instrument_key: str, requires_artifacts: dict[str, Any]
) -> None:
    """`planning/goal_error_attribution`'s own head-site preflight (tasks.md 2.1, design.md
    decision 2), past every projection (`with_lens_entry_params`'s own `own_head` defaults and
    any run-level `head` override applied by `with_head_entry_params`), before any model loads:
    the resolved `head`-producer alias must declare `kind: linear` and `site:
    'projector.out'` -- never the lens target, unlike `validate_lens_head_declaration`'s own
    "head site == lens target" rule, which this instrument's readout (`planning_cost`) never
    triggers (that function already no-ops off `readout: 'head'`) and which would be the wrong
    rule for this instrument's head regardless. A no-op for every other instrument."""
    if instrument_key != _GOAL_ERROR_ATTRIBUTION:
        return
    for alias, entry in requires_artifacts.items():
        if not isinstance(entry, dict) or entry.get("artifact", alias) != "head":
            continue
        kind = entry.get("kind")
        if kind is not None and kind != "linear":
            raise ValueError(f"{instrument_key} head readout requires kind 'linear', got {kind!r}")
        site = entry.get("site")
        if site is not None and site != _GOAL_ERROR_ATTRIBUTION_HEAD_SITE:
            raise ValueError(
                f"{instrument_key} head readout requires site "
                f"{_GOAL_ERROR_ATTRIBUTION_HEAD_SITE!r}, got {site!r}"
            )


def validate_interventions_declaration(
    interventions: Any, *, outputs_root: str | Path, model_ref: Any = None
) -> None:
    """Static checks for a declared `interventions` list (design decision 6): an unknown op, a
    `where` that cannot fit the site's layout family inferred from its name prefix, and a
    `head` source whose artifact id the store does not hold or is not linear -- every check
    raises `ValueError` before any model or dataset loads (spec.md "Preflight rejects
    malformed interventions"). A prefix this module cannot classify is left to production's own
    exact check (`core/model/interventions.py::resolve_interventions`), since the model alone
    knows its `Site.layout`.

    When `model_ref` names a backbone, its static site map (design decision 6) additionally
    rejects an unknown site and a read-only site's steering before any hook is registered,
    naming the steerable alternative (spec.md "Readable-only sites cannot be steered", first
    scenario) -- a model without a static map (`model_ref` is `None` or names anything else)
    keeps only the prefix-family check above, unchanged."""
    if not isinstance(interventions, (list, tuple)):
        raise ValueError("run parameter 'interventions' must be a list")
    store: ArtifactStore | None = None
    site_map = _model_static_site_map(model_ref)
    for raw_spec in interventions:
        if not isinstance(raw_spec, dict):
            raise ValueError(f"interventions entry must be a mapping, got {raw_spec!r}")
        op = raw_spec.get("op")
        if op not in INTERVENTION_OPS:
            raise ValueError(
                f"unknown intervention op {op!r}; ops must be one of {INTERVENTION_OPS}"
            )
        if op == "scale_units":
            # `head` units are refused before any model loads (`add-jspace` design decision
            # 5: "`head` is refused at preflight") -- a plain string check against the
            # declared spec, since which kinds are exact (`Units.component_is_exact`) is
            # otherwise known only after `resolve_units` builds them.
            units_spec = raw_spec.get("units")
            units_kind = units_spec.get("kind") if isinstance(units_spec, dict) else None
            if units_kind == "head":
                raise ValueError(
                    "interventions op 'scale_units' refuses units kind 'head': its reading is "
                    "not an exact decomposition onto its own atoms"
                )
        if op == "set_code":
            # The same two static checks as `scale_units` above (`add-sae` design decision 5),
            # plus a `times_max` check: only `sae` units (and not a `randomize`d one, whose
            # `code_max` is `None` -- `add-sae` design decision 4) carry a stored code maximum,
            # so a declared `times_max` against any other kind fails here, before any model or
            # artifact loads.
            units_spec = raw_spec.get("units")
            units_kind = units_spec.get("kind") if isinstance(units_spec, dict) else None
            if units_kind == "head":
                raise ValueError(
                    "interventions op 'set_code' refuses units kind 'head': its reading is not "
                    "an exact decomposition onto its own atoms"
                )
            values = raw_spec.get("values")
            if isinstance(values, dict):
                uses_times_max = any(
                    isinstance(value, dict) and "times_max" in value for value in values.values()
                )
                if uses_times_max:
                    is_randomized = isinstance(units_spec, dict) and bool(
                        units_spec.get("randomize")
                    )
                    if units_kind != "sae" or is_randomized:
                        raise ValueError(
                            "interventions op 'set_code' value 'times_max' needs units with a "
                            f"stored code maximum ('code_max'); units kind {units_kind!r} has "
                            "none"
                        )
        site = raw_spec.get("site")
        where = raw_spec.get("where")
        if isinstance(site, str):
            family = _interventions_prefix_family(site)
            allowed = _INTERVENTIONS_WHERE_BY_PREFIX_FAMILY.get(family) if family else None
            if allowed is not None and where not in allowed:
                raise ValueError(
                    f"site {site!r} has an unsupported 'where' {where!r} for its layout "
                    f"family; must be one of {sorted(allowed)}"
                )
            if site_map is not None:
                declared = site_map.get(site)
                if declared is None:
                    raise ValueError(f"unknown site {site!r}; declared sites: {sorted(site_map)}")
                if declared.read == "input":
                    raise ValueError(
                        f"site {site!r} is read-only and cannot be steered; steer "
                        f"{declared.steer_via!r} instead"
                    )
                if where == "cls" and not declared.cls:
                    raise ValueError(f"site {site!r} declares no CLS token for where='cls'")
        source = raw_spec.get("source")
        head_payload = source.get("head") if isinstance(source, dict) else None
        if isinstance(head_payload, dict):
            artifact_id = head_payload.get("artifact")
            if not isinstance(artifact_id, str) or not artifact_id.strip():
                raise ValueError("interventions 'head' source needs a non-empty 'artifact' id")
            if store is None:
                store = ArtifactStore(outputs_root)
            artifact = store.get(artifact_id)
            if artifact is None:
                raise ValueError(
                    f"interventions head source: artifact {artifact_id!r} not found in the store"
                )
            kind = artifact.meta.get("inputs", {}).get("kind")
            if kind != "linear":
                raise ValueError(
                    f"interventions head source: artifact {artifact_id!r} is not a linear "
                    f"head (kind={kind!r})"
                )
        jlens_payload = source.get("jlens") if isinstance(source, dict) else None
        if isinstance(jlens_payload, dict):
            lens_artifact_id = jlens_payload.get("artifact")
            head_artifact_id = jlens_payload.get("head")
            if not isinstance(lens_artifact_id, str) or not lens_artifact_id.strip():
                raise ValueError("interventions 'jlens' source needs a non-empty 'artifact' id")
            if not isinstance(head_artifact_id, str) or not head_artifact_id.strip():
                raise ValueError("interventions 'jlens' source needs a non-empty 'head' id")
            if store is None:
                store = ArtifactStore(outputs_root)
            lens_artifact = store.get(lens_artifact_id)
            if lens_artifact is None:
                raise ValueError(
                    f"interventions jlens source: lens artifact {lens_artifact_id!r} not found "
                    "in the store"
                )
            lens_sources = lens_artifact.meta.get("inputs", {}).get("sources", [])
            lens_target = lens_artifact.meta.get("inputs", {}).get("target")
            if isinstance(site, str) and site not in lens_sources:
                raise ValueError(
                    f"interventions jlens source: site {site!r} is not a source of lens "
                    f"{lens_artifact_id!r}; lens sources: {sorted(lens_sources)}"
                )
            head_artifact = store.get(head_artifact_id)
            if head_artifact is None:
                raise ValueError(
                    f"interventions jlens source: head artifact {head_artifact_id!r} not found "
                    "in the store"
                )
            head_kind = head_artifact.meta.get("inputs", {}).get("kind")
            if head_kind != "linear":
                raise ValueError(
                    f"interventions jlens source: head {head_artifact_id!r} is not a linear "
                    f"head (kind={head_kind!r})"
                )
            head_site = head_artifact.meta.get("inputs", {}).get("site")
            if head_site != lens_target:
                raise ValueError(
                    f"interventions jlens source: head {head_artifact_id!r} is on site "
                    f"{head_site!r}, which does not match lens {lens_artifact_id!r}'s own "
                    f"target {lens_target!r}"
                )
            if isinstance(site, str):
                family = _interventions_prefix_family(site)
                allowed = _JLENS_WHERE_BY_PREFIX_FAMILY.get(family) if family else None
                if allowed is not None and where not in allowed:
                    raise ValueError(
                        f"interventions jlens source at site {site!r} needs 'where' in "
                        f"{sorted(allowed)}, got {where!r}"
                    )
        inlp_payload = source.get("inlp") if isinstance(source, dict) else None
        if isinstance(inlp_payload, dict):
            # `set_readout`'s `inlp` source (`add-inlp` design.md decision 8): the artifact
            # exists, declares `inlp_site`, `rounds` (when given) is within its own round
            # count, and `target_angle` (when given) is refused unless that site's benchmark is
            # circular -- before any model loads (spec.md "Angle on a linear target").
            inlp_artifact_id = inlp_payload.get("artifact")
            if not isinstance(inlp_artifact_id, str) or not inlp_artifact_id.strip():
                raise ValueError("interventions 'inlp' source needs a non-empty 'artifact' id")
            inlp_site = inlp_payload.get("site")
            if not isinstance(inlp_site, str) or not inlp_site.strip():
                raise ValueError("interventions 'inlp' source needs a non-empty 'site'")
            if store is None:
                store = ArtifactStore(outputs_root)
            inlp_artifact = store.get(inlp_artifact_id)
            if inlp_artifact is None:
                raise ValueError(
                    f"interventions inlp source: artifact {inlp_artifact_id!r} not found in "
                    "the store"
                )
            site_meta = inlp_artifact.meta.get("sites", {}).get(inlp_site)
            if site_meta is None:
                raise ValueError(
                    f"interventions inlp source: site {inlp_site!r} is not in artifact "
                    f"{inlp_artifact_id!r}; artifact sites: "
                    f"{sorted(inlp_artifact.meta.get('sites', {}))}"
                )
            rounds = inlp_payload.get("rounds")
            if rounds is not None:
                n_rounds = len(inlp_artifact.arrays.get(f"rank.{inlp_site}", []))
                if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
                    raise ValueError(
                        f"interventions inlp source 'rounds' must be a positive int, got {rounds!r}"
                    )
                if rounds > n_rounds:
                    raise ValueError(
                        f"interventions inlp source: 'rounds' {rounds} exceeds artifact "
                        f"{inlp_artifact_id!r}'s own round count {n_rounds}"
                    )
            params = raw_spec.get("params")
            if (
                isinstance(params, dict)
                and "target_angle" in params
                and not site_meta.get("circular")
            ):
                benchmark = inlp_artifact.meta.get("inputs", {}).get("benchmark")
                raise ValueError(
                    "interventions inlp source: 'target_angle' needs a circular benchmark; "
                    f"artifact {inlp_artifact_id!r} site {inlp_site!r} benchmark "
                    f"{benchmark!r} is not circular"
                )


@dataclass(frozen=True)
class PlansDeclaration:
    """Pure plans inputs carried into later resource materialization."""

    env: str
    contract: EvaluationContract
    certification: CertificationContract
    mode: str
    selector: str
    stride: int


def validate_plans_declaration(
    *,
    env: Any,
    entry_params: dict[str, Any],
    static_mode: str | None = None,
    budget: Budget | None = None,
) -> PlansDeclaration:
    """Validate plans inputs without constructing an adapter or screening goal windows."""
    if not isinstance(env, str) or not env.strip():
        raise ValueError("plans declaration needs a non-empty env")
    if not isinstance(entry_params, dict):
        raise ValueError("plans declaration parameters must be a mapping")
    unknown = sorted(
        set(entry_params)
        - {"contract", "stride", "mode", "certification", _INTERVENTIONS_ENTRY_PARAM_KEY}
    )
    if unknown:
        raise ValueError(f"plans declaration has unknown parameter(s): {', '.join(unknown)}")

    payload = entry_params.get("contract")
    if not isinstance(payload, dict):
        raise ValueError("plans declaration needs a contract mapping")
    try:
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
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid plans contract: {exc}") from exc

    # Check the environment's declared capabilities against `contract.selector` from the
    # registered adapter *class* alone -- no adapter constructed, no row read, no environment
    # stepped (design decision 2). An `env` that names no registered adapter is left to
    # `worlds.py::build_adapter`'s own refusal once the manifest is loaded; this class-level
    # check runs only when `env` is already a resolvable adapter class.
    adapter_cls = ADAPTERS.get(env)
    if adapter_cls is not None:
        missing_capabilities = sorted(
            name
            for name in plans_env_requires(contract.selector)
            if not _adapter_class_declares(adapter_cls, name)
        )
        if missing_capabilities:
            raise ValueError(
                f"env {env!r} is missing required capability: {', '.join(missing_capabilities)}"
            )

    declared_mode = entry_params.get("mode", static_mode)
    if declared_mode is not None and declared_mode != contract.mode:
        raise ValueError(
            f"plans declaration mode {declared_mode!r} does not match contract mode "
            f"{contract.mode!r}"
        )
    stride = entry_params.get("stride", 1)
    if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
        raise ValueError("plans declaration stride must be a positive integer")

    effective_budget = budget or Budget()
    effective_contract = replace(
        contract,
        task=replace(
            contract.task,
            episodes=min(
                contract.task.episodes,
                effective_budget.n_windows,
                effective_budget.n_episodes,
            ),
        ),
    )
    effective_contract.validate()
    raw_certification = entry_params.get("certification")
    if raw_certification is None:
        certification = CertificationContract(uncertainty_seed=effective_contract.seed)
    else:
        certification = certification_contract_from_mapping(raw_certification)
    return PlansDeclaration(
        env=env,
        contract=effective_contract,
        certification=certification,
        mode=effective_contract.mode,
        selector=effective_contract.selector,
        stride=stride,
    )


#: `validate_auxiliary_declaration`'s accepted primary-model prefixes (design decision 7): a
#: trained `run:<id>` or a `backbone:<name>` recipe, either expanded the same way.
_AUXILIARY_PRIMARY_PREFIXES = ("run:", "backbone:")


@dataclass(frozen=True)
class AuxiliaryMember:
    """One validated link from a random model to a primary latent request."""

    alias: str
    split: str
    original_ref: str
    expanded_ref: str


@dataclass(frozen=True)
class AuxiliaryPair:
    """A canonical seed and its ordered train/test requests."""

    seed: int
    members: tuple[AuxiliaryMember, AuxiliaryMember]


def validate_auxiliary_declaration(
    params: dict[str, Any],
    *,
    primary_model: str | None,
    requires: dict[str, Any],
    measure: Callable[..., Any],
    default_split: str,
) -> tuple[AuxiliaryPair, ...]:
    """Normalize the complete auxiliary declaration without loading any resource.

    `primary_model` (design decision 7: "`validate_auxiliary_declaration` accepts a
    `backbone:` primary and expands each seed to `random:<seed>@backbone:<name>`") is a
    nonempty `run:<id>` or `backbone:<name>` reference; either expands the same way, through
    `f"random:{seed}@{primary_model}"` below (spec.md "Random-encoder pairs for a backbone
    primary")."""
    if "artifact_sets" not in params:
        return ()
    artifact_sets = params["artifact_sets"]
    if not isinstance(artifact_sets, dict):
        raise ValueError("auxiliary artifact_sets must be a mapping")
    if set(artifact_sets) != {"random_encoder_features"}:
        raise ValueError("auxiliary artifact_sets has an unsupported key")
    if "random_encoder_features" in params:
        raise ValueError("auxiliary random_encoder_features conflicts with raw feature input")
    if not isinstance(primary_model, str) or not any(
        primary_model.startswith(prefix) and primary_model[len(prefix) :].strip()
        for prefix in _AUXILIARY_PRIMARY_PREFIXES
    ):
        raise ValueError(
            "auxiliary random_encoder_features needs a nonempty run: or backbone: primary model"
        )
    parameters = inspect.signature(measure).parameters
    direct = parameters.get("random_encoder_features")
    accepts_keyword = direct is not None and direct.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    accepts_var_keyword = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    if not accepts_keyword and not accepts_var_keyword:
        raise ValueError("auxiliary consumer cannot bind random_encoder_features")
    pairs = artifact_sets["random_encoder_features"]
    if not isinstance(pairs, (list, tuple)) or len(pairs) != 3:
        raise ValueError(
            "auxiliary random_encoder_features must declare exactly three train/test pairs"
        )

    normalized: list[AuxiliaryPair] = []
    seen_seeds: set[int] = set()
    for pair_index, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(
                f"auxiliary random_encoder_features pair {pair_index} must contain train and test"
            )
        members: list[AuxiliaryMember] = []
        pair_seed: int | None = None
        pair_ref: str | None = None
        for position, raw in enumerate(pair):
            if not isinstance(raw, dict) or set(raw) != {"model", "alias", "split"}:
                raise ValueError(
                    f"auxiliary pair {pair_index} member {position} needs exactly "
                    "model, alias and split keys"
                )
            reference = raw["model"]
            if not isinstance(reference, str) or not reference.endswith("@primary"):
                raise ValueError(f"auxiliary pair {pair_index} model must use @primary")
            match = re.fullmatch(r"random:(0|[1-9][0-9]*)@primary", reference)
            if match is None:
                raise ValueError(
                    f"auxiliary pair {pair_index} seed must be canonical nonnegative decimal"
                )
            seed = int(match.group(1))
            if seed > 2**64 - 1:
                raise ValueError(
                    f"auxiliary pair {pair_index} seed exceeds torch manual_seed range"
                )
            if pair_seed is not None and (seed != pair_seed or reference != pair_ref):
                raise ValueError(f"auxiliary pair {pair_index} train/test model seeds must match")
            pair_seed, pair_ref = seed, reference
            expected_split = ("train", "test")[position]
            if raw["split"] != expected_split:
                raise ValueError(f"auxiliary pair {pair_index} split order must be train then test")
            alias = raw["alias"]
            if not isinstance(alias, str) or not alias.strip() or alias not in requires:
                raise ValueError(
                    f"auxiliary pair {pair_index} alias must name a primary requirement"
                )
            requirement = requires[alias]
            if not isinstance(requirement, dict) or requirement.get("artifact", alias) != "latents":
                raise ValueError(f"auxiliary alias {alias!r} must name a latents producer")
            if requirement.get("split", default_split) != expected_split:
                raise ValueError(
                    f"auxiliary alias {alias!r} split disagrees with its primary request"
                )
            members.append(
                AuxiliaryMember(
                    alias=alias,
                    split=expected_split,
                    original_ref=reference,
                    expanded_ref=f"random:{seed}@{primary_model}",
                )
            )
        assert pair_seed is not None
        if pair_seed in seen_seeds:
            raise ValueError(f"auxiliary random_encoder_features has duplicate seed {pair_seed}")
        seen_seeds.add(pair_seed)
        normalized.append(AuxiliaryPair(pair_seed, (members[0], members[1])))
    return tuple(normalized)


def _suite_entries(spec: RunModel) -> list[dict[str, Any]]:
    if isinstance(spec, InterpSuiteRun):
        return list(spec.instruments)
    if isinstance(spec, EvalSuiteRun):
        raw = spec.params.get("instruments", [])
        if not isinstance(raw, list):
            raise ValueError("suite params.instruments must be a list")
        return list(raw)
    return []


def _entry_params(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in raw.items() if key not in {"use", "controls", "certification"}
    }


def _merged_requirements(requires: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    return with_plans_entry_params(requires, params)


def _validate_reuse_reference(
    raw: Any, *, instrument_key: str, load_metrics: Callable[..., dict[str, Any]]
) -> None:
    if not isinstance(raw, str) or not raw.startswith("run:") or raw == "run:":
        raise ValueError(
            f"suite instrument {instrument_key!r} use must be an explicit non-empty "
            "run:<id> reference"
        )
    run_id = raw.removeprefix("run:")
    metrics = load_metrics(run_id)
    if instrument_key not in metrics:
        raise ValueError(f"use: {raw!r} does not name a run of instrument {instrument_key!r}")


def _validate_plans_entries(spec: RunModel, requires: dict[str, Any], *, budget: Budget) -> None:
    for raw_alias, raw_entry in requires.items():
        entry = dict(raw_entry or {})
        producer_name = entry.get("artifact", raw_alias)
        if producer_name == "plans":
            validate_plans_declaration(
                env=getattr(spec, "env", None),
                entry_params={
                    key: value
                    for key, value in entry.items()
                    if key not in {"artifact", "selector"}
                },
                static_mode=entry.get("mode"),
                budget=budget,
            )


def transformed_pairs_env_id(env: str | None, dataset_ref: str | None) -> str | None:
    """The registered `env_id` a `transformed_pairs` alias transforms frames with: the run's
    own `env` when it names a registered adapter, else the single `env_id` every composition
    source's manifest records. `None` when neither is known yet (no dataset declared)."""
    if env in ADAPTERS:
        return env
    sources = peek_dataset_env_ids(dataset_ref) if dataset_ref else ()
    env_ids = {env_id for _dataset_id, env_id in sources}
    if not env_ids:
        return None
    if len(env_ids) != 1 or None in env_ids:
        raise ValueError(
            "transformed_pairs needs every composition source to share one recorded env_id; "
            f"sources: {dict(sources)}"
        )
    (env_id,) = env_ids
    return env_id


def validate_transformed_pairs_declaration(
    *, env: str | None, dataset_ref: str | None, entry_params: dict[str, Any]
) -> None:
    """Refuse a `transformed_pairs` alias whose transform is unknown, or whose world's
    registered adapter class lacks the capability the transform needs, before any model
    loads (spec.md "World without the symmetry")."""
    transform = entry_params.get("transform", "quarter_turn")
    if transform not in TRANSFORM_ENV_REQUIRES:
        raise ValueError(
            f"transformed_pairs transform must be one of {sorted(TRANSFORM_ENV_REQUIRES)}, "
            f"got {transform!r}"
        )
    env_id = transformed_pairs_env_id(env, dataset_ref)
    if env_id is None:
        return
    adapter_cls = ADAPTERS.get(env_id)
    if adapter_cls is None:
        raise ValueError(
            f"transformed_pairs: env_id {env_id!r} names no registered adapter "
            f"(registered: {sorted(ADAPTERS)})"
        )
    missing = [
        name
        for name in sorted(TRANSFORM_ENV_REQUIRES[transform])
        if not _adapter_class_declares(adapter_cls, name)
    ]
    if missing:
        raise ValueError(f"env {env_id!r} is missing required capability: {', '.join(missing)}")


def _validate_transformed_pairs_entries(spec: RunModel, requires: dict[str, Any]) -> None:
    for raw_alias, raw_entry in requires.items():
        entry = dict(raw_entry or {})
        if entry.get("artifact", raw_alias) == "transformed_pairs":
            validate_transformed_pairs_declaration(
                env=getattr(spec, "env", None),
                dataset_ref=getattr(spec, "dataset", None),
                entry_params=entry,
            )


def _prepare_static_artifact_calls(
    requires: dict[str, Any], *, budget: Budget, env: str | None
) -> None:
    """Validate lookup, descriptors and signatures without constructing a store or resources."""
    prepare_artifact_calls(
        requires,
        store=None,
        model=None,
        identity={},
        dataset=None,  # type: ignore[arg-type]
        spec=None,  # type: ignore[arg-type]
        budget=budget,
        split="test",
        seed=0,
        device=torch.device("cpu"),
        env=env,
        bridge_plans=False,
    )


def _validate_backbone_site_requests(requires: dict[str, Any], *, model_ref: Any) -> None:
    """Static checks for a requested backbone site declared on an `activations` or `head`
    alias: an unknown site name, and `tokens: cls` at a site that declares no CLS token
    (design decision 6: "Static site maps"; spec.md "The site map derives from the recipe" and
    "Token reduction and positions respect the declared prefix", first scenario). A no-op when
    `model_ref` names no backbone (`_model_static_site_map` returns `None`), so every existing
    prefix-family check elsewhere in this module keeps applying unchanged for other models."""
    site_map = _model_static_site_map(model_ref)
    if site_map is None:
        return
    for alias, raw_entry in requires.items():
        entry = dict(raw_entry or {})
        producer_name = entry.get("artifact", alias)
        if producer_name == "activations":
            sites = entry.get("sites") or []
            tokens = entry.get("tokens")
        elif producer_name == "head":
            declared_site = entry.get("site")
            sites = [declared_site] if isinstance(declared_site, str) else []
            tokens = entry.get("tokens")
        else:
            continue
        for site in sites:
            if not isinstance(site, str):
                continue
            declared = site_map.get(site)
            if declared is None:
                raise ValueError(
                    f"alias {alias!r} names unknown site {site!r}; declared sites: "
                    f"{sorted(site_map)}"
                )
            if tokens == "cls" and not declared.cls:
                raise ValueError(
                    f"alias {alias!r} names tokens='cls' at site {site!r}, which declares no "
                    "CLS token"
                )


def validate_model_ref(model_ref: Any) -> None:
    """Validate static model reference syntax before any network, dataset, or model load."""
    if isinstance(model_ref, str) and model_ref.startswith("hf:"):
        parse_hf_model_ref(model_ref)


def _validate_artifact_run_static(
    spec: RunModel, *, budget: Budget, outputs_root: str | Path
) -> None:
    validate_model_ref(getattr(spec, "model", None))
    artifact = getattr(spec, "artifact", None)
    if not isinstance(artifact, str) or not artifact.strip():
        raise ValueError("ArtifactRun.artifact must name a non-empty artifact producer")
    requires = {artifact: dict(spec.params)}
    requires = with_derived_targets_entry_params(
        requires, dict(spec.params), dataset_ref=getattr(spec, "dataset", None)
    )
    if _INTERVENTIONS_ENTRY_PARAM_KEY in spec.params:
        validate_interventions_declaration(
            spec.params[_INTERVENTIONS_ENTRY_PARAM_KEY],
            outputs_root=outputs_root,
            model_ref=getattr(spec, "model", None),
        )
    _validate_backbone_site_requests(requires, model_ref=getattr(spec, "model", None))
    validate_view_declaration(
        requires,
        view=spec.params.get(_VIEW_ENTRY_PARAM_KEY),
        model_ref=getattr(spec, "model", None),
    )
    validate_source_declaration(requires, default_split=getattr(spec, "split", None) or "test")
    _validate_plans_entries(spec, requires, budget=budget)
    _validate_transformed_pairs_entries(spec, requires)
    _prepare_static_artifact_calls(requires, budget=budget, env=getattr(spec, "env", None))


def validate_static(
    spec: RunModel,
    *,
    instruments: dict[str, InstrumentSpec],
    outputs_root: str | Path,
    budget: Budget,
    mode: str,
    load_metrics: Callable[..., dict[str, Any]],
) -> None:
    """Reject declarations and producer signature errors before model/data loading."""
    validate_model_ref(getattr(spec, "model", None))
    if spec.kind == "artifact":
        _validate_artifact_run_static(spec, budget=budget, outputs_root=outputs_root)
        return
    if spec.kind == "instrument":
        key = spec.instrument
        if not isinstance(key, str) or not key.strip():
            raise ValueError("InstrumentRun.instrument must be a non-empty instrument name")
        if key not in instruments:
            raise ValueError(f"unknown instrument: {key!r}")
        instrument = prepare_instrument_scope(instruments[key], dict(spec.params))
        params = dict(spec.params)
        validate_auxiliary_declaration(
            params,
            primary_model=spec.model,
            requires=instrument.requires.get("artifacts", {}),
            measure=instrument.measure,
            default_split=getattr(spec, "split", None) or "test",
        )
        entries = [(key, params, instrument)]
    elif spec.kind == "suite":
        entries = []
        for raw in _suite_entries(spec):
            if not isinstance(raw, dict) or len(raw) != 1:
                raise ValueError("each suite instrument entry must contain exactly one name")
            instrument_key, raw_params = next(iter(raw.items()))
            if not isinstance(instrument_key, str) or not instrument_key.strip():
                raise ValueError("suite instrument names must be non-empty strings")
            if instrument_key not in instruments:
                raise ValueError(f"unknown instrument: {instrument_key!r}")
            if not isinstance(raw_params, dict):
                raise ValueError(
                    f"suite instrument {instrument_key!r} parameters must be a mapping"
                )
            params = dict(raw_params)
            instrument = prepare_instrument_scope(instruments[instrument_key], params)
            validate_auxiliary_declaration(
                params,
                primary_model=spec.model,
                requires=instrument.requires.get("artifacts", {}),
                measure=instruments[instrument_key].measure,
                default_split="test",
            )
            if "use" in params:
                _validate_reuse_reference(
                    params["use"], instrument_key=instrument_key, load_metrics=load_metrics
                )
            entries.append((instrument_key, params, instrument))
    else:
        return

    # Signature checks use inert declarations. Device is pinned to CPU so static validation
    # never probes or initializes a hardware backend; the one exception is `interventions`'
    # own `head` source, which the store's `get` answers read-only, needing no model
    # (design decision 6).
    for _instrument_key, params, instrument in entries:
        if "use" in params:
            continue
        entry_params = _entry_params(params)
        if _INTERVENTIONS_ENTRY_PARAM_KEY in entry_params:
            validate_interventions_declaration(
                entry_params[_INTERVENTIONS_ENTRY_PARAM_KEY],
                outputs_root=outputs_root,
                model_ref=spec.model,
            )
        validate_lens_declaration(
            entry_params,
            model_ref=spec.model,
            dataset_ref=spec.dataset,
            outputs_root=outputs_root,
        )
        own_head = _instrument_key == _GOAL_ERROR_ATTRIBUTION
        validate_goal_error_attribution_declaration(_instrument_key, entry_params)
        requires = with_plans_entry_params(instrument.requires.get("artifacts", {}), entry_params)
        requires = with_lens_entry_params(requires, entry_params, own_head=own_head)
        requires = with_activations_entry_params(requires, entry_params)
        requires = with_head_entry_params(requires, entry_params)
        requires = with_inlp_entry_params(requires, entry_params)
        requires = with_derived_targets_entry_params(
            requires, entry_params, dataset_ref=spec.dataset
        )
        requires = with_sae_entry_params(requires, entry_params)
        requires = with_sae_splice_entry_params(requires, entry_params)
        requires = with_exemplars_entry_params(requires, entry_params)
        validate_lens_head_declaration(requires, entry_params)
        validate_goal_error_attribution_head_declaration(_instrument_key, requires)
        requires = with_interventions_entry_params(requires, entry_params)
        requires = with_source_entry_params(requires, entry_params)
        requires = with_view_entry_params(requires, entry_params)
        _validate_backbone_site_requests(requires, model_ref=spec.model)
        validate_view_declaration(
            requires, view=entry_params.get(_VIEW_ENTRY_PARAM_KEY), model_ref=spec.model
        )
        validate_source_declaration(requires, default_split=getattr(spec, "split", None) or "test")
        validate_inlp_declaration(requires)
        # spec.md "Benchmark runs need no dataset or environment", "Window alias without a
        # dataset": a run whose every alias is benchmark-sourced needs no `dataset` at all; a
        # run with any other alias still does, and the rejection names it, here at preflight,
        # before any model or dataset loads (design decision 6). Skipped for a member that
        # `check_requirements` will itself skip before any producer runs -- a simulator
        # instrument in `mode: logs` -- so a dataset-free suite with such a member (this
        # module's own static boundary knows nothing else about eventual capability skips,
        # which need a resolved model) is not rejected for a dataset it will never need.
        if not (instrument.requires.get("simulator") and mode == "logs"):
            needs_dataset = aliases_needing_dataset(requires)
            if needs_dataset and not getattr(spec, "dataset", None):
                raise ValueError(
                    f"instrument {_instrument_key!r} needs a dataset for alias(es) "
                    f"{', '.join(needs_dataset)}, but the run names none"
                )
        # A suite or instrument member never aborts over an unsupported oracle control alias
        # (design decision 2); the pruned alias's own unmet capability is recorded on the
        # member's metrics by `run.py`, not raised here.
        requires, _unmet_requirements = prune_unsupported_oracle_control(
            requires, env=getattr(spec, "env", None)
        )
        _validate_plans_entries(spec, requires, budget=budget)
        _validate_transformed_pairs_entries(spec, requires)
        _prepare_static_artifact_calls(requires, budget=budget, env=getattr(spec, "env", None))
        declarations = prepare_artifact_declarations(
            requires, budget=budget, env=getattr(spec, "env", None)
        )
        # Import lazily to avoid the runner/preflight module cycle at collection time.
        from worldmodel_dx.core.runner.run import _validate_member_bindings

        _validate_member_bindings(
            instrument,
            requires,
            entry_params,
            output_schemas={alias: schema for alias, _producer, schema in declarations},
        )
