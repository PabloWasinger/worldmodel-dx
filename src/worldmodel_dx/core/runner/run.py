"""Run resolved declarations, persist their metrics, and maintain study relationships.

All run kinds dispatch through ``run_resolved``. Studies preflight their complete suite
matrix before compute, execute each child through ``run_suite``, and publish one parent
outcome with a manifest of completed children and failures.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

import imageio.v3 as iio
import numpy as np
import yaml

import worldmodel_dx.instruments as _instruments_pkg
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.data.composition import CombinedDataset
from worldmodel_dx.core.runner.preflight import (
    AuxiliaryPair,
    aliases_needing_dataset,
    prepare_instrument_scope,
    prune_unsupported_oracle_control,
    validate_auxiliary_declaration,
    validate_static,
    with_activations_entry_params,
    with_derived_targets_entry_params,
    with_exemplars_entry_params,
    with_head_entry_params,
    with_inlp_entry_params,
    with_interventions_entry_params,
    with_lens_entry_params,
    with_plans_entry_params,
    with_sae_entry_params,
    with_sae_splice_entry_params,
    with_source_entry_params,
    with_view_entry_params,
)
from worldmodel_dx.core.runner.registry import InstrumentSpec, discover
from worldmodel_dx.core.runner.resolve import (
    check_requirements,
    labels_available,
    prepare_artifact_calls,
    prepare_artifact_declarations,
    resolve_artifacts,
    resolve_data,
    resolve_model,
    resolve_model_data_frameskip,
)
from worldmodel_dx.core.runner.schema import (
    Budget,
    EvalSuiteRun,
    InterpSuiteRun,
    Mode,
    RunModel,
    StudyRun,
    parse_run,
)
from worldmodel_dx.core.runs.index import (
    append_to_index,
    find_run,
    make_run_dir,
    query_runs,
)
from worldmodel_dx.core.runs.provenance import collect_provenance, write_provenance
from worldmodel_dx.core.runs.records import RunKind, RunRecord

#: Suite-entry keys that are structural to the suite schema, never forwarded to `measure`
#: or a control as an entry parameter (design decision 6: "the suite entry's parameters
#: (minus use)"): `use` names a run to reuse (handled by `run_suite` before dispatch ever
#: sees the entry), and `controls` is `InterpSuiteRun`'s own free-form list of the controls
#: an interp suite cites for promotion (schema.py's `instruments: list[dict[str, Any]]`
#: carries it verbatim) -- decision 7 already runs every control `controls.py` defines, so
#: this field documents intent for a reader/`report.py`, it does not select what runs.
_SUITE_ENTRY_RESERVED_KEYS = frozenset({"use", "controls"})

#: `add-lens-diagnosis` tasks.md 2.1 (`preflight.py::_GOAL_ERROR_ATTRIBUTION`, not imported: the
#: same literal-string precedent this module's own `"planning/certified_success"` check above
#: already sets): the one instrument whose `readout` head is its own, not the lens's --
#: `_with_plans_entry_params`'s `own_head` keeps its head alias under `readout: planning_cost`.
_GOAL_ERROR_ATTRIBUTION = "planning/goal_error_attribution"

#: The split every suite resolves its own instrument entries against (module docstring,
#: task 4.1 judgment call 4): neither `EvalSuiteRun` nor `InterpSuiteRun` declares a `split`
#: field yet.
_SUITE_SPLIT = "test"


def _is_recorded_model_reference(ref: str | None) -> bool:
    """Whether `ref` names a model whose provenance an `inputs` entry must record, alongside
    the run's own artifacts: a prior run (`run:<id>`), a HuggingFace checkpoint
    (`hf:<repo_id>[@<revision>]`), or a backbone (`backbone:<name>` or
    `random:<seed>@backbone:<name>`). A plain dataset-model alias (`synthetic:...`) carries
    no separate identity to cite here; its content already enters the artifact hash
    `resolve_artifacts` records."""
    if ref is None:
        return False
    return (
        ref.startswith("run:")
        or ref.startswith("hf:")
        or ref.startswith("backbone:")
        or "@backbone:" in ref
    )


#: An entry's own producer-only parameters (`port-planning-instruments` task 4.2): `contract`
#: (a nested mapping shaped like `EvaluationContract.to_dict()`) and `stride` (the goal-window
#: screening stride) reach `resolve_artifacts`' own `plans` bridge (`resolve.py::
#: _build_plans_kwargs`, `_with_plans_entry_params` below), never `measure`, which declares
#: neither -- `_measure_instrument` strips both before every `measure` dispatch, the same
#: shape `_SUITE_ENTRY_RESERVED_KEYS` already gives the suite schema's own structural keys,
#: scoped to the producer side instead. The runner derives each declared control alias's
#: contract before production; pure controls receive only the resulting arrays. `sites` and
#: `tokens` (`add-model-sites` design.md decision 7) join this set for the same reason: they
#: reach every `activations` alias through `_with_plans_entry_params`'s own
#: `with_activations_entry_params` projection, never `measure`, which reads the resulting
#: `act.<site>` arrays instead. `head` (`add-site-heads` design.md decision 7) joins it too:
#: it reaches every `head` alias through `_with_plans_entry_params`'s own
#: `with_head_entry_params` projection, never `measure`, which reads the resulting head
#: arrays (`param.vector`, `test_pred`, ...) instead. `source` (`add-benchmarks` design.md
#: decision 6) joins it the same way: it reaches every alias whose producer is `activations`
#: or `head` through `with_source_entry_params`, never `measure`. `view` (`add-input-views`
#: design.md decision 8) joins it too: it reaches every `latents`/`activations`/`head` alias
#: through `with_view_entry_params`, never `measure`, which reads the resulting `slot_frames`-
#: aligned arrays instead. `lens` (`add-jacobian-lens` design.md decision 8) joins it too: it
#: reaches every `jacobian_lens` alias, and every `activations` alias when `sites` is absent,
#: through `with_lens_entry_params`, never `measure`, which reads the resulting `jacobian.
#: <source>`/`act.<site>` arrays instead. `sae_splice` (`add-sae` design.md decision 7) joins
#: it too: it reaches the `sae` alias and `features/sae_splice`'s own four `transitions`
#: aliases through `with_sae_splice_entry_params`, never `measure`, which reads the resulting
#: `<alias>_real` arrays instead.
_PRODUCER_ONLY_PARAM_KEYS = frozenset(
    {
        "contract",
        "stride",
        "certification",
        "sites",
        "tokens",
        "head",
        "inlp",
        "interventions",
        "source",
        "view",
        "lens",
        "exemplars",
        "sae_splice",
        "derived_targets",
    }
)

METRICS_FILENAME = "metrics.json"


def _with_plans_entry_params(
    requires_artifacts: dict[str, Any],
    entry_params: dict[str, Any],
    *,
    own_head: bool = False,
    dataset_ref: str | None = None,
) -> dict[str, Any]:
    """Delegate alias-specific contract projection to the shared preflight rule, then project
    `sites`/`tokens` (design decision 7) into every `activations`/`inlp` alias the same way
    (`add-inlp` design decision 1), then `head` (`add-site-heads` design decision 7) into every
    `head` alias, then `inlp` (`add-inlp` design decision 1) into every `inlp` alias, then each
    resolved `derived_targets` entry (`add-derived-targets` design decision 3) onto every
    `head`/`inlp` alias naming it as `derived:<name>`, then `sae` (`add-sae` design decision 3)
    into every `sae` alias, then `sae_splice` (`add-sae` design decision 7) into
    `features/sae_splice`'s own aliases, then `interventions` (`add-interventions` design
    decision 6) into every model-calling alias, then `source` (`add-benchmarks` design decision
    6) into every `activations`/`head` alias, then `view` (`add-input-views` design decision 8)
    into every `latents`/`activations`/`head` alias, then `lens` (`add-jacobian-lens` design
    decision 8) into every `jacobian_lens` alias and, when `sites` is absent, every
    `activations` alias too -- last, so its own `plans`-alias projection can see each alias's
    already-merged contract, and `lens`'s own conditional `activations` projection can see
    whether `sites` was declared.

    `own_head` (`add-lens-diagnosis` tasks.md 2.1) is forwarded to `with_lens_entry_params`
    verbatim -- true only for `planning/goal_error_attribution` (`run_instrument`'s own caller
    below, keyed on `spec.instrument`, the same literal-string precedent `run_resolved`'s own
    `"planning/certified_success"` check already sets), whose `readout` head is its own, not
    the lens's. `dataset_ref` (the run's own `spec.dataset`) is forwarded to
    `with_derived_targets_entry_params` verbatim -- the composition its resolved
    `derived_targets` mapping reads columns against."""
    projected = with_plans_entry_params(requires_artifacts, entry_params)
    projected = with_lens_entry_params(projected, entry_params, own_head=own_head)
    projected = with_activations_entry_params(projected, entry_params)
    projected = with_head_entry_params(projected, entry_params)
    projected = with_inlp_entry_params(projected, entry_params)
    projected = with_derived_targets_entry_params(projected, entry_params, dataset_ref=dataset_ref)
    projected = with_sae_entry_params(projected, entry_params)
    projected = with_sae_splice_entry_params(projected, entry_params)
    projected = with_exemplars_entry_params(projected, entry_params)
    projected = with_interventions_entry_params(projected, entry_params)
    projected = with_source_entry_params(projected, entry_params)
    return with_view_entry_params(projected, entry_params)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _repo_instruments_root() -> Path:
    return Path(_instruments_pkg.__file__).parent


def _discover_instruments(instruments_root: str | Path | None) -> dict[str, InstrumentSpec]:
    """The repository's own `instruments/` plus `instruments_root` when given, merged (a
    later root's entries win on a name collision)."""
    found = dict(discover(_repo_instruments_root()))
    if instruments_root is not None:
        found.update(discover(instruments_root))
    return found


def _write_metrics(run_dir: Path, metrics: dict[str, Any]) -> None:
    (run_dir / METRICS_FILENAME).write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


#: Directory the runner writes instrument figures under, inside the run directory (design
#: decision 4: "figures/<family>/<instrument>/<name>.png").
_FIGURES_DIRNAME = "figures"


def _pop_instrument_figures(
    instrument_key: str, result: dict[str, Any], run_dir: Path
) -> dict[str, Any]:
    """Pop a top-level `figures` mapping of name -> uint8 `(H, W, 3)` array from an
    instrument's primary metrics entry (design decision 4), write each array as a PNG at
    `figures/<family>/<instrument>/<name>.png` inside `run_dir`, and replace the mapping with
    `{name: relative_path}` so pixels never reach `metrics.json`. A value that is not a uint8
    `(H, W, 3)` array raises, naming `instrument_key` and the figure, before anything is
    written -- called before `_write_metrics` so a run whose figures fail leaves no
    `metrics.json`. Controls are never passed to this function: only the primary result is
    checked for a top-level `figures` key."""
    if "figures" not in result:
        return result
    result = dict(result)
    figures = result.pop("figures")
    if not isinstance(figures, dict):
        raise ValueError(f"{instrument_key}'s figures must be a mapping of name to array")
    family, _, name = instrument_key.partition("/")
    written: dict[str, str] = {}
    for figure_name, array in figures.items():
        if (
            not isinstance(array, np.ndarray)
            or array.dtype != np.uint8
            or array.ndim != 3
            or array.shape[2] != 3
        ):
            raise ValueError(
                f"{instrument_key}'s figure {figure_name!r} must be a uint8 (H, W, 3) array"
            )
        relative_path = Path(_FIGURES_DIRNAME) / family / name / f"{figure_name}.png"
        absolute_path = run_dir / relative_path
        absolute_path.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(absolute_path, array)
        written[figure_name] = relative_path.as_posix()
    result["figures"] = written
    return result


def _effective_execution(
    spec: RunModel,
    *,
    mode: Mode | None,
    budget: Budget | None,
) -> tuple[Mode, Budget]:
    """Resolve API overrides over the typed YAML values, then over schema defaults."""
    effective_mode = spec.mode if mode is None else mode
    if effective_mode not in ("sim", "logs"):
        raise ValueError(f"mode must be 'sim' or 'logs', got {effective_mode!r}")
    return effective_mode, spec.budget if budget is None else budget


def _artifact_realization(artifacts: dict[str, Artifact]) -> dict[str, Any]:
    """Summarize realized work from stored arrays and semantic metadata."""
    realized: dict[str, Any] = {}
    for alias, artifact in artifacts.items():
        arrays = artifact.arrays
        row_array = next(
            (
                arrays[name]
                for name in (
                    "window_indices",
                    "window_episodes",
                    "transition_episodes",
                    "predicted",
                    "real",
                    "latents",
                    "episodes.episode_ids",
                )
                if name in arrays and np.asarray(arrays[name]).ndim >= 1
            ),
            None,
        )
        rows = int(np.asarray(row_array).shape[0]) if row_array is not None else 0
        episode_array = next(
            (
                arrays[name]
                for name in arrays
                if name.endswith("_episodes") or name == "episodes.episode_ids"
            ),
            None,
        )
        episodes = (
            int(np.unique(np.asarray(episode_array)).size) if episode_array is not None else None
        )
        horizons = artifact.meta.get("n_horizons")
        if horizons is None:
            prediction = arrays.get("predicted")
            if prediction is not None and np.asarray(prediction).ndim >= 2:
                horizons = int(np.asarray(prediction).shape[1])
        realized[alias] = {
            "cache_status": artifact.cache_status,
            "rows": rows,
            "episodes": episodes,
            "horizons": None if horizons is None else int(horizons),
        }
    return realized


def _write_execution_config(
    run_dir: Path,
    spec: RunModel,
    *,
    mode: Mode,
    budget: Budget,
    realized: dict[str, Any],
    skips: dict[str, str] | None = None,
    requested_mode: Mode | None = None,
    requested_budget: Budget | None = None,
) -> Path:
    """Persist requested and effective controls, including the YAML source values."""
    requested_mode = spec.mode if requested_mode is None else requested_mode
    requested_budget = spec.budget if requested_budget is None else requested_budget
    payload = spec.model_dump(mode="json")
    from worldmodel_dx.core.runner.preflight import certification_profile

    if spec.kind == RunKind.INSTRUMENT and spec.instrument == "planning/certified_success":
        payload.setdefault("params", {})["certification"] = certification_profile(dict(spec.params))
    elif spec.kind == RunKind.SUITE:
        entries = (
            payload.get("instruments", [])
            if isinstance(spec, InterpSuiteRun)
            else payload.get("params", {}).get("instruments", [])
        )
        for entry in entries:
            if not isinstance(entry, dict) or len(entry) != 1:
                continue
            instrument_key, raw_params = next(iter(entry.items()))
            if instrument_key == "planning/certified_success" and isinstance(raw_params, dict):
                raw_params["certification"] = certification_profile(raw_params)

    payload["mode"] = mode
    payload["budget"] = budget.model_dump(mode="json")
    payload["execution"] = {
        "requested": {
            "mode": requested_mode,
            "budget": requested_budget.model_dump(mode="json"),
        },
        "yaml": {
            "mode": spec.mode,
            "budget": spec.budget.model_dump(mode="json"),
        },
        "effective": {"mode": mode, "budget": budget.model_dump(mode="json")},
        "realized": {"artifacts": realized, "skips": skips or {}},
    }
    path = Path(run_dir) / "config.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def load_metrics(run_id: str, *, outputs_root: str | Path) -> dict[str, Any]:
    """Read `metrics.json` of `run_id` under `outputs_root`, through `core.runs`."""
    record = find_run(outputs_root, run_id)
    if record is None:
        raise ValueError(f"no such run: {run_id!r}")
    return json.loads((Path(record.run_dir) / METRICS_FILENAME).read_text())


def _source_labels_for_episodes(dataset: CombinedDataset, episode_indices: Any) -> list[str]:
    """One source label per entry of `episode_indices` (a `window_episodes` array of
    *combined* episode ids): the originating source's `dataset_id`, recovered from the
    combined `episode_uid` (`"<dataset_uid>:<local index>"`) through `dataset.sources`'
    manifests -- the metric address's `@source=<name>` parameter names exactly this (design
    decision 8)."""
    episode_indices = np.asarray(episode_indices)
    if episode_indices.ndim != 1:
        raise ValueError("episode identities must be one-dimensional")
    if not np.issubdtype(episode_indices.dtype, np.number):
        raise ValueError("episode identities must be integer ids")
    if not np.all(np.isfinite(episode_indices)):
        raise ValueError("episode identities must be finite")
    if not np.issubdtype(episode_indices.dtype, np.integer):
        raise ValueError("episode identities must be integer ids")

    uid_to_name = {
        source.manifest.dataset_uid: source.manifest.dataset_id for source in dataset.sources
    }
    episode_uids = dataset.episode_uids()
    labels: list[str] = []
    for raw_index in episode_indices:
        combined_episode = int(raw_index)
        if combined_episode < 0 or combined_episode >= len(episode_uids):
            raise ValueError("episode identities must reference combined dataset episodes")
        dataset_uid = episode_uids[combined_episode].rsplit(":", 1)[0]
        labels.append(uid_to_name.get(dataset_uid, dataset_uid))
    return labels


def _named_arrays(artifacts: dict[str, Artifact]) -> dict[str, Any]:
    """Every array of alias `a` as `a_<array>`, plus the bare `<array>` name when exactly
    one alias's artifact stores an array by that name (design decision 5: "Every array of
    alias `a` is available as `a_<array>`; `<array>` is available when exactly one required
    artifact stores it").

    `port-planning-instruments` task 4.2 extension: an array whose own stored name carries a
    dot (`plans`'s own `episodes.episode_ids`, `adaptive.selector_costs`,
    `fixed_pool.<selector>_predicted_costs`, ...) is *also* grouped by the part before the
    first dot into one nested dict per `(alias, prefix)` -- `f"{alias}_{prefix}"` always,
    bare `prefix` when exactly one alias produces that prefix group, the same "aliased always,
    bare when unique" rule the flat names above already follow. This is what lets
    `certified_success/measure.py`'s own `measure(episodes: dict[str, np.ndarray], *,
    oracle_episodes=None, ...)` (design.md "Contracts") bind `episodes` to `plans`'s own
    `{"episode_ids": ..., "official_success": ..., ...}` and a *second* `plans`-producer
    alias named `"oracle"` to bind `oracle_episodes` the same way -- a plain array name with a
    dot in it can never be a Python parameter name, so the flat names above are reachable only
    through a `**kwargs`-declaring function, while every planning instrument's own `measure`
    declares the grouped name directly.
    """
    aliased: dict[str, Any] = {}
    counts: dict[str, int] = {}
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    for alias, artifact in artifacts.items():
        for array_name, array in artifact.arrays.items():
            aliased[f"{alias}_{array_name}"] = array
            counts[array_name] = counts.get(array_name, 0) + 1
            if "." in array_name:
                prefix, _, suffix = array_name.partition(".")
                groups.setdefault(alias, {}).setdefault(prefix, {})[suffix] = array
    named = dict(aliased)
    for artifact in artifacts.values():
        for array_name, array in artifact.arrays.items():
            if counts[array_name] == 1:
                named[array_name] = array

    prefix_alias_counts: dict[str, int] = {}
    for prefixes in groups.values():
        for prefix in prefixes:
            prefix_alias_counts[prefix] = prefix_alias_counts.get(prefix, 0) + 1
    for alias, prefixes in groups.items():
        for prefix, sub in prefixes.items():
            named[f"{alias}_{prefix}"] = sub
            if prefix_alias_counts[prefix] == 1:
                named[prefix] = sub
    if "plans_episodes" in named:
        named["episodes"] = named["plans_episodes"]
    if "oracle_plans_episodes" in named:
        named["oracle_episodes"] = named["oracle_plans_episodes"]
    if "random_plans_episodes" in named:
        named["random_policy_episodes"] = named["random_plans_episodes"]
    return named


def _unique_array(artifacts: dict[str, Artifact], array_name: str) -> Any | None:
    """The array named `array_name`, when exactly one of `artifacts` stores it -- `None`
    otherwise (design decision 6: "`source_labels` ... one per row of the unique
    `window_episodes` array, when there is one")."""
    matches = [
        artifact.arrays[array_name]
        for artifact in artifacts.values()
        if array_name in artifact.arrays
    ]
    return matches[0] if len(matches) == 1 else None


def _instrument_params(
    artifacts: dict[str, Artifact], dataset: CombinedDataset | None
) -> dict[str, Any]:
    """The `params` dict `measure`/a control receives when it declares one (design decision
    6): `episode_sources` (one source label per combined episode index of the whole
    dataset, regardless of aliasing), `meta` (each alias's own artifact `meta`, keyed by
    alias), and `source_labels` (one per row of the unique `window_episodes` array, when
    there is one -- absent when two or more aliases each store their own, as in the
    two-aliases scenario). `dataset` is `None` for a dataset-free benchmark run
    (`add-benchmarks` design.md decision 6): `episode_sources` is then empty, and no
    `*_episodes` array exists on a benchmark artifact for `source_labels_by_alias` to key off
    of either."""
    episode_sources = (
        _source_labels_for_episodes(dataset, range(len(dataset.episode_uids())))
        if dataset is not None
        else []
    )
    params: dict[str, Any] = {
        "episode_sources": episode_sources,
        "meta": {alias: artifact.meta for alias, artifact in artifacts.items()},
        "artifact_refs": {
            alias: f"artifact:{artifact.hash}" for alias, artifact in artifacts.items()
        },
    }
    window_episodes = _unique_array(artifacts, "window_episodes")
    if window_episodes is not None:
        params["source_labels"] = _source_labels_for_episodes(dataset, window_episodes)
    source_labels_by_alias: dict[str, dict[str, list[str]]] = {}
    for alias, artifact in artifacts.items():
        episode_arrays = [
            (array_name, array)
            for array_name, array in artifact.arrays.items()
            if array_name.endswith("_episodes")
        ]
        if len(episode_arrays) == 1:
            array_name, episode_ids = episode_arrays[0]
            source_labels_by_alias[alias] = {
                array_name: _source_labels_for_episodes(dataset, episode_ids)
            }
    params["source_labels_by_alias"] = source_labels_by_alias
    return params


def _dispatch_kwargs(
    func: Callable[..., Any],
    named_arrays: dict[str, Any],
    entry_params: dict[str, Any],
    *,
    params: dict[str, Any] | None,
    producer_context: dict[str, Any] | None = None,
    label: str,
    strict: bool = True,
) -> dict[str, Any]:
    """The keyword arguments `func` (an instrument's `measure` or a control) is actually
    called with (design decisions 5-7): every array `named_arrays` names that `func`'s own
    signature declares (or all of them, for a `**kwargs` function -- decision 5), then
    `entry_params` the same way -- `func`'s own keyword parameters from the entry (decisions
    6, 7) -- then `params` under the `params` keyword when `func` declares it. `strict`
    (default `True`, `measure`'s call sites only) adds decision 6's sibling clause for
    `measure` specifically: "an unknown one raises". A control receives only its own keyword
    parameters from the entry with no such clause (decision 7), so `_apply_control` passes
    `strict=False` and an entry parameter the control's signature does not declare is simply
    not passed, the same as any other array or entry key the signature omits. A required
    parameter neither an array nor an entry parameter supplies raises naming it and the
    available array names (decision 5: "a named array that no artifact provides raises
    listing the available names").

    `producer_context`, like `params`, reaches only a function that declares it by name.
    Planning controls in this change are pure array transforms; artifact resolution is owned by
    the runner before this dispatch."""
    parameters = inspect.signature(func).parameters
    accepts_var_keyword = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )

    if strict and not accepts_var_keyword:
        unrecognized = sorted(set(entry_params) - set(parameters))
        if unrecognized:
            raise ValueError(
                f"{label} names parameter(s) it does not declare: {', '.join(unrecognized)}"
            )

    kwargs: dict[str, Any] = {
        name: value
        for name, value in named_arrays.items()
        if accepts_var_keyword or name in parameters
    }
    kwargs.update(
        {
            name: value
            for name, value in entry_params.items()
            if accepts_var_keyword or name in parameters
        }
    )
    if params is not None and ("params" in parameters or accepts_var_keyword):
        kwargs["params"] = params
    if producer_context is not None and ("producer_context" in parameters or accepts_var_keyword):
        kwargs["producer_context"] = producer_context

    missing = [
        name
        for name, parameter in parameters.items()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and name not in kwargs
    ]
    if missing:
        available = ", ".join(sorted(named_arrays)) or "none"
        raise ValueError(
            f"{label} names array(s) no required artifact provides: {', '.join(missing)} "
            f"(available arrays: {available})"
        )

    if not accepts_var_keyword:
        kwargs = {name: value for name, value in kwargs.items() if name in parameters}
    return kwargs


def _apply_control(
    control_fn: Callable[..., Any],
    named_arrays: dict[str, Any],
    entry_params: dict[str, Any],
    *,
    producer_context: dict[str, Any] | None = None,
    label: str,
) -> dict[str, Any]:
    """`named_arrays` merged with whatever `control_fn` replaces (design decision 7): a
    dict return replaces exactly the arrays it names; a bare-array return replaces the
    control's sole array parameter (`control_fn` must name exactly one array for this form
    to be unambiguous). `entry_params` reaches only the keyword parameters `control_fn`
    itself declares (decision 7's narrower "its own keyword parameters from the entry",
    unlike decision 6's stricter rule for `measure`): dispatched with `strict=False`, so an
    entry parameter that `measure` declares but this control does not (an ordinary case --
    e.g. a `threshold` `measure` takes and a `shuffled_dims(latents, *, rng=None)` control
    that has no use for it) is left out rather than raising. `producer_context`
    (`port-planning-instruments` task 4.2) reaches a control the same way (`_dispatch_kwargs`'s
    own `params`-shaped injection): a control resolving its own second artifact declares it by
    name, one no plain array-transform control needs."""
    parameters = inspect.signature(control_fn).parameters
    accepts_var_keyword = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    array_names_used = [name for name in named_arrays if accepts_var_keyword or name in parameters]

    kwargs = _dispatch_kwargs(
        control_fn,
        named_arrays,
        entry_params,
        params=None,
        producer_context=producer_context,
        label=label,
        strict=False,
    )
    transformed = control_fn(**kwargs)

    merged = dict(named_arrays)
    if isinstance(transformed, dict):
        merged.update(transformed)
        return merged

    if len(array_names_used) != 1:
        raise ValueError(
            f"{label} returns a bare array but names {len(array_names_used)} array "
            "parameter(s); return a dict of replaced arrays to disambiguate"
        )
    merged[array_names_used[0]] = transformed
    return merged


def _resolve_control_paths(
    result: Mapping[str, Any], path: list[str], *, label: str
) -> list[list[str]]:
    """Expand one literal control-result path against the primary result mapping.

    `unify-probes` design.md decision 3: `heads/benchmark`'s own `control_results`
    (`requires.yaml`'s `{control: [control_score]}`) is declared once, statically, for both
    the single-`site` result (`control_score` sits at the top level) and the several-`sites`
    result (`{site: {..., control_score, ...}, ...}`, in request order) `with_head_
    entry_params`'s alias expansion produces -- the same static declaration cannot name a
    `site` it does not know ahead of time. When the path's own first segment is absent from a
    non-empty `result` all of whose values are themselves mappings (the site-grouped shape;
    a flat result mixes scalar/list values like `task`/`score_ci` among its keys, so it never
    matches this), the path is resolved inside every one of `result`'s own groups instead, in
    `result`'s own key order, with each resolved path prefixed by its group's key -- one
    declared path then reaches every site's own `control_score`, the same way one `sites`
    request reaches every site's own `activations` (decision 4)."""
    if not isinstance(result, Mapping):
        raise ValueError(f"{label} path requires a mapping result")
    if (
        path
        and path[0] != "*"
        and path[0] not in result
        and result
        and all(isinstance(value, Mapping) for value in result.values())
    ):
        return [
            [group, *inner]
            for group, group_result in result.items()
            for inner in _resolve_control_paths(
                group_result, path, label=f"{label} group {group!r}"
            )
        ]
    states: list[tuple[list[str], Any]] = [([], result)]
    for position, segment in enumerate(path):
        next_states: list[tuple[list[str], Any]] = []
        for resolved, current in states:
            if not isinstance(current, Mapping):
                raise ValueError(
                    f"{label} path encountered scalar before segment {segment!r} "
                    f"at position {position}"
                )
            if segment == "*":
                if not current:
                    raise ValueError(
                        f"{label} path wildcard at position {position} has empty wildcard"
                    )
                for key, value in current.items():
                    if not isinstance(key, str):
                        raise ValueError(f"{label} path wildcard selected a non-string key")
                    next_states.append((resolved + [key], value))
                continue
            if segment not in current:
                raise ValueError(
                    f"{label} path is missing segment {segment!r} at position {position}"
                )
            next_states.append((resolved + [segment], current[segment]))
        states = next_states
    return [resolved for resolved, _value in states]


def _apply_unmet_requirements(
    result: dict[str, Any], unmet_requirements: dict[str, str]
) -> dict[str, Any]:
    """Fold a dropped control alias's unmet capability into a member's own metrics entry
    (design decision 2: "The runner adds the unmet requirement to the member's metrics entry
    so the reason names OraclePolicy"). The instrument's own certification helper already
    reports `incomplete` when a required control is absent -- the pruned alias's array never
    reaches `measure` -- so this never changes `eligibility` or the target; it only names the
    capability the run could not satisfy."""
    if not unmet_requirements:
        return result
    result = dict(result)
    result["unmet_requirements"] = dict(unmet_requirements)
    reason = result.get("eligibility_reason")
    capabilities = ",".join(sorted(set(unmet_requirements.values())))
    if isinstance(reason, str) and capabilities and capabilities not in reason:
        result["eligibility_reason"] = f"{reason}:{capabilities}"
    return result


def _measure_instrument(
    instrument_spec: InstrumentSpec,
    artifacts: dict[str, Artifact],
    dataset: CombinedDataset,
    entry_params: dict[str, Any],
    *,
    producer_context: dict[str, Any] | None = None,
    auxiliary_features: list[tuple[np.ndarray, np.ndarray]] | None = None,
    consumer_run_id: str | None = None,
) -> dict[str, Any]:
    """Call `instrument_spec.measure` once and resolve or apply its controls over `artifacts`
    (design decisions 4-7): arrays are passed as stored, dispatched by name (decision 4, 5);
    `entry_params` (the suite/instrument run's own parameters, `use` and suite-schema keys
    already stripped) reach the keyword parameters `measure`/a control declares (decision
    6); each declared `control_results` path becomes a typed reference into that primary
    result, while every undeclared control runs through `measure` on the arrays it replaces
    (decision 7). The returned `metrics.json` entry is `{...measure()..., "controls": {...}}`.

    Producer-only and runner-owned declarations (`contract`, `stride`, `certification`) are
    consumed before measurement. Controls receive array aliases from the already resolved
    artifacts and cannot trigger production themselves."""
    named_arrays = _named_arrays(artifacts)
    params = _instrument_params(artifacts, dataset)
    if consumer_run_id is not None:
        params["consumer_run_id"] = consumer_run_id
    instrument_key = f"{instrument_spec.family}/{instrument_spec.name}"
    measure_label = f"{instrument_key}'s measure"
    measure_entry_params = {
        name: value
        for name, value in entry_params.items()
        if name not in _PRODUCER_ONLY_PARAM_KEYS and name != "artifact_sets"
    }
    if auxiliary_features is not None:
        measure_entry_params["random_encoder_features"] = auxiliary_features

    measure_kwargs = _dispatch_kwargs(
        instrument_spec.measure,
        named_arrays,
        measure_entry_params,
        params=params,
        label=measure_label,
    )
    result = dict(instrument_spec.measure(**measure_kwargs))

    # A controls-bearing instrument receives a runner-owned wrapper below. Reject a
    # primary result that already uses that key before resolving or dispatching any
    # control, rather than silently discarding the instrument's primary data.
    if instrument_spec.controls and "controls" in result:
        raise ValueError(
            f"{instrument_key}'s primary result cannot contain the top-level 'controls' key "
            "because the runner reserves it for control results"
        )

    # Resolve every declared reference against the unwrapped primary result before adding
    # the runner-owned controls mapping. This keeps a wildcard rooted in a source-local
    # result from accidentally traversing metadata or a sibling control output.
    internal_controls = {
        control_name: {
            "kind": "internal",
            "paths": _resolve_control_paths(
                result,
                path,
                label=f"{instrument_key}'s control {control_name!r}",
            ),
        }
        for control_name, path in instrument_spec.control_results.items()
    }

    if instrument_spec.controls:
        controls_result: dict[str, Any] = {}
        for control_name, control_fn in instrument_spec.controls.items():
            if control_name in internal_controls:
                controls_result[control_name] = internal_controls[control_name]
                continue
            merged_arrays = _apply_control(
                control_fn,
                named_arrays,
                {key: value for key, value in entry_params.items() if key != "artifact_sets"},
                producer_context=producer_context,
                label=f"{instrument_key}'s control {control_name!r}",
            )
            control_measure_kwargs = _dispatch_kwargs(
                instrument_spec.measure,
                merged_arrays,
                measure_entry_params,
                params=params,
                label=measure_label,
            )
            control_result = dict(instrument_spec.measure(**control_measure_kwargs))
            # Controls never return figures (design decision 4): a control's own `measure`
            # call is discarded here, before any file is written, rather than passed to
            # `_pop_instrument_figures` -- only the primary result's top-level `figures` key
            # is ever written to disk.
            control_result.pop("figures", None)
            controls_result[control_name] = control_result
        result["controls"] = controls_result
    elif internal_controls:
        result["controls"] = internal_controls
    return result


def _dataset_identity(dataset: CombinedDataset | None) -> tuple[str | None, str | None]:
    """Return the sole resolved source manifest's identity. A missing dataset or a
    multi-source composition has no scalar dataset identity, so both fields stay absent.
    """
    if dataset is None or len(dataset.sources) != 1:
        return None, None
    manifest = dataset.sources[0].manifest
    return manifest.dataset_id, manifest.content_hash


def _build_record(
    *,
    run_id: str,
    kind: RunKind,
    run_dir: Path,
    spec: RunModel,
    seed: int | None,
    inputs: tuple[str, ...],
    provenance: dict[str, Any],
    tags: dict[str, str] | None = None,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        kind=kind,
        run_dir=str(run_dir),
        created=provenance.get("created") or datetime.now(UTC).isoformat(timespec="seconds"),
        why=spec.why,
        seed=seed,
        model=spec.model,
        env=spec.env,
        dataset_id=provenance.get("dataset_id"),
        dataset_content_hash=provenance.get("dataset_content_hash"),
        inputs=inputs,
        tags=dict(spec.tags if tags is None else tags),
        source="native",
        commit=provenance.get("commit_hash"),
        legacy_dir=None,
    )


def _resolved_seed(spec: RunModel) -> int:
    return spec.seed if spec.seed is not None else 0


def _suite_instrument_entries(spec: RunModel) -> list[dict[str, Any]]:
    """The list of `{"<family>/<name>": {...params...}}` entries a suite runs, in order
    (task 4.1 judgment call 3): `InterpSuiteRun`'s own `instruments` field, or an
    `EvalSuiteRun`'s `params["instruments"]` (it stays a bare `RunSpec` envelope -- the eval
    suite file itself is a non-goal of this change)."""
    if isinstance(spec, InterpSuiteRun):
        return list(spec.instruments)
    return list(spec.params.get("instruments", []))


def _preflight_array_names(
    requires: dict[str, Any], output_schemas: dict[str, Any]
) -> dict[str, Any]:
    """Expose exactly the declared arrays through the runtime alias/group mapper."""
    inert = {
        alias: Artifact(
            hash=f"preflight:{alias}",
            arrays={name: np.empty(0, dtype=np.float32) for name in schema.names},
            meta={},
            path=Path("."),
        )
        for alias, schema in output_schemas.items()
    }
    return _named_arrays(inert)


def _validate_member_bindings(
    instrument_spec: InstrumentSpec,
    requires: dict[str, Any],
    entry_params: dict[str, Any],
    *,
    output_schemas: dict[str, Any],
) -> None:
    """Validate measure and control signatures through the execution dispatcher."""
    named_arrays = _preflight_array_names(requires, output_schemas)
    measure_params = {
        name: value
        for name, value in entry_params.items()
        if name not in _PRODUCER_ONLY_PARAM_KEYS and name != "artifact_sets"
    }
    if "artifact_sets" in entry_params:
        # Static signature binding sees the eventual array-valued input, never the
        # structural declaration. No random model or artifact is created here.
        measure_params["random_encoder_features"] = ()
    key = f"{instrument_spec.family}/{instrument_spec.name}"
    _dispatch_kwargs(
        instrument_spec.measure,
        named_arrays,
        measure_params,
        params={},
        label=f"{key}'s measure",
    )
    if instrument_spec.controls:
        for name, control in instrument_spec.controls.items():
            # An internal control (`control_results`) is a literal reference resolved
            # against the primary measurement, never dispatched on its own with named
            # arrays -- see `_measure_instrument`'s own `internal_controls` skip.
            if name in instrument_spec.control_results:
                continue
            _dispatch_kwargs(
                control,
                named_arrays,
                entry_params,
                params=None,
                producer_context={},
                label=f"{key}'s control {name!r}",
                strict=False,
            )


def _prepare_auxiliary_requests(
    entry_params: dict[str, Any],
    *,
    primary_model: str | None,
    instrument_spec: InstrumentSpec,
    prepared_calls: list[tuple[str, Callable[..., Artifact], dict[str, Any], Any]],
    outputs_root: str | Path,
    default_split: str,
) -> list[dict[str, Any]]:
    """Clone bound primary latent calls, resolving each random model once per pair."""
    plan = validate_auxiliary_declaration(
        entry_params,
        primary_model=primary_model,
        requires=instrument_spec.requires.get("artifacts", {}),
        measure=instrument_spec.measure,
        default_split=default_split,
    )
    if not plan:
        return []
    calls_by_alias = {call[0]: call for call in prepared_calls}
    prepared: list[dict[str, Any]] = []
    for pair in plan:
        random_model, random_identity, _scaler = resolve_model(
            pair.members[0].expanded_ref, outputs_root=outputs_root
        )
        member_calls: list[tuple[Any, ...]] = []
        for member in pair.members:
            alias, producer, primary_kwargs, output_schema = calls_by_alias[member.alias]
            random_kwargs = {
                **primary_kwargs,
                "model": random_model,
                "model_identity": random_identity,
            }
            member_calls.append((member, alias, producer, random_kwargs, output_schema))
        prepared.append(
            {
                "plan": pair,
                "model": random_model,
                "identity": random_identity,
                "members": member_calls,
            }
        )
    return prepared


def _produce_auxiliary_features(
    prepared: list[dict[str, Any]],
    *,
    primary_artifacts: dict[str, Artifact],
    store: ArtifactStore,
    dataset: CombinedDataset,
    composition_spec: Any,
    budget: Budget,
    seed: int,
    env: str | None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]], list[str]]:
    """Use normal producer calls and verify exact selected rows before measurement."""
    if not prepared:
        return [], [], []
    features: list[tuple[np.ndarray, np.ndarray]] = []
    evidence: list[dict[str, Any]] = []
    hashes: list[str] = []
    for pair_request in prepared:
        pair: AuxiliaryPair = pair_request["plan"]
        arrays: list[np.ndarray] = []
        members_evidence: list[dict[str, Any]] = []
        for member, alias, producer, kwargs, output_schema in pair_request["members"]:
            produced = resolve_artifacts(
                {},
                store=store,
                model=pair_request["model"],
                identity=pair_request["identity"],
                dataset=dataset,
                spec=composition_spec,
                budget=budget,
                split=member.split,
                seed=seed,
                env=env,
                prepared_calls=[(alias, producer, kwargs, output_schema)],
            )
            auxiliary = produced[alias]
            primary = primary_artifacts[alias]
            for identity_name in ("window_indices", "window_episodes"):
                if not np.array_equal(
                    auxiliary.arrays[identity_name], primary.arrays[identity_name]
                ):
                    raise ValueError(
                        f"auxiliary {identity_name} alignment differs from primary alias {alias!r}"
                    )
            auxiliary_latents = np.asarray(auxiliary.arrays["latents"])
            primary_latents = np.asarray(primary.arrays["latents"])
            if (
                auxiliary_latents.ndim < 2
                or primary_latents.ndim < 2
                or auxiliary_latents.shape[0] != primary_latents.shape[0]
            ):
                raise ValueError(f"auxiliary feature row alignment differs for alias {alias!r}")
            if auxiliary.cache_status not in ("computed", "reused"):
                raise ValueError("auxiliary producer did not report an actual cache outcome")
            arrays.append(auxiliary_latents)
            hashes.append(f"artifact:{auxiliary.hash}")
            members_evidence.append(
                {
                    "alias": alias,
                    "split": member.split,
                    "original_reference": member.original_ref,
                    "expanded_reference": member.expanded_ref,
                    "primary_artifact_hash": primary.hash,
                    "auxiliary_artifact_hash": auxiliary.hash,
                    "effective_request": auxiliary.meta["inputs"],
                    "cache_status": auxiliary.cache_status,
                }
            )
        features.append((arrays[0], arrays[1]))
        evidence.append(
            {
                "seed": pair.seed,
                "model_identity": pair_request["identity"],
                "scaler_identity": pair_request["identity"].get("normalizer"),
                "members": members_evidence,
            }
        )
    return features, evidence, hashes


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def run_resolved(
    spec: RunModel,
    *,
    outputs_root: str | Path,
    mode: Mode | None = None,
    instruments_root: str | Path | None = None,
    budget: Budget | None = None,
) -> RunRecord:
    """Run `spec` by its `kind`, under `outputs_root`; returns the `RunRecord` (design
    "Contracts": run.py)."""
    effective_mode, effective_budget = _effective_execution(spec, mode=mode, budget=budget)
    if spec.kind == RunKind.ARTIFACT:
        return run_artifact(
            spec, outputs_root=outputs_root, mode=effective_mode, budget=effective_budget
        )
    if spec.kind == RunKind.INSTRUMENT:
        return run_instrument(
            spec,
            outputs_root=outputs_root,
            mode=effective_mode,
            instruments_root=instruments_root,
            budget=effective_budget,
        )
    if spec.kind == RunKind.SUITE:
        return run_suite(
            spec,
            outputs_root=outputs_root,
            mode=effective_mode,
            instruments_root=instruments_root,
            budget=effective_budget,
        )
    if spec.kind == RunKind.STUDY:
        return run_study(
            spec,
            outputs_root=outputs_root,
            mode=effective_mode,
            instruments_root=instruments_root,
            budget=effective_budget,
        )
    raise ValueError(f"run_resolved cannot run kind {spec.kind!r}")


# ---------------------------------------------------------------------------
# Artifact
# ---------------------------------------------------------------------------


def run_artifact(
    spec: RunModel,
    *,
    outputs_root: str | Path,
    mode: Mode | None = None,
    budget: Budget | None = None,
) -> RunRecord:
    """Produce the artifact `spec` names, through the store, and record the run. `spec.params`
    (an `ArtifactRun`'s free params) forward as the entry's own parameters (design decision
    3), so a producer parameter beyond the common arguments can be named directly in the
    resolved YAML."""
    requested_mode, requested_budget = mode, budget
    mode, budget = _effective_execution(spec, mode=mode, budget=budget)
    if spec.artifact is None:
        raise ValueError("ArtifactRun.artifact must name the artifact type to produce")
    if spec.model is None or spec.dataset is None:
        raise ValueError("ArtifactRun needs both model and dataset references")

    validate_static(
        spec,
        instruments={},
        outputs_root=outputs_root,
        budget=budget,
        mode=mode,
        load_metrics=lambda run_id: load_metrics(run_id, outputs_root=outputs_root),
    )

    model, model_identity, _action_scaler = resolve_model(spec.model, outputs_root=outputs_root)
    model_frameskip = resolve_model_data_frameskip(spec.model, outputs_root=outputs_root)
    dataset, composition_spec = resolve_data(spec.dataset, model_frameskip=model_frameskip)
    store = ArtifactStore(outputs_root)
    split = spec.split or _SUITE_SPLIT
    seed = _resolved_seed(spec)

    requires = with_derived_targets_entry_params(
        {spec.artifact: dict(spec.params)}, dict(spec.params), dataset_ref=spec.dataset
    )
    artifacts = resolve_artifacts(
        requires,
        store=store,
        model=model,
        identity=model_identity,
        dataset=dataset,
        spec=composition_spec,
        budget=budget,
        split=split,
        seed=seed,
        env=spec.env,
    )
    artifact = artifacts[spec.artifact]

    inputs = [f"artifact:{artifact.hash}"]
    if _is_recorded_model_reference(spec.model):
        inputs.append(spec.model)

    run_id, run_dir = make_run_dir(Path(outputs_root), spec.name)
    _write_execution_config(
        run_dir,
        spec,
        mode=mode,
        budget=budget,
        realized={spec.artifact: _artifact_realization({spec.artifact: artifact})[spec.artifact]},
        requested_mode=requested_mode,
        requested_budget=requested_budget,
    )
    dataset_id, dataset_content_hash = _dataset_identity(dataset)
    provenance_payload = collect_provenance(
        seed=seed,
        dataset_id=dataset_id,
        dataset_content_hash=dataset_content_hash,
        command=["run_artifact", spec.name],
    )
    write_provenance(run_dir, provenance_payload)

    record = _build_record(
        run_id=run_id,
        kind=RunKind.ARTIFACT,
        run_dir=run_dir,
        spec=spec,
        seed=seed,
        inputs=tuple(inputs),
        provenance=provenance_payload,
    )
    append_to_index(Path(outputs_root), record)
    return record


# ---------------------------------------------------------------------------
# Instrument
# ---------------------------------------------------------------------------


def run_instrument(
    spec: RunModel,
    *,
    outputs_root: str | Path,
    mode: Mode | None = None,
    instruments_root: str | Path | None = None,
    budget: Budget | None = None,
) -> RunRecord:
    """Resolve `spec`'s model, dataset and artifacts, call the instrument's `measure`, and
    write `metrics.json` and provenance (decision 8: reports are per source)."""
    requested_mode, requested_budget = mode, budget
    mode, budget = _effective_execution(spec, mode=mode, budget=budget)
    if spec.instrument is None:
        raise ValueError("InstrumentRun.instrument must name the instrument to run")
    if spec.model is None:
        raise ValueError("InstrumentRun needs a model reference")

    instruments = _discover_instruments(instruments_root)
    validate_static(
        spec,
        instruments=instruments,
        outputs_root=outputs_root,
        budget=budget,
        mode=mode,
        load_metrics=lambda run_id: load_metrics(run_id, outputs_root=outputs_root),
    )
    if spec.instrument not in instruments:
        raise ValueError(f"unknown instrument: {spec.instrument!r}")
    instrument_spec = prepare_instrument_scope(instruments[spec.instrument], dict(spec.params))

    entry_params = {
        name: value
        for name, value in dict(spec.params).items()
        if name not in _SUITE_ENTRY_RESERVED_KEYS
    }
    requires = _with_plans_entry_params(
        instrument_spec.requires.get("artifacts", {}),
        entry_params,
        own_head=spec.instrument == _GOAL_ERROR_ATTRIBUTION,
        dataset_ref=spec.dataset,
    )

    model, model_identity, _action_scaler = resolve_model(spec.model, outputs_root=outputs_root)
    model_frameskip = resolve_model_data_frameskip(spec.model, outputs_root=outputs_root)
    # Dataset-free resolution (design decision 6): `resolve_data` is skipped entirely when the
    # run names no dataset -- `validate_static` has already rejected any alias that would need
    # one (spec.md "Benchmark runs need no dataset or environment").
    if spec.dataset is not None:
        dataset, composition_spec = resolve_data(spec.dataset, model_frameskip=model_frameskip)
    else:
        dataset, composition_spec = None, None
    seed = _resolved_seed(spec)
    run_id, run_dir = make_run_dir(Path(outputs_root), spec.name)

    # A benchmark-sourced alias's labels come from the benchmark, not the dataset (design
    # decision 6): `heads/benchmark`'s own `labels: true` is satisfied by either.
    run_labels_available = (dataset is not None and labels_available(dataset)) or any(
        dict(raw_entry or {}).get("source") is not None for raw_entry in requires.values()
    )
    skip_reason = check_requirements(
        instrument_spec.requires,
        model=model,
        mode=mode,
        labels_available=run_labels_available,
    )

    inputs: list[str] = []
    if _is_recorded_model_reference(spec.model):
        inputs.append(spec.model)
    realized: dict[str, Any] = {}
    skips: dict[str, str] = {}
    if skip_reason is not None:
        metrics = {spec.instrument: {"skipped": skip_reason}}
        skips[spec.instrument] = skip_reason
    else:
        store = ArtifactStore(outputs_root)
        split = spec.split or _SUITE_SPLIT
        # Preserve the generic runner context for controls that explicitly declare it; the
        # planning controls in this change consume aliases resolved by the runner instead.
        producer_context = {
            "store": store,
            "model": model,
            "identity": model_identity,
            "dataset": dataset,
            "spec": composition_spec,
            "budget": budget,
            "split": split,
            "seed": seed,
            "device": None,
            "env": spec.env,
        }
        requires, unmet_requirements = prune_unsupported_oracle_control(requires, env=spec.env)
        declarations = prepare_artifact_declarations(requires, budget=budget, env=spec.env)
        _validate_member_bindings(
            instrument_spec,
            requires,
            entry_params,
            output_schemas={alias: schema for alias, _producer, schema in declarations},
        )
        prepared_calls = prepare_artifact_calls(
            requires,
            store=store,
            model=model,
            identity=model_identity,
            dataset=dataset,
            spec=composition_spec,
            budget=budget,
            split=split,
            seed=seed,
            env=spec.env,
        )
        auxiliary_requests = _prepare_auxiliary_requests(
            entry_params,
            primary_model=spec.model,
            instrument_spec=instrument_spec,
            prepared_calls=prepared_calls,
            outputs_root=outputs_root,
            default_split=split,
        )
        artifacts = resolve_artifacts(
            requires,
            store=store,
            model=model,
            identity=model_identity,
            dataset=dataset,
            spec=composition_spec,
            budget=budget,
            split=split,
            seed=seed,
            env=spec.env,
            prepared_calls=prepared_calls,
        )
        inputs.extend(f"artifact:{artifact.hash}" for artifact in artifacts.values())
        inputs.extend(
            f"comparison:{comparison_id}"
            for comparison_id in dict.fromkeys(
                artifact.meta["comparison_id"]
                for artifact in artifacts.values()
                if isinstance(artifact.meta.get("comparison_id"), str)
            )
        )
        realized = _artifact_realization(artifacts)
        auxiliary_features, auxiliary_evidence, auxiliary_inputs = _produce_auxiliary_features(
            auxiliary_requests,
            primary_artifacts=artifacts,
            store=store,
            dataset=dataset,
            composition_spec=composition_spec,
            budget=budget,
            seed=seed,
            env=spec.env,
        )
        inputs.extend(auxiliary_inputs)
        if auxiliary_evidence:
            realized["auxiliary"] = {"random_encoder_features": auxiliary_evidence}
        metrics = {
            spec.instrument: _pop_instrument_figures(
                spec.instrument,
                _apply_unmet_requirements(
                    _measure_instrument(
                        instrument_spec,
                        artifacts,
                        dataset,
                        entry_params,
                        producer_context=producer_context,
                        auxiliary_features=auxiliary_features if auxiliary_requests else None,
                        consumer_run_id=run_id,
                    ),
                    unmet_requirements,
                ),
                run_dir,
            )
        }

    _write_execution_config(
        run_dir,
        spec,
        mode=mode,
        budget=budget,
        realized=realized,
        skips=skips,
        requested_mode=requested_mode,
        requested_budget=requested_budget,
    )
    dataset_id, dataset_content_hash = _dataset_identity(dataset)
    provenance_payload = collect_provenance(
        seed=seed,
        dataset_id=dataset_id,
        dataset_content_hash=dataset_content_hash,
        command=["run_instrument", spec.name],
    )
    write_provenance(run_dir, provenance_payload)
    _write_metrics(run_dir, metrics)

    record = _build_record(
        run_id=run_id,
        kind=RunKind.INSTRUMENT,
        run_dir=run_dir,
        spec=spec,
        seed=seed,
        inputs=tuple(inputs),
        provenance=provenance_payload,
    )
    append_to_index(Path(outputs_root), record)
    return record


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------


def _prepare_suite(
    spec: RunModel,
    *,
    outputs_root: str | Path,
    mode: Mode | None = None,
    instruments_root: str | Path | None = None,
    budget: Budget | None = None,
) -> dict[str, Any]:
    """Resolve all suite resources, capabilities, and producer calls without executing."""
    requested_mode, requested_budget = mode, budget
    mode, budget = _effective_execution(spec, mode=mode, budget=budget)
    instruments = _discover_instruments(instruments_root)
    entries = _suite_instrument_entries(spec)
    seed = _resolved_seed(spec)

    validate_static(
        spec,
        instruments=instruments,
        outputs_root=outputs_root,
        budget=budget,
        mode=mode,
        load_metrics=lambda run_id: load_metrics(run_id, outputs_root=outputs_root),
    )

    model: Any = None
    model_identity: dict[str, Any] = {}
    dataset: CombinedDataset | None = None
    composition_spec = None
    model_frameskip: int | None = None
    if spec.model is not None:
        model, model_identity, _action_scaler = resolve_model(spec.model, outputs_root=outputs_root)
        model_frameskip = resolve_model_data_frameskip(spec.model, outputs_root=outputs_root)
    if spec.dataset is not None:
        dataset, composition_spec = resolve_data(spec.dataset, model_frameskip=model_frameskip)
    dataset_labels_available = dataset is not None and labels_available(dataset)

    prepared_members: list[dict[str, Any]] = []
    # Resolve every capability and argument binding before the first producer is allowed to
    # run.  A later malformed member therefore cannot leave a partial suite in the cache.
    for entry in entries:
        ((instrument_key, raw_entry_params),) = entry.items()
        raw_entry_params = raw_entry_params or {}
        use_ref = raw_entry_params.get("use")

        if use_ref is not None:
            prepared_members.append(
                {"instrument_key": instrument_key, "raw": raw_entry_params, "use": use_ref}
            )
            continue

        if instrument_key not in instruments:
            raise ValueError(f"unknown instrument: {instrument_key!r}")
        instrument_spec = prepare_instrument_scope(
            instruments[instrument_key], dict(raw_entry_params)
        )

        entry_params = {
            name: value
            for name, value in raw_entry_params.items()
            if name not in _SUITE_ENTRY_RESERVED_KEYS
        }
        requires = _with_plans_entry_params(
            instrument_spec.requires.get("artifacts", {}),
            entry_params,
            own_head=instrument_key == _GOAL_ERROR_ATTRIBUTION,
            dataset_ref=spec.dataset,
        )
        # A benchmark-sourced alias's labels come from the benchmark, not the dataset (design
        # decision 6): `heads/benchmark`'s own `labels: true` is satisfied by either.
        member_labels_available = dataset_labels_available or any(
            dict(raw_entry or {}).get("source") is not None for raw_entry in requires.values()
        )
        skip_reason = check_requirements(
            instrument_spec.requires,
            model=model,
            mode=mode,
            labels_available=member_labels_available,
        )
        if skip_reason is not None:
            prepared_members.append(
                {"instrument_key": instrument_key, "raw": raw_entry_params, "skip": skip_reason}
            )
            continue

        if model is None:
            raise ValueError(
                f"instrument {instrument_key!r} needs a model, but suite {spec.name!r} names none"
            )
        # Dataset-free resolution (design decision 6): a member whose every alias is
        # benchmark-sourced needs no dataset at all; `validate_static` already rejected any
        # other member naming no dataset (spec.md "Benchmark runs need no dataset or
        # environment"), so reaching here with `dataset is None` means this member needs none.
        if aliases_needing_dataset(requires) and (dataset is None or composition_spec is None):
            raise ValueError(
                f"instrument {instrument_key!r} needs a dataset, but suite {spec.name!r} names none"
            )

        store = ArtifactStore(outputs_root)
        # Generic context injection remains available to controls that declare it. The
        # planning controls here use runner-resolved artifact aliases.
        producer_context = {
            "store": store,
            "model": model,
            "identity": model_identity,
            "dataset": dataset,
            "spec": composition_spec,
            "budget": budget,
            "split": _SUITE_SPLIT,
            "seed": seed,
            "device": None,
            "env": spec.env,
        }
        requires, unmet_requirements = prune_unsupported_oracle_control(requires, env=spec.env)
        declarations = prepare_artifact_declarations(requires, budget=budget, env=spec.env)
        _validate_member_bindings(
            instrument_spec,
            requires,
            entry_params,
            output_schemas={alias: schema for alias, _producer, schema in declarations},
        )
        prepared_calls = None
        prepared_members.append(
            {
                "instrument_key": instrument_key,
                "raw": raw_entry_params,
                "entry_params": entry_params,
                "instrument": instrument_spec,
                "store": store,
                "producer_context": producer_context,
                "requires": requires,
                "prepared_calls": prepared_calls,
                "unmet_requirements": unmet_requirements,
            }
        )

    # Resource-dependent planning bridges and producer keyword preparation happen only after
    # every non-skipped member has passed capability and binding checks.
    for member in prepared_members:
        if "skip" in member or "use" in member or member.get("prepared_calls") is not None:
            continue
        requires = member["requires"]
        store = member["store"]
        prepared_calls = prepare_artifact_calls(
            requires,
            store=store,
            model=model,
            identity=model_identity,
            dataset=dataset,
            spec=composition_spec,
            budget=budget,
            split=_SUITE_SPLIT,
            seed=seed,
            env=spec.env,
            bridge_plans=False,
        )
        member["prepared_calls"] = prepared_calls

    # Every member's ordinary capability and binding checks have now completed. Random
    # source models are resolved once per pair before any member enters production.
    for member in prepared_members:
        if "skip" in member or "use" in member:
            continue
        member["auxiliary_requests"] = _prepare_auxiliary_requests(
            member["entry_params"],
            primary_model=spec.model,
            instrument_spec=member["instrument"],
            prepared_calls=member["prepared_calls"],
            outputs_root=outputs_root,
            default_split=_SUITE_SPLIT,
        )

    return {
        "spec": spec,
        "outputs_root": Path(outputs_root),
        "requested_mode": requested_mode,
        "requested_budget": requested_budget,
        "mode": mode,
        "budget": budget,
        "instruments": instruments,
        "seed": seed,
        "model": model,
        "model_identity": model_identity,
        "dataset": dataset,
        "composition_spec": composition_spec,
        "prepared_members": prepared_members,
    }


def _materialize_suite_plans(prepared: dict[str, Any]) -> None:
    """Build plans adapters/windows after every study cell passed post-load checks."""
    spec = prepared["spec"]
    for member in prepared["prepared_members"]:
        if "skip" in member or "use" in member:
            continue
        member["prepared_calls"] = prepare_artifact_calls(
            member["requires"],
            store=member["store"],
            model=prepared["model"],
            identity=prepared["model_identity"],
            dataset=prepared["dataset"],
            spec=prepared["composition_spec"],
            budget=prepared["budget"],
            split=_SUITE_SPLIT,
            seed=prepared["seed"],
            env=spec.env,
        )


def _execute_suite(prepared: dict[str, Any], *, parent_run_id: str | None = None) -> RunRecord:
    """Produce, measure, and publish a suite after all preparation barriers have passed."""
    spec = prepared["spec"]
    outputs_root = prepared["outputs_root"]
    requested_mode = prepared["requested_mode"]
    requested_budget = prepared["requested_budget"]
    mode = prepared["mode"]
    budget = prepared["budget"]
    seed = prepared["seed"]
    model = prepared["model"]
    model_identity = prepared["model_identity"]
    dataset = prepared["dataset"]
    composition_spec = prepared["composition_spec"]
    prepared_members = prepared["prepared_members"]
    metrics: dict[str, Any] = {}
    inputs: list[str] = []
    if _is_recorded_model_reference(spec.model):
        inputs.append(spec.model)
    realized: dict[str, Any] = {}
    skips: dict[str, str] = {}
    run_id, run_dir = make_run_dir(Path(outputs_root), spec.name)

    for member in prepared_members:
        instrument_key = member["instrument_key"]
        if "use" in member:
            reused_run_id = str(member["use"]).removeprefix("run:")
            reused_metrics = load_metrics(reused_run_id, outputs_root=outputs_root)
            metrics[instrument_key] = reused_metrics[instrument_key]
            inputs.append(f"run:{reused_run_id}")
            continue
        if "skip" in member:
            metrics[instrument_key] = {"skipped": member["skip"]}
            skips[instrument_key] = member["skip"]
            continue
        instrument_spec = member["instrument"]
        entry_params = member["entry_params"]
        store = member["store"]
        producer_context = member["producer_context"]
        requires = member["requires"]
        prepared_calls = member["prepared_calls"]
        artifacts = resolve_artifacts(
            requires,
            store=store,
            model=model,
            identity=model_identity,
            dataset=dataset,
            spec=composition_spec,
            budget=budget,
            split=_SUITE_SPLIT,
            seed=seed,
            env=spec.env,
            prepared_calls=prepared_calls,
        )
        inputs.extend(f"artifact:{artifact.hash}" for artifact in artifacts.values())
        inputs.extend(
            f"comparison:{comparison_id}"
            for comparison_id in dict.fromkeys(
                artifact.meta["comparison_id"]
                for artifact in artifacts.values()
                if isinstance(artifact.meta.get("comparison_id"), str)
            )
        )
        realized[instrument_key] = _artifact_realization(artifacts)
        auxiliary_features, auxiliary_evidence, auxiliary_inputs = _produce_auxiliary_features(
            member.get("auxiliary_requests", []),
            primary_artifacts=artifacts,
            store=store,
            dataset=dataset,
            composition_spec=composition_spec,
            budget=budget,
            seed=seed,
            env=spec.env,
        )
        inputs.extend(auxiliary_inputs)
        if auxiliary_evidence:
            realized[instrument_key]["auxiliary"] = {"random_encoder_features": auxiliary_evidence}
        metrics[instrument_key] = _pop_instrument_figures(
            instrument_key,
            _apply_unmet_requirements(
                _measure_instrument(
                    instrument_spec,
                    artifacts,
                    dataset,
                    entry_params,
                    producer_context=producer_context,
                    auxiliary_features=(
                        auxiliary_features if member.get("auxiliary_requests") else None
                    ),
                    consumer_run_id=run_id,
                ),
                member.get("unmet_requirements", {}),
            ),
            run_dir,
        )

    _write_execution_config(
        run_dir,
        spec,
        mode=mode,
        budget=budget,
        realized=realized,
        skips=skips,
        requested_mode=requested_mode,
        requested_budget=requested_budget,
    )
    dataset_id, dataset_content_hash = _dataset_identity(dataset)
    provenance_payload = collect_provenance(
        seed=seed,
        dataset_id=dataset_id,
        dataset_content_hash=dataset_content_hash,
        command=["run_suite", spec.name],
    )
    write_provenance(run_dir, provenance_payload)
    _write_metrics(run_dir, metrics)

    if parent_run_id is not None:
        inputs.append(f"run:{parent_run_id}")
    record = _build_record(
        run_id=run_id,
        kind=RunKind.SUITE,
        run_dir=run_dir,
        spec=spec,
        seed=seed,
        inputs=tuple(inputs),
        provenance=provenance_payload,
    )
    append_to_index(Path(outputs_root), record)
    return record


def run_suite(
    spec: RunModel,
    *,
    outputs_root: str | Path,
    mode: Mode | None = None,
    instruments_root: str | Path | None = None,
    budget: Budget | None = None,
    parent_run_id: str | None = None,
    _prepared: dict[str, Any] | None = None,
) -> RunRecord:
    """Run a suite, optionally using a study-wide precomputed execution plan."""
    if _prepared is None:
        prepared = _prepare_suite(
            spec,
            outputs_root=outputs_root,
            mode=mode,
            instruments_root=instruments_root,
            budget=budget,
        )
    else:
        prepared = _prepared
    if _prepared is None:
        _materialize_suite_plans(prepared)
    return _execute_suite(prepared, parent_run_id=parent_run_id)


# ---------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------


def _resolve_study_suite(reference: str) -> tuple[Path, RunModel]:
    """Resolve one explicit YAML path or unique suite name under declared roots."""
    candidate = Path(reference).expanduser()
    repo_root = Path(__file__).resolve().parents[4]
    if candidate.is_file():
        resolved = candidate.resolve()
    elif not candidate.is_absolute() and (repo_root / candidate).is_file():
        resolved = (repo_root / candidate).resolve()
    else:
        suite_roots = (repo_root / "suites" / "eval", repo_root / "suites" / "interp")
        matches: set[Path] = set()
        relative = Path(reference)
        for root in suite_roots:
            lookup = relative
            if lookup.parts and lookup.parts[0] in {"eval", "interp"}:
                if lookup.parts[0] != root.name:
                    continue
                lookup = Path(*lookup.parts[1:])
            options = [root / lookup]
            if lookup.suffix not in {".yaml", ".yml"}:
                options.extend((root / f"{lookup}.yaml", root / f"{lookup}.yml"))
            for option in options:
                if option.is_file():
                    matches.add(option.resolve())
        if not matches:
            raise ValueError(f"study suite {reference!r} does not resolve to a YAML file")
        if len(matches) > 1:
            raise ValueError(
                f"study suite name {reference!r} is ambiguous: {sorted(map(str, matches))}"
            )
        resolved = next(iter(matches))
    if resolved.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(f"study suite path must be YAML: {str(resolved)!r}")
    payload = yaml.safe_load(resolved.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"study suite {str(resolved)!r} must contain a YAML mapping")
    parsed = parse_run(payload)
    if not isinstance(parsed, (EvalSuiteRun, InterpSuiteRun)):
        raise ValueError(f"study suite {str(resolved)!r} does not declare kind: suite")
    return resolved, parsed


def _study_cell_spec(
    suite_spec: RunModel,
    *,
    model: str,
    env: str | None,
    dataset: str | None,
    seed: int,
) -> RunModel:
    """Copy a parsed suite declaration and apply one cell's effective execution values. `model`
    is always required; `dataset`/`env` are not (design decision 6: "Dataset-free resolution",
    "`_study_cell_spec` requires `dataset`/`env` only for cells that need windows") -- a cell
    whose suite genuinely needs one is rejected later, by `validate_static`'s own per-alias
    check on the cell's own resolved suite spec, which names the alias that needs it (spec.md
    "Window alias without a dataset"), rather than by this blanket, alias-blind check."""
    values = {
        "model": model,
        "env": env,
        "dataset": dataset,
        "seed": seed,
    }
    child = suite_spec.model_copy(update=values)
    if child.model is None:
        raise ValueError(
            f"study suite {child.name!r} needs a model value after applying the cell declaration"
        )
    return child


def _study_grid(spec: StudyRun, *, mode: Mode, budget: Budget) -> list[dict[str, Any]]:
    if not spec.models:
        raise ValueError("study models must be non-empty")
    if not spec.suites:
        raise ValueError("study suites must be non-empty")
    seeds = list(spec.seeds)
    if not seeds:
        first_seed = 0 if spec.seed is None else spec.seed
        seeds = list(range(first_seed, first_seed + budget.seeds))
    if len(seeds) > budget.seeds:
        raise ValueError(
            f"study seed count {len(seeds)} exceeds effective budget.seeds ({budget.seeds})"
        )
    resolved_suites: list[tuple[str, str, RunModel]] = []
    seen_suite_paths: set[Path] = set()
    for reference in spec.suites:
        suite_path, suite_spec = _resolve_study_suite(reference)
        if suite_path in seen_suite_paths:
            raise ValueError(
                f"study suite grid contains duplicate resolved suite {str(suite_path)!r}"
            )
        seen_suite_paths.add(suite_path)
        resolved_suites.append((reference, str(suite_path), suite_spec))

    cells: list[dict[str, Any]] = []
    for model, env_ref, seed, (suite_ref, suite_path, suite_spec) in product(
        spec.models, spec.envs or [None], seeds, resolved_suites
    ):
        effective_env = env_ref if env_ref is not None else suite_spec.env
        effective_dataset = spec.dataset or suite_spec.dataset
        child_spec = _study_cell_spec(
            suite_spec,
            model=model,
            env=effective_env,
            dataset=effective_dataset,
            seed=seed,
        )
        cells.append(
            {
                "model": model,
                "env": effective_env,
                "dataset": effective_dataset,
                "seed": seed,
                "suite": suite_ref,
                "suite_path": suite_path,
                "suite_spec": child_spec,
            }
        )
    if not cells:
        raise ValueError("study execution grid must be non-empty")
    return cells


def run_study(
    spec: RunModel,
    *,
    outputs_root: str | Path,
    mode: Mode | None = None,
    instruments_root: str | Path | None = None,
    budget: Budget | None = None,
) -> RunRecord:
    """Preflight and execute every resolved study suite cell, retaining truthful outcomes."""
    if not isinstance(spec, StudyRun):
        raise TypeError("run_study needs a StudyRun")
    requested_mode, requested_budget = mode, budget
    mode, budget = _effective_execution(spec, mode=mode, budget=budget)
    cells = _study_grid(spec, mode=mode, budget=budget)

    # Parse and statically validate every member before creating a parent run directory or
    # loading a model, dataset, producer, store, or environment.
    instruments = _discover_instruments(instruments_root)
    for cell in cells:
        validate_static(
            cell["suite_spec"],
            instruments=instruments,
            outputs_root=outputs_root,
            budget=budget,
            mode=mode,
            load_metrics=lambda run_id: load_metrics(run_id, outputs_root=outputs_root),
        )

    # Load each cell's model/data and prepare capability, binding, and producer arguments
    # before the first cell is allowed to execute any producer.
    prepared_cells = [
        _prepare_suite(
            cell["suite_spec"],
            outputs_root=outputs_root,
            mode=mode,
            instruments_root=instruments_root,
            budget=budget,
        )
        for cell in cells
    ]
    # All cells have now passed model/data resolution, capabilities, and binding checks. Only
    # now may any plans bridge construct an adapter or screen goal windows.
    for prepared in prepared_cells:
        _materialize_suite_plans(prepared)

    run_id, run_dir = make_run_dir(Path(outputs_root), spec.name)
    _write_execution_config(
        run_dir,
        spec,
        mode=mode,
        budget=budget,
        realized={},
        requested_mode=requested_mode,
        requested_budget=requested_budget,
    )
    provenance_payload = collect_provenance(
        seed=spec.seed,
        dataset_id=None,
        dataset_content_hash=None,
        command=["run_study", spec.name],
    )
    write_provenance(run_dir, provenance_payload)
    manifest: dict[str, Any] = {
        "study_run_id": run_id,
        "status": "running",
        "cells": [
            {key: value for key, value in cell.items() if key not in {"suite_spec"}}
            | {"child_run_id": None, "status": "pending", "reason": None}
            for cell in cells
        ],
    }
    manifest_path = run_dir / "study_manifest.json"

    def publish_parent(status: str) -> RunRecord:
        manifest["status"] = status
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        tags = dict(spec.tags)
        tags["execution_status"] = status
        record = _build_record(
            run_id=run_id,
            kind=RunKind.STUDY,
            run_dir=run_dir,
            spec=spec,
            seed=spec.seed,
            inputs=(),
            provenance=provenance_payload,
            tags=tags,
        )
        append_to_index(Path(outputs_root), record)
        return record

    existing_child_ids: set[str] = set()
    try:
        for cell, outcome, prepared in zip(cells, manifest["cells"], prepared_cells, strict=True):
            existing_child_ids = {
                record.run_id
                for record in query_runs(
                    Path(outputs_root),
                    kind=RunKind.SUITE,
                    inputs_contain=f"run:{run_id}",
                )
            }
            child = run_suite(
                cell["suite_spec"],
                outputs_root=outputs_root,
                mode=mode,
                instruments_root=instruments_root,
                budget=budget,
                parent_run_id=run_id,
                _prepared=prepared,
            )
            outcome["child_run_id"] = child.run_id
            outcome["status"] = "completed"
            outcome["reason"] = None
            child_config = yaml.safe_load((Path(child.run_dir) / "config.yaml").read_text())
            outcome["skips"] = child_config["execution"]["realized"].get("skips", {})
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    except Exception as exc:
        newly_indexed_children = [
            record
            for record in query_runs(
                Path(outputs_root),
                kind=RunKind.SUITE,
                inputs_contain=f"run:{run_id}",
            )
            if record.run_id not in existing_child_ids
        ]
        if len(newly_indexed_children) == 1:
            # Preserve a child that made it into the append-only index even if an error
            # surfaced before run_suite returned its record to this orchestration layer.
            child = newly_indexed_children[0]
            outcome["child_run_id"] = child.run_id
            # The indexed child is retained even if its config is what triggered the
            # exception. Do not retry that read before publishing the failed parent.
        outcome["status"] = "failed"
        outcome["reason"] = f"{type(exc).__name__}: {exc}"
        publish_parent("failed")
        cell_label = {key: outcome[key] for key in ("model", "env", "dataset", "seed", "suite")}
        raise RuntimeError(
            f"study {spec.name!r} parent run:{run_id} failed cell {cell_label}: {exc}"
        ) from exc
    return publish_parent("completed")
