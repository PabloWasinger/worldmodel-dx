"""`PLANS_REQUIRES = frozenset({"Encodes", "Predicts"})`; `produce_plans(...) -> Artifact`
with arrays `episodes.*`, `adaptive.*`, `fixed_pool.*` and `meta.contract` (design
"Contracts": producer.py; decisions 4, 5).

Ports the origin's `mpc/artifacts.py` persistence (`WMDX_LEGACY_REPO` at `2e5abcb`, schema
version 3) onto this repository's `ArtifactStore`: the artifact is the origin's v3 bundle
minus frames (decision 4) -- `episodes` (ids, initial/goal/final/best states, official and
final success, first success step, best step, executed actions and lengths), `adaptive` (ids,
replan index, candidate actions, selector costs, top-k, true final/best costs, official and
final success per candidate), `fixed_pool` (candidate actions and costs per selector and
oracle); a frame is re-rendered through `EnvAdapter.render_from_state` when an instrument
needs one, never stored. Identity includes the contract (decision 5): `artifact_id("plans",
1, {model, dataset, contract, mode, selector, seed})`, so two contracts give two artifacts
and `meta.contract` lets an instrument refuse arrays produced under another one (spec
"Contract validation and identity").

Implemented by task 5.2, against `tests/core/plans/test_producer.py` (task 5.1): artifact
arrays and `meta.contract`, identity changes with the contract, reuse through the store.

Design decision 10 (task 4.5, `tests/core/plans/test_producer_audit_arrays.py`): `adaptive.*`
and `fixed_pool.*` store the origin's own full audit group (`mpc/evaluation.py::
_adaptive_payload`/`_fixed_payload` at `2e5abcb`), not the narrower group task 5.2 first
shipped -- `execution.py::ClosedLoopEvaluator._audit_replan`/`run_fixed_pool` now compute
every field below directly, this module only assembles them under the origin's own array
names so a native artifact and an imported v3 bundle (`legacy.py::import_v3_artifact`, whose
own names are untouched by this task) expose the same arrays.

`_VERSION` moved 1 -> 2 with task 4.5's audit-array schema change. Version 3 adds the ordered
screened task IDs/rows, stride and world identity derived from the selected dataset manifest;
without those inputs a `plans` artifact already on disk could be reused for a different goal
population or simulator configuration.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from worldmodel_dx.core.artifacts.identity import (
    artifact_id,
    canonical_json_bytes,
    dataset_identity_of,
)
from worldmodel_dx.core.artifacts.output_schema import OutputSchema
from worldmodel_dx.core.artifacts.plans.contracts import (
    CertificationContract,
    EvaluationContract,
    build_planning_comparison,
    simulation_semantics_for,
)
from worldmodel_dx.core.artifacts.plans.execution import (
    ClosedLoopEvaluator,
    run_control,
    run_fixed_pool,
)
from worldmodel_dx.core.artifacts.plans.goals import GoalSelectionResult
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.data.manifest import episode_uid
from worldmodel_dx.core.env.protocol import OraclePolicy
from worldmodel_dx.core.model.interventions import apply_interventions, resolve_interventions
from worldmodel_dx.core.model.protocol import capabilities_of

if TYPE_CHECKING:
    from worldmodel_dx.core.artifacts.plans.contracts import EvaluationContract
    from worldmodel_dx.core.artifacts.plans.goals import GoalWindow
    from worldmodel_dx.core.artifacts.plans.policy import Planner
    from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
    from worldmodel_dx.core.env.protocol import EnvAdapter

#: The capabilities `produce_plans` requires of a model before touching anything else --
#: `adapter` included (module docstring, this file's own test-1 red-phase check:
#: `test_produce_plans_refuses_a_model_without_predicts` passes `adapter=None`).
PLANS_REQUIRES: frozenset[str] = frozenset({"Encodes", "Predicts"})

#: The environment capabilities every plans run needs regardless of selector (design
#: decision 2, `add-env-capabilities` task 2.3): goal screening reads `GoalCriterion`, the
#: closed-loop/fixed-pool cost and the control mode's replay both read `Simulates`, and every
#: mode's audit rendering reads `RendersState`. `plans_env_requires` adds `OraclePolicy` only
#: for the `oracle` selector, mirroring the `oracle`-only requirement `EvaluationContract.
#: validate` already enforces for `CONTROL_SELECTOR_NAMES` (`contracts.py`).
PLANS_ENV_REQUIRES: frozenset[str] = frozenset({"GoalCriterion", "Simulates", "RendersState"})


def plans_env_requires(selector: str) -> frozenset[str]:
    """The environment capabilities a plans run with this `contract.selector` needs, checked
    against the registered adapter *class* in `core/runner/preflight.py::
    validate_plans_declaration` before any adapter is constructed or dataset row is read
    (design decision 2). `"oracle"` additionally needs `OraclePolicy` -- the same refusal
    `resolve.py` used to raise only after building the adapter (`add-env-adapter`'s "Explicit
    unsupported oracle"), now checked before any resource is touched.
    """
    if selector == "oracle":
        return PLANS_ENV_REQUIRES | {"OraclePolicy"}
    return PLANS_ENV_REQUIRES


#: `artifact_id`'s producer version for `produce_plans`/`legacy.py::import_v3_artifact` --
#: both name their artifacts under the one `"plans"` producer (design decision 5, decision 6).
#: Version 2 invalidated the pre-4.5 audit-array schema. Version 3 adds ordered screening
#: tasks, required stride, and manifest-derived world identity to the hash inputs. Version 4
#: adds observed stop fields and versioned simulation semantics. Version 5 binds state/criterion
#: semantics into identity. Version 6 adds full-mean
#: actions and horizon/reducer evidence for comparable regret audits. Version 8 adds canonical
#: per-row task UIDs to the closed-loop and control output schema.
_VERSION = 8


def output_schema(*, mode: str, selector: str | None = None) -> OutputSchema:
    """Declare the exact mode-specific arrays for one bound ``produce_plans`` call."""
    if mode == "closed_loop":
        names = (
            "episodes.episode_ids",
            "episodes.task_ids",
            "episodes.initial_states",
            "episodes.goal_states",
            "episodes.final_states",
            "episodes.best_states",
            "episodes.initial_criterion_distances",
            "episodes.best_criterion_distances",
            "episodes.final_criterion_distances",
            "episodes.official_success",
            "episodes.final_success",
            "episodes.first_success_steps",
            "episodes.best_steps",
            "episodes.executed_actions",
            "episodes.executed_action_lengths",
            "episodes.terminated",
            "episodes.truncated",
            "episodes.budget_exhausted",
            "episodes.stop_reasons",
            "adaptive.episode_ids",
            "adaptive.replan_indices",
            "adaptive.candidate_ids",
            "adaptive.actions",
            "adaptive.selector_costs",
            "adaptive.topk_indices",
            "adaptive.final_costs",
            "adaptive.best_costs",
            "adaptive.official_success",
            "adaptive.final_success",
            "adaptive.refined_mean_final_cost",
            "adaptive.refined_mean_final_success",
            "adaptive.refined_mean_actions",
            "adaptive.requested_horizons",
            "adaptive.action_block_sizes",
            "adaptive.refined_mean_evaluated_horizons",
            "adaptive.candidate_evaluated_horizons",
            "adaptive.receding_prefix_horizons",
            "adaptive.audit_reducers",
            "adaptive.refined_mean_realized_action_lengths",
            "adaptive.candidate_realized_action_lengths",
        )
    elif mode == "control":
        names = (
            "episodes.episode_ids",
            "episodes.task_ids",
            "episodes.initial_states",
            "episodes.goal_states",
            "episodes.final_states",
            "episodes.best_states",
            "episodes.initial_criterion_distances",
            "episodes.best_criterion_distances",
            "episodes.final_criterion_distances",
            "episodes.official_success",
            "episodes.final_success",
            "episodes.first_success_steps",
            "episodes.best_steps",
            "episodes.executed_actions",
            "episodes.executed_action_lengths",
            "episodes.terminated",
            "episodes.truncated",
            "episodes.budget_exhausted",
            "episodes.stop_reasons",
        )
    elif mode == "fixed_pool":
        if not isinstance(selector, str) or not selector.strip():
            raise ValueError("fixed_pool plans output schema needs selector")
        names = (
            "fixed_pool.episode_ids",
            "fixed_pool.candidate_ids",
            "fixed_pool.actions",
            "fixed_pool.task_final_costs",
            "fixed_pool.official_success",
            "fixed_pool.final_success",
            f"fixed_pool.{selector}_predicted_costs",
            f"fixed_pool.{selector}_real_costs",
        )
    else:
        raise ValueError(f"unsupported plans output mode: {mode!r}")
    return OutputSchema.from_names(names)


def _selected_task_uids(windows: Sequence[GoalWindow]) -> np.ndarray:
    """Canonical IDs for the validated selection.

    Private reducer fixtures may pass windows directly.
    """
    selected = getattr(windows, "selected_episode_uids", None)
    if selected is None:
        selected = tuple(str(window.episode) for window in windows)
    return np.asarray(selected, dtype=str)


def _produce_closed_loop(
    adapter: EnvAdapter,
    dataset: CombinedDataset,
    windows: Sequence[GoalWindow],
    *,
    contract: EvaluationContract,
    planner: Planner | None,
    cost: Any,
    oracle: Any,
    model: object = None,
    resolved_interventions: Sequence[Any] = (),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """`episodes.*`/`adaptive.*` only (design decision 4; module docstring: origin
    `"closed_loop requires episodes and adaptive candidates only"`). `resolved_interventions`
    (`add-interventions` design decision 6: "module hooks fire on every path, so a
    producer-level `steer_sites` block covers planning without touching the solver") wraps
    the whole evaluator run, reaching every `encode`/`predict` call `planner`/`cost` make
    through `model`."""
    if planner is None or cost is None or oracle is None:
        raise ValueError("closed_loop mode requires planner, cost and oracle")
    if not windows:
        raise ValueError("closed_loop mode requires at least one goal window")

    evaluator = ClosedLoopEvaluator(adapter, planner, cost, oracle, contract=contract)
    with apply_interventions(model, resolved_interventions):
        trace = evaluator.run(dataset, windows)

    # One audited replan per episode (spec "Closed loop with audited candidates"): screened
    # windows never start already-successful (`goals.py::select_goal_windows`), so every
    # episode's own closed loop takes at least one step and audits replan 0 -- this is a
    # correctness invariant of the pipeline, not an incidental fact about this fixture.
    if len(trace.adaptive_captures) != len(trace.episode_ids):
        raise ValueError(
            "produce_plans requires exactly one audited replan per episode: got "
            f"{len(trace.adaptive_captures)} captures for {len(trace.episode_ids)} episodes; "
            "closed_loop windows must come from select_goal_windows, which screens out any "
            "start the adapter already counts as success"
        )

    n_candidates = int(trace.adaptive_captures[0]["n_candidates"])

    arrays: dict[str, np.ndarray] = {
        "episodes.episode_ids": trace.episode_ids,
        "episodes.task_ids": _selected_task_uids(windows),
        "episodes.initial_states": trace.initial_states,
        "episodes.goal_states": trace.goal_states,
        "episodes.final_states": trace.final_states,
        "episodes.best_states": trace.best_states,
        "episodes.initial_criterion_distances": trace.initial_criterion_distances,
        "episodes.best_criterion_distances": trace.best_criterion_distances,
        "episodes.final_criterion_distances": trace.final_criterion_distances,
        "episodes.official_success": trace.official_success,
        "episodes.final_success": trace.final_success,
        "episodes.first_success_steps": trace.first_success_steps,
        "episodes.best_steps": trace.best_steps,
        "episodes.executed_actions": trace.executed_actions,
        "episodes.executed_action_lengths": trace.executed_action_lengths,
        "episodes.terminated": trace.terminated,
        "episodes.truncated": trace.truncated,
        "episodes.budget_exhausted": trace.budget_exhausted,
        "episodes.stop_reasons": trace.stop_reasons,
        # The origin's own `_adaptive_payload` names (module docstring, design decision 10):
        # `replan_indices`/`candidate_ids` plural/aligned, and the full truth split
        # (`final_costs`/`best_costs`/`official_success`/`final_success`) plus the refined
        # mean's own outcome, none of which the pre-task-4.5 shape carried.
        "adaptive.episode_ids": trace.episode_ids,
        "adaptive.replan_indices": np.zeros(len(trace.episode_ids), dtype=np.int64),
        "adaptive.candidate_ids": np.tile(np.arange(n_candidates), (len(trace.episode_ids), 1)),
        "adaptive.actions": np.stack(
            [np.asarray(capture["actions"]) for capture in trace.adaptive_captures]
        ),
        "adaptive.selector_costs": np.stack(
            [np.asarray(capture["selector_costs"]) for capture in trace.adaptive_captures]
        ),
        "adaptive.topk_indices": np.stack(
            [np.asarray(capture["topk_indices"]) for capture in trace.adaptive_captures]
        ),
        "adaptive.final_costs": np.stack(
            [np.asarray(capture["final_costs"]) for capture in trace.adaptive_captures]
        ),
        "adaptive.best_costs": np.stack(
            [np.asarray(capture["best_costs"]) for capture in trace.adaptive_captures]
        ),
        "adaptive.official_success": np.stack(
            [np.asarray(capture["official_success"]) for capture in trace.adaptive_captures]
        ),
        "adaptive.final_success": np.stack(
            [np.asarray(capture["final_success"]) for capture in trace.adaptive_captures]
        ),
        "adaptive.refined_mean_final_cost": np.asarray(
            [capture["refined_mean_final_cost"] for capture in trace.adaptive_captures]
        ),
        "adaptive.refined_mean_final_success": np.asarray(
            [capture["refined_mean_final_success"] for capture in trace.adaptive_captures],
            dtype=bool,
        ),
        "adaptive.refined_mean_actions": np.stack(
            [np.asarray(capture["refined_mean_actions"]) for capture in trace.adaptive_captures]
        ),
        "adaptive.requested_horizons": np.asarray(
            [capture["requested_horizon"] for capture in trace.adaptive_captures], dtype=np.int64
        ),
        "adaptive.action_block_sizes": np.asarray(
            [capture["action_block_size"] for capture in trace.adaptive_captures], dtype=np.int64
        ),
        "adaptive.refined_mean_evaluated_horizons": np.asarray(
            [capture["refined_mean_evaluated_horizon"] for capture in trace.adaptive_captures],
            dtype=np.int64,
        ),
        "adaptive.candidate_evaluated_horizons": np.stack(
            [capture["candidate_evaluated_horizons"] for capture in trace.adaptive_captures]
        ),
        "adaptive.receding_prefix_horizons": np.asarray(
            [capture["receding_prefix_horizon"] for capture in trace.adaptive_captures],
            dtype=np.int64,
        ),
        "adaptive.audit_reducers": np.asarray(
            [capture["audit_reducer"] for capture in trace.adaptive_captures], dtype="U32"
        ),
        "adaptive.refined_mean_realized_action_lengths": np.asarray(
            [capture["refined_mean_realized_action_length"] for capture in trace.adaptive_captures],
            dtype=np.int64,
        ),
        "adaptive.candidate_realized_action_lengths": np.stack(
            [capture["candidate_realized_action_lengths"] for capture in trace.adaptive_captures]
        ),
    }
    return arrays, {}


def _produce_fixed_pool(
    adapter: EnvAdapter,
    dataset: CombinedDataset,
    windows: Sequence[GoalWindow],
    *,
    contract: EvaluationContract,
    solver: Any,
    oracle: Any,
    model: object = None,
    resolved_interventions: Sequence[Any] = (),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """`fixed_pool.*` only, one row per window (design decision 4; module docstring: origin
    `"fixed_pool requires exactly one fixed_pool payload"`). `execution.py::run_fixed_pool`
    already proved same-seed bitwise determinism at the function level (task 4.1's own CRN
    test); this loop's own job is aggregating one draw per screened episode.
    `resolved_interventions` wraps every window's solve (`add-interventions` design
    decision 6)."""
    if solver is None or oracle is None:
        raise ValueError("fixed_pool mode requires solver and oracle")
    if not windows:
        raise ValueError("fixed_pool mode requires at least one goal window")

    with apply_interventions(model, resolved_interventions):
        results = [
            run_fixed_pool(
                adapter, solver, oracle, contract=contract, dataset=dataset, window=window
            )
            for window in windows
        ]
    n_candidates = int(results[0].actions.shape[0])
    selector = contract.selector

    # The origin's own `_fixed_payload` names (module docstring, design decision 10):
    # `task_final_costs`/`official_success`/`final_success` (the oracle's own audit trace,
    # not just its scalar final cost) plus per-selector `<selector>_predicted_costs`/
    # `<selector>_real_costs` -- `calibration_gap/measure.py` reads exactly these.
    arrays: dict[str, np.ndarray] = {
        "fixed_pool.episode_ids": np.asarray([w.episode for w in windows], dtype=np.int64),
        "fixed_pool.candidate_ids": np.tile(np.arange(n_candidates), (len(windows), 1)),
        "fixed_pool.actions": np.stack([result.actions.numpy() for result in results]),
        "fixed_pool.task_final_costs": np.stack(
            [result.oracle_costs.numpy() for result in results]
        ),
        "fixed_pool.official_success": np.stack([result.official_success for result in results]),
        "fixed_pool.final_success": np.stack([result.final_success for result in results]),
        f"fixed_pool.{selector}_predicted_costs": np.stack(
            [result.selector_costs.numpy() for result in results]
        ),
        f"fixed_pool.{selector}_real_costs": np.stack(
            [result.real_costs.numpy() for result in results]
        ),
    }
    # decision 3: "meta.json records the seed and the noise hash so a CRN audit can compare
    # cells" -- the seed itself is already part of `meta.contract`; one hash per window here.
    extra_meta = {"noise_hash": [result.noise_hash for result in results]}
    return arrays, extra_meta


def _produce_control(
    adapter: EnvAdapter,
    dataset: CombinedDataset,
    windows: Sequence[GoalWindow],
    *,
    contract: EvaluationContract,
    action_low: np.ndarray | None,
    action_high: np.ndarray | None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Emit observed control outcomes, physical actions, and stop evidence.

    Both analytic-oracle and seeded-random controls share the closed-loop episode
    outcome fields. Replan audit arrays remain specific to the planning policy.
    """
    if action_low is None or action_high is None:
        raise ValueError("control mode requires action_low and action_high")
    if not windows:
        raise ValueError("control mode requires at least one goal window")

    results = [
        run_control(
            adapter,
            contract=contract,
            dataset=dataset,
            window=window,
            action_low=action_low,
            action_high=action_high,
        )
        for window in windows
    ]
    arrays: dict[str, np.ndarray] = {
        "episodes.episode_ids": np.asarray([r.episode_id for r in results], dtype=np.int64),
        "episodes.task_ids": _selected_task_uids(windows),
        "episodes.initial_states": np.stack([r.initial_state for r in results]),
        "episodes.goal_states": np.stack([r.goal_state for r in results]),
        "episodes.final_states": np.stack([r.final_state for r in results]),
        "episodes.best_states": np.stack([r.best_state for r in results]),
        "episodes.initial_criterion_distances": np.asarray(
            [r.initial_criterion_distance for r in results], dtype=np.float64
        ),
        "episodes.best_criterion_distances": np.asarray(
            [r.best_criterion_distance for r in results], dtype=np.float64
        ),
        "episodes.final_criterion_distances": np.asarray(
            [r.final_criterion_distance for r in results], dtype=np.float64
        ),
        "episodes.official_success": np.asarray([r.official_success for r in results], dtype=bool),
        "episodes.final_success": np.asarray([r.final_success for r in results], dtype=bool),
        "episodes.first_success_steps": np.asarray(
            [np.nan if r.first_success_step is None else r.first_success_step for r in results],
            dtype=np.float64,
        ),
        "episodes.best_steps": np.asarray([r.best_step for r in results], dtype=np.int64),
        "episodes.executed_actions": np.stack([r.executed_actions for r in results]),
        "episodes.executed_action_lengths": np.asarray(
            [r.executed_action_length for r in results], dtype=np.int64
        ),
        "episodes.terminated": np.asarray([r.terminated for r in results], dtype=bool),
        "episodes.truncated": np.asarray([r.truncated for r in results], dtype=bool),
        "episodes.budget_exhausted": np.asarray([r.budget_exhausted for r in results], dtype=bool),
        "episodes.stop_reasons": np.asarray([r.stop_reason for r in results], dtype="U16"),
    }
    extra_meta = {"noise_hash": [r.noise_hash for r in results]}
    return arrays, extra_meta


def _validate_selection(
    windows: GoalSelectionResult,
    dataset: CombinedDataset,
    manifest: Any,
    contract: EvaluationContract,
) -> list[dict[str, Any]]:
    """Reject contradictory selection metadata before deriving or looking up an artifact hash."""
    if windows.episode_cap != contract.task.episodes:
        raise ValueError("selection episode_cap must match contract.task.episodes")
    if len(windows) > windows.episode_cap:
        raise ValueError("selection contains more windows than its episode_cap")
    if windows.not_visited_due_to_episode_cap and len(windows) < windows.episode_cap:
        raise ValueError("unvisited episodes require the selection cap to have been reached")

    episode_uids = dataset.episode_uids()
    if len(windows.selected_episode_uids) != len(windows.windows):
        raise ValueError("selected episode UID count must match the selected windows")
    if len({window.episode for window in windows}) != len(windows):
        raise ValueError("selection must contain at most one window per episode")

    selected_tasks: list[dict[str, Any]] = []
    for window, selected_uid in zip(windows.windows, windows.selected_episode_uids, strict=True):
        if isinstance(window.episode, bool) or not isinstance(window.episode, int):
            raise ValueError("selected window episode must be an integer dataset index")
        if window.episode < 0 or window.episode >= len(episode_uids):
            raise ValueError("selected window episode is outside the dataset")
        expected_uid = episode_uids[window.episode]
        if selected_uid != expected_uid:
            raise ValueError(
                f"selected episode UID {selected_uid!r} does not match dataset UID {expected_uid!r}"
            )
        if window.start < 0 or window.offset < 1:
            raise ValueError("selected goal windows require start >= 0 and offset >= 1")
        selected_tasks.append(
            {
                "episode_uid": expected_uid,
                "start_row": int(window.start),
                "goal_row": int(window.start + window.offset),
            }
        )

    visited = windows.visited_episode_ids
    visited_set = set(visited)
    not_visited = windows.not_visited_due_to_episode_cap
    if len(visited_set) != len(visited) or len(set(not_visited)) != len(not_visited):
        raise ValueError("screening visited and capped episode IDs must be unique")
    if visited_set & set(not_visited):
        raise ValueError("screening visited and capped episode IDs must be disjoint")
    candidate_uids = tuple(uid for uid, _ in windows.candidate_start_counts)
    if candidate_uids != visited:
        raise ValueError("candidate-start counts must align with visited episode IDs")
    if any(count < 0 for _, count in windows.candidate_start_counts):
        raise ValueError("candidate-start counts cannot be negative")
    if not set(windows.selected_episode_uids).issubset(visited_set):
        raise ValueError("selected episode UIDs must be present in the visited screening cohort")
    if any(
        value < 0
        for value in (windows.screened_out, windows.already_solved, windows.eligible_candidates)
    ):
        raise ValueError("screening candidate counts cannot be negative")
    total_starts = sum(count for _, count in windows.candidate_start_counts)
    accounted_starts = windows.screened_out + windows.already_solved + windows.eligible_candidates
    if total_starts != accounted_starts:
        raise ValueError("screening candidate counts do not partition the candidate starts")

    split_episode_uids = {
        episode_uid(manifest.dataset_uid, int(index)) for index in manifest.episodes(windows.split)
    }
    expected_cohort = set(episode_uids) & split_episode_uids
    if visited_set | set(not_visited) != expected_cohort:
        raise ValueError("screening visited and capped IDs do not cover the selected split cohort")
    return selected_tasks


def produce_plans(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    adapter: EnvAdapter | None,
    windows: Sequence[GoalWindow],
    *,
    contract: EvaluationContract,
    planner: Planner | None = None,
    cost: Any | None = None,
    oracle: Any | None = None,
    solver: Any | None = None,
    screening_stride: int,
    certification: CertificationContract | None = None,
    action_low: np.ndarray | None = None,
    action_high: np.ndarray | None = None,
    interventions: Sequence[Mapping[str, Any]] = (),
) -> Artifact:
    """The plans artifact for `contract.mode` over `dataset`/`spec`/`windows`, produced or
    reused through `store` (design "Contracts"; decision 5's identity).

    Checks `model` against `PLANS_REQUIRES` before touching `adapter` or `windows` at all.
    `contract.mode` then dispatches to the
    already-implemented run path that mode's own array group belongs to (decision 8):
    `"closed_loop"` needs `planner`/`cost`/`oracle`, `"fixed_pool"` needs `solver`/`oracle`,
    `"control"` needs `action_low`/`action_high` -- each keyword argument this repository's
    own callers pass is otherwise unused and stays `None`.

    `interventions` (`add-interventions` design decision 5) applies inside planning cost
    evaluation only for the model-backed modes, `closed_loop` and `fixed_pool` (whose only
    selector, `latent_mse`, calls `model.encode`/`model.predict` through `cost`/`solver`);
    `control` mode's `oracle`/`random` selectors never call the model, so `interventions` is
    neither applied nor resolved for it, and its resolved identity joins `inputs` only when
    non-empty and the mode is model-backed -- a `control` request, or a model-backed request
    without interventions, keeps the id it had before this parameter existed.
    """
    missing = PLANS_REQUIRES - capabilities_of(model)
    if missing:
        raise TypeError(f"Model is missing required capability: {', '.join(sorted(missing))}")

    model_backed_mode = contract.mode in ("closed_loop", "fixed_pool")
    resolved = (
        resolve_interventions(
            interventions,
            model=model,
            store=store,
            dataset=dataset,
            composition=spec,
            model_identity=model_identity,
            device="cpu",
        )
        if interventions and model_backed_mode
        else []
    )

    if not isinstance(windows, GoalSelectionResult):
        raise TypeError("produce_plans requires the immutable GoalSelectionResult from screening")
    if certification is None:
        certification = CertificationContract(uncertainty_seed=contract.seed)
    certification.validate()

    if len(dataset.sources) != 1:
        raise ValueError("plans identity requires a single-source dataset manifest")
    manifest = dataset.sources[0].manifest
    selected_tasks = _validate_selection(windows, dataset, manifest, contract)

    # Keep the shared screening record in both artifact metadata and identity inputs.
    if (
        isinstance(screening_stride, bool)
        or not isinstance(screening_stride, int)
        or screening_stride < 1
    ):
        raise ValueError("screening_stride must be a positive integer")
    if screening_stride != windows.stride:
        raise ValueError("screening_stride must match the immutable selection's recorded stride")

    # Derive simulator identity from the selected manifest. Callers cannot omit or override
    # this behavior-relevant input at the producer boundary.
    collection_config = manifest.collection_config or {}
    if not isinstance(collection_config, Mapping):
        raise ValueError("manifest collection_config must be a mapping")
    env_kwargs = collection_config.get("env_kwargs") or {}
    if not isinstance(env_kwargs, Mapping):
        raise ValueError("manifest collection_config.env_kwargs must be a mapping")
    world_identity = {
        "env_id": manifest.env_id,
        "env_kwargs": dict(env_kwargs),
        "simulation_semantics": simulation_semantics_for(adapter.env_id),
    }

    # Contract fields remain explicit; screening stride, ordered source task IDs/rows, and
    # canonicalized manifest world config close the identity gaps where equal contracts yield
    # different task populations or simulator behavior.
    state_layout = tuple(adapter.state_layout)
    state_kinds = tuple(adapter.state_kinds)
    if not state_layout or len(state_layout) != len(state_kinds):
        raise ValueError("adapter state_layout and state_kinds must be nonempty and aligned")
    if any(kind not in {"linear", "angle"} for kind in state_kinds):
        raise ValueError("adapter state_kinds must contain only 'linear' or 'angle'")

    criterion = {
        "id": f"{adapter.env_id}:criterion_distance",
        "units": "success_thresholds",
        "threshold": 1.0,
        "comparison_operator": "<",
        "success_relation": "criterion_distance < 1.0",
    }
    if action_low is None or action_high is None:
        action_low = np.full(int(adapter.action_dim), -1.0, dtype=np.float32)
        action_high = np.full(int(adapter.action_dim), 1.0, dtype=np.float32)
    selection_record = windows.to_dict()
    selection_id = "sha256:" + hashlib.sha256(canonical_json_bytes(selection_record)).hexdigest()
    action_coordinates = {
        "schema": "planning-action-coordinates-v1",
        "units": "physical_actions",
        "action_dim": int(adapter.action_dim),
        "action_block_size": int(spec.frameskip),
        "action_low": np.asarray(action_low, dtype=np.float64).tolist(),
        "action_high": np.asarray(action_high, dtype=np.float64).tolist(),
        "model_coordinate_transform": "identity",
    }
    comparison_record, comparison_id = build_planning_comparison(
        evaluation_contract=contract.to_dict(),
        dataset_identity=dataset_identity_of(dataset, spec),
        world=world_identity,
        action_coordinates=action_coordinates,
        criterion=criterion,
        taskset={
            "selection_id": selection_id,
            "record": selection_record,
            "selected_task_ids": [
                item["episode_uid"] for item in selection_record["selected_goals"]["ids"]
            ],
        },
        rng_protocol={
            "schema": "planning-rng-protocol-v1",
            "generator": "numpy.PCG64",
            "seed": contract.seed,
            "scope": "per-control-alias-call",
        },
        effective_budget={
            "physical_steps": contract.task.eval_budget,
            "physical_step_units": "adapter_steps",
            "windows": windows.episode_cap,
            "window_units": "goal_windows",
            "episodes": len(windows),
            "episode_units": "episodes",
        },
        observed_stop_policy={
            "schema": "planning-observed-stop-policy-v1",
            "priority": ["success", "termination", "truncation", "budget"],
        },
        certification=certification,
    )

    inputs: dict[str, Any] = {
        "model": model_identity,
        "dataset": dataset_identity_of(dataset, spec),
        "contract": contract.to_dict(),
        "certification_contract": certification.to_dict(),
        "comparison_record": comparison_record,
        "comparison_id": comparison_id,
        "mode": contract.mode,
        "selector": contract.selector,
        "seed": contract.seed,
        "screening": {
            "stride": screening_stride,
            "windows": selected_tasks,
            "record": windows.to_dict(),
        },
        "state_layout": list(state_layout),
        "state_kinds": list(state_kinds),
        "criterion": criterion,
        "world": world_identity,
    }
    if resolved:
        inputs["interventions"] = [r.identity for r in resolved]
    artifact_hash = artifact_id("plans", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if contract.mode == "closed_loop":
            arrays, extra_meta = _produce_closed_loop(
                adapter,
                dataset,
                windows,
                contract=contract,
                planner=planner,
                cost=cost,
                oracle=oracle,
                model=model,
                resolved_interventions=resolved,
            )
        elif contract.mode == "fixed_pool":
            arrays, extra_meta = _produce_fixed_pool(
                adapter,
                dataset,
                windows,
                contract=contract,
                solver=solver,
                oracle=oracle,
                model=model,
                resolved_interventions=resolved,
            )
        elif contract.mode == "control":
            arrays, extra_meta = _produce_control(
                adapter,
                dataset,
                windows,
                contract=contract,
                action_low=action_low,
                action_high=action_high,
            )
        else:
            raise ValueError(f"produce_plans does not support mode {contract.mode!r}")

        meta: dict[str, Any] = {
            "contract": contract.to_dict(),
            "certification_contract": certification.to_dict(),
            "comparison_record": comparison_record,
            "comparison_id": comparison_id,
            "native_execution": True,
            "oracle_capability": {
                "supported": isinstance(adapter, OraclePolicy),
                "reason": None
                if isinstance(adapter, OraclePolicy)
                else "adapter_has_no_oracle_policy",
            },
            "inputs": inputs,
            "simulation_semantics": simulation_semantics_for(adapter.env_id),
            "screening": windows.to_dict(),
            "state_layout": list(state_layout),
            "state_kinds": list(state_kinds),
            "criterion": criterion,
            **extra_meta,
        }
        return arrays, meta

    return store.get_or_produce(artifact_hash, produce)
