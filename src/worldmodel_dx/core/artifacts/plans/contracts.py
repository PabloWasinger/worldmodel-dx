"""Plans contracts: `PlannerContract`, `TaskContract`, `EvaluationContract` (design
"Contracts": contracts.py; proposal "What Changes": "the three contracts ported with
`validate`; the contract is part of the identity and copied into the artifact").

Ports `jepa_interp.mpc.contracts` (`WMDX_LEGACY_REPO` at `2e5abcb`) over dataclasses instead
of `omegaconf.DictConfig`: no `from_config`, no `cfg`/`allow_control` escape hatch on
`validate` -- a control-only selector or `planner.open_loop=True` is valid if and only if
`mode == "control"`, a pure function of the contract's own fields. Two departures from the
origin, both scoped by this change's non-goals (proposal.md "Non-goals": "no probe-based
selectors"; design decision 8: "`goal_latent_only` is not ported"):

- `SELECTOR_NAMES`/`CONTROL_SELECTOR_NAMES` drop every `probe_*` name; the only deployed
  selector is `latent_mse` (`cost.py::LatentMSECost`, task 3.2) and the only control-only one
  is `oracle` (`cost.py::SimulatorCost`, design decision 1).
- `EVALUATION_MODES` drops `goal_latent_only`.

`PlannerContract` carries `cost` and `open_loop` as its own fields (design "Contracts": listed
there), which the origin kept on the bare `cfg.planner` outside the frozen contract.

`validate()` is what a contract's own construction and every downstream consumer trust instead
of re-checking fields piecemeal (design decision 5, "identity includes the contract":
`artifact_id("plans", 1, {..., contract, ...})`, so two contracts give two artifacts and
`meta.contract` lets an instrument refuse arrays produced under another contract; spec
"Contract validation and identity"). `to_dict()` is the JSON-safe nested mapping `meta.json`
stores.

Implemented by task 2.2, against `tests/core/plans/test_contracts.py` (task 2.1), a port of
`tests/test_mpc_contracts.py` at `2e5abcb`.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any

#: The only protocol version this change plans under (design "Context": "the origin's MPC
#: protocol v3"). `EvaluationContract.validate` refuses any other value.
PROTOCOL_V3 = "v3"

#: Selectors a deployed cell may choose the executed plan with (module docstring: `probe_*`
#: dropped, scoped to `port-probing-instruments`).
SELECTOR_NAMES = ("latent_mse",)

#: Selectors that may only choose a policy in an explicit `mode="control"` cell: the analytic
#: `oracle` and the seeded physical-action `random` baseline.
CONTROL_SELECTOR_NAMES = ("oracle", "random")

#: Supported evaluation modes (design decision 8: `goal_latent_only` not ported -- "its metric
#: belongs to the instruments and its arrays are a subset of `fixed_pool`").
EVALUATION_MODES = ("closed_loop", "fixed_pool", "control")

SIMULATION_SEMANTICS_SCHEMA = "planning-simulation-semantics-v1"


def simulation_semantics_for(env_id: str) -> dict[str, Any]:
    """Describe live stepping and canonical-state simulation for a planning artifact.

    Reads `exact_continuation` off the registered adapter class in `ADAPTERS`
    (`add-env-capabilities` design decision 5), never a hardcoded env-id set: an unregistered
    `env_id`, or one whose adapter does not declare `Simulates`, fails closed to `False`. The
    synthetic fixture has a complete public state and pure matching dynamics
    (`exact_continuation = True`); PushT's public state omits warm contact state and therefore
    only supports canonical reconstruction (`exact_continuation = False`).
    """
    if not isinstance(env_id, str) or not env_id.strip():
        raise ValueError("simulation semantics require a non-empty env_id")
    # Imported here, not at module level: `core.artifacts` stays importable without pulling in
    # `core.env.adapters`' own dependencies (mirrors `collect.py`'s late `ADAPTERS` import,
    # design decision 5).
    from worldmodel_dx.core.env.adapters import ADAPTERS

    adapter_cls = ADAPTERS.get(env_id)
    exact_live_continuation = bool(getattr(adapter_cls, "exact_continuation", False))
    return {
        "schema": SIMULATION_SEMANTICS_SCHEMA,
        "env_id": env_id,
        "live_execution": "observed_adapter_steps",
        "candidate_simulation": "canonical_public_state",
        "exact_live_continuation": exact_live_continuation,
    }


def guard_claim_scope(record: Any, claim_scope: str) -> None:
    """Reject claims that the recorded adapter semantics cannot support.

    This is a pure check over the persisted semantic record, suitable for a measurement
    instrument to apply without accessing a model or an environment.
    """
    if not isinstance(record, dict) or record.get("schema") != SIMULATION_SEMANTICS_SCHEMA:
        raise ValueError("missing or unsupported planning simulation semantic schema")
    if not isinstance(record.get("env_id"), str) or not record["env_id"].strip():
        raise ValueError("simulation semantic record is missing env_id")
    if record != simulation_semantics_for(record["env_id"]):
        raise ValueError("malformed or unsupported planning simulation semantic record")
    if claim_scope == "live_success":
        if record.get("live_execution") != "observed_adapter_steps":
            raise ValueError("live_success requires observed adapter-step semantics")
        return
    if claim_scope == "exact_counterfactual":
        if record.get("exact_live_continuation") is not True:
            raise ValueError(f"{record['env_id']} cannot support exact physical continuation")
        return
    raise ValueError(f"unsupported claim scope: {claim_scope!r}")


@dataclass(frozen=True)
class PlannerContract:
    """The planner numbers that make two cells comparable (design "Contracts")."""

    horizon: int
    num_samples: int
    n_steps: int
    topk: int
    var_scale: float
    receding_horizon: int
    warm_start: bool
    cost: str
    open_loop: bool


@dataclass(frozen=True)
class TaskContract:
    """The task numbers that make two cells comparable (design "Contracts")."""

    episodes: int
    goal_offset: int
    eval_budget: int
    min_block_displacement: float


@dataclass(frozen=True)
class EvaluationContract:
    """One evaluation cell's full, validated contract (design "Contracts"; decision 5: part
    of the plans artifact's identity, copied into `meta.contract`)."""

    protocol: str
    mode: str
    selector: str
    seed: int
    planner: PlannerContract
    task: TaskContract

    def validate(self) -> None:
        """Raise `ValueError` on the first thing that would make this contract incomparable,
        invalid, or unsafe to run (module docstring: no `cfg`, no `allow_control` -- every
        check is a pure function of this contract's own fields)."""
        if self.protocol != PROTOCOL_V3:
            raise ValueError(
                f"EvaluationContract requires protocol {PROTOCOL_V3!r}, got {self.protocol!r}"
            )
        if self.mode not in EVALUATION_MODES:
            raise ValueError(
                f"Unsupported evaluation mode: {self.mode!r}; expected one of {EVALUATION_MODES}"
            )
        positive = {
            "planner.horizon": self.planner.horizon,
            "planner.num_samples": self.planner.num_samples,
            "planner.n_steps": self.planner.n_steps,
            "planner.topk": self.planner.topk,
            "planner.var_scale": self.planner.var_scale,
            "planner.receding_horizon": self.planner.receding_horizon,
            "task.episodes": self.task.episodes,
            "task.goal_offset": self.task.goal_offset,
            "task.eval_budget": self.task.eval_budget,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError(f"MPC contract values must be positive: {', '.join(invalid)}")
        if self.task.min_block_displacement < 0:
            raise ValueError("task.min_block_displacement must be non-negative")
        if self.planner.topk < 2:
            raise ValueError("planner.topk must be at least 2 for the sample standard deviation")
        if self.planner.topk > self.planner.num_samples:
            raise ValueError("planner.topk must be <= planner.num_samples")
        if self.planner.receding_horizon > self.planner.horizon:
            raise ValueError("planner.receding_horizon must be <= planner.horizon")

        all_selectors = SELECTOR_NAMES + CONTROL_SELECTOR_NAMES
        if self.selector not in all_selectors:
            raise ValueError(
                f"Unsupported terminal selector: {self.selector!r}; expected one of {all_selectors}"
            )
        is_control_selector = self.selector in CONTROL_SELECTOR_NAMES
        if is_control_selector and self.mode != "control":
            raise ValueError(f"Selector {self.selector!r} is control-only; mode is {self.mode!r}")
        if self.planner.open_loop and self.mode != "control":
            raise ValueError("planner.open_loop is available only in control mode")

    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe nested mapping, not the dataclasses themselves -- what `meta.json`
        stores (decision 5: "the contract is part of the identity and copied into the
        artifact")."""
        return {
            "protocol": self.protocol,
            "mode": self.mode,
            "selector": self.selector,
            "seed": self.seed,
            "planner": asdict(self.planner),
            "task": asdict(self.task),
        }


@dataclass(frozen=True)
class CertificationContract:
    """Pre-execution target, control scope and paired validity-gate contract."""

    evidence_target: str = "certification"
    claim_scope: str = "live_success"
    independent_unit: str = "episode"
    required_control_kinds: tuple[str, ...] = ("oracle", "random_policy")
    intentionally_unavailable: tuple[str, ...] = ()
    gate_id: str = "paired-oracle-discrimination-v1"
    gate_boundary: float = 0.0
    uncertainty_method: str = "paired_episode_bootstrap"
    n_resamples: int = 1000
    confidence: float = 0.95
    uncertainty_seed: int = 0
    schema: str = "planning-certification-v1"

    def validate(self) -> None:
        from math import isfinite

        if self.schema != "planning-certification-v1":
            raise ValueError("unsupported CertificationContract schema")
        if not isinstance(self.evidence_target, str) or self.evidence_target not in {
            "certification",
            "descriptive",
        }:
            raise ValueError("evidence_target must be certification or descriptive")
        if not isinstance(self.claim_scope, str) or self.claim_scope not in {
            "live_success",
            "exact_counterfactual",
        }:
            raise ValueError("unsupported certification claim_scope")
        if self.independent_unit != "episode":
            raise ValueError("certification independent_unit is fixed to episode")
        if self.gate_id != "paired-oracle-discrimination-v1":
            raise ValueError("unsupported certification gate_id")
        if self.uncertainty_method != "paired_episode_bootstrap":
            raise ValueError("unsupported certification uncertainty_method")
        if (
            isinstance(self.n_resamples, bool)
            or not isinstance(self.n_resamples, int)
            or self.n_resamples != 1000
        ):
            raise ValueError("n_resamples is fixed to 1000 for certification schema v1")
        if (
            isinstance(self.uncertainty_seed, bool)
            or not isinstance(self.uncertainty_seed, int)
            or self.uncertainty_seed < 0
        ):
            raise ValueError("uncertainty_seed must be a nonnegative integer")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not isfinite(self.confidence)
            or self.confidence != 0.95
        ):
            raise ValueError("confidence is fixed to 0.95 for certification schema v1")
        if (
            isinstance(self.gate_boundary, bool)
            or not isinstance(self.gate_boundary, (int, float))
            or not isfinite(self.gate_boundary)
            or self.gate_boundary != 0.0
        ):
            raise ValueError("gate_boundary is fixed to finite zero")
        if not isinstance(self.required_control_kinds, tuple) or any(
            not isinstance(kind, str) for kind in self.required_control_kinds
        ):
            raise ValueError("required_control_kinds must be a tuple of strings")
        if len(set(self.required_control_kinds)) != len(self.required_control_kinds):
            raise ValueError("required_control_kinds must not contain duplicates")
        allowed_controls = {"oracle", "random_policy"}
        if set(self.required_control_kinds) - allowed_controls:
            raise ValueError("required_control_kinds contains an unknown control kind")
        if not isinstance(self.intentionally_unavailable, tuple) or any(
            not isinstance(marker, str) for marker in self.intentionally_unavailable
        ):
            raise ValueError("intentionally_unavailable must be a tuple of strings")
        allowed_markers = {
            "native_execution",
            "matched_controls",
            "screening",
            "validity_gate",
            "uncertainty",
        }
        if (
            len(set(self.intentionally_unavailable)) != len(self.intentionally_unavailable)
            or set(self.intentionally_unavailable) - allowed_markers
        ):
            raise ValueError("intentionally_unavailable contains unknown or duplicate markers")
        if self.evidence_target == "certification":
            if self.required_control_kinds != ("oracle", "random_policy"):
                raise ValueError("certification requires ordered oracle and random_policy controls")
            if self.intentionally_unavailable:
                raise ValueError("certification cannot declare unavailable prerequisites")
        elif not self.intentionally_unavailable:
            raise ValueError("descriptive target requires unavailable prerequisite markers")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema": self.schema,
            "evidence_target": self.evidence_target,
            "claim_scope": self.claim_scope,
            "independent_unit": self.independent_unit,
            "required_control_kinds": list(self.required_control_kinds),
            "intentionally_unavailable": list(self.intentionally_unavailable),
            "gate_id": self.gate_id,
            "gate_boundary": float(self.gate_boundary),
            "uncertainty_method": self.uncertainty_method,
            "n_resamples": self.n_resamples,
            "confidence": float(self.confidence),
            "uncertainty_seed": self.uncertainty_seed,
        }


def certification_contract_from_mapping(payload: Any) -> CertificationContract:
    """Parse and validate a full typed contract or a short pre-execution profile."""
    if isinstance(payload, CertificationContract):
        payload.validate()
        return payload
    if not isinstance(payload, dict):
        raise ValueError("certification contract must be a mapping")
    profile_fields = {
        "evidence_target",
        "claim_scope",
        "required_control_kinds",
        "intentionally_unavailable",
    }
    if set(payload) <= profile_fields:
        payload = {**payload}
        defaults = CertificationContract()
        for name in ("required_control_kinds", "intentionally_unavailable"):
            value = payload.get(name, getattr(defaults, name))
            if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
                raise ValueError(f"{name} must be a sequence of strings")
            payload[name] = tuple(value)
        full = defaults.to_dict()
        full["required_control_kinds"] = defaults.required_control_kinds
        full["intentionally_unavailable"] = defaults.intentionally_unavailable
        full.update(payload)
        payload = full
    else:
        fields = {
            "schema",
            "evidence_target",
            "claim_scope",
            "independent_unit",
            "required_control_kinds",
            "intentionally_unavailable",
            "gate_id",
            "gate_boundary",
            "uncertainty_method",
            "n_resamples",
            "confidence",
            "uncertainty_seed",
        }
        if set(payload) != fields:
            raise ValueError("certification contract mapping is incomplete or has unknown fields")
        payload = {**payload}
        for name in ("required_control_kinds", "intentionally_unavailable"):
            value = payload[name]
            if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
                raise ValueError(f"{name} must be a sequence of strings")
            payload[name] = tuple(value)
    contract = CertificationContract(**payload)
    contract.validate()
    return contract


def build_planning_comparison(
    *,
    evaluation_contract: dict[str, Any],
    dataset_identity: dict[str, Any],
    world: dict[str, Any],
    action_coordinates: dict[str, Any],
    criterion: dict[str, Any],
    taskset: dict[str, Any],
    rng_protocol: dict[str, Any] | str,
    effective_budget: dict[str, Any],
    observed_stop_policy: dict[str, Any] | str,
    certification: CertificationContract | dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Build and fingerprint the complete shared comparison record."""
    from worldmodel_dx.core.artifacts.identity import canonical_json_bytes

    if not isinstance(evaluation_contract, dict) or not {"mode", "selector"} <= set(
        evaluation_contract
    ):
        raise ValueError("evaluation_contract must include its mode and selector")
    if not isinstance(dataset_identity, dict) or not dataset_identity:
        raise ValueError("dataset_identity must be a non-empty mapping")
    if not isinstance(world, dict) or not world:
        raise ValueError("world must be a non-empty semantic mapping")
    if not isinstance(action_coordinates, dict) or not action_coordinates:
        raise ValueError("action_coordinates must be a non-empty canonical mapping")
    if not isinstance(criterion, dict) or not criterion:
        raise ValueError("criterion must be a non-empty mapping")
    if not isinstance(taskset, dict) or not taskset:
        raise ValueError("taskset and immutable selection identity are required")
    if not isinstance(effective_budget, dict) or not effective_budget:
        raise ValueError("effective_budget must include bounded quantities and units")
    required_entries = {
        "dataset_identity": {"sources", "num_steps", "frameskip"},
        "world": {"env_id", "env_kwargs", "simulation_semantics"},
        "action_coordinates": {
            "schema",
            "units",
            "action_dim",
            "action_block_size",
            "action_low",
            "action_high",
            "model_coordinate_transform",
        },
        "criterion": {"id", "units", "threshold", "comparison_operator", "success_relation"},
        "taskset": {"selection_id", "record", "selected_task_ids"},
        "effective_budget": {
            "physical_steps",
            "physical_step_units",
            "windows",
            "window_units",
            "episodes",
            "episode_units",
        },
    }
    components = {
        "dataset_identity": dataset_identity,
        "world": world,
        "action_coordinates": action_coordinates,
        "criterion": criterion,
        "taskset": taskset,
        "effective_budget": effective_budget,
    }
    for component, required in required_entries.items():
        if not required <= set(components[component]):
            missing = ", ".join(sorted(required - set(components[component])))
            raise ValueError(f"{component} is missing required comparison fields: {missing}")
    sources = dataset_identity.get("sources")
    source_fields = {
        "dataset_id",
        "dataset_uid",
        "content_hash",
        "selection",
        "n_episodes",
        "n_selected_episodes",
        "split_sizes",
        "split_rule",
    }
    if (
        not isinstance(sources, list)
        or not sources
        or any(
            not isinstance(source, dict) or not source_fields <= set(source) for source in sources
        )
    ):
        raise ValueError("dataset_identity.sources must contain complete source identity records")
    if (
        isinstance(dataset_identity["num_steps"], bool)
        or not isinstance(dataset_identity["num_steps"], int)
        or dataset_identity["num_steps"] < 1
    ):
        raise ValueError("dataset_identity.num_steps must be a positive integer")
    if (
        isinstance(dataset_identity["frameskip"], bool)
        or not isinstance(dataset_identity["frameskip"], int)
        or dataset_identity["frameskip"] < 1
    ):
        raise ValueError("dataset_identity.frameskip must be a positive integer")
    if (
        not isinstance(world["env_id"], str)
        or not world["env_id"].strip()
        or not isinstance(world["env_kwargs"], dict)
    ):
        raise ValueError("world must contain a non-empty env_id and env_kwargs mapping")
    semantics = world["simulation_semantics"]
    if not isinstance(semantics, dict) or semantics != simulation_semantics_for(world["env_id"]):
        raise ValueError("world must contain a validated simulation fidelity record")
    if (
        action_coordinates["schema"] != "planning-action-coordinates-v1"
        or action_coordinates["units"] != "physical_actions"
    ):
        raise ValueError("action_coordinates must use the versioned physical-action convention")
    action_dim = action_coordinates["action_dim"]
    if isinstance(action_dim, bool) or not isinstance(action_dim, int) or action_dim < 1:
        raise ValueError("action_coordinates.action_dim must be a positive integer")
    if (
        isinstance(action_coordinates["action_block_size"], bool)
        or not isinstance(action_coordinates["action_block_size"], int)
        or action_coordinates["action_block_size"] < 1
    ):
        raise ValueError("action_coordinates.action_block_size must be a positive integer")
    if (
        not isinstance(action_coordinates["model_coordinate_transform"], str)
        or not action_coordinates["model_coordinate_transform"].strip()
    ):
        raise ValueError("action_coordinates must declare model coordinate transform")
    for bound_name in ("action_low", "action_high"):
        bound = action_coordinates[bound_name]
        if (
            not isinstance(bound, list)
            or len(bound) != action_dim
            or any(
                not isinstance(value, (int, float)) or isinstance(value, bool) for value in bound
            )
        ):
            raise ValueError(
                f"action_coordinates.{bound_name} must contain one numeric bound "
                "per action dimension"
            )
    if any(
        low >= high
        for low, high in zip(
            action_coordinates["action_low"], action_coordinates["action_high"], strict=True
        )
    ):
        raise ValueError("action_coordinates lower bounds must be less than upper bounds")
    threshold = criterion["threshold"]
    operator = criterion["comparison_operator"]
    if (
        not isinstance(criterion["id"], str)
        or not criterion["id"].strip()
        or criterion["units"] != "success_thresholds"
        or isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or threshold < 0
        or not isinstance(operator, str)
        or operator not in {"<", "<="}
        or criterion["success_relation"] != f"criterion_distance {operator} {float(threshold)}"
    ):
        raise ValueError(
            "criterion must declare a finite nonnegative threshold and supported "
            "comparison semantics"
        )
    record = taskset["record"]
    selected = taskset["selected_task_ids"]
    if (
        not isinstance(taskset["selection_id"], str)
        or not taskset["selection_id"].startswith("sha256:")
        or not isinstance(record, dict)
        or not isinstance(selected, list)
        or any(not isinstance(item, str) or not item for item in selected)
    ):
        raise ValueError(
            "taskset must contain a canonical selection identity and selected task IDs"
        )
    selected_record = (
        record.get("selected_goals", {}).get("ids")
        if isinstance(record.get("selected_goals"), dict)
        else None
    )
    if (
        selected_record is not None
        and [item.get("episode_uid") for item in selected_record if isinstance(item, dict)]
        != selected
    ):
        raise ValueError("taskset selected task IDs differ from its immutable screening record")
    if isinstance(taskset["selection_id"], str):
        selection_digest = hashlib.sha256(canonical_json_bytes(record)).hexdigest()
        if taskset["selection_id"] != f"sha256:{selection_digest}":
            raise ValueError("taskset selection_id does not match its canonical screening record")
    if not isinstance(rng_protocol, dict) or not {"schema", "generator", "seed", "scope"} <= set(
        rng_protocol
    ):
        raise ValueError("rng_protocol must declare schema, generator, seed and scope")
    if (
        not isinstance(rng_protocol["seed"], int)
        or isinstance(rng_protocol["seed"], bool)
        or rng_protocol["seed"] < 0
    ):
        raise ValueError("rng_protocol.seed must be a nonnegative integer")
    if not isinstance(observed_stop_policy, dict) or not {"schema", "priority"} <= set(
        observed_stop_policy
    ):
        raise ValueError("observed_stop_policy must declare schema and priority")
    if observed_stop_policy["priority"] != ["success", "termination", "truncation", "budget"]:
        raise ValueError("observed_stop_policy priority is unsupported")
    if not {"physical_steps", "windows", "episodes"} <= set(effective_budget):
        raise ValueError("effective_budget is missing bounded quantities")
    for count_key in ("physical_steps", "windows", "episodes"):
        value = effective_budget[count_key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"effective_budget.{count_key} must be a nonnegative integer")
    for unit_key in ("physical_step_units", "window_units", "episode_units"):
        if (
            not isinstance(effective_budget[unit_key], str)
            or not effective_budget[unit_key].strip()
        ):
            raise ValueError(f"effective_budget.{unit_key} must declare units")
    cert = certification_contract_from_mapping(certification).to_dict()
    contract = dict(evaluation_contract)
    contract.pop("mode")
    contract.pop("selector")
    record = {
        "schema": "planning-comparison-v1",
        "evaluation_contract": contract,
        "dataset_identity": dataset_identity,
        "world": world,
        "action_coordinates": action_coordinates,
        "criterion": criterion,
        "taskset": taskset,
        "rng_protocol": rng_protocol,
        "effective_budget": effective_budget,
        "observed_stop_policy": observed_stop_policy,
        "certification": cert,
    }
    digest = hashlib.sha256(canonical_json_bytes(record)).hexdigest()
    return record, f"sha256:{digest}"
