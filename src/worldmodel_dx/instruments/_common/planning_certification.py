"""Pure planning evidence assembly and paired oracle validity gate."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import Any

import numpy as np

from worldmodel_dx.core.artifacts.identity import canonical_json_bytes
from worldmodel_dx.core.artifacts.plans.contracts import (
    CertificationContract,
    certification_contract_from_mapping,
    guard_claim_scope,
)
from worldmodel_dx.instruments._common.acceptance import (
    ControlEvidence,
    EvidenceIdentity,
    EvidenceTarget,
    MeasurementEvidence,
    UncertaintyEvidence,
    UnitEvidence,
    assess_measurement,
)


def evaluate_planning_evidence(
    episodes: dict[str, np.ndarray],
    *,
    controls: dict[str, dict[str, np.ndarray]],
    params: dict[str, Any] | None,
    certification: CertificationContract | dict[str, Any] | None,
    consumer_run_id: str | None,
) -> dict[str, Any]:
    """Return recorded gate and acceptance results without accessing runtime resources."""
    params = params or {}
    meta = params.get("meta", {})
    if not isinstance(meta, dict):
        raise ValueError("planning artifact metadata must be a mapping")
    primary = meta.get("plans", {})
    if not isinstance(primary, dict):
        raise ValueError("primary plans metadata must be a mapping")
    raw_contract = primary.get("certification_contract") if certification is None else certification
    contract = certification_contract_from_mapping(raw_contract or {})
    target = EvidenceTarget(contract.evidence_target)
    comparison = primary.get("comparison_record", primary.get("comparison"))
    comparison_id = primary.get("comparison_id")
    screening = primary.get("screening")
    native_value = primary.get("native_execution", primary.get("native", False))
    if not isinstance(native_value, bool):
        raise ValueError("native_execution metadata must be an explicit boolean")
    native = native_value
    semantics = primary.get("simulation_semantics")
    if semantics is None and native:
        raise ValueError("native planning measurement is missing simulation fidelity semantics")
    if semantics is not None:
        guard_claim_scope(semantics, contract.claim_scope)

    if not isinstance(comparison, dict) or not isinstance(comparison_id, str):
        return _incomplete("identity_incomplete", comparison_id, contract)
    expected_id = "sha256:" + hashlib.sha256(canonical_json_bytes(comparison)).hexdigest()
    if comparison_id != expected_id:
        raise ValueError("planning comparison ID does not match its canonical record")
    world_record = comparison.get("world")
    if not isinstance(world_record, dict):
        raise ValueError("planning comparison is missing its semantic world record")
    if semantics is not None and semantics != world_record.get("simulation_semantics"):
        raise ValueError("planning simulation fidelity differs from canonical comparison identity")
    saved_contract = comparison.get("certification")
    if saved_contract != contract.to_dict():
        raise ValueError(
            "certification contract differs from the canonical planning comparison identity"
        )
    taskset = comparison.get("taskset", {})
    if not isinstance(taskset, dict):
        raise ValueError("planning comparison taskset must be a mapping")
    selection_id = taskset.get("selection_id")
    selected_ids = taskset.get("selected_task_ids")
    selection_record = taskset.get("record")
    dataset_identity = comparison.get("dataset_identity")
    if (
        not isinstance(selection_id, str)
        or not isinstance(selected_ids, list)
        or not isinstance(selection_record, dict)
        or not isinstance(dataset_identity, dict)
    ):
        return _incomplete("identity_incomplete", comparison_id, contract)
    expected_selection_id = (
        "sha256:" + hashlib.sha256(canonical_json_bytes(selection_record)).hexdigest()
    )
    if selection_id != expected_selection_id:
        raise ValueError("planning selection ID does not match its canonical record")
    selected_group = selection_record.get("selected_goals")
    recorded_ids = selected_group.get("ids") if isinstance(selected_group, dict) else None
    if (
        not isinstance(recorded_ids, list)
        or any(
            not isinstance(item, dict) or not isinstance(item.get("episode_uid"), str)
            for item in recorded_ids
        )
        or [item["episode_uid"] for item in recorded_ids] != selected_ids
    ):
        raise ValueError("planning selection IDs contradict the immutable screening record")
    if any(not isinstance(item, str) or not item.strip() for item in selected_ids) or len(
        set(selected_ids)
    ) != len(selected_ids):
        raise ValueError("planning task IDs must be unique non-empty strings")
    population_id = "sha256:" + hashlib.sha256(canonical_json_bytes(dataset_identity)).hexdigest()
    identity = EvidenceIdentity(population_id, comparison_id, selection_id)

    # Validate every supplied alias before the empty-cohort return. An empty estimate has no
    # MeasurementEvidence, but contradictory stored controls remain malformed input.
    for alias in ("oracle_plans", "random_plans"):
        control_meta = meta.get(alias)
        if control_meta is None:
            continue
        if not isinstance(control_meta, dict):
            raise ValueError(f"{alias} metadata must be a mapping")
        control_comparison = control_meta.get("comparison_record", control_meta.get("comparison"))
        if control_comparison != comparison or control_meta.get("comparison_id") != comparison_id:
            raise ValueError(f"planning comparison identity mismatch for {alias}")
        control_native = control_meta.get("native_execution", control_meta.get("native", False))
        if not isinstance(control_native, bool) or control_native != native:
            raise ValueError(f"native execution status mismatch for {alias}")
        control_semantics = control_meta.get("simulation_semantics")
        if control_semantics != world_record.get("simulation_semantics"):
            raise ValueError(f"simulation fidelity mismatch for {alias}")

    ids = _episode_task_ids(episodes, selected_ids, require_explicit=native)
    if set(ids) != set(selected_ids):
        raise ValueError(
            "primary episode task identity differs from the immutable selected taskset"
        )
    final_success = _strict_success_array(episodes, len(ids), "primary")
    official_success = np.asarray(episodes.get("official_success"))
    if official_success.shape != (len(ids),) or official_success.dtype.kind != "b":
        raise ValueError(
            "primary official_success must be a one-dimensional boolean array aligned with task IDs"
        )
    oracle = controls.get("oracle")
    random_policy = controls.get("random_policy")
    for kind, alias, data in (
        ("oracle", "oracle_plans", oracle),
        ("random_policy", "random_plans", random_policy),
    ):
        if data is None:
            continue
        control_meta = meta.get(alias)
        if not isinstance(control_meta, dict):
            raise ValueError(f"{alias} arrays have no persisted artifact identity")
        control_ids = _episode_task_ids(data, selected_ids, require_explicit=native)
        if set(control_ids) != set(ids):
            raise ValueError(f"{kind} control task identity differs from primary taskset")
        _strict_success_array(data, len(control_ids), kind)
        ref = params.get("artifact_refs", {}).get(alias)
        if not isinstance(ref, str) or not ref.startswith("artifact:") or ref == "artifact:":
            raise ValueError(f"{kind} control is missing an actual artifact reference")
    screening_valid = _validate_screening(screening, selection_id, selected_ids)
    if len(ids) == 0:
        return {
            "comparison_id": comparison_id,
            "comparison_record": comparison,
            "estimate": None,
            "estimate_available": False,
            "eligibility": "incomplete",
            "eligibility_reason": "empty_population",
            "measurement_evidence": None,
            "gate": {
                "status": "unavailable",
                "reason": "empty_population",
                "lower": None,
                "upper": None,
                "reference": comparison_id,
            },
            "certification_contract": contract.to_dict(),
        }

    if native and (not consumer_run_id or not consumer_run_id.strip()):
        return _incomplete("native_execution_run_id_missing", comparison_id, contract)
    gate = _paired_gate(oracle, random_policy, ids, contract, comparison_id)
    estimate = float(np.mean(final_success.astype(np.float64)))
    oracle_capability = primary.get("oracle_capability")
    oracle_unavailable = None
    if isinstance(oracle_capability, dict) and oracle_capability.get("supported") is False:
        oracle_unavailable = {"reason": oracle_capability.get("reason") or "oracle_unsupported"}

    control_evidence: list[ControlEvidence] = []
    for kind, alias, data in (
        ("oracle", "oracle_plans", oracle),
        ("random_policy", "random_plans", random_policy),
    ):
        if kind not in contract.required_control_kinds or data is None:
            continue
        control_evidence.append(
            ControlEvidence(
                kind=kind,
                run_id=consumer_run_id,
                native=native,
                completed=True,
                identity=identity,
                reference=params["artifact_refs"][alias],
                contrasted_confound="policy performance under a matched taskset",
                matched_quantities=(
                    "taskset",
                    "world",
                    "action_coordinates",
                    "budget",
                    "criterion",
                ),
                changed_quantity=kind,
                invalidation_rule="invalidate when shared comparison identity differs",
            )
        )
    if target is EvidenceTarget.CERTIFICATION:
        if not native:
            return _incomplete("native_execution_missing", comparison_id, contract)
        if not screening_valid:
            return _incomplete("screening_missing", comparison_id, contract)
        if len(control_evidence) < len(contract.required_control_kinds):
            missing_kind = next(
                (
                    kind
                    for kind in contract.required_control_kinds
                    if all(item.kind != kind for item in control_evidence)
                ),
                "control",
            )
            return _incomplete(
                f"compatible_control_missing:{missing_kind}", comparison_id, contract
            )
    unavailable = set(contract.intentionally_unavailable)
    if target is EvidenceTarget.DESCRIPTIVE:
        missing: set[str] = set()
        if not native:
            missing.add("native_execution")
        if len(control_evidence) < len(contract.required_control_kinds):
            missing.add("matched_controls")
        if not screening_valid:
            missing.add("screening")
        if gate["status"] == "unavailable":
            missing.update(("validity_gate", "uncertainty"))
        if len(ids) < 2:
            missing.add("uncertainty")
        required_missing = missing - unavailable
        if required_missing:
            return _incomplete(
                "descriptive_prerequisite_unmarked:" + ",".join(sorted(required_missing)),
                comparison_id,
                contract,
            )
        unavailable.update(missing)

    gate_passed = (
        True if gate["status"] == "passed" else False if gate["status"] == "failed" else None
    )
    lower, upper = gate.get("lower"), gate.get("upper")
    uncertainty = None
    if lower is not None and upper is not None and len(ids) > 1:
        uncertainty = UncertaintyEvidence(
            method=contract.uncertainty_method,
            lower=lower,
            upper=upper,
            units=UnitEvidence(tuple(ids), tuple(ids)),
        )
    evidence = MeasurementEvidence(
        target=target,
        target_selected_before_execution=True,
        target_changed_after_execution=False,
        estimand="episode_final_success_rate",
        identity=identity,
        measurement_run_id=consumer_run_id,
        measurement_native=native,
        estimate=estimate,
        reference=f"comparison:{comparison_id}",
        required_control_kinds=contract.required_control_kinds,
        controls=tuple(control_evidence),
        screening_passed=True if screening_valid else None,
        gate_passed=gate_passed,
        uncertainty=uncertainty,
        intentionally_unavailable=(
            tuple(sorted(unavailable)) if target is EvidenceTarget.DESCRIPTIVE else ()
        ),
    )
    decision = assess_measurement(evidence)
    return {
        "comparison_id": comparison_id,
        "comparison_record": comparison,
        "estimate": estimate,
        "estimate_available": True,
        "eligibility": decision.state.value,
        "eligibility_reason": decision.reason,
        "measurement_evidence": _evidence_dict(evidence),
        "gate": gate,
        "certification_contract": contract.to_dict(),
        **({"oracle_unavailable": oracle_unavailable} if oracle_unavailable is not None else {}),
    }


def _episode_task_ids(
    episodes: dict[str, np.ndarray], selected_ids: list[str], *, require_explicit: bool = False
) -> tuple[str, ...]:
    if "task_ids" not in episodes:
        if require_explicit:
            raise ValueError("native planning evidence requires persisted episode task_ids")
        values = selected_ids
    else:
        raw = np.asarray(episodes["task_ids"])
        if raw.ndim != 1 or raw.dtype.kind not in "US":
            raise ValueError("episode task_ids must be a one-dimensional string array")
        values = raw.tolist()
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("episode task IDs must be non-empty strings")
    result = tuple(values)
    if len(set(result)) != len(result):
        raise ValueError("episode task IDs must be unique")
    return result


def _strict_success_array(episodes: dict[str, np.ndarray], expected: int, label: str) -> np.ndarray:
    if "final_success" not in episodes:
        raise ValueError(f"{label} episode outcomes are missing final_success")
    values = np.asarray(episodes["final_success"])
    if values.shape != (expected,) or values.dtype.kind != "b":
        raise ValueError(
            f"{label} final_success must be a one-dimensional boolean array aligned with task IDs"
        )
    return values


def _validate_screening(screening: Any, selection_id: str, selected_ids: list[str]) -> bool:
    if screening is None:
        return False
    if not isinstance(screening, dict) or screening.get("schema") != "planning-goal-screening-v1":
        raise ValueError("malformed native screening record")
    selected = screening.get("selected_goals")
    if (
        not isinstance(selected, dict)
        or selected.get("count") != len(selected_ids)
        or selected.get("unit") != "goals"
    ):
        raise ValueError("malformed native selected-goal screening count")
    selected_rows = selected.get("ids")
    if not isinstance(selected_rows, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("episode_uid"), str)
        for item in selected_rows
    ):
        raise ValueError("native screening record contains malformed task IDs")
    if [item["episode_uid"] for item in selected_rows] != selected_ids:
        raise ValueError("native screening task IDs differ from the immutable selection")
    expected_selection_id = "sha256:" + hashlib.sha256(canonical_json_bytes(screening)).hexdigest()
    if expected_selection_id != selection_id:
        raise ValueError("native screening record does not match the immutable selection ID")
    for field, unit in (
        ("visited_episodes", "episodes"),
        ("candidate_starts", "candidate_starts"),
        ("screened_out", "candidate_starts"),
        ("already_solved", "candidate_starts"),
        ("eligible_candidates", "candidate_starts"),
        ("not_visited_due_to_episode_cap", "episodes"),
    ):
        record = screening.get(field)
        if (
            not isinstance(record, dict)
            or record.get("unit") != unit
            or not isinstance(record.get("count"), int)
            or isinstance(record.get("count"), bool)
            or record["count"] < 0
        ):
            raise ValueError(f"malformed native screening field: {field}")
    return True


def _paired_gate(
    oracle: Any,
    random_policy: Any,
    ids: tuple[str, ...],
    contract: CertificationContract,
    reference: str,
) -> dict[str, Any]:
    if oracle is None or random_policy is None or len(ids) < 2:
        return {
            "status": "unavailable",
            "reason": "paired_controls_or_uncertainty_missing",
            "lower": None,
            "upper": None,
            "reference": reference,
        }
    oracle_ids = _episode_task_ids(oracle, list(ids), require_explicit=True)
    random_ids = _episode_task_ids(random_policy, list(ids), require_explicit=True)
    oracle_success = _strict_success_array(oracle, len(oracle_ids), "oracle")
    random_success = _strict_success_array(random_policy, len(random_ids), "random_policy")
    if set(oracle_ids) != set(ids) or set(random_ids) != set(ids):
        raise ValueError("control task identity differs from primary taskset")
    oracle_by_id = dict(zip(oracle_ids, oracle_success.tolist(), strict=True))
    random_by_id = dict(zip(random_ids, random_success.tolist(), strict=True))
    ordered_ids = sorted(ids)
    delta = np.asarray(
        [oracle_by_id[task_id] - random_by_id[task_id] for task_id in ordered_ids], dtype=np.float64
    )
    rng = np.random.Generator(np.random.PCG64(contract.uncertainty_seed))
    indices = rng.integers(0, len(ids), size=(contract.n_resamples, len(ordered_ids)))
    means = delta[indices].mean(axis=1)
    tail = (1.0 - contract.confidence) / 2.0
    lower, upper = (float(x) for x in np.quantile(means, [tail, 1.0 - tail], method="linear"))
    if lower > contract.gate_boundary:
        status, reason = "passed", "lower_bound_above_boundary"
    elif upper < contract.gate_boundary:
        status, reason = "failed", "upper_bound_below_boundary"
    else:
        status = "inconclusive"
        reason = (
            "interval_touches_boundary"
            if lower == contract.gate_boundary or upper == contract.gate_boundary
            else "interval_crosses_boundary"
        )
    return {
        "status": status,
        "reason": reason,
        "lower": lower,
        "upper": upper,
        "reference": reference,
    }


def _incomplete(
    reason: str, reference: Any, contract: CertificationContract | None = None
) -> dict[str, Any]:
    return {
        "comparison_id": reference,
        "estimate": None,
        "estimate_available": False,
        "eligibility": "incomplete",
        "eligibility_reason": reason,
        "measurement_evidence": None,
        "gate": {
            "status": "unavailable",
            "reason": reason,
            "lower": None,
            "upper": None,
            "reference": reference,
        },
        "certification_contract": contract.to_dict() if contract else None,
    }


def _evidence_dict(evidence: MeasurementEvidence) -> dict[str, Any]:
    result = asdict(evidence)
    result["target"] = evidence.target.value
    return result
