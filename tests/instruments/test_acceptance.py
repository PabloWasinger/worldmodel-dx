"""Known-answer contracts for pure scientific acceptance decisions."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import yaml

from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, InterpSuiteRun, parse_run
from worldmodel_dx.instruments._common.acceptance import (
    ClaimPrerequisite,
    ClaimStatus,
    ComparisonProvenance,
    ControlEvidence,
    Direction,
    DirectionalState,
    EvidenceIdentity,
    EvidenceTarget,
    MeasurementEvidence,
    MeasurementState,
    MetricOrientation,
    NamedPrerequisiteReference,
    PromotionEvidence,
    RemediationBasis,
    RemediationEvidence,
    ReproductionEvidence,
    ReproductionKind,
    StructuralClaimEvidence,
    StructuralClaimKind,
    UncertaintyEvidence,
    UnitEvidence,
    assess_causal_claim_structure,
    assess_directional_interval,
    assess_exact_counterfactual,
    assess_measurement,
    assess_promotion,
    assess_reproduction_remediation,
    assess_so2_claim_structure,
    assess_uncertainty,
    orient_metric_delta,
)

IDENTITY = EvidenceIdentity(
    population_id="pusht-test-v1",
    contract_id="planning-v3",
    selection_id="held-out-groups-a",
)


def test_descriptive_suite_fixture_runs_with_the_native_runner(tmp_path: Path) -> None:
    fixture = (
        Path(__file__).parents[1] / "fixtures" / "scientific-acceptance" / "descriptive-suite.yaml"
    )

    parsed = parse_run(yaml.safe_load(fixture.read_text()))

    assert isinstance(parsed, InterpSuiteRun)
    assert parsed.why
    assert parsed.exploratory is True
    assert parsed.promotion_candidates == []
    assert [next(iter(entry)) for entry in parsed.instruments] == [
        "prediction/one_step",
        "prediction/rollout_error",
    ]

    record = run_resolved(parsed, outputs_root=tmp_path, budget=Budget(n_windows=24))
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)

    assert set(metrics) == {"prediction/one_step", "prediction/rollout_error"}
    assert "mse_pred" in metrics["prediction/one_step"]
    assert "per_horizon" in metrics["prediction/rollout_error"]


def _uncertainty(*, unit_ids: tuple[str, ...] = ("episode-1", "episode-2")) -> UncertaintyEvidence:
    return UncertaintyEvidence(
        method="episode_clustered_bootstrap",
        lower=0.4,
        upper=0.8,
        units=UnitEvidence(
            observation_ids=tuple(f"window-{index}" for index in range(len(unit_ids))),
            independent_unit_ids=unit_ids,
        ),
    )


def _control(
    kind: str,
    *,
    run_id: str = "native-run-1",
    identity: EvidenceIdentity = IDENTITY,
    reference: str | None = None,
    contrasted_confound: object = "control-confound",
    matched_quantities: object = ("population", "selection"),
    changed_quantity: object = "control-assignment",
    invalidation_rule: object = "control-result-invalidates-comparison",
    native: object = True,
    completed: object = True,
) -> ControlEvidence:
    return ControlEvidence(
        kind=kind,
        run_id=run_id,
        native=cast(bool, native),
        completed=cast(bool, completed),
        identity=identity,
        reference=f"control:{kind}" if reference is None else reference,
        contrasted_confound=cast(str, contrasted_confound),
        matched_quantities=cast(tuple[str, ...], matched_quantities),
        changed_quantity=cast(str, changed_quantity),
        invalidation_rule=cast(str, invalidation_rule),
    )


def _certification_evidence(**overrides: object) -> MeasurementEvidence:
    fields: dict[str, object] = {
        "target": EvidenceTarget.CERTIFICATION,
        "target_selected_before_execution": True,
        "target_changed_after_execution": False,
        "estimand": "executed_planning_success",
        "identity": IDENTITY,
        "measurement_run_id": "native-run-1",
        "measurement_native": True,
        "estimate": 0.6,
        "reference": "run:native-run-1",
        "required_control_kinds": ("oracle", "random"),
        "controls": (_control("oracle"), _control("random")),
        "screening_passed": True,
        "gate_passed": True,
        "uncertainty": _uncertainty(),
        "intentionally_unavailable": (),
    }
    fields.update(overrides)
    return MeasurementEvidence(**fields)  # type: ignore[arg-type]


def _promotion_evidence(**overrides: object) -> PromotionEvidence:
    measurement = _certification_evidence()
    fields: dict[str, object] = {
        "measurement": measurement,
        "measurement_decision": assess_measurement(measurement),
        "primary_metric": "executed_planning_success",
        "orientation": MetricOrientation.HIGHER_IS_BETTER,
        "primary_contrast": "candidate_minus_oracle",
        "threshold_registration_reference": "registry:threshold-v1",
        "development_group_ids": ("group-dev",),
        "validation_group_ids": ("group-valid",),
        "uncertainty": _uncertainty(),
        "multiplicity_registration_reference": "registry:multiplicity-v1",
        "external_criterion_reference": "run:external-criterion-v1",
        "external_criterion_run_id": "native-run-external-1",
        "external_criterion_identity": IDENTITY,
        "evaluation_cost": 12.0,
        "cost_reference": "run:cost-v1",
        "false_discard_criterion_reference": "registry:false-discard-v1",
        "false_discard_result_reference": "run:false-discard-v1",
    }
    fields.update(overrides)
    return PromotionEvidence(**fields)  # type: ignore[arg-type]


def test_certification_target_without_native_execution_is_incomplete() -> None:
    result = assess_measurement(
        _certification_evidence(measurement_run_id=None, measurement_native=False)
    )

    assert result.state is MeasurementState.INCOMPLETE
    assert result.reason == "native_execution_missing"


def test_predeclared_descriptive_reference_result_is_descriptive_without_native_run() -> None:
    evidence = _certification_evidence(
        target=EvidenceTarget.DESCRIPTIVE,
        measurement_run_id=None,
        measurement_native=False,
        reference="reference:published-v3",
        required_control_kinds=(),
        controls=(),
        screening_passed=None,
        gate_passed=None,
        uncertainty=None,
        intentionally_unavailable=("native_execution", "matched_controls", "uncertainty"),
    )

    result = assess_measurement(evidence)

    assert result.state is MeasurementState.DESCRIPTIVE
    assert result.reason == "descriptive_target_valid"
    assert result.evidence_references == ("reference:published-v3",)


def test_descriptive_target_with_declared_missing_control_is_incomplete() -> None:
    evidence = _certification_evidence(
        target=EvidenceTarget.DESCRIPTIVE,
        measurement_run_id=None,
        measurement_native=False,
        reference="reference:published-v3",
        required_control_kinds=("oracle",),
        controls=(),
        screening_passed=None,
        gate_passed=None,
        uncertainty=None,
        intentionally_unavailable=("native_execution",),
    )

    result = assess_measurement(evidence)

    assert result.state is MeasurementState.INCOMPLETE
    assert result.reason == "compatible_control_missing:oracle"


def test_descriptive_target_with_non_native_declared_control_is_incomplete() -> None:
    evidence = _certification_evidence(
        target=EvidenceTarget.DESCRIPTIVE,
        measurement_run_id=None,
        measurement_native=False,
        reference="reference:published-v3",
        required_control_kinds=("oracle",),
        controls=(_control("oracle", native=False),),
        screening_passed=None,
        gate_passed=None,
        uncertainty=None,
        intentionally_unavailable=("native_execution",),
    )

    result = assess_measurement(evidence)

    assert result.state is MeasurementState.INCOMPLETE
    assert result.reason == "compatible_control_missing:oracle"


def test_descriptive_target_with_incomplete_declared_control_is_incomplete() -> None:
    evidence = _certification_evidence(
        target=EvidenceTarget.DESCRIPTIVE,
        measurement_run_id=None,
        measurement_native=False,
        reference="reference:published-v3",
        required_control_kinds=("oracle",),
        controls=(_control("oracle", completed=False),),
        screening_passed=None,
        gate_passed=None,
        uncertainty=None,
        intentionally_unavailable=("native_execution",),
    )

    result = assess_measurement(evidence)

    assert result.state is MeasurementState.INCOMPLETE
    assert result.reason == "compatible_control_missing:oracle"


def test_descriptive_target_with_incompatible_declared_control_is_invalid() -> None:
    other_identity = EvidenceIdentity(
        population_id="pusht-train-v1",
        contract_id="planning-v3",
        selection_id="held-out-groups-a",
    )
    evidence = _certification_evidence(
        target=EvidenceTarget.DESCRIPTIVE,
        measurement_run_id=None,
        measurement_native=False,
        reference="reference:published-v3",
        required_control_kinds=("oracle",),
        controls=(_control("oracle", identity=other_identity),),
        screening_passed=None,
        gate_passed=None,
        uncertainty=None,
        intentionally_unavailable=("native_execution",),
    )

    result = assess_measurement(evidence)

    assert result.state is MeasurementState.INVALID
    assert result.reason == "control_identity_mismatch:oracle"


def test_changed_certification_target_is_invalid_instead_of_descriptive_downgrade() -> None:
    evidence = _certification_evidence(
        target=EvidenceTarget.DESCRIPTIVE,
        target_changed_after_execution=True,
        measurement_run_id=None,
        measurement_native=False,
        required_control_kinds=(),
        controls=(),
        screening_passed=None,
        gate_passed=None,
        uncertainty=None,
        intentionally_unavailable=("native_execution",),
    )

    result = assess_measurement(evidence)

    assert result.state is MeasurementState.INVALID
    assert result.reason == "evidence_target_changed"


def test_identity_mismatched_control_is_invalid_before_missing_evidence() -> None:
    other_identity = EvidenceIdentity(
        population_id="pusht-train-v1",
        contract_id="planning-v3",
        selection_id="held-out-groups-a",
    )
    result = assess_measurement(
        _certification_evidence(
            controls=(_control("oracle", identity=other_identity),),
            uncertainty=None,
        )
    )

    assert result.state is MeasurementState.INVALID
    assert result.reason == "control_identity_mismatch:oracle"


def test_failed_gate_is_invalid_before_a_missing_certification_control() -> None:
    result = assess_measurement(
        _certification_evidence(gate_passed=False, controls=(_control("oracle"),))
    )

    assert result.state is MeasurementState.INVALID
    assert result.reason == "validity_gate_failed"


def test_empty_required_controls_cannot_certify() -> None:
    result = assess_measurement(_certification_evidence(required_control_kinds=(), controls=()))

    assert result.state is MeasurementState.INVALID
    assert result.reason == "required_controls_empty"


def test_complete_matching_native_record_certifies_without_unioning_other_runs() -> None:
    result = assess_measurement(_certification_evidence())

    assert result.state is MeasurementState.CERTIFIED
    assert result.reason == "native_evidence_complete"
    assert result.evidence_references == (
        "run:native-run-1",
        "control:oracle",
        "control:random",
    )


def test_control_from_another_native_run_is_incomplete_not_a_certification_union() -> None:
    result = assess_measurement(
        _certification_evidence(
            controls=(_control("oracle"), _control("random", run_id="native-run-2"))
        )
    )

    assert result.state is MeasurementState.INCOMPLETE
    assert result.reason == "compatible_control_missing:random"


def test_blank_native_control_reference_cannot_certify() -> None:
    result = assess_measurement(
        _certification_evidence(controls=(_control("oracle", reference=" "), _control("random")))
    )

    assert result.state is MeasurementState.INVALID
    assert result.reason == "control_reference_missing:oracle"


def test_repeated_windows_keep_one_independent_episode_and_leave_uncertainty_unavailable() -> None:
    uncertainty = _uncertainty(unit_ids=("episode-1", "episode-1", "episode-1"))

    result = assess_uncertainty(uncertainty)

    assert result.independent_unit_ids == ("episode-1",)
    assert result.independent_unit_count == 1
    assert result.available is False
    assert result.reason == "fewer_than_two_independent_units"


@pytest.mark.parametrize("estimate", (float("nan"), float("inf"), float("-inf")))
def test_nonfinite_measurement_estimate_is_invalid(estimate: float) -> None:
    result = assess_measurement(_certification_evidence(estimate=estimate))

    assert result.state is MeasurementState.INVALID
    assert result.reason == "estimate_nonfinite"


@pytest.mark.parametrize("estimate", (True, "0.6", 10**1000))
def test_malformed_measurement_estimate_is_invalid_without_raising(estimate: object) -> None:
    result = assess_measurement(_certification_evidence(estimate=estimate))

    assert result.state is MeasurementState.INVALID
    assert result.reason == "estimate_nonfinite"


@pytest.mark.parametrize(
    ("lower", "upper"),
    ((float("nan"), 0.8), (0.4, float("inf")), (0.4, float("-inf"))),
)
def test_nonfinite_uncertainty_bounds_are_unavailable_and_incomplete_for_certification(
    lower: float, upper: float
) -> None:
    uncertainty = UncertaintyEvidence(
        method="episode_clustered_bootstrap",
        lower=lower,
        upper=upper,
        units=UnitEvidence(
            observation_ids=("window-1", "window-2"),
            independent_unit_ids=("episode-1", "episode-2"),
        ),
    )

    uncertainty_result = assess_uncertainty(uncertainty)
    measurement_result = assess_measurement(_certification_evidence(uncertainty=uncertainty))

    assert uncertainty_result.available is False
    assert uncertainty_result.reason == "uncertainty_bounds_nonfinite"
    assert measurement_result.state is MeasurementState.INCOMPLETE
    assert measurement_result.reason == "uncertainty_unavailable:uncertainty_bounds_nonfinite"


@pytest.mark.parametrize("lower", (True, "0.4", 10**1000))
def test_malformed_uncertainty_bound_is_unavailable_without_raising(lower: object) -> None:
    result = assess_uncertainty(
        UncertaintyEvidence(
            method="episode_clustered_bootstrap",
            lower=lower,
            upper=0.8,
            units=UnitEvidence(
                observation_ids=("window-1", "window-2"),
                independent_unit_ids=("episode-1", "episode-2"),
            ),
        )
    )

    assert result.available is False
    assert result.reason == "uncertainty_bounds_nonfinite"


@pytest.mark.parametrize(
    ("direction", "lower", "upper"),
    [
        (Direction.POSITIVE, 0.0, 0.4),
        (Direction.NEGATIVE, -0.4, 0.0),
        (Direction.POSITIVE, -0.1, 0.4),
        (Direction.NEGATIVE, -0.4, 0.1),
    ],
)
def test_directional_interval_touching_or_crossing_boundary_is_inconclusive(
    direction: Direction, lower: float, upper: float
) -> None:
    result = assess_directional_interval(
        direction=direction,
        lower=lower,
        upper=upper,
        boundary=0.0,
        gate_passed=True,
    )

    assert result.state is DirectionalState.INCONCLUSIVE
    assert result.reason == "interval_does_not_strictly_clear_boundary"


@pytest.mark.parametrize(
    ("lower", "upper", "boundary"),
    ((float("nan"), 0.4, 0.0), (0.1, float("inf"), 0.0), (0.1, 0.4, float("nan"))),
)
def test_nonfinite_directional_interval_or_boundary_is_unavailable(
    lower: float, upper: float, boundary: float
) -> None:
    result = assess_directional_interval(
        direction=Direction.POSITIVE,
        lower=lower,
        upper=upper,
        boundary=boundary,
        gate_passed=True,
    )

    assert result.state is DirectionalState.UNAVAILABLE
    assert result.reason == "interval_bounds_nonfinite_or_missing"


@pytest.mark.parametrize(
    ("direction", "gate_passed", "reason"),
    [
        (Direction.POSITIVE, "false", "validity_gate_invalid"),
        (Direction.POSITIVE, 0, "validity_gate_invalid"),
        (cast(Direction, "positive"), True, "direction_invalid"),
    ],
)
def test_directional_interval_rejects_malformed_boolean_and_enum_inputs(
    direction: Direction, gate_passed: object, reason: str
) -> None:
    result = assess_directional_interval(
        direction=direction,
        lower=0.1,
        upper=0.4,
        boundary=0.0,
        gate_passed=cast(bool, gate_passed),
    )

    assert result.state is DirectionalState.INVALID
    assert result.reason == reason


@pytest.mark.parametrize("value", ["0.1", True, 10**1000])
def test_directional_interval_malformed_finite_reals_are_unavailable_without_raising(
    value: object,
) -> None:
    result = assess_directional_interval(
        direction=Direction.POSITIVE,
        lower=cast(float, value),
        upper=0.4,
        boundary=0.0,
        gate_passed=True,
    )

    assert result.state is DirectionalState.UNAVAILABLE
    assert result.reason == "interval_bounds_nonfinite_or_missing"


def test_canonical_public_state_rollout_cannot_establish_exact_warm_contact_counterfactual() -> (
    None
):
    result = assess_exact_counterfactual(
        canonical_public_state=True,
        reconstructs_live_contact_state=False,
    )

    assert result.status is ClaimStatus.UNSUPPORTED
    assert result.reason == "live_contact_state_not_reconstructed"


def test_missing_live_contact_state_rejects_exact_counterfactual() -> None:
    result = assess_exact_counterfactual(
        canonical_public_state=False,
        reconstructs_live_contact_state=False,
    )

    assert result.status is ClaimStatus.UNSUPPORTED
    assert result.reason == "live_contact_state_not_reconstructed"


@pytest.mark.parametrize(
    ("canonical_public_state", "reconstructs_live_contact_state"),
    [("true", True), (True, "true"), (1, True)],
)
def test_exact_counterfactual_rejects_malformed_boolean_inputs(
    canonical_public_state: object, reconstructs_live_contact_state: object
) -> None:
    result = assess_exact_counterfactual(
        canonical_public_state=cast(bool, canonical_public_state),
        reconstructs_live_contact_state=cast(bool, reconstructs_live_contact_state),
    )

    assert result.status.value == "invalid"
    assert result.reason == "counterfactual_flags_invalid"


def test_certified_controlled_measurement_with_external_criterion_is_promotion_candidate() -> None:
    result = assess_promotion(_promotion_evidence())

    assert result.eligible_for_review is True
    assert result.reason == "promotion_structure_complete"
    assert result.empirical_independence_verified is False


def test_metric_orientation_turns_lower_is_better_improvement_into_positive_delta() -> None:
    assert orient_metric_delta(0.3, MetricOrientation.HIGHER_IS_BETTER) == pytest.approx(0.3)
    assert orient_metric_delta(-0.3, MetricOrientation.LOWER_IS_BETTER) == pytest.approx(0.3)


def test_unsigned_metric_orientation_is_not_a_promotion_candidate() -> None:
    result = assess_promotion(
        _promotion_evidence(orientation=cast(MetricOrientation, "absolute_correlation"))
    )

    assert result.eligible_for_review is False
    assert result.reason == "metric_orientation_invalid"


def test_descriptive_measurement_cannot_be_promoted() -> None:
    measurement = _certification_evidence()
    descriptive_decision = assess_measurement(
        _certification_evidence(
            target=EvidenceTarget.DESCRIPTIVE,
            measurement_run_id=None,
            measurement_native=False,
            reference="reference:descriptive-v1",
            required_control_kinds=(),
            controls=(),
            screening_passed=None,
            gate_passed=None,
            uncertainty=None,
            intentionally_unavailable=("native_execution",),
        )
    )

    result = assess_promotion(
        _promotion_evidence(measurement=measurement, measurement_decision=descriptive_decision)
    )

    assert result.eligible_for_review is False
    assert result.reason == "measurement_not_certified"


def test_promotion_rechecks_complete_matching_measurement_controls() -> None:
    measurement = _certification_evidence(controls=(_control("oracle"),))
    stale_decision = assess_measurement(_certification_evidence())

    result = assess_promotion(
        _promotion_evidence(measurement=measurement, measurement_decision=stale_decision)
    )

    assert result.eligible_for_review is False
    assert result.reason == "measurement_controls_incomplete"


def test_missing_promotion_uncertainty_is_ineligible_without_raising() -> None:
    result = assess_promotion(_promotion_evidence(uncertainty=None))

    assert result.eligible_for_review is False
    assert result.reason == "held_out_uncertainty_unavailable"


def test_missing_promotion_measurement_is_ineligible_without_raising() -> None:
    result = assess_promotion(_promotion_evidence(measurement=None))

    assert result.eligible_for_review is False
    assert result.reason == "measurement_evidence_missing"


def test_malformed_promotion_measurement_record_is_ineligible_without_raising() -> None:
    result = assess_promotion(
        _promotion_evidence(measurement=_certification_evidence(identity=None))
    )

    assert result.eligible_for_review is False
    assert result.reason == "measurement_evidence_not_certified"


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("primary_metric", " ", "primary_metric_missing"),
        ("primary_contrast", "\t", "primary_contrast_missing"),
        ("threshold_registration_reference", " ", "threshold_registration_missing"),
        ("multiplicity_registration_reference", " ", "multiplicity_policy_missing"),
        ("external_criterion_reference", " ", "external_criterion_missing"),
        ("external_criterion_run_id", " ", "external_criterion_missing"),
        ("development_group_ids", (" ",), "validation_groups_missing"),
        ("validation_group_ids", ("group-valid", None), "validation_groups_missing"),
        ("cost_reference", " ", "evaluation_cost_reference_missing"),
        ("false_discard_criterion_reference", " ", "false_discard_criterion_missing"),
        ("false_discard_result_reference", " ", "false_discard_evidence_missing"),
    ],
)
def test_promotion_rejects_blank_or_malformed_required_identifiers(
    field: str, value: object, reason: str
) -> None:
    result = assess_promotion(_promotion_evidence(**{field: value}))

    assert result.eligible_for_review is False
    assert result.reason == reason


def test_missing_external_criterion_identity_is_ineligible_without_raising() -> None:
    result = assess_promotion(_promotion_evidence(external_criterion_identity=None))

    assert result.eligible_for_review is False
    assert result.reason == "external_criterion_identity_incomplete"


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("primary_contrast", "", "primary_contrast_missing"),
        ("multiplicity_registration_reference", "", "multiplicity_policy_missing"),
        ("evaluation_cost", None, "evaluation_cost_missing"),
        ("false_discard_result_reference", "", "false_discard_evidence_missing"),
    ],
)
def test_promotion_requires_registered_primary_and_cost_evidence(
    field: str, value: object, reason: str
) -> None:
    result = assess_promotion(_promotion_evidence(**{field: value}))

    assert result.eligible_for_review is False
    assert result.reason == reason


def test_overlapping_development_and_validation_groups_are_ineligible() -> None:
    result = assess_promotion(
        _promotion_evidence(
            development_group_ids=("group-shared",),
            validation_group_ids=("group-shared",),
        )
    )

    assert result.eligible_for_review is False
    assert result.reason == "development_validation_groups_overlap"


@pytest.mark.parametrize(
    ("markers", "reason"),
    [
        ("native_execution", "intentionally_unavailable_malformed"),
        ((" ",), "intentionally_unavailable_malformed"),
        (("uncertainty", "uncertainty"), "intentionally_unavailable_duplicate"),
        (("unknown-prerequisite",), "intentionally_unavailable_unknown"),
    ],
)
def test_intentionally_unavailable_markers_are_typed_and_unique(
    markers: object, reason: str
) -> None:
    result = assess_measurement(
        _certification_evidence(
            target=EvidenceTarget.DESCRIPTIVE,
            measurement_run_id=None,
            measurement_native=False,
            reference="reference:published-v3",
            required_control_kinds=(),
            controls=(),
            screening_passed=None,
            gate_passed=None,
            uncertainty=None,
            intentionally_unavailable=cast(tuple[str, ...], markers),
        )
    )

    assert result.state is MeasurementState.INVALID
    assert result.reason == reason


def test_certification_cannot_declare_required_evidence_unavailable() -> None:
    result = assess_measurement(_certification_evidence(intentionally_unavailable=("uncertainty",)))

    assert result.state is MeasurementState.INVALID
    assert result.reason == "intentionally_unavailable_incompatible"


def test_certification_control_requires_structural_declarations() -> None:
    result = assess_measurement(
        _certification_evidence(
            controls=(_control("oracle", contrasted_confound=None), _control("random"))
        )
    )

    assert result.state is MeasurementState.INVALID
    assert result.reason == "control_declaration_missing:oracle:contrasted_confound"


def test_association_only_record_cannot_support_causal_claim() -> None:
    result = assess_causal_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.CAUSAL,
            identity=IDENTITY,
            association_reference="analysis:association-v1",
            prerequisites=(),
        )
    )

    assert result.structurally_complete is False
    assert result.reason == "association_only"


def test_complete_causal_structure_is_not_a_claim_of_causal_sufficiency() -> None:
    result = assess_causal_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.CAUSAL,
            identity=IDENTITY,
            association_reference="analysis:association-v1",
            prerequisites=(
                NamedPrerequisiteReference(
                    ClaimPrerequisite.INTERVENTION,
                    "intervention:ablate-v1",
                ),
                NamedPrerequisiteReference(ClaimPrerequisite.CAPACITY, "control:capacity-v1"),
                NamedPrerequisiteReference(ClaimPrerequisite.COST, "control:cost-v1"),
                NamedPrerequisiteReference(ClaimPrerequisite.TRAINING, "control:training-v1"),
                NamedPrerequisiteReference(
                    ClaimPrerequisite.CANONICAL_PERFORMANCE,
                    "control:canonical-performance-v1",
                ),
            ),
        )
    )

    assert result.structurally_complete is True
    assert result.reason == "causal_structure_complete_not_sufficient"


def test_c4_only_record_cannot_support_continuous_so2_claim() -> None:
    result = assess_so2_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.SO2,
            identity=IDENTITY,
            association_reference="symmetry:c4-v1",
            prerequisites=(),
        )
    )

    assert result.structurally_complete is False
    assert result.reason == "c4_evidence_only"


def test_complete_so2_structure_is_limited_to_structural_validation() -> None:
    result = assess_so2_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.SO2,
            identity=IDENTITY,
            association_reference="symmetry:c4-v1",
            prerequisites=(
                NamedPrerequisiteReference(
                    ClaimPrerequisite.TRANSFORMATION,
                    "calibration:transformation-v1",
                ),
                NamedPrerequisiteReference(ClaimPrerequisite.DYNAMICS, "calibration:dynamics-v1"),
                NamedPrerequisiteReference(
                    ClaimPrerequisite.ACTION_GOAL,
                    "calibration:action-goal-v1",
                ),
                NamedPrerequisiteReference(ClaimPrerequisite.RENDERER, "calibration:renderer-v1"),
            ),
        )
    )

    assert result.structurally_complete is True
    assert result.reason == "so2_structure_complete_not_sufficient"


def test_duplicate_causal_prerequisite_category_is_rejected() -> None:
    result = assess_causal_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.CAUSAL,
            identity=IDENTITY,
            association_reference="analysis:association-v1",
            prerequisites=(
                NamedPrerequisiteReference(ClaimPrerequisite.INTERVENTION, "intervention:ablate"),
                NamedPrerequisiteReference(ClaimPrerequisite.CAPACITY, "control:capacity-a"),
                NamedPrerequisiteReference(ClaimPrerequisite.CAPACITY, "control:capacity-b"),
                NamedPrerequisiteReference(ClaimPrerequisite.TRAINING, "control:training"),
                NamedPrerequisiteReference(
                    ClaimPrerequisite.CANONICAL_PERFORMANCE,
                    "control:canonical-performance",
                ),
            ),
        )
    )

    assert result.structurally_complete is False
    assert result.reason == "claim_prerequisite_duplicate:capacity"


def test_unknown_causal_prerequisite_category_is_rejected() -> None:
    result = assess_causal_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.CAUSAL,
            identity=IDENTITY,
            association_reference="analysis:association-v1",
            prerequisites=(
                NamedPrerequisiteReference(
                    cast(ClaimPrerequisite, "unregistered"),
                    "control:unregistered",
                ),
            ),
        )
    )

    assert result.structurally_complete is False
    assert result.reason == "claim_prerequisite_unknown"


def test_known_but_inappropriate_causal_prerequisite_is_rejected() -> None:
    result = assess_causal_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.CAUSAL,
            identity=IDENTITY,
            association_reference="analysis:association-v1",
            prerequisites=(
                NamedPrerequisiteReference(
                    ClaimPrerequisite.INTERVENTION,
                    "intervention:ablate-v1",
                ),
                NamedPrerequisiteReference(
                    ClaimPrerequisite.TRANSFORMATION,
                    "calibration:transformation-v1",
                ),
            ),
        )
    )

    assert result.structurally_complete is False
    assert result.reason == "claim_prerequisite_unknown_for_kind:transformation"


def test_known_but_inappropriate_so2_prerequisite_is_rejected() -> None:
    result = assess_so2_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.SO2,
            identity=IDENTITY,
            association_reference="symmetry:c4-v1",
            prerequisites=(
                NamedPrerequisiteReference(
                    ClaimPrerequisite.TRANSFORMATION,
                    "calibration:transformation-v1",
                ),
                NamedPrerequisiteReference(
                    ClaimPrerequisite.INTERVENTION,
                    "intervention:ablate-v1",
                ),
            ),
        )
    )

    assert result.structurally_complete is False
    assert result.reason == "claim_prerequisite_unknown_for_kind:intervention"


def test_null_named_prerequisite_is_rejected_without_raising() -> None:
    result = assess_causal_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.CAUSAL,
            identity=IDENTITY,
            association_reference="analysis:association-v1",
            prerequisites=(cast(NamedPrerequisiteReference, None),),
        )
    )

    assert result.structurally_complete is False
    assert result.reason == "claim_prerequisite_malformed"


@pytest.mark.parametrize("reference", [None, 42, " "])
def test_none_nonstring_or_blank_named_prerequisite_reference_is_rejected(
    reference: object,
) -> None:
    result = assess_causal_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.CAUSAL,
            identity=IDENTITY,
            association_reference="analysis:association-v1",
            prerequisites=(
                NamedPrerequisiteReference(
                    ClaimPrerequisite.CAPACITY,
                    cast(str, reference),
                ),
            ),
        )
    )

    assert result.structurally_complete is False
    assert result.reason == "claim_prerequisite_reference_missing:capacity"


def test_missing_structural_identity_is_rejected_without_raising() -> None:
    result = assess_causal_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.CAUSAL,
            identity=None,
            association_reference="analysis:association-v1",
            prerequisites=(),
        )
    )

    assert result.structurally_complete is False
    assert result.reason == "claim_evidence_identity_or_reference_missing"


def test_missing_named_so2_renderer_calibration_is_rejected() -> None:
    result = assess_so2_claim_structure(
        StructuralClaimEvidence(
            kind=StructuralClaimKind.SO2,
            identity=IDENTITY,
            association_reference="symmetry:c4-v1",
            prerequisites=(
                NamedPrerequisiteReference(
                    ClaimPrerequisite.TRANSFORMATION,
                    "calibration:transformation-v1",
                ),
                NamedPrerequisiteReference(ClaimPrerequisite.DYNAMICS, "calibration:dynamics-v1"),
                NamedPrerequisiteReference(
                    ClaimPrerequisite.ACTION_GOAL,
                    "calibration:action-goal-v1",
                ),
            ),
        )
    )

    assert result.structurally_complete is False
    assert result.reason == "claim_prerequisite_missing:renderer"


def _reproduction_evidence(**overrides: object) -> ReproductionEvidence:
    fields: dict[str, object] = {
        "kind": ReproductionKind.EXACT,
        "original_evidence_references": ("reference:legacy-v1", "result:port-before-fix"),
        "original_criteria_reference": "contract:comparison-v1",
        "mismatch_detected": True,
        "comparison": _comparison_provenance(),
        "remediation": RemediationEvidence(
            basis=RemediationBasis.GENUINE_CODE_OR_PROVENANCE_BUG,
            root_cause_reference="diagnosis:input-hash-v1",
            independent_review_reference="review:owner-v1",
            contract_decision_reference="decision:remediation-v1",
            rerun_reference="run:comparison-rerun-v1",
            prospective_criteria_reference=None,
        ),
    }
    fields.update(overrides)
    return ReproductionEvidence(**fields)  # type: ignore[arg-type]


def _comparison_provenance(**overrides: object) -> ComparisonProvenance:
    fields: dict[str, object] = {
        "immutable_source_reference": "source:legacy-v1",
        "immutable_input_reference": "input:hash-v1",
        "population_id": "pusht-test-v1",
        "selection_id": "held-out-groups-a",
        "backend": "torch-cpu",
        "device": "cpu",
        "dtype": "float32",
        "criterion_reference": "criterion:exact-v1",
        "rationale_reference": "rationale:backend-v1",
        "procedure_reference": "procedure:exact-bytes-v1",
        "matched_seeds": ("seed-1", "seed-2"),
        "independent_unit_ids": ("episode-1", "episode-2"),
        "resampling_unit_ids": ("episode-1", "episode-2"),
        "aggregation_reference": "aggregation:mean-v1",
    }
    fields.update(overrides)
    return ComparisonProvenance(**fields)  # type: ignore[arg-type]


def test_reproduction_requires_complete_comparison_provenance() -> None:
    result = assess_reproduction_remediation(_reproduction_evidence(comparison=None))

    assert result.eligible_for_rerun is False
    assert result.reason == "comparison_provenance_missing"


def test_stochastic_reproduction_requires_matched_units_and_procedure() -> None:
    result = assess_reproduction_remediation(
        _reproduction_evidence(
            kind=ReproductionKind.STOCHASTIC,
            comparison=_comparison_provenance(
                matched_seeds=(),
                independent_unit_ids=(),
                resampling_unit_ids=(),
                aggregation_reference=None,
                procedure_reference="procedure:stochastic-v1",
            ),
        )
    )

    assert result.eligible_for_rerun is False
    assert result.reason == "stochastic_provenance_missing:matched_seeds"


def test_complete_stochastic_reproduction_provenance_is_eligible_for_rerun() -> None:
    result = assess_reproduction_remediation(
        _reproduction_evidence(
            kind=ReproductionKind.STOCHASTIC,
            comparison=_comparison_provenance(procedure_reference="procedure:stochastic-v1"),
        )
    )

    assert result.eligible_for_rerun is True
    assert result.reason == "reviewed_remediation_ready_for_rerun"


def test_reference_fit_remediation_is_rejected() -> None:
    result = assess_reproduction_remediation(
        _reproduction_evidence(
            remediation=RemediationEvidence(
                basis=RemediationBasis.REFERENCE_FIT,
                root_cause_reference="diagnosis:fit-number-v1",
                independent_review_reference="review:owner-v1",
                contract_decision_reference="decision:remediation-v1",
                rerun_reference="run:comparison-rerun-v1",
                prospective_criteria_reference=None,
            )
        )
    )

    assert result.eligible_for_rerun is False
    assert result.reason == "reference_fit_remediation_forbidden"


def test_unknown_remediation_basis_is_rejected() -> None:
    result = assess_reproduction_remediation(
        _reproduction_evidence(
            remediation=RemediationEvidence(
                basis=cast(RemediationBasis, "decoded_unknown_basis"),
                root_cause_reference="diagnosis:unknown-v1",
                independent_review_reference="review:owner-v1",
                contract_decision_reference="decision:remediation-v1",
                rerun_reference="run:comparison-rerun-v1",
                prospective_criteria_reference=None,
            )
        )
    )

    assert result.eligible_for_rerun is False
    assert result.reason == "remediation_basis_unknown"


def test_unknown_reproduction_kind_is_rejected() -> None:
    result = assess_reproduction_remediation(
        _reproduction_evidence(kind=cast(ReproductionKind, "decoded_unknown_kind"))
    )

    assert result.eligible_for_rerun is False
    assert result.reason == "reproduction_kind_unknown"


@pytest.mark.parametrize(
    ("field", "reason"),
    [
        ("original_evidence_references", "original_evidence_missing"),
        ("original_criteria_reference", "original_criteria_missing"),
        ("root_cause_reference", "root_cause_reference_missing"),
        ("independent_review_reference", "independent_review_reference_missing"),
        ("contract_decision_reference", "contract_decision_reference_missing"),
        ("rerun_reference", "rerun_reference_missing"),
        ("prospective_criteria_reference", "prospective_criteria_reference_missing"),
    ],
)
def test_reproduction_rejects_blank_or_malformed_references(field: str, reason: str) -> None:
    if field == "original_evidence_references":
        evidence = _reproduction_evidence(original_evidence_references=(None,))
    elif field == "original_criteria_reference":
        evidence = _reproduction_evidence(original_criteria_reference=" ")
    else:
        remediation_fields = {
            "basis": RemediationBasis.GENUINE_CODE_OR_PROVENANCE_BUG,
            "root_cause_reference": "diagnosis:input-hash-v1",
            "independent_review_reference": "review:owner-v1",
            "contract_decision_reference": "decision:remediation-v1",
            "rerun_reference": "run:comparison-rerun-v1",
            "prospective_criteria_reference": None,
        }
        remediation_fields[field] = " "
        evidence = _reproduction_evidence(
            remediation=RemediationEvidence(**remediation_fields)  # type: ignore[arg-type]
        )

    result = assess_reproduction_remediation(evidence)

    assert result.eligible_for_rerun is False
    assert result.reason == reason


def test_missing_reproduction_evidence_is_rejected_without_raising() -> None:
    result = assess_reproduction_remediation(cast(ReproductionEvidence, None))

    assert result.eligible_for_rerun is False
    assert result.reason == "reproduction_evidence_missing"


def test_reviewed_genuine_bug_remediation_preserves_original_criteria_for_rerun() -> None:
    result = assess_reproduction_remediation(_reproduction_evidence())

    assert result.eligible_for_rerun is True
    assert result.reason == "reviewed_remediation_ready_for_rerun"
    assert result.original_criteria_reference == "contract:comparison-v1"
