"""Pure evidence decisions for scientific acceptance contracts.

The helpers validate recorded evidence only. They do not access models,
environments, files, or freeform verdict expressions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


def _nonblank_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _nonblank_identifier_tuple(value: object) -> bool:
    return isinstance(value, tuple) and bool(value) and all(_nonblank_text(item) for item in value)


_INTENTIONALLY_UNAVAILABLE_PREREQUISITES = frozenset(
    {"native_execution", "matched_controls", "screening", "validity_gate", "uncertainty"}
)


_COMPARISON_PROVENANCE_FIELDS = (
    "immutable_source_reference",
    "immutable_input_reference",
    "population_id",
    "selection_id",
    "backend",
    "device",
    "dtype",
    "criterion_reference",
    "rationale_reference",
    "procedure_reference",
)


class EvidenceTarget(StrEnum):
    """The contract-selected intent fixed before an evidence-producing run."""

    CERTIFICATION = "certification"
    DESCRIPTIVE = "descriptive"


class MeasurementState(StrEnum):
    INVALID = "invalid"
    INCOMPLETE = "incomplete"
    DESCRIPTIVE = "descriptive"
    CERTIFIED = "certified"


class Direction(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"


class DirectionalState(StrEnum):
    SUPPORTED = "supported"
    INCONCLUSIVE = "inconclusive"
    UNAVAILABLE = "unavailable"
    INVALID = "invalid"


class ClaimStatus(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    INVALID = "invalid"


class MetricOrientation(StrEnum):
    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


class StructuralClaimKind(StrEnum):
    CAUSAL = "causal"
    SO2 = "so2"


class ClaimPrerequisite(StrEnum):
    INTERVENTION = "intervention"
    CAPACITY = "capacity"
    COST = "cost"
    TRAINING = "training"
    CANONICAL_PERFORMANCE = "canonical_performance"
    TRANSFORMATION = "transformation"
    DYNAMICS = "dynamics"
    ACTION_GOAL = "action_goal"
    RENDERER = "renderer"


class ReproductionKind(StrEnum):
    EXACT = "exact"
    ROUNDED = "rounded"
    TOLERANCE = "tolerance"
    STOCHASTIC = "stochastic"


class RemediationBasis(StrEnum):
    GENUINE_CODE_OR_PROVENANCE_BUG = "genuine_code_or_provenance_bug"
    REFERENCE_FIT = "reference_fit"


@dataclass(frozen=True)
class EvidenceIdentity:
    """The population, contract, and selection shared by compatible evidence."""

    population_id: str
    contract_id: str
    selection_id: str

    def is_complete(self) -> bool:
        return all(
            _nonblank_text(value)
            for value in (self.population_id, self.contract_id, self.selection_id)
        )


@dataclass(frozen=True)
class ControlEvidence:
    kind: str
    run_id: str | None
    native: bool
    completed: bool
    identity: EvidenceIdentity
    reference: str
    contrasted_confound: str | None = None
    matched_quantities: tuple[str, ...] = ()
    changed_quantity: str | None = None
    invalidation_rule: str | None = None


@dataclass(frozen=True)
class UnitEvidence:
    """Observation rows and the independent unit each row belongs to."""

    observation_ids: tuple[str, ...]
    independent_unit_ids: tuple[str, ...]


@dataclass(frozen=True)
class UncertaintyEvidence:
    method: str | None
    lower: float | None
    upper: float | None
    units: UnitEvidence


@dataclass(frozen=True)
class MeasurementEvidence:
    target: EvidenceTarget
    target_selected_before_execution: bool
    target_changed_after_execution: bool
    estimand: str
    identity: EvidenceIdentity
    measurement_run_id: str | None
    measurement_native: bool
    estimate: float
    reference: str
    required_control_kinds: tuple[str, ...]
    controls: tuple[ControlEvidence, ...]
    screening_passed: bool | None
    gate_passed: bool | None
    uncertainty: UncertaintyEvidence | None
    intentionally_unavailable: tuple[str, ...]


@dataclass(frozen=True)
class MeasurementDecision:
    state: MeasurementState
    reason: str
    evidence_references: tuple[str, ...]


@dataclass(frozen=True)
class UncertaintyDecision:
    available: bool
    reason: str
    independent_unit_ids: tuple[str, ...]
    independent_unit_count: int


@dataclass(frozen=True)
class DirectionalDecision:
    state: DirectionalState
    reason: str


@dataclass(frozen=True)
class ClaimDecision:
    status: ClaimStatus
    reason: str


@dataclass(frozen=True)
class PromotionEvidence:
    """Recorded prerequisites for a human promotion review.

    References show that a prerequisite was recorded. They do not establish the
    empirical independence or generality of the underlying experiment.
    """

    measurement: MeasurementEvidence
    measurement_decision: MeasurementDecision
    primary_metric: str
    orientation: MetricOrientation
    primary_contrast: str
    threshold_registration_reference: str
    development_group_ids: tuple[str, ...]
    validation_group_ids: tuple[str, ...]
    uncertainty: UncertaintyEvidence | None
    multiplicity_registration_reference: str
    external_criterion_reference: str
    external_criterion_run_id: str
    external_criterion_identity: EvidenceIdentity
    evaluation_cost: float | None
    cost_reference: str
    false_discard_criterion_reference: str
    false_discard_result_reference: str


@dataclass(frozen=True)
class PromotionDecision:
    eligible_for_review: bool
    reason: str
    empirical_independence_verified: bool = False


@dataclass(frozen=True)
class StructuralClaimEvidence:
    """Recorded prerequisites for a bounded causal or SO(2) claim review."""

    kind: StructuralClaimKind
    identity: EvidenceIdentity
    association_reference: str
    prerequisites: tuple[NamedPrerequisiteReference, ...]


@dataclass(frozen=True)
class StructuralClaimDecision:
    structurally_complete: bool
    reason: str


@dataclass(frozen=True)
class NamedPrerequisiteReference:
    """One named prerequisite and its immutable evidence reference."""

    category: ClaimPrerequisite
    reference: str


@dataclass(frozen=True)
class RemediationEvidence:
    basis: RemediationBasis
    root_cause_reference: str
    independent_review_reference: str
    contract_decision_reference: str
    rerun_reference: str
    prospective_criteria_reference: str | None


@dataclass(frozen=True)
class ComparisonProvenance:
    """Immutable provenance and the predeclared rule for one comparison row."""

    immutable_source_reference: str | None = None
    immutable_input_reference: str | None = None
    population_id: str | None = None
    selection_id: str | None = None
    backend: str | None = None
    device: str | None = None
    dtype: str | None = None
    criterion_reference: str | None = None
    rationale_reference: str | None = None
    procedure_reference: str | None = None
    matched_seeds: tuple[str, ...] = ()
    independent_unit_ids: tuple[str, ...] = ()
    resampling_unit_ids: tuple[str, ...] = ()
    aggregation_reference: str | None = None


@dataclass(frozen=True)
class ReproductionEvidence:
    kind: ReproductionKind
    original_evidence_references: tuple[str, ...]
    original_criteria_reference: str
    mismatch_detected: bool
    remediation: RemediationEvidence | None
    comparison: ComparisonProvenance | None = None


@dataclass(frozen=True)
class ReproductionDecision:
    eligible_for_rerun: bool
    reason: str
    original_criteria_reference: str


def assess_uncertainty(evidence: UncertaintyEvidence) -> UncertaintyDecision:
    """Validate clustered uncertainty without treating repeated rows as new units."""
    if not isinstance(evidence, UncertaintyEvidence):
        return UncertaintyDecision(False, "uncertainty_evidence_missing", (), 0)
    units = evidence.units
    if not isinstance(units, UnitEvidence):
        return UncertaintyDecision(False, "uncertainty_units_missing", (), 0)
    if not isinstance(units.observation_ids, tuple) or not isinstance(
        units.independent_unit_ids, tuple
    ):
        return UncertaintyDecision(False, "unit_identity_invalid", (), 0)
    if not all(
        _nonblank_text(identifier)
        for identifier in units.observation_ids + units.independent_unit_ids
    ):
        return UncertaintyDecision(False, "unit_identity_invalid", (), 0)
    if len(units.observation_ids) != len(units.independent_unit_ids):
        return UncertaintyDecision(False, "unit_identity_mismatch", (), 0)

    independent_ids = tuple(dict.fromkeys(units.independent_unit_ids))
    count = len(independent_ids)
    if count < 2:
        return UncertaintyDecision(
            False,
            "fewer_than_two_independent_units",
            independent_ids,
            count,
        )
    if not _nonblank_text(evidence.method):
        return UncertaintyDecision(False, "uncertainty_method_missing", independent_ids, count)
    if evidence.lower is None or evidence.upper is None:
        return UncertaintyDecision(False, "uncertainty_bounds_missing", independent_ids, count)
    if not _finite_number(evidence.lower) or not _finite_number(evidence.upper):
        return UncertaintyDecision(False, "uncertainty_bounds_nonfinite", independent_ids, count)
    if evidence.lower > evidence.upper:
        return UncertaintyDecision(False, "uncertainty_bounds_reversed", independent_ids, count)
    return UncertaintyDecision(True, "uncertainty_available", independent_ids, count)


def assess_measurement(evidence: MeasurementEvidence) -> MeasurementDecision:
    """Classify recorded evidence under the contract's fixed target and precedence."""
    if not isinstance(evidence, MeasurementEvidence):
        return MeasurementDecision(MeasurementState.INVALID, "measurement_evidence_missing", ())
    references = (evidence.reference,)

    invalid_reason = _invalid_measurement_reason(evidence)
    if invalid_reason is not None:
        return MeasurementDecision(MeasurementState.INVALID, invalid_reason, references)

    if evidence.target is EvidenceTarget.DESCRIPTIVE:
        if not evidence.intentionally_unavailable:
            return MeasurementDecision(
                MeasurementState.INVALID,
                "descriptive_prerequisites_missing",
                references,
            )
        for kind in evidence.required_control_kinds:
            if _compatible_control(evidence, kind) is None:
                return MeasurementDecision(
                    MeasurementState.INCOMPLETE,
                    f"compatible_control_missing:{kind}",
                    references,
                )
        return MeasurementDecision(
            MeasurementState.DESCRIPTIVE,
            "descriptive_target_valid",
            references,
        )

    if not evidence.required_control_kinds:
        return MeasurementDecision(MeasurementState.INVALID, "required_controls_empty", references)
    if not evidence.measurement_native or not evidence.measurement_run_id:
        return MeasurementDecision(
            MeasurementState.INCOMPLETE,
            "native_execution_missing",
            references,
        )
    if evidence.screening_passed is None:
        return MeasurementDecision(MeasurementState.INCOMPLETE, "screening_missing", references)
    if evidence.gate_passed is None:
        return MeasurementDecision(MeasurementState.INCOMPLETE, "validity_gate_missing", references)

    compatible_controls: list[ControlEvidence] = []
    for kind in evidence.required_control_kinds:
        control = _compatible_control(evidence, kind)
        if control is None:
            return MeasurementDecision(
                MeasurementState.INCOMPLETE,
                f"compatible_control_missing:{kind}",
                references,
            )
        compatible_controls.append(control)

    if evidence.uncertainty is None:
        return MeasurementDecision(MeasurementState.INCOMPLETE, "uncertainty_missing", references)
    uncertainty = assess_uncertainty(evidence.uncertainty)
    if not uncertainty.available:
        return MeasurementDecision(
            MeasurementState.INCOMPLETE,
            f"uncertainty_unavailable:{uncertainty.reason}",
            references,
        )

    return MeasurementDecision(
        MeasurementState.CERTIFIED,
        "native_evidence_complete",
        references + tuple(control.reference for control in compatible_controls),
    )


def assess_directional_interval(
    *,
    direction: Direction,
    lower: float | None,
    upper: float | None,
    boundary: float,
    gate_passed: bool | None,
) -> DirectionalDecision:
    """Apply strict interval endpoints to a preregistered directional claim."""
    if not isinstance(direction, Direction):
        return DirectionalDecision(DirectionalState.INVALID, "direction_invalid")
    if gate_passed is None:
        return DirectionalDecision(DirectionalState.UNAVAILABLE, "validity_gate_missing")
    if not isinstance(gate_passed, bool):
        return DirectionalDecision(DirectionalState.INVALID, "validity_gate_invalid")
    if gate_passed is False:
        return DirectionalDecision(DirectionalState.INVALID, "validity_gate_failed")
    if (
        lower is None
        or upper is None
        or not all(_finite_number(value) for value in (lower, upper, boundary))
    ):
        return DirectionalDecision(
            DirectionalState.UNAVAILABLE,
            "interval_bounds_nonfinite_or_missing",
        )
    if lower > upper:
        return DirectionalDecision(DirectionalState.INVALID, "interval_bounds_reversed")
    if direction is Direction.POSITIVE and lower > boundary:
        return DirectionalDecision(
            DirectionalState.SUPPORTED,
            "positive_interval_strictly_above_boundary",
        )
    if direction is Direction.NEGATIVE and upper < boundary:
        return DirectionalDecision(
            DirectionalState.SUPPORTED,
            "negative_interval_strictly_below_boundary",
        )
    return DirectionalDecision(
        DirectionalState.INCONCLUSIVE,
        "interval_does_not_strictly_clear_boundary",
    )


def assess_exact_counterfactual(
    *,
    canonical_public_state: bool,
    reconstructs_live_contact_state: bool,
) -> ClaimDecision:
    """Require reconstructed live contact state for an exact warm-contact claim."""
    if not isinstance(canonical_public_state, bool) or not isinstance(
        reconstructs_live_contact_state, bool
    ):
        return ClaimDecision(ClaimStatus.INVALID, "counterfactual_flags_invalid")
    if not reconstructs_live_contact_state:
        return ClaimDecision(ClaimStatus.UNSUPPORTED, "live_contact_state_not_reconstructed")
    return ClaimDecision(ClaimStatus.SUPPORTED, "required_fidelity_evidence_recorded")


def assess_promotion(evidence: PromotionEvidence) -> PromotionDecision:
    """Check recorded promotion prerequisites without promoting or proving independence."""
    if not isinstance(evidence, PromotionEvidence):
        return PromotionDecision(False, "promotion_evidence_missing")
    if not isinstance(evidence.measurement, MeasurementEvidence):
        return PromotionDecision(False, "measurement_evidence_missing")
    if not isinstance(evidence.measurement_decision, MeasurementDecision):
        return PromotionDecision(False, "measurement_decision_missing")
    if evidence.measurement_decision.state is not MeasurementState.CERTIFIED:
        return PromotionDecision(False, "measurement_not_certified")

    actual_measurement = assess_measurement(evidence.measurement)
    if actual_measurement.state is not MeasurementState.CERTIFIED:
        if actual_measurement.reason in {
            "required_controls_empty",
            "native_execution_missing",
        } or actual_measurement.reason.startswith("compatible_control_missing:"):
            return PromotionDecision(False, "measurement_controls_incomplete")
        return PromotionDecision(False, "measurement_evidence_not_certified")
    if not _nonblank_text(evidence.primary_metric):
        return PromotionDecision(False, "primary_metric_missing")
    if not isinstance(evidence.orientation, MetricOrientation):
        return PromotionDecision(False, "metric_orientation_invalid")
    if not _nonblank_text(evidence.primary_contrast):
        return PromotionDecision(False, "primary_contrast_missing")
    if not _nonblank_text(evidence.threshold_registration_reference):
        return PromotionDecision(False, "threshold_registration_missing")
    if not _nonblank_identifier_tuple(
        evidence.development_group_ids
    ) or not _nonblank_identifier_tuple(evidence.validation_group_ids):
        return PromotionDecision(False, "validation_groups_missing")
    if set(evidence.development_group_ids) & set(evidence.validation_group_ids):
        return PromotionDecision(False, "development_validation_groups_overlap")
    if evidence.uncertainty is None:
        return PromotionDecision(False, "held_out_uncertainty_unavailable")
    uncertainty = assess_uncertainty(evidence.uncertainty)
    if not uncertainty.available:
        return PromotionDecision(False, "held_out_uncertainty_unavailable")
    if not _nonblank_text(evidence.multiplicity_registration_reference):
        return PromotionDecision(False, "multiplicity_policy_missing")
    if not _nonblank_text(evidence.external_criterion_reference) or not _nonblank_text(
        evidence.external_criterion_run_id
    ):
        return PromotionDecision(False, "external_criterion_missing")
    if (
        not isinstance(evidence.external_criterion_identity, EvidenceIdentity)
        or not evidence.external_criterion_identity.is_complete()
    ):
        return PromotionDecision(False, "external_criterion_identity_incomplete")
    if evidence.external_criterion_identity != evidence.measurement.identity:
        return PromotionDecision(False, "external_criterion_identity_mismatch")
    if evidence.external_criterion_run_id == evidence.measurement.measurement_run_id:
        return PromotionDecision(False, "external_criterion_not_separate_run")
    if not _finite_number(evidence.evaluation_cost):
        return PromotionDecision(False, "evaluation_cost_missing")
    if not _nonblank_text(evidence.cost_reference):
        return PromotionDecision(False, "evaluation_cost_reference_missing")
    if not _nonblank_text(evidence.false_discard_criterion_reference):
        return PromotionDecision(False, "false_discard_criterion_missing")
    if not _nonblank_text(evidence.false_discard_result_reference):
        return PromotionDecision(False, "false_discard_evidence_missing")
    return PromotionDecision(True, "promotion_structure_complete")


def orient_metric_delta(raw_delta: float, orientation: MetricOrientation) -> float:
    """Express a metric delta so positive always means improvement.

    This is arithmetic over a declared orientation only; it does not establish
    association, generality, or empirical independence.
    """
    if not _finite_number(raw_delta):
        raise ValueError("raw_delta must be finite")
    if orientation is MetricOrientation.HIGHER_IS_BETTER:
        return raw_delta
    if orientation is MetricOrientation.LOWER_IS_BETTER:
        return -raw_delta
    raise ValueError(f"unsupported metric orientation: {orientation!r}")


def assess_causal_claim_structure(evidence: StructuralClaimEvidence) -> StructuralClaimDecision:
    """Reject association-only causal upgrades without declaring causal sufficiency."""
    if not isinstance(evidence, StructuralClaimEvidence):
        return StructuralClaimDecision(False, "claim_evidence_missing")
    if evidence.kind is not StructuralClaimKind.CAUSAL:
        return StructuralClaimDecision(False, "claim_kind_mismatch")
    if (
        not isinstance(evidence.identity, EvidenceIdentity)
        or not evidence.identity.is_complete()
        or not _nonblank_text(evidence.association_reference)
    ):
        return StructuralClaimDecision(False, "claim_evidence_identity_or_reference_missing")
    prerequisite_error = _prerequisite_record_error(evidence.prerequisites)
    if prerequisite_error is not None:
        return StructuralClaimDecision(False, prerequisite_error)
    categories = {prerequisite.category for prerequisite in evidence.prerequisites}
    if ClaimPrerequisite.INTERVENTION not in categories:
        return StructuralClaimDecision(False, "association_only")
    required = (
        ClaimPrerequisite.INTERVENTION,
        ClaimPrerequisite.CAPACITY,
        ClaimPrerequisite.COST,
        ClaimPrerequisite.TRAINING,
        ClaimPrerequisite.CANONICAL_PERFORMANCE,
    )
    requirement_error = _required_prerequisite_error(categories, required)
    if requirement_error is not None:
        return StructuralClaimDecision(False, requirement_error)
    return StructuralClaimDecision(True, "causal_structure_complete_not_sufficient")


def assess_so2_claim_structure(evidence: StructuralClaimEvidence) -> StructuralClaimDecision:
    """Reject C4-only upgrades without declaring continuous-symmetry sufficiency."""
    if not isinstance(evidence, StructuralClaimEvidence):
        return StructuralClaimDecision(False, "claim_evidence_missing")
    if evidence.kind is not StructuralClaimKind.SO2:
        return StructuralClaimDecision(False, "claim_kind_mismatch")
    if (
        not isinstance(evidence.identity, EvidenceIdentity)
        or not evidence.identity.is_complete()
        or not _nonblank_text(evidence.association_reference)
    ):
        return StructuralClaimDecision(False, "claim_evidence_identity_or_reference_missing")
    prerequisite_error = _prerequisite_record_error(evidence.prerequisites)
    if prerequisite_error is not None:
        return StructuralClaimDecision(False, prerequisite_error)
    categories = {prerequisite.category for prerequisite in evidence.prerequisites}
    if ClaimPrerequisite.TRANSFORMATION not in categories:
        return StructuralClaimDecision(False, "c4_evidence_only")
    required = (
        ClaimPrerequisite.TRANSFORMATION,
        ClaimPrerequisite.DYNAMICS,
        ClaimPrerequisite.ACTION_GOAL,
        ClaimPrerequisite.RENDERER,
    )
    requirement_error = _required_prerequisite_error(categories, required)
    if requirement_error is not None:
        return StructuralClaimDecision(False, requirement_error)
    return StructuralClaimDecision(True, "so2_structure_complete_not_sufficient")


def assess_reproduction_remediation(evidence: ReproductionEvidence) -> ReproductionDecision:
    """Allow only documented, reviewed genuine-bug remediation to proceed to rerun."""
    if not isinstance(evidence, ReproductionEvidence):
        return ReproductionDecision(False, "reproduction_evidence_missing", "")
    criteria = (
        evidence.original_criteria_reference
        if isinstance(evidence.original_criteria_reference, str)
        else ""
    )
    if not isinstance(evidence.kind, ReproductionKind):
        return ReproductionDecision(False, "reproduction_kind_unknown", criteria)
    if not isinstance(evidence.mismatch_detected, bool):
        return ReproductionDecision(False, "mismatch_flag_invalid", criteria)
    if not evidence.mismatch_detected:
        return ReproductionDecision(False, "remediation_not_needed", criteria)
    if (
        not isinstance(evidence.original_evidence_references, tuple)
        or not evidence.original_evidence_references
        or not all(_nonblank_text(reference) for reference in evidence.original_evidence_references)
    ):
        return ReproductionDecision(False, "original_evidence_missing", criteria)
    if not _nonblank_text(criteria):
        return ReproductionDecision(False, "original_criteria_missing", criteria)
    comparison = evidence.comparison
    if not isinstance(comparison, ComparisonProvenance):
        return ReproductionDecision(False, "comparison_provenance_missing", criteria)
    comparison_error = _comparison_provenance_error(comparison, evidence.kind)
    if comparison_error is not None:
        return ReproductionDecision(False, comparison_error, criteria)
    remediation = evidence.remediation
    if not isinstance(remediation, RemediationEvidence):
        return ReproductionDecision(False, "reviewed_remediation_missing", criteria)
    if (
        not isinstance(remediation.basis, RemediationBasis)
        or remediation.basis is not RemediationBasis.GENUINE_CODE_OR_PROVENANCE_BUG
    ):
        reason = (
            "reference_fit_remediation_forbidden"
            if remediation.basis is RemediationBasis.REFERENCE_FIT
            else "remediation_basis_unknown"
        )
        return ReproductionDecision(False, reason, criteria)
    if not _nonblank_text(remediation.root_cause_reference):
        return ReproductionDecision(False, "root_cause_reference_missing", criteria)
    if not _nonblank_text(remediation.independent_review_reference):
        return ReproductionDecision(False, "independent_review_reference_missing", criteria)
    if not _nonblank_text(remediation.contract_decision_reference):
        return ReproductionDecision(False, "contract_decision_reference_missing", criteria)
    if not _nonblank_text(remediation.rerun_reference):
        return ReproductionDecision(False, "rerun_reference_missing", criteria)
    if remediation.prospective_criteria_reference is not None and not _nonblank_text(
        remediation.prospective_criteria_reference
    ):
        return ReproductionDecision(False, "prospective_criteria_reference_missing", criteria)
    return ReproductionDecision(True, "reviewed_remediation_ready_for_rerun", criteria)


def _prerequisite_record_error(
    prerequisites: object,
) -> str | None:
    if not isinstance(prerequisites, tuple):
        return "claim_prerequisites_malformed"
    seen: set[ClaimPrerequisite] = set()
    for prerequisite in prerequisites:
        if not isinstance(prerequisite, NamedPrerequisiteReference):
            return "claim_prerequisite_malformed"
        if not isinstance(prerequisite.category, ClaimPrerequisite):
            return "claim_prerequisite_unknown"
        if prerequisite.category in seen:
            return f"claim_prerequisite_duplicate:{prerequisite.category.value}"
        if not _nonblank_text(prerequisite.reference):
            return f"claim_prerequisite_reference_missing:{prerequisite.category.value}"
        seen.add(prerequisite.category)
    return None


def _required_prerequisite_error(
    categories: set[ClaimPrerequisite],
    required: tuple[ClaimPrerequisite, ...],
) -> str | None:
    required_categories = set(required)
    unknown = categories - required_categories
    if unknown:
        category = sorted(unknown, key=lambda item: item.value)[0]
        return f"claim_prerequisite_unknown_for_kind:{category.value}"
    for category in required:
        if category not in categories:
            return f"claim_prerequisite_missing:{category.value}"
    return None


def _invalid_measurement_reason(evidence: MeasurementEvidence) -> str | None:
    if not isinstance(evidence.target, EvidenceTarget):
        return "evidence_target_invalid"
    intentionally_unavailable_error = _intentionally_unavailable_error(
        evidence.intentionally_unavailable
    )
    if intentionally_unavailable_error is not None:
        return intentionally_unavailable_error
    if evidence.target is EvidenceTarget.CERTIFICATION and evidence.intentionally_unavailable:
        return "intentionally_unavailable_incompatible"
    if not isinstance(evidence.target_selected_before_execution, bool) or not isinstance(
        evidence.target_changed_after_execution, bool
    ):
        return "measurement_record_malformed"
    if not evidence.target_selected_before_execution:
        return "evidence_target_not_predeclared"
    if evidence.target_changed_after_execution:
        return "evidence_target_changed"
    if not _nonblank_text(evidence.estimand):
        return "estimand_missing"
    if not isinstance(evidence.identity, EvidenceIdentity) or not evidence.identity.is_complete():
        return "identity_incomplete"
    if not _nonblank_text(evidence.reference):
        return "evidence_reference_missing"
    if not _finite_number(evidence.estimate):
        return "estimate_nonfinite"
    if evidence.measurement_run_id is not None and not _nonblank_text(evidence.measurement_run_id):
        return "measurement_record_malformed"
    if not isinstance(evidence.required_control_kinds, tuple) or not all(
        _nonblank_text(kind) for kind in evidence.required_control_kinds
    ):
        return "required_control_kinds_malformed"
    if not isinstance(evidence.controls, tuple):
        return "controls_malformed"
    if not isinstance(evidence.measurement_native, bool):
        return "measurement_record_malformed"
    if evidence.screening_passed is not None and not isinstance(evidence.screening_passed, bool):
        return "measurement_record_malformed"
    if evidence.gate_passed is not None and not isinstance(evidence.gate_passed, bool):
        return "measurement_record_malformed"
    if evidence.screening_passed is False:
        return "screening_failed"
    if evidence.gate_passed is False:
        return "validity_gate_failed"
    for control in evidence.controls:
        if not isinstance(control, ControlEvidence):
            return "control_record_malformed"
        if not _nonblank_text(control.kind):
            return "control_record_malformed"
        if control.run_id is not None and not _nonblank_text(control.run_id):
            return "control_record_malformed"
        if not isinstance(control.native, bool) or not isinstance(control.completed, bool):
            return "control_record_malformed"
        declaration_error = _control_declaration_error(control)
        if declaration_error is not None:
            return f"control_declaration_missing:{control.kind}:{declaration_error}"
        if not _nonblank_text(control.reference):
            return f"control_reference_missing:{control.kind}"
        if control.identity != evidence.identity:
            return f"control_identity_mismatch:{control.kind}"
    return None


def _compatible_control(evidence: MeasurementEvidence, kind: str) -> ControlEvidence | None:
    for control in evidence.controls:
        if (
            control.kind == kind
            and control.completed
            and control.native
            and control.run_id == evidence.measurement_run_id
            and control.identity == evidence.identity
        ):
            return control
    return None


def _control_declaration_error(control: ControlEvidence) -> str | None:
    if not _nonblank_text(control.contrasted_confound):
        return "contrasted_confound"
    if not _nonblank_identifier_tuple(control.matched_quantities):
        return "matched_quantities"
    if not _nonblank_text(control.changed_quantity):
        return "changed_quantity"
    if not _nonblank_text(control.invalidation_rule):
        return "invalidation_rule"
    return None


def _intentionally_unavailable_error(markers: object) -> str | None:
    if not isinstance(markers, tuple):
        return "intentionally_unavailable_malformed"
    if not all(_nonblank_text(marker) for marker in markers):
        return "intentionally_unavailable_malformed"
    if len(set(markers)) != len(markers):
        return "intentionally_unavailable_duplicate"
    if set(markers) - _INTENTIONALLY_UNAVAILABLE_PREREQUISITES:
        return "intentionally_unavailable_unknown"
    return None


def _comparison_provenance_error(
    comparison: ComparisonProvenance, kind: ReproductionKind
) -> str | None:
    for field_name in _COMPARISON_PROVENANCE_FIELDS:
        if not _nonblank_text(getattr(comparison, field_name)):
            return f"comparison_provenance_missing:{field_name}"
    if kind is not ReproductionKind.STOCHASTIC:
        return None
    if not _nonblank_identifier_tuple(comparison.matched_seeds):
        return "stochastic_provenance_missing:matched_seeds"
    if not _nonblank_identifier_tuple(comparison.independent_unit_ids):
        return "stochastic_provenance_missing:independent_units"
    if not _nonblank_identifier_tuple(comparison.resampling_unit_ids):
        return "stochastic_provenance_missing:resampling_units"
    if not _nonblank_text(comparison.aggregation_reference):
        return "stochastic_provenance_missing:aggregation"
    return None
