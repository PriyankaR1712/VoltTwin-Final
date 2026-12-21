"""Typed evidence and result contracts shared by intervention models."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal


SourceClass = Literal[
    "dataset_measured",
    "external_measured",
    "cnn_prediction",
    "manually_supplied",
    "synthetic_demo",
    "experimental_assumption",
    "manufacturer_documentation",
    "bms_record",
]
VerificationStatus = Literal["verified", "unverified", "not_applicable"]
AssessmentStatus = Literal["feasible", "infeasible", "unknown"]
CalibrationStatus = Literal["uncalibrated", "calibrated_for_scope", "calibration_unavailable"]


@dataclass(frozen=True)
class Provenance:
    """Origin of one value; provenance is mandatory and battery-scoped."""

    source_class: SourceClass
    source_id: str
    verification_status: VerificationStatus
    battery_id: str
    timestamp: str | None = None

    def __post_init__(self) -> None:
        allowed_sources = {
            "dataset_measured", "external_measured", "cnn_prediction",
            "manually_supplied", "synthetic_demo", "experimental_assumption",
            "manufacturer_documentation", "bms_record",
        }
        if self.source_class not in allowed_sources:
            raise ValueError("Unsupported evidence source_class.")
        if self.verification_status not in {"verified", "unverified", "not_applicable"}:
            raise ValueError("Unsupported verification_status.")
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("Evidence source_id cannot be empty.")
        if not isinstance(self.battery_id, str) or not self.battery_id.strip():
            raise ValueError("Evidence battery_id cannot be empty.")
        if self.timestamp is not None and (
            not isinstance(self.timestamp, str) or not self.timestamp.strip()
        ):
            raise ValueError("Evidence timestamp must be a non-empty string when supplied.")


@dataclass(frozen=True)
class EvidenceValue:
    """A scalar with a declared unit and auditable provenance."""

    value: float
    unit: str
    provenance: Provenance

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise ValueError("Evidence value must be numeric.")
        if not math.isfinite(float(self.value)):
            raise ValueError("Evidence value must be finite.")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("Evidence unit is required.")
        if not isinstance(self.provenance, Provenance):
            raise ValueError("Evidence provenance is required.")

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": float(self.value),
            "unit": self.unit,
            "provenance": {
                "source_class": self.provenance.source_class,
                "source_id": self.provenance.source_id,
                "verification_status": self.provenance.verification_status,
                "battery_id": self.provenance.battery_id,
                "timestamp": self.provenance.timestamp,
            },
        }


@dataclass(frozen=True)
class ModelAssessment:
    """Common result envelope. Missing calibration never implies efficacy."""

    intervention_id: str
    name: str
    purpose: str
    model_version: str
    battery_id: str
    snapshot_version: int | None
    eligibility_status: AssessmentStatus
    baseline_outcome: dict[str, Any] | None
    intervention_outcome: dict[str, Any] | None
    degradation_impact: dict[str, Any] | None
    calibration_status: CalibrationStatus
    uncertainty_status: Literal["quantified", "not_quantified"]
    uncertainty: dict[str, Any] | None
    data_classification: str
    inputs: dict[str, Any]
    missing_inputs: tuple[str, ...] = ()
    explanations: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    research_references: tuple[str, ...] = ()
    constraint_violations: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "intervention_id": self.intervention_id,
            "name": self.name,
            "purpose": self.purpose,
            "model_version": self.model_version,
            "battery_id": self.battery_id,
            "snapshot_version": self.snapshot_version,
            "eligibility_status": self.eligibility_status,
            "baseline_outcome": self.baseline_outcome,
            "intervention_outcome": self.intervention_outcome,
            "degradation_impact": self.degradation_impact,
            "calibration_status": self.calibration_status,
            "uncertainty_status": self.uncertainty_status,
            "uncertainty": self.uncertainty,
            "data_classification": self.data_classification,
            "inputs": self.inputs,
            "missing_inputs": list(self.missing_inputs),
            "explanations": list(self.explanations),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "research_references": list(self.research_references),
            "constraint_violations": list(self.constraint_violations),
        }


def classification_for(values: list[EvidenceValue]) -> str:
    """Return a source label without collapsing mixed provenance."""
    classes = {item.provenance.source_class for item in values}
    if not classes:
        return "unavailable"
    if len(classes) == 1:
        return next(iter(classes))
    return "mixed:" + ",".join(sorted(classes))


def validate_evidence_identity(
    battery_id: str, values: list[EvidenceValue], *, mode: str
) -> tuple[bool, str | None]:
    if mode not in {"assessment", "sensitivity"}:
        raise ValueError("mode must be 'assessment' or 'sensitivity'.")
    for item in values:
        if item.provenance.battery_id != battery_id:
            raise ValueError("Evidence battery identity does not match the model input.")
        if item.provenance.source_class in {"synthetic_demo", "experimental_assumption"} and mode != "sensitivity":
            return False, f"{item.provenance.source_class} inputs require explicit sensitivity mode."
    return True, None


def require_unit(value: EvidenceValue, expected: set[str], field_name: str) -> float:
    if value.unit not in expected:
        raise ValueError(
            f"Unsupported unit for {field_name}: {value.unit!r}; expected one of {sorted(expected)}."
        )
    return float(value.value)

