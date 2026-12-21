"""Trace-based charging profile descriptors and sourced limit checks.

No degradation score is calculated: such a score requires chemistry-specific
calibration against matched aging data that is not present in VoltTwin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from digital_twin.interventions.intervention_evidence import (
    EvidenceValue,
    ModelAssessment,
    Provenance,
    classification_for,
    validate_evidence_identity,
)


@dataclass(frozen=True)
class ChargingSample:
    elapsed_s: float
    current_a: float
    voltage_v: float
    soc_fraction: float
    temperature_k: float
    provenance: Provenance
    current_unit: str = "A"
    voltage_unit: str = "V"
    soc_unit: str = "fraction"
    temperature_unit: str = "K"
    elapsed_unit: str = "s"

    def __post_init__(self) -> None:
        values = (self.elapsed_s, self.current_a, self.voltage_v, self.soc_fraction, self.temperature_k)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("Charging sample values must be finite numbers.")
        if (self.elapsed_unit, self.current_unit, self.voltage_unit, self.soc_unit) != ("s", "A", "V", "fraction"):
            raise ValueError("Unsupported charging sample unit; expected s, A, V, and fraction.")
        if self.temperature_unit not in {"K", "degC"}:
            raise ValueError("Unsupported temperature unit; expected K or degC.")
        if self.elapsed_s < 0 or self.current_a < 0 or self.voltage_v <= 0:
            raise ValueError("Charging time/current must be non-negative and voltage positive.")
        if self.temperature_unit == "degC":
            if self.temperature_k <= -273.15:
                raise ValueError("Temperature must be above absolute zero.")
            object.__setattr__(self, "temperature_k", self.temperature_k + 273.15)
        elif self.temperature_k <= 0:
            raise ValueError("Absolute temperature must be greater than zero kelvin.")
        if not 0 <= self.soc_fraction <= 1:
            raise ValueError("soc_fraction must be between 0 and 1.")
        if not isinstance(self.provenance, Provenance):
            raise ValueError("Charging sample provenance is required.")


@dataclass(frozen=True)
class ChargingProfile:
    profile_id: str
    samples: tuple[ChargingSample, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise ValueError("profile_id cannot be empty.")
        if not isinstance(self.samples, tuple):
            raise ValueError("Charging profile samples must be supplied as a tuple.")
        if 0 < len(self.samples) < 2:
            raise ValueError("A non-empty charging profile requires at least two time-aligned samples.")
        if any(not isinstance(sample, ChargingSample) for sample in self.samples):
            raise ValueError("Charging profile samples must be ChargingSample values.")
        times = [sample.elapsed_s for sample in self.samples]
        if any(right <= left for left, right in zip(times, times[1:])):
            raise ValueError("Charging sample elapsed_s values must be strictly increasing.")
        if self.samples and len({sample.provenance.battery_id for sample in self.samples}) != 1:
            raise ValueError("All charging samples must refer to the same battery.")


@dataclass(frozen=True)
class ChargingConstraint:
    value: float
    unit: str
    provenance: Provenance

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)) or not math.isfinite(self.value):
            raise ValueError("Charging constraint value must be finite and numeric.")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("Charging constraint unit is required.")
        if not isinstance(self.provenance, Provenance):
            raise ValueError("Charging constraint provenance is required.")


@dataclass(frozen=True)
class BatteryChargingSpecification:
    battery_id: str
    snapshot_version: int | None
    chemistry: str | None
    manufacturer: str | None
    model: str | None
    rated_capacity: ChargingConstraint | None
    maximum_current: ChargingConstraint | None = None
    maximum_voltage: ChargingConstraint | None = None
    minimum_temperature: ChargingConstraint | None = None
    maximum_temperature: ChargingConstraint | None = None
    maximum_soc: ChargingConstraint | None = None
    constraints_complete: bool = False
    constraint_set_provenance: Provenance | None = None
    specification_provenance: Provenance | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.battery_id, str) or not self.battery_id.strip():
            raise ValueError("battery_id cannot be empty.")
        if self.snapshot_version is not None and (type(self.snapshot_version) is not int or self.snapshot_version < 0):
            raise ValueError("snapshot_version must be a non-negative integer or None.")
        for name in ("chemistry", "manufacturer", "model"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when supplied.")
        if self.rated_capacity is not None and not isinstance(self.rated_capacity, ChargingConstraint):
            raise ValueError("rated_capacity must be ChargingConstraint or None.")
        if self.rated_capacity is not None and (self.rated_capacity.unit != "Ah" or self.rated_capacity.value <= 0):
            raise ValueError("rated_capacity must be positive and expressed in Ah.")
        for name in ("maximum_current", "maximum_voltage", "minimum_temperature", "maximum_temperature", "maximum_soc"):
            constraint = getattr(self, name)
            if constraint is None:
                continue
            expected = {
                "maximum_current": "A", "maximum_voltage": "V",
                "minimum_temperature": "K", "maximum_temperature": "K",
                "maximum_soc": "fraction",
            }[name]
            if constraint.unit != expected:
                raise ValueError(f"Unsupported unit for {name}; expected {expected}.")
        if self.constraint_set_provenance is not None and not isinstance(self.constraint_set_provenance, Provenance):
            raise ValueError("constraint_set_provenance must be Provenance or None.")
        if self.specification_provenance is not None and not isinstance(self.specification_provenance, Provenance):
            raise ValueError("specification_provenance must be Provenance or None.")
        if self.constraints_complete and self.constraint_set_provenance is None:
            raise ValueError("A complete charging envelope requires provenance for the constraint set.")


def _profile_metrics(profile: ChargingProfile, capacity_ah: float | None) -> dict:
    samples = profile.samples
    charge_ah = sum(
        (left.current_a + right.current_a) * 0.5 * (right.elapsed_s - left.elapsed_s) / 3600.0
        for left, right in zip(samples, samples[1:])
    )
    energy_wh = sum(
        (left.current_a * left.voltage_v + right.current_a * right.voltage_v)
        * 0.5 * (right.elapsed_s - left.elapsed_s) / 3600.0
        for left, right in zip(samples, samples[1:])
    )
    return {
        "profile_id": profile.profile_id,
        "duration_s": samples[-1].elapsed_s - samples[0].elapsed_s,
        "charge_throughput_ah": charge_ah,
        "energy_wh": energy_wh,
        "maximum_current_a": max(sample.current_a for sample in samples),
        "maximum_c_rate_per_hour": (
            None if capacity_ah is None else max(sample.current_a for sample in samples) / capacity_ah
        ),
        "voltage_range_v": [min(s.voltage_v for s in samples), max(s.voltage_v for s in samples)],
        "soc_range_fraction": [min(s.soc_fraction for s in samples), max(s.soc_fraction for s in samples)],
        "temperature_range_k": [min(s.temperature_k for s in samples), max(s.temperature_k for s in samples)],
        "interpretation": "Descriptive trace metrics only; not a degradation or safety score.",
    }


def _check_constraints(profile: ChargingProfile, spec: BatteryChargingSpecification) -> list[str]:
    violations: list[str] = []
    fields = (
        ("maximum_current", lambda s: s.current_a, lambda c: c.value, ">"),
        ("maximum_voltage", lambda s: s.voltage_v, lambda c: c.value, ">"),
        ("minimum_temperature", lambda s: s.temperature_k, lambda c: c.value, "<"),
        ("maximum_temperature", lambda s: s.temperature_k, lambda c: c.value, ">"),
        ("maximum_soc", lambda s: s.soc_fraction, lambda c: c.value, ">"),
    )
    for name, sample_value, limit_value, direction in fields:
        constraint = getattr(spec, name)
        if (
            constraint is None
            or constraint.provenance.verification_status != "verified"
            or constraint.provenance.source_class not in {"manufacturer_documentation", "bms_record"}
            or constraint.provenance.battery_id != spec.battery_id
        ):
            continue
        for sample in profile.samples:
            value = sample_value(sample)
            limit = limit_value(constraint)
            if (direction == ">" and value > limit) or (direction == "<" and value < limit):
                violations.append(f"{profile.profile_id} violates documented {name}={limit:g} {constraint.unit}.")
                break
    return violations


def compare_charging_profiles(
    specification: BatteryChargingSpecification,
    baseline: ChargingProfile,
    intervention: ChargingProfile,
    *,
    mode: str = "assessment",
) -> ModelAssessment:
    """Compare complete charge traces without a fabricated degradation score."""
    if not isinstance(specification, BatteryChargingSpecification):
        raise ValueError("specification must be BatteryChargingSpecification.")
    if not isinstance(baseline, ChargingProfile) or not isinstance(intervention, ChargingProfile):
        raise ValueError("baseline and intervention must be complete ChargingProfile values.")
    if mode not in {"assessment", "sensitivity"}:
        raise ValueError("mode must be 'assessment' or 'sensitivity'.")
    missing_profiles = tuple(
        name for name, profile in (("baseline_trace_samples", baseline), ("intervention_trace_samples", intervention))
        if len(profile.samples) < 2
    )
    if missing_profiles:
        return ModelAssessment(
            intervention_id="adaptive_charging_profile_optimization",
            name="Battery-aware adaptive charging profile optimization",
            purpose="Compare time-aligned charge profile descriptors and sourced constraints.",
            model_version="adaptive-charge-profile-v1",
            battery_id=specification.battery_id,
            snapshot_version=specification.snapshot_version,
            eligibility_status="unknown",
            baseline_outcome=None,
            intervention_outcome=None,
            degradation_impact=None,
            calibration_status="uncalibrated",
            uncertainty_status="not_quantified",
            uncertainty=None,
            data_classification="unavailable",
            inputs={"baseline_profile_id": baseline.profile_id, "intervention_profile_id": intervention.profile_id},
            missing_inputs=missing_profiles,
            explanations=("Comparison unavailable: complete time-aligned charge traces are required; aggregate summaries are not expanded into traces.",),
            limitations=("No degradation score or SOH change is calculated.",),
        )
    if baseline.samples[0].provenance.battery_id != specification.battery_id or intervention.samples[0].provenance.battery_id != specification.battery_id:
        raise ValueError("Charging profile battery identity does not match specification.")
    evidence_values = [] if specification.rated_capacity is None else [specification.rated_capacity]
    constraints = [specification.maximum_current, specification.maximum_voltage, specification.minimum_temperature, specification.maximum_temperature, specification.maximum_soc]
    applicable_constraints = [item for item in constraints if item is not None]
    evidence_values.extend(item for item in constraints if item is not None)
    if any(
        item.provenance.battery_id != specification.battery_id for item in evidence_values
    ):
        raise ValueError("Charging specification evidence battery identity does not match specification.")
    all_provenance = [sample.provenance for profile in (baseline, intervention) for sample in profile.samples]
    all_provenance.extend(item.provenance for item in evidence_values)
    if specification.constraint_set_provenance is not None:
        all_provenance.append(specification.constraint_set_provenance)
    if specification.specification_provenance is not None:
        all_provenance.append(specification.specification_provenance)
    for provenance in all_provenance:
        if provenance.battery_id != specification.battery_id:
            raise ValueError("Charging sample battery identity does not match specification.")
    blocked = any(p.source_class in {"synthetic_demo", "experimental_assumption"} for p in all_provenance)
    if blocked and mode != "sensitivity":
        return ModelAssessment(
            intervention_id="adaptive_charging_profile_optimization",
            name="Battery-aware adaptive charging profile optimization",
            purpose="Compare time-aligned charge profile descriptors and sourced limits.",
            model_version="adaptive-charge-profile-v1",
            battery_id=specification.battery_id,
            snapshot_version=specification.snapshot_version,
            eligibility_status="unknown", baseline_outcome=None, intervention_outcome=None,
            degradation_impact=None, calibration_status="uncalibrated",
            uncertainty_status="not_quantified", uncertainty=None,
            data_classification="synthetic_demo",
            inputs={"baseline_profile_id": baseline.profile_id, "intervention_profile_id": intervention.profile_id},
            explanations=("synthetic_demo or experimental_assumption traces require explicit sensitivity mode.",),
            limitations=("No degradation score or SOH change is calculated.",),
        )

    capacity = None if specification.rated_capacity is None else float(specification.rated_capacity.value)
    baseline_out = _profile_metrics(baseline, capacity)
    intervention_out = _profile_metrics(intervention, capacity)
    violations = _check_constraints(baseline, specification) + _check_constraints(intervention, specification)
    constraint_records = ([] if specification.rated_capacity is None else [specification.rated_capacity]) + [c for c in constraints if c is not None]
    documented = all(
        c.provenance.source_class in {"manufacturer_documentation", "bms_record"}
        and c.provenance.verification_status == "verified"
        and c.provenance.battery_id == specification.battery_id
        for c in constraint_records
    )
    documented = documented and specification.constraints_complete and (
        specification.constraint_set_provenance is not None
        and specification.constraint_set_provenance.source_class in {"manufacturer_documentation", "bms_record"}
        and specification.constraint_set_provenance.verification_status == "verified"
        and specification.constraint_set_provenance.battery_id == specification.battery_id
    )
    documented = documented and bool(applicable_constraints)
    documented = documented and (
        specification.specification_provenance is not None
        and specification.specification_provenance.source_class == "manufacturer_documentation"
        and specification.specification_provenance.verification_status == "verified"
        and specification.specification_provenance.battery_id == specification.battery_id
    )
    sample_sources = [sample.provenance.source_class for profile in (baseline, intervention) for sample in profile.samples]
    verified_samples = all(
        sample.provenance.verification_status == "verified"
        and sample.provenance.source_class in {"dataset_measured", "external_measured", "bms_record"}
        for profile in (baseline, intervention) for sample in profile.samples
    )
    status = "infeasible" if violations else (
        "feasible" if specification.constraints_complete and documented and verified_samples else "unknown"
    )
    missing_contract_inputs = []
    if capacity is None:
        missing_contract_inputs.append("rated_capacity_ah_for_c_rate")
    if not specification.constraints_complete:
        missing_contract_inputs.append("complete_manufacturer_or_bms_charge_envelope")
    if not applicable_constraints:
        missing_contract_inputs.append("documented_charging_limits")
    for name in ("chemistry", "manufacturer", "model"):
        if getattr(specification, name) is None:
            missing_contract_inputs.append(name)
    if specification.constraints_complete and (
        specification.constraint_set_provenance is None
        or specification.constraint_set_provenance.verification_status != "verified"
        or specification.constraint_set_provenance.source_class not in {"manufacturer_documentation", "bms_record"}
        or specification.constraint_set_provenance.battery_id != specification.battery_id
    ):
        missing_contract_inputs.append("verified_charge_envelope_provenance")
    if (
        specification.specification_provenance is None
        or specification.specification_provenance.source_class != "manufacturer_documentation"
        or specification.specification_provenance.verification_status != "verified"
        or specification.specification_provenance.battery_id != specification.battery_id
    ):
        missing_contract_inputs.append("verified_battery_chemistry_and_model_provenance")
    if any(
        c.provenance.verification_status != "verified"
        or c.provenance.source_class not in {"manufacturer_documentation", "bms_record"}
        for c in constraint_records
    ):
        missing_contract_inputs.append("verified_manufacturer_or_bms_constraint_provenance")
    source_classes = {p.source_class for p in all_provenance}
    classification = (
        next(iter(source_classes)) if len(source_classes) == 1
        else "mixed:" + ",".join(sorted(source_classes))
    )
    return ModelAssessment(
        intervention_id="adaptive_charging_profile_optimization",
        name="Battery-aware adaptive charging profile optimization",
        purpose="Compare time-aligned charge profile descriptors and sourced constraints.",
        model_version="adaptive-charge-profile-v1",
        battery_id=specification.battery_id,
        snapshot_version=specification.snapshot_version,
        eligibility_status=status,
        baseline_outcome=baseline_out,
        intervention_outcome=intervention_out,
        degradation_impact=None,
        calibration_status="uncalibrated",
        uncertainty_status="not_quantified",
        uncertainty=None,
        data_classification=classification,
        inputs={
            "battery_specification": {
                "chemistry": specification.chemistry,
                "manufacturer": specification.manufacturer,
                "model": specification.model,
                "rated_capacity": (
                    None if specification.rated_capacity is None else {
                        "value": capacity,
                        "unit": "Ah",
                        "provenance": {
                            "source_class": specification.rated_capacity.provenance.source_class,
                            "source_id": specification.rated_capacity.provenance.source_id,
                            "verification_status": specification.rated_capacity.provenance.verification_status,
                            "battery_id": specification.rated_capacity.provenance.battery_id,
                            "timestamp": specification.rated_capacity.provenance.timestamp,
                        },
                    }
                ),
                "identity_provenance": (
                    None if specification.specification_provenance is None else {
                        "source_class": specification.specification_provenance.source_class,
                        "source_id": specification.specification_provenance.source_id,
                        "verification_status": specification.specification_provenance.verification_status,
                        "battery_id": specification.specification_provenance.battery_id,
                        "timestamp": specification.specification_provenance.timestamp,
                    }
                ),
            },
            "charging_constraints": {
                "constraints_complete": specification.constraints_complete,
                **{
                    name: None if (constraint := getattr(specification, name)) is None else {
                        "value": float(constraint.value),
                        "unit": constraint.unit,
                        "provenance": {
                            "source_class": constraint.provenance.source_class,
                            "source_id": constraint.provenance.source_id,
                            "verification_status": constraint.provenance.verification_status,
                            "battery_id": constraint.provenance.battery_id,
                            "timestamp": constraint.provenance.timestamp,
                        },
                    }
                    for name in (
                        "rated_capacity", "maximum_current", "maximum_voltage",
                        "minimum_temperature", "maximum_temperature", "maximum_soc",
                    )
                },
            },
            "baseline_profile_id": baseline.profile_id,
            "intervention_profile_id": intervention.profile_id,
            "baseline_trace_provenance": _trace_provenance(baseline),
            "intervention_trace_provenance": _trace_provenance(intervention),
            "constraint_set_provenance": (
                None if specification.constraint_set_provenance is None else {
                    "source_class": specification.constraint_set_provenance.source_class,
                    "source_id": specification.constraint_set_provenance.source_id,
                    "verification_status": specification.constraint_set_provenance.verification_status,
                    "battery_id": specification.constraint_set_provenance.battery_id,
                    "timestamp": specification.constraint_set_provenance.timestamp,
                }
            ),
        },
        missing_inputs=tuple(missing_contract_inputs),
        explanations=(
            "Profile descriptors use trapezoidal integration of the supplied aligned current/voltage traces.",
            "No degradation comparison is available without a calibrated chemistry-specific aging model.",
            "A feasible status means the supplied complete, verified constraints passed; it is not safety certification.",
        ),
        assumptions=("Current and voltage are linearly interpolated between adjacent samples for descriptive integration.",),
        limitations=(
            "Aggregate CNN features cannot reconstruct time ordering or aligned SOC/current/temperature events.",
            "No lithium-plating, degradation, SOH-restoration, or lifetime claim is calculated.",
            "Manufacturer/BMS constraints must be supplied for the exact battery; no universal charging limit is assumed.",
        ),
        research_references=(
            "Weiss et al. (2021), Advanced Energy Materials 11, 2101126, DOI:10.1002/aenm.202101126",
            "Gao et al. (2022), Batteries 8(11), 234, DOI:10.3390/batteries8110234",
        ),
        constraint_violations=tuple(violations),
    )


def _trace_provenance(profile: ChargingProfile) -> list[dict]:
    """Expose each sample's source metadata without expanding numerical traces."""
    return [
        {
            "source_class": sample.provenance.source_class,
            "source_id": sample.provenance.source_id,
            "verification_status": sample.provenance.verification_status,
            "battery_id": sample.provenance.battery_id,
            "timestamp": sample.provenance.timestamp,
            "elapsed_s": sample.elapsed_s,
        }
        for sample in profile.samples
    ]

