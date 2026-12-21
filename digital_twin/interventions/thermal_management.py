"""Lumped thermal scenario comparison for BTMS research sensitivity work."""

from __future__ import annotations

from dataclasses import dataclass

from digital_twin.interventions.intervention_evidence import (
    EvidenceValue,
    ModelAssessment,
    classification_for,
    require_unit,
    validate_evidence_identity,
)


@dataclass(frozen=True)
class ThermalModelInput:
    battery_id: str
    snapshot_version: int | None
    initial_temperature: EvidenceValue | None
    thermal_capacity: EvidenceValue | None
    heat_generation: EvidenceValue | None
    baseline_heat_removed: EvidenceValue | None
    intervention_heat_removed: EvidenceValue | None
    duration: EvidenceValue | None

    def __post_init__(self) -> None:
        if not isinstance(self.battery_id, str) or not self.battery_id.strip():
            raise ValueError("battery_id cannot be empty.")
        if self.snapshot_version is not None and (
            type(self.snapshot_version) is not int or self.snapshot_version < 0
        ):
            raise ValueError("snapshot_version must be a non-negative integer or None.")


def _as_temperature_k(value: EvidenceValue) -> float:
    temperature = require_unit(value, {"K", "degC"}, "initial_temperature")
    result = temperature if value.unit == "K" else temperature + 273.15
    if result <= 0:
        raise ValueError("Absolute temperature must be greater than zero kelvin.")
    return result


def _outcome(initial_k: float, capacity: float, generation: float, removed: float, duration: float) -> dict:
    final = initial_k + (generation - removed) * duration / capacity
    return {
        "initial_temperature_k": initial_k,
        "final_temperature_k": final,
        "temperature_change_k": final - initial_k,
        "duration_s": duration,
        "heat_generation_w": generation,
        "heat_removed_w": removed,
        "thermal_capacity_j_per_k": capacity,
        "equation": "C_th * dT/dt = Q_gen - Q_cool; constant terms integrated over duration",
    }


def assess_thermal_scenario(
    inputs: ThermalModelInput, *, mode: str = "assessment"
) -> ModelAssessment:
    """Compare thermal trajectories from one initial condition.

    The function does not infer BTMS efficacy or battery degradation. Values
    must be supplied with provenance; illustrative assumptions require the
    explicit ``sensitivity`` mode.
    """
    if not isinstance(inputs, ThermalModelInput):
        raise ValueError("inputs must be ThermalModelInput.")
    names = (
        "initial_temperature", "thermal_capacity", "heat_generation",
        "baseline_heat_removed", "intervention_heat_removed", "duration",
    )
    missing = tuple(name for name in names if getattr(inputs, name) is None)
    provided = [getattr(inputs, name) for name in names if getattr(inputs, name) is not None]
    valid_mode, source_error = validate_evidence_identity(inputs.battery_id, provided, mode=mode)
    evidence = {name: getattr(inputs, name).as_dict() for name in names if getattr(inputs, name) is not None}
    classification = classification_for(provided)
    references = (
        "Mahamud & Park (2022), Energies 15(11), 3930, DOI:10.3390/en15113930",
        "Kučinskis et al. (2022), Journal of Power Sources 549, 232129, DOI:10.1016/j.jpowsour.2022.232129",
    )
    limitations = (
        "SOH recovery is not modeled; temperature change is not a degradation estimate.",
        "Constant heat generation/removal and a single uniform temperature node are simplifying assumptions.",
        "No BTMS improvement or physical safety conclusion follows from this model.",
        "Degradation impact is unavailable without chemistry- and mechanism-specific aging calibration.",
    )
    common = dict(
        intervention_id="btms_inspection_optimization",
        name="BTMS inspection and thermal-management optimization",
        purpose="Compare lumped temperature trajectories under supplied baseline and cooling inputs.",
        model_version="btms-lumped-v1",
        battery_id=inputs.battery_id,
        snapshot_version=inputs.snapshot_version,
        eligibility_status="unknown",
        baseline_outcome=None,
        intervention_outcome=None,
        degradation_impact=None,
        calibration_status="uncalibrated",
        uncertainty_status="not_quantified",
        uncertainty=None,
        data_classification=classification,
        inputs=evidence,
        missing_inputs=missing,
        assumptions=(
            "C_th, Q_gen, and Q_cool are constant over the supplied duration.",
            "The modeled unit is a single isothermal lump; cell-to-cell gradients are not represented.",
        ),
        limitations=limitations,
        research_references=references,
    )
    if missing:
        return ModelAssessment(
            **common,
            explanations=("Thermal comparison unavailable because required inputs are missing.",),
        )
    if not valid_mode:
        return ModelAssessment(
            **common,
            explanations=(source_error or "Inputs are not available for this mode.",),
        )

    temp = inputs.initial_temperature
    cap = inputs.thermal_capacity
    gen = inputs.heat_generation
    base_cool = inputs.baseline_heat_removed
    int_cool = inputs.intervention_heat_removed
    duration_ev = inputs.duration
    assert all(isinstance(item, EvidenceValue) for item in (temp, cap, gen, base_cool, int_cool, duration_ev))
    initial_k = _as_temperature_k(temp)
    capacity = require_unit(cap, {"J/K"}, "thermal_capacity")
    generation = require_unit(gen, {"W"}, "heat_generation")
    baseline_removed = require_unit(base_cool, {"W"}, "baseline_heat_removed")
    intervention_removed = require_unit(int_cool, {"W"}, "intervention_heat_removed")
    duration = require_unit(duration_ev, {"s"}, "duration")
    if capacity <= 0:
        raise ValueError("thermal_capacity must be greater than zero.")
    if min(generation, baseline_removed, intervention_removed, duration) < 0:
        raise ValueError("Heat rates and duration must be non-negative.")

    return ModelAssessment(
        **{
            **common,
            "baseline_outcome": _outcome(initial_k, capacity, generation, baseline_removed, duration),
            "intervention_outcome": _outcome(initial_k, capacity, generation, intervention_removed, duration),
            "explanations": (
                "Thermal trajectories were calculated from supplied values using the lumped energy balance.",
                "Eligibility remains unknown because sourced BTMS intervention rules are not configured.",
            ),
        }
    )

