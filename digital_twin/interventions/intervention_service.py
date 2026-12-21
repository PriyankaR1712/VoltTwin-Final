"""Run both maintenance models and the baseline from one registered snapshot."""

from __future__ import annotations

from digital_twin.counterfactual_service import (
    _get_registered_snapshot,
    _snapshot_twin,
    _validate_additional_cycles,
)
from digital_twin.interventions.charging_optimization import (
    BatteryChargingSpecification,
    ChargingProfile,
    compare_charging_profiles,
)
from digital_twin.interventions.intervention_evidence import ModelAssessment
from digital_twin.interventions.thermal_management import (
    ThermalModelInput,
    assess_thermal_scenario,
)


def _unavailable_thermal(battery_id: str, snapshot_version: int) -> ModelAssessment:
    return assess_thermal_scenario(
        ThermalModelInput(
            battery_id=battery_id,
            snapshot_version=snapshot_version,
            initial_temperature=None,
            thermal_capacity=None,
            heat_generation=None,
            baseline_heat_removed=None,
            intervention_heat_removed=None,
            duration=None,
        )
    )


def _unavailable_charging(battery_id: str, snapshot_version: int) -> ModelAssessment:
    specification = BatteryChargingSpecification(
        battery_id=battery_id,
        snapshot_version=snapshot_version,
        chemistry=None,
        manufacturer=None,
        model=None,
        rated_capacity=None,
    )
    return compare_charging_profiles(
        specification,
        ChargingProfile("baseline-unavailable", ()),
        ChargingProfile("intervention-unavailable", ()),
    )


def assess_registered_interventions(
    twin_registry,
    battery_id: str,
    additional_cycles: int,
    state_snapshot: dict,
    *,
    thermal_input: ThermalModelInput | None = None,
    charging_specification: BatteryChargingSpecification | None = None,
    baseline_charging_profile: ChargingProfile | None = None,
    intervention_charging_profile: ChargingProfile | None = None,
    mode: str = "assessment",
) -> dict:
    """Evaluate baseline, thermal, and charging outputs against one snapshot.

    The model outputs use the same snapshot identity/version but separate
    physical evidence. They never mutate the registered manager. Baseline SOH
    remains the existing illustrative projection; intervention outputs are
    temperature/profile descriptors and are not converted to SOH deltas.
    """
    _validate_additional_cycles(additional_cycles)
    snapshot = _get_registered_snapshot(twin_registry, battery_id, state_snapshot)
    version = snapshot["version"]
    manager_state = snapshot["state"]
    operational = manager_state["twin_state"]
    baseline = _snapshot_twin(snapshot).simulate(
        additional_cycles=additional_cycles,
        maintenance_recovery=0.0,
    )
    baseline_result = {
        "scenario": "No maintenance",
        "initial_soh": baseline["initial_soh"],
        "projected_soh": baseline["projected_soh"],
        "projected_soh_percent": baseline["projected_soh_percent"],
        "additional_cycles": additional_cycles,
        "snapshot_version": version,
        "projection_status": "experimental_baseline",
        "is_physically_validated": False,
    }

    if thermal_input is not None:
        if thermal_input.battery_id != battery_id or thermal_input.snapshot_version != version:
            raise ValueError("Thermal evidence identity or snapshot version does not match the captured snapshot.")
        thermal_result = assess_thermal_scenario(thermal_input, mode=mode)
    else:
        thermal_result = _unavailable_thermal(battery_id, version)

    if charging_specification is None:
        charging_result = _unavailable_charging(battery_id, version)
    else:
        if charging_specification.battery_id != battery_id or charging_specification.snapshot_version != version:
            raise ValueError("Charging evidence identity or snapshot version does not match the captured snapshot.")
        charging_result = compare_charging_profiles(
            charging_specification,
            baseline_charging_profile or ChargingProfile("baseline-unavailable", ()),
            intervention_charging_profile or ChargingProfile("intervention-unavailable", ()),
            mode=mode,
        )

    return {
        "battery_id": battery_id,
        "snapshot_version": version,
        "snapshot_soh": operational["soh"],
        "state_source": manager_state["state_source"],
        "latest_observation_index": manager_state["last_observation_index"],
        "prediction_count": manager_state["prediction_count"],
        "baseline": baseline_result,
        "interventions": {
            "btms_inspection_optimization": thermal_result.as_dict(),
            "adaptive_charging_profile_optimization": charging_result.as_dict(),
        },
        "is_simulation": True,
        "degradation_impact_available": False,
        "notice": (
            "Baseline SOH is an experimental projection. Thermal and charging outputs are separate model descriptors; "
            "no intervention SOH delta or maintenance effectiveness is calculated."
        ),
    }
