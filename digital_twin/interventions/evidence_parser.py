"""Strict JSON-to-model evidence conversion used by API/orchestrator adapters."""

from __future__ import annotations

from typing import Any

from digital_twin.interventions.charging_optimization import (
    BatteryChargingSpecification,
    ChargingConstraint,
    ChargingProfile,
    ChargingSample,
)
from digital_twin.interventions.intervention_evidence import EvidenceValue, Provenance
from digital_twin.interventions.thermal_management import ThermalModelInput


def _object(value: Any, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object.")
    return value


def _provenance(value: Any, field: str) -> Provenance:
    data = _object(value, field)
    allowed = {"source_class", "source_id", "verification_status", "battery_id", "timestamp"}
    if set(data) - allowed or not {"source_class", "source_id", "verification_status", "battery_id"}.issubset(data):
        raise ValueError(f"{field} has missing or unsupported provenance fields.")
    return Provenance(**data)


def _evidence(value: Any, field: str, battery_id: str) -> EvidenceValue:
    data = _object(value, field)
    if set(data) != {"value", "unit", "provenance"}:
        raise ValueError(f"{field} must contain value, unit, and provenance only.")
    result = EvidenceValue(data["value"], data["unit"], _provenance(data["provenance"], f"{field}.provenance"))
    if result.provenance.battery_id != battery_id:
        raise ValueError(f"{field} evidence belongs to another battery.")
    return result


def _constraint(value: Any, field: str, battery_id: str) -> ChargingConstraint | None:
    if value is None:
        return None
    data = _object(value, field)
    if set(data) != {"value", "unit", "provenance"}:
        raise ValueError(f"{field} must contain value, unit, and provenance only.")
    result = ChargingConstraint(data["value"], data["unit"], _provenance(data["provenance"], f"{field}.provenance"))
    if result.provenance.battery_id != battery_id:
        raise ValueError(f"{field} evidence belongs to another battery.")
    return result


def _charging_profile(value: Any, field: str, battery_id: str) -> ChargingProfile | None:
    if value is None:
        return None
    data = _object(value, field)
    if set(data) != {"profile_id", "samples"} or not isinstance(data.get("samples"), list):
        raise ValueError(f"{field} requires profile_id and a samples array.")
    samples = []
    sample_keys = {
        "elapsed_s", "current_a", "voltage_v", "soc_fraction", "temperature_k", "provenance",
        "current_unit", "voltage_unit", "soc_unit", "temperature_unit", "elapsed_unit",
    }
    for index, sample in enumerate(data["samples"]):
        item = _object(sample, f"{field}.samples[{index}]")
        required = {"elapsed_s", "current_a", "voltage_v", "soc_fraction", "temperature_k", "provenance"}
        if not required.issubset(item) or set(item) - sample_keys:
            raise ValueError(f"{field}.samples[{index}] has missing or unsupported fields.")
        source = _provenance(item["provenance"], f"{field}.samples[{index}].provenance")
        if source.battery_id != battery_id:
            raise ValueError(f"{field}.samples[{index}] belongs to another battery.")
        sample_values = {key: sample_value for key, sample_value in item.items() if key != "provenance"}
        samples.append(ChargingSample(**sample_values, provenance=source))
    return ChargingProfile(data["profile_id"], tuple(samples))


def parse_intervention_evidence(
    value: Any,
    *,
    battery_id: str,
    snapshot_version: int,
) -> dict:
    """Parse optional evidence only when it explicitly matches a snapshot."""
    if value is None:
        return {}
    data = _object(value, "intervention_evidence")
    allowed = {"battery_id", "snapshot_version", "thermal", "charging"}
    if set(data) - allowed or not {"battery_id", "snapshot_version"}.issubset(data):
        raise ValueError("intervention_evidence is missing identity or contains unsupported fields.")
    if data["battery_id"] != battery_id:
        raise ValueError("intervention_evidence battery identity does not match the Twin.")
    if type(data["snapshot_version"]) is not int or data["snapshot_version"] != snapshot_version:
        raise ValueError("intervention_evidence snapshot version does not match the captured Twin snapshot.")

    thermal_input = None
    if data.get("thermal") is not None:
        thermal = _object(data["thermal"], "thermal")
        required = {
            "initial_temperature", "thermal_capacity", "heat_generation",
            "baseline_heat_removed", "intervention_heat_removed", "duration",
        }
        if set(thermal) != required:
            raise ValueError("thermal evidence has missing or unsupported fields.")
        thermal_input = ThermalModelInput(
            battery_id=battery_id,
            snapshot_version=snapshot_version,
            **{key: None if item is None else _evidence(item, f"thermal.{key}", battery_id) for key, item in thermal.items()},
        )

    charging_spec = baseline_profile = intervention_profile = None
    if data.get("charging") is not None:
        charging = _object(data["charging"], "charging")
        allowed_charging = {
            "chemistry", "manufacturer", "model", "rated_capacity", "maximum_current",
            "maximum_voltage", "minimum_temperature", "maximum_temperature", "maximum_soc",
            "constraints_complete", "constraint_set_provenance", "specification_provenance",
            "baseline_profile", "intervention_profile",
        }
        if set(charging) - allowed_charging or not {"baseline_profile", "intervention_profile"}.issubset(charging):
            raise ValueError("charging evidence has missing or unsupported fields.")
        if "constraints_complete" in charging and type(charging["constraints_complete"]) is not bool:
            raise ValueError("charging.constraints_complete must be a boolean.")
        provenance_kwargs = {}
        for name in ("constraint_set_provenance", "specification_provenance"):
            raw = charging.get(name)
            provenance_kwargs[name] = None if raw is None else _provenance(raw, f"charging.{name}")
            if provenance_kwargs[name] is not None and provenance_kwargs[name].battery_id != battery_id:
                raise ValueError(f"charging.{name} belongs to another battery.")
        constraint_kwargs = {
            name: _constraint(charging.get(name), f"charging.{name}", battery_id)
            for name in (
                "rated_capacity", "maximum_current", "maximum_voltage", "minimum_temperature",
                "maximum_temperature", "maximum_soc",
            )
        }
        charging_spec = BatteryChargingSpecification(
            battery_id=battery_id,
            snapshot_version=snapshot_version,
            chemistry=charging.get("chemistry"),
            manufacturer=charging.get("manufacturer"),
            model=charging.get("model"),
            constraints_complete=charging.get("constraints_complete", False),
            **constraint_kwargs,
            **provenance_kwargs,
        )
        baseline_profile = _charging_profile(charging["baseline_profile"], "charging.baseline_profile", battery_id)
        intervention_profile = _charging_profile(charging["intervention_profile"], "charging.intervention_profile", battery_id)

    return {
        "thermal_input": thermal_input,
        "charging_specification": charging_spec,
        "baseline_charging_profile": baseline_profile,
        "intervention_charging_profile": intervention_profile,
    }
