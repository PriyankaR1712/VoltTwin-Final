import pytest

from digital_twin.interventions.intervention_evidence import EvidenceValue, Provenance
from digital_twin.interventions.thermal_management import (
    ThermalModelInput,
    assess_thermal_scenario,
)


def ev(value, unit, key, *, source="external_measured", verified="verified"):
    return EvidenceValue(
        value=value,
        unit=unit,
        provenance=Provenance(
            source_class=source,
            source_id=f"fixture:{key}",
            verification_status=verified,
            battery_id="BAT-1",
            timestamp="2026-01-01T00:00:00Z",
        ),
    )


def complete_input(**overrides):
    values = {
        "battery_id": "BAT-1",
        "snapshot_version": 3,
        "initial_temperature": ev(298.15, "K", "temp"),
        "thermal_capacity": ev(5000.0, "J/K", "capacity"),
        "heat_generation": ev(100.0, "W", "generation"),
        "baseline_heat_removed": ev(80.0, "W", "baseline_cooling"),
        "intervention_heat_removed": ev(90.0, "W", "candidate_cooling"),
        "duration": ev(60.0, "s", "duration", source="manually_supplied", verified="unverified"),
    }
    values.update(overrides)
    return ThermalModelInput(**values)


def test_lumped_thermal_calculation_compares_scenarios_without_soh_recovery():
    result = assess_thermal_scenario(complete_input())

    assert result.model_version == "btms-lumped-v1"
    assert result.baseline_outcome["final_temperature_k"] == pytest.approx(298.39)
    assert result.intervention_outcome["final_temperature_k"] == pytest.approx(298.27)
    assert result.intervention_outcome["final_temperature_k"] - result.baseline_outcome["final_temperature_k"] == pytest.approx(-0.12)
    assert result.degradation_impact is None
    assert result.calibration_status == "uncalibrated"
    assert result.uncertainty_status == "not_quantified"
    assert "SOH recovery" in result.limitations[0]


def test_missing_thermal_inputs_return_unavailable():
    result = assess_thermal_scenario(complete_input(intervention_heat_removed=None))

    assert result.eligibility_status == "unknown"
    assert result.baseline_outcome is None
    assert "intervention_heat_removed" in result.missing_inputs


@pytest.mark.parametrize("value", [True, float("nan"), 0.0, -1.0])
def test_invalid_thermal_capacity_is_rejected(value):
    with pytest.raises(ValueError):
        assess_thermal_scenario(complete_input(thermal_capacity=ev(value, "J/K", "capacity")))


def test_unsupported_thermal_units_are_rejected():
    with pytest.raises(ValueError, match="unit"):
        assess_thermal_scenario(complete_input(thermal_capacity=ev(5.0, "kJ", "capacity")))


def test_cross_battery_evidence_is_rejected():
    other = EvidenceValue(
        value=298.15,
        unit="K",
        provenance=Provenance(
            source_class="external_measured",
            source_id="sensor-1",
            verification_status="verified",
            battery_id="BAT-OTHER",
            timestamp="2026-01-01T00:00:00Z",
        ),
    )
    with pytest.raises(ValueError, match="battery"):
        assess_thermal_scenario(complete_input(initial_temperature=other))


def test_synthetic_inputs_are_unavailable_outside_explicit_sensitivity_mode():
    synthetic = ev(298.15, "K", "temp", source="synthetic_demo", verified="not_applicable")
    result = assess_thermal_scenario(complete_input(initial_temperature=synthetic))

    assert result.eligibility_status == "unknown"
    assert result.baseline_outcome is None
    assert any("synthetic" in reason for reason in result.explanations)


def test_explicit_sensitivity_mode_labels_synthetic_assumptions():
    synthetic = ev(298.15, "K", "temp", source="synthetic_demo", verified="not_applicable")
    result = assess_thermal_scenario(complete_input(initial_temperature=synthetic), mode="sensitivity")

    assert result.eligibility_status == "unknown"
    assert result.baseline_outcome is not None
    assert "synthetic_demo" in result.data_classification
    assert result.calibration_status == "uncalibrated"

