from dataclasses import replace

import pytest

from digital_twin.interventions.charging_optimization import (
    BatteryChargingSpecification,
    ChargingConstraint,
    ChargingProfile,
    ChargingSample,
    compare_charging_profiles,
)
from digital_twin.interventions.intervention_evidence import Provenance


def provenance(battery="BAT-1", source="external_measured", verification="verified"):
    return Provenance(
        source_class=source,
        source_id="fixture:session-1",
        verification_status=verification,
        battery_id=battery,
        timestamp="2026-01-01T00:00:00Z",
    )


def profile(name, current=5.0, *, battery="BAT-1", source="external_measured"):
    prov = provenance(battery=battery, source=source)
    return ChargingProfile(
        profile_id=name,
        samples=(
            ChargingSample(0.0, current, 350.0, 0.20, 298.15, prov),
            ChargingSample(60.0, current, 360.0, 0.30, 299.15, prov),
            ChargingSample(120.0, 0.0, 365.0, 0.40, 299.15, prov),
        ),
    )


def specification(*, constraints=None, capacity=True, chemistry="chemistry supplied by owner"):
    return BatteryChargingSpecification(
        battery_id="BAT-1",
        snapshot_version=7,
        chemistry=chemistry,
        manufacturer="manufacturer supplied by owner",
        model="battery model supplied by owner",
        rated_capacity=(ChargingConstraint(10.0, "Ah", provenance(source="manufacturer_documentation")) if capacity else None),
        maximum_current=constraints,
    )


def test_complete_traces_return_profile_descriptors_but_no_unvalidated_degradation_delta():
    result = compare_charging_profiles(
        specification(), profile("baseline", 5.0), profile("candidate", 4.0)
    )

    assert result.model_version == "adaptive-charge-profile-v1"
    assert result.baseline_outcome["duration_s"] == pytest.approx(120.0)
    assert result.baseline_outcome["maximum_c_rate_per_hour"] == pytest.approx(0.5)
    assert result.intervention_outcome["maximum_c_rate_per_hour"] == pytest.approx(0.4)
    assert result.degradation_impact is None
    assert result.calibration_status == "uncalibrated"
    assert result.uncertainty_status == "not_quantified"
    assert result.eligibility_status == "unknown"


def test_documented_current_constraint_is_checked_without_universal_default():
    constraint = ChargingConstraint(
        4.5, "A", provenance(source="manufacturer_documentation")
    )
    result = compare_charging_profiles(
        specification(constraints=constraint), profile("baseline", 5.0), profile("candidate", 4.0)
    )

    assert result.eligibility_status == "infeasible"
    assert any("baseline" in item for item in result.constraint_violations)
    assert not any("candidate" in item for item in result.constraint_violations)
    assert result.inputs["charging_constraints"]["maximum_current"] == {
        "value": 4.5,
        "unit": "A",
        "provenance": {
            "source_class": "manufacturer_documentation",
            "source_id": "fixture:session-1",
            "verification_status": "verified",
            "battery_id": "BAT-1",
            "timestamp": "2026-01-01T00:00:00Z",
        },
    }


def test_verified_complete_battery_specific_envelope_can_pass_model_constraints():
    source = provenance(source="manufacturer_documentation")
    spec = replace(
        specification(
            constraints=ChargingConstraint(6.0, "A", source),
        ),
        constraints_complete=True,
        constraint_set_provenance=source,
        specification_provenance=source,
    )
    result = compare_charging_profiles(spec, profile("baseline", 5.0), profile("candidate", 4.0))

    assert result.eligibility_status == "feasible"
    assert result.degradation_impact is None
    assert any("not safety certification" in explanation for explanation in result.explanations)


def test_missing_or_unverified_constraints_remain_unknown():
    unverified = ChargingConstraint(
        4.5, "A", provenance(source="manufacturer_documentation", verification="unverified")
    )
    result = compare_charging_profiles(
        specification(constraints=unverified), profile("baseline"), profile("candidate")
    )

    assert result.eligibility_status == "unknown"
    assert result.baseline_outcome is not None
    assert result.missing_inputs


def test_missing_capacity_or_chemistry_keeps_descriptors_and_marks_comparison_unknown():
    result = compare_charging_profiles(
        specification(capacity=False, chemistry=None), profile("baseline"), profile("candidate")
    )

    assert result.eligibility_status == "unknown"
    assert result.baseline_outcome["maximum_c_rate_per_hour"] is None
    assert "rated_capacity_ah_for_c_rate" in result.missing_inputs
    assert "chemistry" in result.missing_inputs


def test_malformed_profile_shapes_are_rejected():
    prov = provenance()
    with pytest.raises(ValueError):
        bad = ChargingProfile("bad", (
            ChargingSample(0, 1, 3, 0.1, 298, prov),
            ChargingSample(0, 1, 3, 0.2, 298, prov),
        ))
        compare_charging_profiles(specification(), bad, profile("candidate"))


def test_unsupported_units_are_rejected():
    prov = provenance()
    with pytest.raises(ValueError, match="unit"):
        bad = ChargingProfile("bad", (
            ChargingSample(0, 1, 3, 0.1, 298, prov, current_unit="mA"),
            ChargingSample(60, 1, 3.2, 0.2, 298, prov),
        ))
        compare_charging_profiles(specification(), bad, profile("candidate"))


def test_cross_battery_profile_is_rejected():
    with pytest.raises(ValueError, match="battery"):
        compare_charging_profiles(specification(), profile("baseline", battery="OTHER"), profile("candidate"))


def test_aggregate_or_incomplete_trace_returns_unavailable_not_inferred_trace():
    incomplete = ChargingProfile("aggregate-only", ())
    result = compare_charging_profiles(specification(), incomplete, profile("candidate"))

    assert result.eligibility_status == "unknown"
    assert result.baseline_outcome is None
    assert "baseline_trace_samples" in result.missing_inputs


def test_synthetic_profile_requires_explicit_sensitivity_mode():
    result = compare_charging_profiles(
        specification(), profile("baseline", source="synthetic_demo"), profile("candidate"), mode="assessment"
    )

    assert result.eligibility_status == "unknown"
    assert result.baseline_outcome is None
    assert any("synthetic" in reason for reason in result.explanations)


def test_sensitivity_mode_labels_synthetic_profile_and_still_omits_degradation_claim():
    result = compare_charging_profiles(
        specification(), profile("baseline", source="synthetic_demo"), profile("candidate"), mode="sensitivity"
    )

    assert "synthetic_demo" in result.data_classification
    assert result.baseline_outcome is not None
    assert result.degradation_impact is None


def test_experimental_capacity_assumption_requires_sensitivity_mode():
    spec = replace(
        specification(),
        rated_capacity=ChargingConstraint(
            10.0, "Ah", provenance(source="experimental_assumption", verification="not_applicable")
        ),
    )
    result = compare_charging_profiles(spec, profile("baseline"), profile("candidate"))

    assert result.eligibility_status == "unknown"
    assert result.baseline_outcome is None
    assert "experimental_assumption" in result.explanations[0]

