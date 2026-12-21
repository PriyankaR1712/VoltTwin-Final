from copy import deepcopy

import pytest
import torch

from backend.twin_registry import TwinRegistry
from digital_twin import goal_directed_orchestrator as planner
from digital_twin import planner_tool_registry as tool_registry
from digital_twin import twin_manager as twin_manager_module
from digital_twin.baseline_relative_utility import UtilityRanking
from digital_twin.counterfactual_service import simulate_registered_twin
from digital_twin.goal_spec import GoalSpec
from digital_twin.demo_intervention_config import load_demo_feasibility_context
from digital_twin.scenario_validation import EXPECTED_SCENARIOS


def make_snapshot(soh=0.9, prediction_count=4, trend=0.0):
    predictions = [
        {"observation_index": index, "predicted_soh": soh}
        for index in range(prediction_count)
    ]
    degradation = (
        {
            "observation_count": prediction_count,
            "window_size_used": min(25, prediction_count),
            "latest_observed_soh": round(soh, 6),
            "trend_per_sample": trend,
            "is_historical_estimate": True,
            "is_future_forecast": False,
        }
        if prediction_count >= 3 and trend is not None
        else None
    )
    return {
        "battery_id": "battery-1",
        "version": 12,
        "_manager_identity": 99,
        "state": {
            "battery_id": "battery-1",
            "twin_state": {
                "battery_id": "battery-1",
                "soh": soh,
                "soh_percent": soh * 100,
                "cycle_count": 0,
            },
            "last_observation_index": prediction_count + 5,
            "prediction_count": prediction_count,
            "degradation": degradation,
            "rul": None,
            "state_source": "cnn_prediction",
        },
        "history": {
            "battery_id": "battery-1",
            "prediction_history": predictions,
            "observation_history": [],
            "observation_count": prediction_count,
            "state_source": "cnn_prediction",
        },
        "simulation_assumptions": {
            "degradation_per_cycle": 0.0001,
            "maintenance_recovery": 0.0,
        },
    }


def make_counterfactual_response(snapshot, horizon):
    initial = snapshot["state"]["twin_state"]["soh"]
    baseline = max(0.0, initial - 0.01)
    rows = [
        ("No maintenance", 0.0, baseline),
        ("Maintenance A", 0.005, min(1.0, baseline + 0.005)),
        ("Maintenance B", 0.01, min(1.0, baseline + 0.01)),
    ]
    return {
        "battery_id": snapshot["battery_id"],
        "snapshot_version": snapshot["version"],
        "snapshot_soh": initial,
        "state_source": "cnn_prediction",
        "latest_observation_index": snapshot["state"]["last_observation_index"],
        "prediction_count": snapshot["state"]["prediction_count"],
        "is_simulation": True,
        "is_physically_validated": False,
        "scenarios": [
            {
                "scenario": name,
                "initial_soh": initial,
                "projected_soh": projected,
                "additional_cycles": horizon,
                "recovery_assumption": recovery,
                "difference_vs_baseline": projected - baseline,
                "is_simulation": True,
            }
            for name, recovery, projected in rows
        ],
    }


def make_baseline_response(snapshot, horizon):
    initial = snapshot["state"]["twin_state"]["soh"]
    projected = max(0.0, initial - 0.01)
    return {
        "scenario": "No maintenance",
        "initial_soh": initial,
        "projected_soh": projected,
        "projected_soh_percent": projected * 100,
        "additional_cycles": horizon,
        "recovery_assumption": 0.0,
        "difference_vs_baseline": 0.0,
        "is_simulation": True,
        "snapshot_version": snapshot["version"],
    }


class FakeManager:
    def __init__(self, snapshot=None):
        self.snapshot = snapshot or make_snapshot()
        self.snapshot["_manager_identity"] = id(self)
        self.snapshot_calls = 0
        self.last_returned_snapshot = None

    def get_snapshot(self):
        self.snapshot_calls += 1
        self.last_returned_snapshot = deepcopy(self.snapshot)
        self.last_returned_snapshot["_manager_identity"] = id(self)
        return self.last_returned_snapshot


class FakeRegistry:
    def __init__(self, manager):
        self.manager = manager
        self.get_calls = []

    def get(self, battery_id):
        self.get_calls.append(battery_id)
        if battery_id != self.manager.snapshot["battery_id"]:
            raise KeyError(battery_id)
        return self.manager


@pytest.fixture
def harness(monkeypatch):
    manager = FakeManager()
    registry = FakeRegistry(manager)
    calls = {"baseline": [], "counterfactual": [], "intervention": [], "policy": []}
    calls["policy_result"] = {
        "recommended_scenario": "Maintenance B",
        "recommended_action": "Battery Health Diagnostics",
        "status": "acceptable_under_assumptions",
        "reason": "fixture policy result",
    }

    def baseline_service(**kwargs):
        calls["baseline"].append(kwargs)
        return make_baseline_response(
            kwargs["state_snapshot"], kwargs["additional_cycles"]
        )

    def counterfactual_service(**kwargs):
        calls["intervention"].append(kwargs)
        return make_counterfactual_response(
            kwargs["state_snapshot"], kwargs["additional_cycles"]
        )

    def policy_service(**kwargs):
        calls["policy"].append(kwargs)
        return calls["policy_result"]

    def intervention_service(**kwargs):
        calls["intervention"].append(kwargs)
        snapshot = kwargs["state_snapshot"]
        baseline = make_baseline_response(snapshot, kwargs["additional_cycles"])
        baseline["snapshot_version"] = snapshot["version"]
        model_ids = (
            "btms_inspection_optimization",
            "adaptive_charging_profile_optimization",
        )
        return {
            "battery_id": kwargs["battery_id"],
            "snapshot_version": snapshot["version"],
            "state_source": "cnn_prediction",
            "baseline": baseline,
            "interventions": {
                model_id: {
                    "intervention_id": model_id,
                    "battery_id": kwargs["battery_id"],
                    "snapshot_version": snapshot["version"],
                    "eligibility_status": "unknown",
                    "degradation_impact": None,
                    "outcome_status": "unavailable_missing_inputs",
                    "inputs": {},
                    "missing_inputs": ["physical_evidence"],
                    "uncertainty": {"status": "unknown"},
                    "explanation": "Required physical evidence was not supplied.",
                }
                for model_id in model_ids
            },
            "degradation_impact_available": False,
        }

    monkeypatch.setattr(tool_registry, "assess_registered_baseline", baseline_service)
    monkeypatch.setattr(tool_registry, "simulate_registered_twin", counterfactual_service)
    monkeypatch.setattr(tool_registry, "recommend_maintenance", policy_service)
    monkeypatch.setattr(tool_registry, "assess_registered_interventions", intervention_service)
    return manager, registry, calls


def run(goal, harness, **kwargs):
    _, registry, _ = harness
    return planner.run_goal_directed_orchestrator(
        "battery-1", goal, twin_registry=registry, **kwargs
    )


def test_advisory_recommends_evidence_collection_when_model_comparisons_are_unavailable():
    advisory = planner._advisory_recommendation({
        "btms_inspection_optimization": {"baseline_outcome": None, "intervention_outcome": None},
        "adaptive_charging_profile_optimization": {"baseline_outcome": None, "intervention_outcome": None},
    })

    assert advisory["classification"] == "advisory_unverified"
    assert advisory["suggested_intervention_ids"] == []
    assert "Collect battery-specific" in advisory["suggestion"]
    assert "not verified eligibility" in advisory["limitations"]


@pytest.mark.parametrize(
    ("thermal_temp", "base_c_rate", "intervention_c_rate", "expected"),
    [
        (305.0, 2.0, 2.0, ["btms_inspection_optimization"]),
        (320.0, 2.0, 1.0, ["adaptive_charging_profile_optimization"]),
        (305.0, 2.0, 1.0, ["btms_inspection_optimization", "adaptive_charging_profile_optimization"]),
    ],
)
def test_advisory_can_suggest_either_or_both_interventions_without_claiming_verified_action(
    thermal_temp, base_c_rate, intervention_c_rate, expected
):
    advisory = planner._advisory_recommendation({
        "btms_inspection_optimization": {
            "baseline_outcome": {"final_temperature_k": 315.0},
            "intervention_outcome": {"final_temperature_k": thermal_temp},
        },
        "adaptive_charging_profile_optimization": {
            "baseline_outcome": {"maximum_c_rate_per_hour": base_c_rate},
            "intervention_outcome": {"maximum_c_rate_per_hour": intervention_c_rate},
            "constraint_violations": [],
        },
    })

    assert advisory["classification"] == "advisory_unverified"
    assert advisory["suggested_intervention_ids"] == expected
    assert "qualified battery professional" in advisory["suggestion"]
    if "btms_inspection_optimization" in expected:
        assert "Battery Thermal Management System (BTMS) Inspection and Optimization" in advisory["suggestion"]
    if "adaptive_charging_profile_optimization" in expected:
        assert "Battery-Aware Adaptive Charging Profile Optimization" in advisory["suggestion"]
    assert "not verified eligibility" in advisory["limitations"]


def assert_intervention_contract(result, manager, calls):
    assert manager.snapshot_calls == 1
    assert result.assessment_path == "counterfactual_comparison"
    assert [outcome.tool_name for outcome in result.tool_outcomes] == [
        "registered_twin_snapshot", "baseline_assessment", "intervention_assessment"
    ]
    assert len(calls["intervention"]) == 1
    assert calls["intervention"][0]["state_snapshot"] is manager.last_returned_snapshot
    assert calls["policy"] == []
    assert result.utility_ranking is None
    assert result.selected_action is None
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.final_recommendation["candidate"] is None
    assert [row["scenario"] for row in result.candidate_evaluations] == [
        "No maintenance",
        "Maintenance A: BTMS thermal-management optimization",
        "Maintenance B: battery-aware charging optimization",
    ]
    assert result.candidate_evaluations[0]["projected_soh"] is not None
    assert all(
        row["projected_soh"] is None and row["degradation_impact"] is None
        for row in result.candidate_evaluations[1:]
    )
    assert {
        row["model_assessment"]["intervention_id"]
        for row in result.candidate_evaluations[1:]
    } == {"btms_inspection_optimization", "adaptive_charging_profile_optimization"}
    assert all(row["feasibility_status"] == "unknown" for row in result.candidate_evaluations[1:])
    assert all(
        "evidence" in row["model_assessment"]["explanation"].lower()
        for row in result.candidate_evaluations[1:]
    )


def test_explicit_baseline_only_calls_baseline_once_with_captured_snapshot(harness):
    manager, _, calls = harness
    result = run(GoalSpec("baseline", 100, assessment_scope="baseline_only"), harness)

    assert manager.snapshot_calls == 1
    assert len(calls["baseline"]) == 1
    assert calls["baseline"][0]["state_snapshot"] is manager.last_returned_snapshot
    assert result.assessment_path == "baseline_only"
    assert result.candidate_evaluations[0]["scenario"] == "No maintenance"
    assert [item.tool_name for item in result.tool_outcomes] == [
        "registered_twin_snapshot", "baseline_assessment"
    ]
    assert all(item.status == "success" for item in result.tool_outcomes)


def test_baseline_only_never_calls_counterfactual_or_policy(harness):
    _, _, calls = harness
    run(GoalSpec("baseline", 100, assessment_scope="baseline_only"), harness)
    assert len(calls["baseline"]) == 1
    assert calls["intervention"] == []
    assert calls["policy"] == []


def test_plan_recorder_receives_baseline_plan_once_and_in_execution_order(harness):
    plans = []
    result = run(
        GoalSpec("baseline", 100, assessment_scope="baseline_only"),
        harness,
        plan_recorder=plans.append,
    )

    assert plans == [("registered_twin_snapshot", "baseline_assessment")]
    assert [outcome.tool_name for outcome in result.tool_outcomes] == list(plans[0])


def test_comparison_plan_invokes_intervention_assessment_without_policy(harness, monkeypatch):
    plans = []

    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
        plan_recorder=plans.append,
    )

    assert plans == [
        (
            "registered_twin_snapshot",
            "baseline_assessment",
            "intervention_assessment",
        )
    ]
    assert [outcome.tool_name for outcome in result.tool_outcomes] == list(plans[0])
    assert result.termination_status == "completed"
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.final_recommendation["candidate"] is None
    assert result.final_recommendation["advisory"]["classification"] == "advisory_unverified"
    assert result.final_recommendation["advisory"]["suggested_intervention_ids"] == []
    assert "Collect battery-specific" in result.final_recommendation["advisory"]["suggestion"]
    assert result.final_recommendation["advisory"]["baseline_context"] == {
        "projection_status": "experimental_baseline",
        "used_as_maintenance_benefit": False,
    }


def test_plan_recorder_exception_does_not_change_decision_or_execution(harness):
    _, _, calls = harness

    def fail_recording(_plan):
        raise RuntimeError("in-memory recorder failed")

    result = run(
        GoalSpec("baseline", 100, assessment_scope="baseline_only"),
        harness,
        plan_recorder=fail_recording,
    )

    assert result.termination_status == "completed"
    assert [outcome.tool_name for outcome in result.tool_outcomes] == [
        "registered_twin_snapshot",
        "baseline_assessment",
    ]
    assert len(calls["baseline"]) == 1
    assert calls["intervention"] == []
    assert calls["policy"] == []


def test_explicit_counterfactual_calls_both_models_once_without_policy(harness):
    manager, _, calls = harness
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )

    assert manager.snapshot_calls == 1
    assert len(calls["baseline"]) == 1
    assert calls["baseline"][0]["state_snapshot"] is manager.last_returned_snapshot
    assert calls["counterfactual"] == []
    assert len(calls["intervention"]) == 1
    assert calls["intervention"][0]["state_snapshot"] is manager.last_returned_snapshot
    assert result.assessment_path == "counterfactual_comparison"
    assert_intervention_contract(result, manager, calls)
    assert [item.tool_name for item in result.tool_outcomes] == [
        "registered_twin_snapshot", "baseline_assessment",
        "intervention_assessment",
    ]
    assert all(item.status == "success" for item in result.tool_outcomes)
    assert "history" not in result.tool_outcomes[0].result


def test_intervention_assessment_requires_both_model_results(harness, monkeypatch):
    _, _, calls = harness
    original = tool_registry.assess_registered_interventions

    def partial_service(**kwargs):
        response = original(**kwargs)
        response["interventions"].pop("adaptive_charging_profile_optimization")
        return response

    monkeypatch.setattr(tool_registry, "assess_registered_interventions", partial_service)
    result = run(GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"), harness)

    assert result.termination_status == "invalid_scenario_evidence"
    assert result.errors[0]["code"] == "invalid_intervention_assessment"
    assert result.utility_ranking is None
    assert calls["policy"] == []


def test_intervention_baseline_must_match_mandatory_baseline(harness, monkeypatch):
    original = tool_registry.assess_registered_interventions

    def inconsistent_service(**kwargs):
        response = original(**kwargs)
        response["baseline"]["projected_soh"] += 0.01
        return response

    monkeypatch.setattr(tool_registry, "assess_registered_interventions", inconsistent_service)
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )

    assert result.termination_status == "invalid_scenario_evidence"
    assert result.errors[0]["code"] == "invalid_intervention_assessment"
    assert result.utility_ranking is None


def test_auto_selects_counterfactual_when_current_soh_is_below_target(harness):
    manager, _, calls = harness
    manager.snapshot = make_snapshot(soh=0.7)
    result = run(GoalSpec("target", 100, target_soh=0.8), harness)
    assert result.assessment_path == "counterfactual_comparison"
    assert len(calls["intervention"]) == 1


def test_missing_target_does_not_trigger_counterfactual(harness):
    _, _, calls = harness
    result = run(GoalSpec("no-target", 100), harness)
    assert result.assessment_path == "baseline_only"
    assert result.candidate_evaluations[0]["target_attainment"] is None
    assert calls["intervention"] == []


def test_valid_declining_trend_with_consistent_metadata_triggers_counterfactual(harness):
    manager, _, calls = harness
    manager.snapshot = make_snapshot(prediction_count=3, trend=-0.00000001)
    result = run(GoalSpec("trend", 100), harness)
    assert result.assessment_path == "counterfactual_comparison"
    assert result.snapshot_metadata["trend_status"] == "declining"
    assert result.snapshot_metadata["trend_per_sample"] == -0.00000001
    assert len(calls["intervention"]) == 1


def test_insufficient_trend_history_is_unknown_not_declining(harness):
    manager, _, calls = harness
    manager.snapshot = make_snapshot(prediction_count=2, trend=-0.1)
    result = run(GoalSpec("short-history", 100), harness)
    assert result.assessment_path == "baseline_only"
    assert result.snapshot_metadata["trend_status"] == "unknown"
    assert result.snapshot_metadata["trend_per_sample"] is None
    assert calls["intervention"] == []


@pytest.mark.parametrize(
    "mutation",
    [
        lambda degradation: degradation.pop("trend_per_sample"),
        lambda degradation: degradation.update(trend_per_sample=float("nan")),
        lambda degradation: degradation.update(trend_per_sample=float("inf")),
        lambda degradation: degradation.update(trend_per_sample=float("-inf")),
        lambda degradation: degradation.update(trend_per_sample=True),
        lambda degradation: degradation.update(observation_count=3),
    ],
    ids=["missing", "nan", "positive-infinity", "negative-infinity", "boolean", "stale-count"],
)
def test_invalid_or_inconsistent_trend_is_unknown_and_does_not_trigger(
    harness, mutation
):
    manager, _, calls = harness
    manager.snapshot["state"]["degradation"] = {
        **manager.snapshot["state"]["degradation"]
    }
    mutation(manager.snapshot["state"]["degradation"])

    result = run(GoalSpec("invalid-trend", 100), harness)

    assert result.snapshot_metadata["trend_status"] == "unknown"
    assert result.snapshot_metadata["trend_per_sample"] is None
    assert result.assessment_path == "baseline_only"
    assert calls["intervention"] == []


@pytest.mark.parametrize("invalid_soh", [True, float("nan"), 1.1])
def test_invalid_prediction_history_makes_trend_unknown(harness, invalid_soh):
    manager, _, calls = harness
    manager.snapshot["history"]["prediction_history"][-1]["predicted_soh"] = invalid_soh
    manager.snapshot["state"]["degradation"]["trend_per_sample"] = -0.001

    result = run(GoalSpec("invalid-prediction-history", 100), harness)

    assert result.snapshot_metadata["trend_status"] == "unknown"
    assert result.snapshot_metadata["trend_per_sample"] is None
    assert result.assessment_path == "baseline_only"
    assert calls["intervention"] == []


def test_latest_observed_soh_mismatch_makes_trend_unknown(harness):
    manager, _, calls = harness
    manager.snapshot["state"]["degradation"]["latest_observed_soh"] += 0.001

    result = run(GoalSpec("stale-latest-soh", 100), harness)

    assert result.snapshot_metadata["trend_status"] == "unknown"
    assert result.snapshot_metadata["trend_per_sample"] is None
    assert result.assessment_path == "baseline_only"
    assert calls["intervention"] == []


@pytest.mark.parametrize("trend", [0.0, 0.0001])
def test_stable_or_increasing_trend_does_not_trigger_comparison(harness, trend):
    manager, _, calls = harness
    manager.snapshot = make_snapshot(trend=trend)
    result = run(GoalSpec("stable", 100), harness)
    assert result.assessment_path == "baseline_only"
    assert result.snapshot_metadata["trend_status"] == "not_declining"
    assert calls["intervention"] == []


def test_supported_diagnostic_evidence_triggers_counterfactual(harness):
    _, _, calls = harness
    result = run(
        GoalSpec("diagnostics", 100, diagnostic_evidence={"thermal_alert": True}),
        harness,
    )
    assert result.assessment_path == "counterfactual_comparison"
    assert len(calls["intervention"]) == 1


def test_explicit_comparison_scope_triggers_counterfactual(harness):
    result = run(
        GoalSpec("explicit", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.assessment_path == "counterfactual_comparison"


def test_auto_uses_baseline_when_no_trigger_exists(harness):
    result = run(GoalSpec("quiet", 100), harness)
    assert result.assessment_path == "baseline_only"


def test_baseline_target_miss_returns_goal_unmet_without_second_call(harness):
    manager, _, calls = harness
    manager.snapshot = make_snapshot(soh=0.82, trend=0.0)
    result = run(
        GoalSpec(
            "high-target",
            100,
            target_soh=0.9,
            assessment_scope="baseline_only",
        ),
        harness,
    )
    assert result.termination_status == "goal_unmet"
    assert result.goal_status == "goal_unmet"
    assert len(calls["baseline"]) == 1
    assert calls["intervention"] == []


def test_baseline_missing_target_is_unavailable(harness):
    result = run(GoalSpec("no-target", 100, assessment_scope="baseline_only"), harness)
    assert result.goal_status == "target_unavailable"
    assert result.candidate_evaluations[0]["target_attainment"] is None


def test_no_utility_tie_is_inferred_without_calibrated_degradation(harness):
    manager, _, calls = harness
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert_intervention_contract(result, manager, calls)
    assert result.utility_ranking is None
    assert result.policy_comparison["policy_availability"] == "not_invoked"
    assert "no intervention recommendation" in " ".join(result.explanation).lower()


def test_intervention_baseline_must_match_the_single_baseline_assessment(
    harness, monkeypatch
):
    _, _, calls = harness
    original = tool_registry.assess_registered_interventions

    def mismatched_baseline(**kwargs):
        response = original(**kwargs)
        response["baseline"]["projected_soh"] += 0.01
        return response

    monkeypatch.setattr(tool_registry, "assess_registered_interventions", mismatched_baseline)
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.termination_status == "invalid_scenario_evidence"
    assert result.errors[0]["code"] == "invalid_intervention_assessment"
    assert len(calls["baseline"]) == 1
    assert len(calls["intervention"]) == 1
    assert result.tool_outcomes[2].status == "invalid_result"


def test_independent_model_assessments_keep_unknown_feasibility_and_no_soh_delta(
    harness,
):
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )

    assert result.termination_status == "completed"
    assert result.selected_action is None
    assert result.utility_ranking is None
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.final_recommendation["candidate"] is None
    assert set(result.intervention_feasibility) == {
        "Maintenance A: BTMS thermal-management optimization",
        "Maintenance B: battery-aware charging optimization",
    }
    assert all(
        result.intervention_feasibility[name]["missing_evidence"] == [
            "documented_intervention_definition",
            "documented_eligibility_requirements",
        ]
        for name in (
            "Maintenance A: BTMS thermal-management optimization",
            "Maintenance B: battery-aware charging optimization",
        )
    )
    intervention_rows = [
        row
        for row in result.candidate_evaluations
        if row["scenario"] in {
            "Maintenance A: BTMS thermal-management optimization",
            "Maintenance B: battery-aware charging optimization",
        }
    ]
    assert len(intervention_rows) == 2
    assert all(row["feasibility_status"] == "unknown" for row in intervention_rows)
    assert all(
        row["eligibility"] == "unknown"
        for row in intervention_rows
    )
    assert any("not converted into soh improvements" in line.lower()
               for line in result.explanation)


def test_demo_context_keeps_synthetic_feasibility_separate_and_never_claims_soh_benefit(
    harness,
):
    manager, _, calls = harness
    before = manager.get_snapshot()
    result = run(
        GoalSpec("illustrative-demo", 100,
                 assessment_scope="counterfactual_comparison"),
        harness,
        demo_feasibility_context=load_demo_feasibility_context(),
    )

    assert result.termination_status == "completed"
    assert all(
        assessment["definition_classification"]
        == "illustrative_demo_non_production"
        for assessment in result.intervention_feasibility.values()
    )
    assert result.utility_ranking is None
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.final_recommendation["candidate"] is None
    assert all(row["projected_soh"] is None for row in result.candidate_evaluations[1:])
    assert calls["baseline"] and calls["intervention"] and calls["policy"] == []
    assert manager.get_snapshot() == before


def test_user_diagnostic_is_retained_as_trigger_not_physical_model_evidence(harness):
    result = run(
        GoalSpec(
            "diagnostic-feasibility", 100,
            assessment_scope="counterfactual_comparison",
            diagnostic_evidence={"thermal_alert": True},
        ),
        harness,
    )
    assert {row["type"] for row in result.available_evidence} == {"trend", "diagnostic"}
    assert any(
        row["type"] == "diagnostic" and row["field"] == "thermal_alert"
        for row in result.available_evidence
    )
    assert all(
        model["missing_inputs"] == ["physical_evidence"]
        for model in (
            result.candidate_evaluations[1]["model_assessment"],
            result.candidate_evaluations[2]["model_assessment"],
        )
    )


def test_legacy_policy_is_not_invoked_for_intervention_assessments(harness):
    _, _, calls = harness
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.selected_action is None
    assert result.utility_ranking is None
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.policy_comparison["policy_availability"] == "not_invoked"
    assert calls["policy"] == []


def test_legacy_policy_disagreement_does_not_change_model_outputs(harness):
    _, _, calls = harness
    calls["policy_result"] = {
        **calls["policy_result"],
        "recommended_scenario": "Maintenance A",
    }
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.selected_action is None
    assert result.utility_ranking is None
    assert result.policy_comparison["policy_availability"] == "not_invoked"
    assert result.final_recommendation["status"] == "no_recommendation"
    assert calls["policy"] == []


def test_missing_legacy_policy_recommendation_is_irrelevant_to_intervention_assessment(harness):
    _, _, calls = harness
    calls["policy_result"] = {
        **calls["policy_result"],
        "recommended_scenario": None,
    }

    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )

    assert result.selected_action is None
    assert result.utility_ranking is None
    assert result.policy_comparison["policy_availability"] == "not_invoked"
    assert result.tool_outcomes[-1].tool_name == "intervention_assessment"
    assert result.errors == []
    assert calls["policy"] == []


@pytest.mark.parametrize(
    "policy_result",
    [
        None,
        [],
        {},
        {"recommended_scenario": "Maintenance C", "recommended_action": "Review", "status": "ok", "reason": "test"},
        {"recommended_scenario": None, "recommended_action": "Review"},
    ],
)
def test_malformed_legacy_policy_results_are_not_consumed(harness, policy_result):
    _, _, calls = harness
    calls["policy_result"] = policy_result
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.termination_status == "completed"
    assert result.tool_outcomes[-1].tool_name == "intervention_assessment"
    assert result.tool_outcomes[-1].status == "success"
    assert result.final_recommendation["status"] == "no_recommendation"
    assert calls["policy"] == []


def test_legacy_policy_exception_cannot_fail_intervention_assessment(
    harness, monkeypatch
):
    def failing_policy(**kwargs):
        raise RuntimeError("policy unavailable")

    monkeypatch.setattr(tool_registry, "recommend_maintenance", failing_policy)
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )

    assert result.selected_action is None
    assert result.termination_status == "completed"
    assert result.utility_ranking is None
    assert result.policy_comparison["policy_availability"] == "not_invoked"
    assert result.errors == []


def test_no_tie_or_policy_comparison_is_reported_without_soh_benefit(harness, monkeypatch):
    _, _, calls = harness
    calls["policy_result"] = {
        **calls["policy_result"],
        "recommended_scenario": None,
    }
    result = run(
        GoalSpec("tie-unavailable", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )

    assert result.utility_ranking is None
    assert result.selected_action is None
    assert result.policy_comparison["policy_availability"] == "not_invoked"
    assert result.final_recommendation["status"] == "no_recommendation"
    assert calls["policy"] == []


def test_baseline_policy_status_is_not_applicable(harness):
    _, _, calls = harness
    result = run(GoalSpec("baseline", 100, assessment_scope="baseline_only"), harness)
    assert result.policy_comparison["status"] == "not_applicable_baseline_only"
    assert result.policy_comparison["comparison_status"] == "not_applicable"
    assert result.policy_comparison["policy_availability"] == "not_invoked"
    assert calls["policy"] == []


def test_both_paths_return_the_shared_result_model(harness):
    baseline = run(GoalSpec("base", 100, assessment_scope="baseline_only"), harness)
    comparison = run(
        GoalSpec("cf", 100, assessment_scope="counterfactual_comparison"), harness
    )
    assert type(baseline) is type(comparison)
    assert baseline.assessment_path == "baseline_only"
    assert comparison.assessment_path == "counterfactual_comparison"


def test_snapshot_metadata_and_provenance_are_preserved(harness):
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.snapshot_metadata["snapshot_version"] == 12
    assert result.snapshot_metadata["state_source"] == "cnn_prediction"
    assert result.snapshot_metadata["history_state_source"] == "cnn_prediction"
    assert result.snapshot_metadata["observation_index"] == 9
    assert result.snapshot_metadata["prediction_count"] == 4
    assert result.snapshot_metadata["is_physically_validated"] is False


@pytest.mark.parametrize(
    "bad_response",
    [
        "duplicate-name",
        "unexpected-name",
        "missing-row",
        "non-finite-soh",
        "wrong-version",
        "malformed-row",
    ],
)
def test_invalid_intervention_assessment_abstains_without_recommendation(
    harness, monkeypatch, bad_response
):
    _, _, calls = harness
    original = tool_registry.assess_registered_interventions

    def malformed_service(**kwargs):
        response = original(**kwargs)
        if bad_response == "duplicate-name":
            response["interventions"]["btms_inspection_optimization"]["intervention_id"] = "adaptive_charging_profile_optimization"
        elif bad_response == "unexpected-name":
            response["interventions"]["maintenance_c"] = {}
        elif bad_response == "missing-row":
            response["interventions"].pop("adaptive_charging_profile_optimization")
        elif bad_response == "non-finite-soh":
            response["interventions"]["btms_inspection_optimization"]["degradation_impact"] = float("nan")
        elif bad_response == "wrong-version":
            response["interventions"]["btms_inspection_optimization"]["snapshot_version"] += 1
        else:
            response["interventions"]["btms_inspection_optimization"] = {"intervention_id": "btms_inspection_optimization"}
        return response

    monkeypatch.setattr(tool_registry, "assess_registered_interventions", malformed_service)
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.termination_status == "invalid_scenario_evidence"
    assert result.selected_action is None
    assert result.utility_ranking is None
    assert result.policy_comparison["status"] == "unavailable"
    assert result.candidate_evaluations == []
    assert len(calls["intervention"]) == 1
    assert len(calls["baseline"]) == 1
    assert calls["policy"] == []


def test_empty_utility_ranking_does_not_select_intervention(harness, monkeypatch):
    def no_utility_candidates(scenarios, goal, config):
        return UtilityRanking(
            formula_version=config.utility_formula_version,
            utilities={},
            ranked_groups=(),
            target_attainment={name: None for name in EXPECTED_SCENARIOS},
        )

    monkeypatch.setattr(planner, "calculate_baseline_relative_utility", no_utility_candidates)
    result = run(
        GoalSpec("illustrative-demo", 100,
                 assessment_scope="counterfactual_comparison"),
        harness,
        demo_feasibility_context=load_demo_feasibility_context(),
    )
    assert result.utility_ranking is None
    assert result.selected_action is None
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.policy_comparison["policy_availability"] == "not_invoked"


def test_incomplete_utility_ranking_does_not_select_intervention(harness, monkeypatch):
    def partial_utility_candidates(scenarios, goal, config):
        return UtilityRanking(
            formula_version=config.utility_formula_version,
            utilities={"Maintenance A": 0.5},
            ranked_groups=(("Maintenance A",),),
            target_attainment={name: None for name in EXPECTED_SCENARIOS},
        )

    monkeypatch.setattr(planner, "calculate_baseline_relative_utility", partial_utility_candidates)
    result = run(
        GoalSpec("illustrative-demo", 100,
                 assessment_scope="counterfactual_comparison"),
        harness,
        demo_feasibility_context=load_demo_feasibility_context(),
    )

    assert result.utility_ranking is None
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.final_recommendation["candidate"] is None
    assert result.selected_action is None


def test_intervention_assessment_service_failure_is_reported_without_retry(harness, monkeypatch):
    manager, _, calls = harness

    def failing_service(**kwargs):
        calls["intervention"].append(kwargs)
        raise RuntimeError("intervention assessment unavailable")

    monkeypatch.setattr(tool_registry, "assess_registered_interventions", failing_service)
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.termination_status == "service_failure"
    assert result.errors[0]["code"] == "intervention_assessment_failed"
    assert result.tool_outcomes[-1].status == "execution_failure"
    assert result.tool_outcomes[-1].error["message"] == "Tool execution failed."
    assert len(calls["intervention"]) == 1
    assert len(calls["baseline"]) == 1
    assert calls["policy"] == []
    assert manager.snapshot_calls == 1


class ConstantPredictor:
    def predict(self, features):
        return torch.tensor([0.92], dtype=torch.float32)


def test_real_registered_interventions_are_non_mutating_and_validated(monkeypatch):
    monkeypatch.setattr(
        twin_manager_module,
        "SOHPredictor",
        lambda checkpoint_path=None: ConstantPredictor(),
    )
    registry = TwinRegistry()
    manager = registry.initialize("battery-1")
    for index in range(3):
        manager.process_observation([0.5] * 67, observation_index=index + 10)
    snapshot_before = manager.get_snapshot()
    state_before = deepcopy(manager.twin.get_state())
    history_before = deepcopy(manager.get_history())
    observation_index_before = manager.last_observation_index

    result = planner.run_goal_directed_orchestrator(
        "battery-1",
        GoalSpec("real-integration", 50, assessment_scope="counterfactual_comparison"),
        twin_registry=registry,
    )

    assert result.termination_status == "completed"
    assert [row["scenario"] for row in result.candidate_evaluations] == [
        "No maintenance",
        "Maintenance A: BTMS thermal-management optimization",
        "Maintenance B: battery-aware charging optimization",
    ]
    assert result.snapshot_metadata["snapshot_version"] == snapshot_before["version"]
    assert result.snapshot_metadata["observation_index"] == observation_index_before
    assert result.candidate_evaluations[0]["initial_soh"] == pytest.approx(
        snapshot_before["state"]["twin_state"]["soh"]
    )
    assert all(row["projected_soh"] is None for row in result.candidate_evaluations[1:])
    assert all(row["degradation_impact"] is None for row in result.candidate_evaluations[1:])
    assert all(row["feasibility_status"] == "unknown" for row in result.candidate_evaluations[1:])
    assert result.final_recommendation["status"] == "no_recommendation"
    assert manager.twin.get_state() == state_before
    assert manager.get_history() == history_before
    assert manager.last_observation_index == observation_index_before


def test_invalid_goal_returns_structured_error_without_snapshot(harness):
    manager, _, _ = harness
    result = run(object(), harness)
    assert result.termination_status == "invalid_goal"
    assert manager.snapshot_calls == 0


def test_invalid_snapshot_returns_structured_error_without_assessment(harness):
    manager, _, calls = harness
    manager.snapshot["history"]["state_source"] = "manual"
    result = run(GoalSpec("invalid-snapshot", 100), harness)
    assert result.termination_status == "invalid_snapshot"
    assert calls["baseline"] == []
    assert calls["intervention"] == []


def test_utility_calculation_is_not_run_without_calibrated_degradation_outcomes(
    harness, monkeypatch
):
    manager, _, calls = harness

    def fail_utility(*args, **kwargs):
        raise ValueError("utility calculation failed")

    monkeypatch.setattr(planner, "calculate_baseline_relative_utility", fail_utility)
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )

    assert result.termination_status == "completed"
    assert result.utility_ranking is None
    assert [outcome.tool_name for outcome in result.tool_outcomes] == [
        "registered_twin_snapshot", "baseline_assessment", "intervention_assessment"
    ]
    assert result.snapshot_metadata["version"] == manager.last_returned_snapshot["version"]
    assert calls["policy"] == []
