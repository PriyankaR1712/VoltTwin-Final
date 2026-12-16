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
    calls = {"baseline": [], "counterfactual": [], "policy": []}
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
        calls["counterfactual"].append(kwargs)
        return make_counterfactual_response(
            kwargs["state_snapshot"], kwargs["additional_cycles"]
        )

    def policy_service(**kwargs):
        calls["policy"].append(kwargs)
        return calls["policy_result"]

    monkeypatch.setattr(tool_registry, "assess_registered_baseline", baseline_service)
    monkeypatch.setattr(tool_registry, "simulate_registered_twin", counterfactual_service)
    monkeypatch.setattr(tool_registry, "recommend_maintenance", policy_service)
    return manager, registry, calls


def run(goal, harness, **kwargs):
    _, registry, _ = harness
    return planner.run_goal_directed_orchestrator(
        "battery-1", goal, twin_registry=registry, **kwargs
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
    assert calls["counterfactual"] == []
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


def test_comparison_plan_keeps_unreached_policy_tool(harness, monkeypatch):
    plans = []

    def fail_simulation(**kwargs):
        raise RuntimeError("simulation unavailable")

    monkeypatch.setattr(tool_registry, "simulate_registered_twin", fail_simulation)
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
        plan_recorder=plans.append,
    )

    assert plans == [
        (
            "registered_twin_snapshot",
            "baseline_assessment",
            "counterfactual_simulation",
            "maintenance_policy",
        )
    ]
    assert [outcome.tool_name for outcome in result.tool_outcomes] == list(plans[0][:3])
    assert result.termination_status == "service_failure"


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
    assert calls["counterfactual"] == []
    assert calls["policy"] == []


def test_explicit_counterfactual_calls_service_once_and_policy_once(harness):
    manager, _, calls = harness
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )

    assert manager.snapshot_calls == 1
    assert len(calls["baseline"]) == 1
    assert calls["baseline"][0]["state_snapshot"] is manager.last_returned_snapshot
    assert len(calls["counterfactual"]) == 1
    assert calls["counterfactual"][0]["state_snapshot"] is manager.last_returned_snapshot
    assert len(calls["policy"]) == 1
    assert result.assessment_path == "counterfactual_comparison"
    assert [row["scenario"] for row in result.candidate_evaluations] == list(
        EXPECTED_SCENARIOS
    )
    assert [item.tool_name for item in result.tool_outcomes] == [
        "registered_twin_snapshot", "baseline_assessment",
        "counterfactual_simulation", "maintenance_policy",
    ]
    assert all(item.status == "success" for item in result.tool_outcomes)
    assert "history" not in result.tool_outcomes[0].result


def test_counterfactual_requires_complete_valid_scenario_set(harness, monkeypatch):
    _, _, calls = harness
    original = tool_registry.simulate_registered_twin

    def partial_service(**kwargs):
        response = original(**kwargs)
        response["scenarios"].pop()
        return response

    monkeypatch.setattr(tool_registry, "simulate_registered_twin", partial_service)
    result = run(GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"), harness)

    assert result.termination_status == "invalid_scenario_evidence"
    assert result.utility_ranking is None
    assert calls["policy"] == []


def test_counterfactual_rejects_pairwise_inconsistent_initial_soh(harness, monkeypatch):
    original = tool_registry.simulate_registered_twin

    def inconsistent_service(**kwargs):
        response = original(**kwargs)
        response["scenarios"][0]["initial_soh"] += 0.00009
        response["scenarios"][1]["initial_soh"] -= 0.00009
        return response

    monkeypatch.setattr(tool_registry, "simulate_registered_twin", inconsistent_service)
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )

    assert result.termination_status == "invalid_scenario_evidence"
    assert result.errors[0]["code"] == "inconsistent_scenario_initial_soh"
    assert result.utility_ranking is None


def test_auto_selects_counterfactual_when_current_soh_is_below_target(harness):
    manager, _, calls = harness
    manager.snapshot = make_snapshot(soh=0.7)
    result = run(GoalSpec("target", 100, target_soh=0.8), harness)
    assert result.assessment_path == "counterfactual_comparison"
    assert len(calls["counterfactual"]) == 1


def test_missing_target_does_not_trigger_counterfactual(harness):
    _, _, calls = harness
    result = run(GoalSpec("no-target", 100), harness)
    assert result.assessment_path == "baseline_only"
    assert result.candidate_evaluations[0]["target_attainment"] is None
    assert calls["counterfactual"] == []


def test_valid_declining_trend_with_consistent_metadata_triggers_counterfactual(harness):
    manager, _, calls = harness
    manager.snapshot = make_snapshot(prediction_count=3, trend=-0.00000001)
    result = run(GoalSpec("trend", 100), harness)
    assert result.assessment_path == "counterfactual_comparison"
    assert result.snapshot_metadata["trend_status"] == "declining"
    assert result.snapshot_metadata["trend_per_sample"] == -0.00000001
    assert len(calls["counterfactual"]) == 1


def test_insufficient_trend_history_is_unknown_not_declining(harness):
    manager, _, calls = harness
    manager.snapshot = make_snapshot(prediction_count=2, trend=-0.1)
    result = run(GoalSpec("short-history", 100), harness)
    assert result.assessment_path == "baseline_only"
    assert result.snapshot_metadata["trend_status"] == "unknown"
    assert result.snapshot_metadata["trend_per_sample"] is None
    assert calls["counterfactual"] == []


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
    assert calls["counterfactual"] == []


@pytest.mark.parametrize("invalid_soh", [True, float("nan"), 1.1])
def test_invalid_prediction_history_makes_trend_unknown(harness, invalid_soh):
    manager, _, calls = harness
    manager.snapshot["history"]["prediction_history"][-1]["predicted_soh"] = invalid_soh
    manager.snapshot["state"]["degradation"]["trend_per_sample"] = -0.001

    result = run(GoalSpec("invalid-prediction-history", 100), harness)

    assert result.snapshot_metadata["trend_status"] == "unknown"
    assert result.snapshot_metadata["trend_per_sample"] is None
    assert result.assessment_path == "baseline_only"
    assert calls["counterfactual"] == []


def test_latest_observed_soh_mismatch_makes_trend_unknown(harness):
    manager, _, calls = harness
    manager.snapshot["state"]["degradation"]["latest_observed_soh"] += 0.001

    result = run(GoalSpec("stale-latest-soh", 100), harness)

    assert result.snapshot_metadata["trend_status"] == "unknown"
    assert result.snapshot_metadata["trend_per_sample"] is None
    assert result.assessment_path == "baseline_only"
    assert calls["counterfactual"] == []


@pytest.mark.parametrize("trend", [0.0, 0.0001])
def test_stable_or_increasing_trend_does_not_trigger_comparison(harness, trend):
    manager, _, calls = harness
    manager.snapshot = make_snapshot(trend=trend)
    result = run(GoalSpec("stable", 100), harness)
    assert result.assessment_path == "baseline_only"
    assert result.snapshot_metadata["trend_status"] == "not_declining"
    assert calls["counterfactual"] == []


def test_supported_diagnostic_evidence_triggers_counterfactual(harness):
    _, _, calls = harness
    result = run(
        GoalSpec("diagnostics", 100, diagnostic_evidence={"thermal_alert": True}),
        harness,
    )
    assert result.assessment_path == "counterfactual_comparison"
    assert len(calls["counterfactual"]) == 1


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
    assert calls["counterfactual"] == []


def test_baseline_missing_target_is_unavailable(harness):
    result = run(GoalSpec("no-target", 100, assessment_scope="baseline_only"), harness)
    assert result.goal_status == "target_unavailable"
    assert result.candidate_evaluations[0]["target_attainment"] is None


def test_equal_utility_preserves_tie_and_selects_no_unique_candidate(harness):
    _, _, _ = harness
    original_response = tool_registry.simulate_registered_twin

    def tied_service(**kwargs):
        response = original_response(**kwargs)
        response["scenarios"][2]["projected_soh"] = response["scenarios"][1][
            "projected_soh"
        ]
        response["scenarios"][2]["difference_vs_baseline"] = response[
            "scenarios"
        ][1]["difference_vs_baseline"]
        return response

    # The harness service is already a fake; the service contract/utility remain real.
    tool_registry.simulate_registered_twin = tied_service
    try:
        result = run(
            GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
            harness,
        )
    finally:
        tool_registry.simulate_registered_twin = original_response

    assert result.utility_ranking["ranked_groups"][0] == [
        "Maintenance A",
        "Maintenance B",
    ]
    assert result.utility_ranking["analytical_preferred_candidate"] is None
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.selected_action is None
    assert result.termination_status == "tie"
    assert result.policy_comparison["status"] == "tie"
    assert result.policy_comparison["comparison_status"] == "tie"
    assert result.policy_comparison["policy_availability"] == "available"
    assert result.policy_comparison["policy_matches_utility_tie"] is True


def test_counterfactual_baseline_must_match_the_single_baseline_assessment(
    harness, monkeypatch
):
    _, _, calls = harness
    original = tool_registry.simulate_registered_twin

    def mismatched_baseline(**kwargs):
        response = original(**kwargs)
        for row in response["scenarios"]:
            row["projected_soh"] += 0.01
        return response

    monkeypatch.setattr(tool_registry, "simulate_registered_twin", mismatched_baseline)
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.termination_status == "invalid_scenario_evidence"
    assert result.errors[0]["code"] == "invalid_counterfactual_result"
    assert len(calls["baseline"]) == 1
    assert len(calls["counterfactual"]) == 1
    assert result.tool_outcomes[2].status == "invalid_result"


def test_valid_scenarios_keep_utility_analysis_but_unknown_feasibility_is_not_selected(
    harness,
):
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )

    assert result.termination_status == "completed"
    assert result.selected_action is None
    assert result.utility_ranking["utilities"]
    assert result.utility_ranking["ranked_groups"] == [["Maintenance B"], ["Maintenance A"]]
    assert result.utility_ranking["analytical_preferred_candidate"] == "Maintenance B"
    assert set(result.utility_ranking) == {
        "formula_version", "formula", "utilities", "ranked_groups",
        "analytical_preferred_candidate", "target_attainment",
        "is_simulated_utility", "is_physically_validated",
    }
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.final_recommendation["candidate"] is None
    assert set(result.intervention_feasibility) == {"Maintenance A", "Maintenance B"}
    assert all(
        result.intervention_feasibility[name]["missing_evidence"] == [
            "documented_intervention_definition",
            "documented_eligibility_requirements",
        ]
        for name in ("Maintenance A", "Maintenance B")
    )
    intervention_rows = [
        row
        for row in result.candidate_evaluations
        if row["scenario"] in {"Maintenance A", "Maintenance B"}
    ]
    assert len(intervention_rows) == 2
    assert all(row["feasibility_status"] == "unknown" for row in intervention_rows)
    assert all(
        row["eligibility"] == "not_eligible_unknown_feasibility"
        for row in intervention_rows
    )
    assert any("model-based" in line and "not physical safety validation" in line
               for line in result.explanation)


def test_demo_context_reuses_pipeline_and_selects_unique_highest_utility_candidate(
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
    assert set(result.intervention_feasibility) == {
        "Illustrative demo candidate A",
        "Illustrative demo candidate B",
    }
    assert all(
        assessment["status"] == "feasible"
        for assessment in result.intervention_feasibility.values()
    )
    assert all(
        assessment["evidence_used"][0]["provenance"]["source"]
        == "synthetic_demo_configuration"
        for assessment in result.intervention_feasibility.values()
    )
    assert all(
        assessment["definition_classification"]
        == "illustrative_demo_non_production"
        for assessment in result.intervention_feasibility.values()
    )
    assert result.utility_ranking["ranked_groups"] == [
        ["Maintenance B"], ["Maintenance A"]
    ]
    assert result.final_recommendation["status"] == "recommended"
    assert result.final_recommendation["candidate"] == (
        "Illustrative demo candidate B"
    )
    assert result.selected_action == "Illustrative demo candidate B"
    assert result.final_recommendation["selection_context"] == "illustrative_demo"
    assert "synthetic software-demo conditions" in result.final_recommendation["reason"]
    assert result.candidate_evaluations[1]["candidate_label"] == (
        "Illustrative demo candidate A"
    )
    assert result.candidate_evaluations[2]["candidate_label"] == (
        "Illustrative demo candidate B"
    )
    assert calls["baseline"] and calls["counterfactual"] and calls["policy"]
    assert manager.get_snapshot() == before


def test_user_diagnostic_is_recorded_as_unverified_provenance(harness):
    result = run(
        GoalSpec(
            "diagnostic-feasibility", 100,
            assessment_scope="counterfactual_comparison",
            diagnostic_evidence={"thermal_alert": True},
        ),
        harness,
    )
    for name in ("Maintenance A", "Maintenance B"):
        assessment = result.intervention_feasibility[name]
        assert assessment["status"] == "unknown"
        assert assessment["evidence_available"] == [{
            "evidence_key": "thermal_alert",
            "value": True,
            "provenance": {"source": "user_provided", "verification": "unverified"},
        }]
        assert assessment["evidence_used"] == []


def test_policy_agreement_is_reported_without_replacing_utility_selection(harness):
    _, _, calls = harness
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.selected_action is None
    assert result.utility_ranking["analytical_preferred_candidate"] == "Maintenance B"
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.policy_comparison["status"] == "agreement"
    assert result.policy_comparison["comparison_status"] == "agreement"
    assert result.policy_comparison["policy_availability"] == "available"
    assert result.policy_comparison["utility_preferred_candidate"] == "Maintenance B"
    assert result.policy_comparison["utility_selected_candidate"] is None
    assert result.policy_comparison["policy_recommended_scenario"] == "Maintenance B"
    assert len(calls["policy"]) == 1


def test_policy_disagreement_preserves_both_recommendations(harness):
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
    assert result.utility_ranking["analytical_preferred_candidate"] == "Maintenance B"
    assert result.policy_comparison["status"] == "disagreement"
    assert result.policy_comparison["comparison_status"] == "disagreement"
    assert result.policy_comparison["policy_availability"] == "available"
    assert result.policy_comparison["utility_preferred_candidate"] == "Maintenance B"
    assert result.policy_comparison["policy_recommended_scenario"] == "Maintenance A"


def test_policy_without_recommendation_is_unavailable_not_disagreement(harness):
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
    assert result.utility_ranking["analytical_preferred_candidate"] == "Maintenance B"
    assert result.policy_comparison["status"] == "unavailable"
    assert result.policy_comparison["comparison_status"] == "unavailable"
    assert result.policy_comparison["policy_availability"] == "unavailable"
    assert result.policy_comparison["policy_recommended_scenario"] is None
    assert result.policy_comparison["policy_output"]["recommended_scenario"] is None
    assert result.tool_outcomes[-1].status == "success"
    assert result.errors == []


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
def test_malformed_policy_results_are_structured_failures(harness, policy_result):
    _, _, calls = harness
    calls["policy_result"] = policy_result
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.tool_outcomes[-1].status == "execution_failure"
    assert result.tool_outcomes[-1].error["code"] == "invalid_tool_result"
    assert result.errors[-1]["code"] == "maintenance_policy_invalid_result"
    assert result.policy_comparison["policy_availability"] == "unavailable"
    assert result.utility_ranking["utilities"]


def test_policy_exception_preserves_analytical_result_and_reports_unavailable(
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
    assert result.utility_ranking["analytical_preferred_candidate"] == "Maintenance B"
    assert result.policy_comparison["status"] == "unavailable"
    assert result.policy_comparison["comparison_status"] == "unavailable"
    assert result.policy_comparison["policy_availability"] == "unavailable"
    assert result.policy_comparison["utility_preferred_candidate"] == "Maintenance B"
    assert result.errors[0]["code"] == "maintenance_policy_failed"


def test_tied_planner_and_unavailable_policy_are_both_reported(harness, monkeypatch):
    _, _, calls = harness
    calls["policy_result"] = {
        **calls["policy_result"],
        "recommended_scenario": None,
    }
    original = tool_registry.simulate_registered_twin

    def tied_service(**kwargs):
        response = original(**kwargs)
        response["scenarios"][2]["projected_soh"] = response["scenarios"][1][
            "projected_soh"
        ]
        response["scenarios"][2]["difference_vs_baseline"] = response[
            "scenarios"
        ][1]["difference_vs_baseline"]
        return response

    monkeypatch.setattr(tool_registry, "simulate_registered_twin", tied_service)
    result = run(
        GoalSpec("tie-unavailable", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )

    assert len(result.utility_ranking["ranked_groups"][0]) == 2
    assert result.utility_ranking["ranked_groups"][0] == [
        "Maintenance A",
        "Maintenance B",
    ]
    assert result.selected_action is None
    assert result.policy_comparison["status"] == "tie"
    assert result.policy_comparison["comparison_status"] == "tie"
    assert result.policy_comparison["policy_availability"] == "unavailable"
    assert result.policy_comparison["policy_recommended_scenario"] is None
    assert result.policy_comparison["policy_matches_utility_tie"] is None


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
def test_invalid_counterfactual_result_abstains_without_policy(
    harness, monkeypatch, bad_response
):
    _, _, calls = harness
    original = tool_registry.simulate_registered_twin

    def malformed_service(**kwargs):
        response = original(**kwargs)
        if bad_response == "duplicate-name":
            response["scenarios"][2]["scenario"] = response["scenarios"][1]["scenario"]
        elif bad_response == "unexpected-name":
            response["scenarios"][2]["scenario"] = "Maintenance C"
        elif bad_response == "missing-row":
            response["scenarios"].pop()
        elif bad_response == "non-finite-soh":
            response["scenarios"][1]["projected_soh"] = float("nan")
        elif bad_response == "wrong-version":
            response["snapshot_version"] += 1
        else:
            response["scenarios"][1] = {"scenario": "Maintenance A"}
        return response

    monkeypatch.setattr(tool_registry, "simulate_registered_twin", malformed_service)
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.termination_status == "invalid_scenario_evidence"
    assert result.selected_action is None
    assert result.utility_ranking is None
    assert result.policy_comparison["status"] == "unavailable"
    assert result.candidate_evaluations == []
    assert len(calls["counterfactual"]) == 1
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
    assert result.utility_ranking["utilities"] == {}
    assert result.selected_action is None
    assert result.utility_ranking["ranked_groups"] == []
    assert all(
        assessment["status"] == "feasible"
        for assessment in result.intervention_feasibility.values()
    )
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.policy_comparison["status"] == "unavailable"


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

    assert result.utility_ranking["utilities"] == {"Maintenance A": 0.5}
    assert result.utility_ranking["ranked_groups"] == [["Maintenance A"]]
    assert all(
        assessment["status"] == "feasible"
        for assessment in result.intervention_feasibility.values()
    )
    assert result.final_recommendation["status"] == "no_recommendation"
    assert result.final_recommendation["candidate"] is None
    assert result.selected_action is None


def test_counterfactual_service_failure_is_reported_without_retry(harness, monkeypatch):
    manager, _, calls = harness

    def failing_service(**kwargs):
        calls["counterfactual"].append(kwargs)
        raise RuntimeError("simulator unavailable")

    monkeypatch.setattr(tool_registry, "simulate_registered_twin", failing_service)
    result = run(
        GoalSpec("compare", 100, assessment_scope="counterfactual_comparison"),
        harness,
    )
    assert result.termination_status == "service_failure"
    assert result.errors[0]["code"] == "counterfactual_simulation_failed"
    assert result.tool_outcomes[-1].status == "execution_failure"
    assert result.tool_outcomes[-1].error["message"] == "Tool execution failed."
    assert len(calls["counterfactual"]) == 1
    assert len(calls["baseline"]) == 1
    assert calls["policy"] == []
    assert manager.snapshot_calls == 1


class ConstantPredictor:
    def predict(self, features):
        return torch.tensor([0.92], dtype=torch.float32)


def test_real_registered_counterfactual_is_non_mutating_and_validated(monkeypatch):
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
    assert set(row["scenario"] for row in result.candidate_evaluations) == set(
        EXPECTED_SCENARIOS
    )
    assert result.snapshot_metadata["snapshot_version"] == snapshot_before["version"]
    assert result.snapshot_metadata["observation_index"] == observation_index_before
    assert all(
        abs(row["initial_soh"] - snapshot_before["state"]["twin_state"]["soh"])
        <= planner.DEFAULT_PLANNER_CONFIG.scenario_soh_rounding_tolerance
        for row in result.candidate_evaluations
    )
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
    assert calls["counterfactual"] == []


def test_utility_calculation_failure_preserves_snapshot_and_tool_outcomes(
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

    assert result.termination_status == "invalid_service_result"
    assert result.errors[0]["code"] == "utility_calculation_failed"
    assert [outcome.tool_name for outcome in result.tool_outcomes] == [
        "registered_twin_snapshot", "baseline_assessment", "counterfactual_simulation"
    ]
    assert result.snapshot_metadata["version"] == manager.last_returned_snapshot["version"]
    assert calls["policy"] == []
