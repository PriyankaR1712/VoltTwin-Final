"""Deterministic experimental goal-directed assessment orchestration."""

import math
import uuid
from typing import Any, Callable, Optional

from backend.twin_registry import twin_registry as shared_twin_registry
from digital_twin.baseline_relative_utility import calculate_baseline_relative_utility
from digital_twin.decision_models import ExperimentalDecisionResult
from digital_twin.goal_spec import GoalSpec
from digital_twin.intervention_feasibility import (
    DOCUMENTED_INTERVENTION_RULES,
    assess_intervention_feasibility,
    recommend_highest_utility_feasible,
)
from digital_twin.planner_config import DEFAULT_PLANNER_CONFIG, PlannerConfig
from digital_twin import planner_tool_registry
from digital_twin.scenario_validation import EXPECTED_SCENARIOS, validate_counterfactual_response


def _valid_fraction(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def _new_result(
    battery_id: str,
    assessment_path: str = "baseline_only",
    termination_status: str = "failed",
    **kwargs,
) -> ExperimentalDecisionResult:
    safe_battery_id = battery_id if isinstance(battery_id, str) and battery_id else "unknown"
    if assessment_path == "baseline_only":
        kwargs.setdefault(
            "policy_comparison",
            {
                "status": "not_applicable_baseline_only",
                "comparison_status": "not_applicable",
                "policy_availability": "not_invoked",
            },
        )
        kwargs.setdefault("selected_action", "no_intervention_selected")
    return ExperimentalDecisionResult(
        decision_id=str(uuid.uuid4()),
        battery_id=safe_battery_id,
        assessment_path=assessment_path,
        termination_status=termination_status,
        **kwargs,
    )


def _validate_goal(goal: object, config: PlannerConfig) -> GoalSpec:
    if not isinstance(goal, GoalSpec):
        raise ValueError("goal must be a GoalSpec.")
    # Reconstruct so mutable evidence dictionaries cannot bypass validation.
    validated = GoalSpec(
        goal_id=goal.goal_id,
        horizon_cycles=goal.horizon_cycles,
        target_soh=goal.target_soh,
        assessment_scope=goal.assessment_scope,
        diagnostic_evidence=goal.diagnostic_evidence,
        goal_version=goal.goal_version,
        config_version=goal.config_version,
    )
    if validated.config_version != config.config_version:
        raise ValueError(
            "Goal configuration version does not match the active planner config."
        )
    return validated


def _advisory_recommendation(
    model_results: dict[str, Any], baseline: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """Suggest a review direction without changing eligibility or action selection."""
    thermal = model_results.get("btms_inspection_optimization", {})
    thermal_baseline = thermal.get("baseline_outcome") if isinstance(thermal, dict) else None
    thermal_intervention = thermal.get("intervention_outcome") if isinstance(thermal, dict) else None
    thermal_supported = (
        isinstance(thermal_baseline, dict)
        and isinstance(thermal_intervention, dict)
        and isinstance(thermal_baseline.get("final_temperature_k"), (int, float))
        and isinstance(thermal_intervention.get("final_temperature_k"), (int, float))
        and thermal_intervention["final_temperature_k"] < thermal_baseline["final_temperature_k"]
    )

    charging = model_results.get("adaptive_charging_profile_optimization", {})
    charging_baseline = charging.get("baseline_outcome") if isinstance(charging, dict) else None
    charging_intervention = charging.get("intervention_outcome") if isinstance(charging, dict) else None
    charging_supported = (
        isinstance(charging_baseline, dict)
        and isinstance(charging_intervention, dict)
        and isinstance(charging_baseline.get("maximum_c_rate_per_hour"), (int, float))
        and isinstance(charging_intervention.get("maximum_c_rate_per_hour"), (int, float))
        and charging_intervention["maximum_c_rate_per_hour"] < charging_baseline["maximum_c_rate_per_hour"]
        and not charging.get("constraint_violations")
    )

    if thermal_supported and charging_supported:
        action_ids = ["btms_inspection_optimization", "adaptive_charging_profile_optimization"]
        action = (
            "Review Maintenance A — Battery Thermal Management System (BTMS) Inspection and Optimization, "
            "and Maintenance B — Battery-Aware Adaptive Charging Profile Optimization with a qualified battery professional."
        )
        reason = "Both supplied scenarios show modelled differences that may merit engineering review."
    elif thermal_supported:
        action_ids = ["btms_inspection_optimization"]
        action = "Review Maintenance A — Battery Thermal Management System (BTMS) Inspection and Optimization with a qualified battery professional."
        reason = "The supplied BTMS scenario has a lower modelled final temperature than its baseline."
    elif charging_supported:
        action_ids = ["adaptive_charging_profile_optimization"]
        action = "Review Maintenance B — Battery-Aware Adaptive Charging Profile Optimization with a qualified battery professional."
        reason = "The supplied charging profile has a lower maximum C-rate and no reported constraint violation."
    else:
        action_ids = []
        action = "Collect battery-specific thermal evidence and complete charging-session traces before choosing a maintenance action."
        reason = "The available assessments do not establish a supported direction for Maintenance A or B."

    return {
        "classification": "advisory_unverified",
        "suggested_intervention_ids": action_ids,
        "suggestion": action,
        "reason": reason,
        "baseline_context": {
            "projection_status": "experimental_baseline" if isinstance(baseline, dict) else "unavailable",
            "used_as_maintenance_benefit": False,
        },
        "practical_next_steps": [
            "For BTMS review, have a qualified technician inspect cooling components, sensors, flow, and service records.",
            "For charging review, compare complete measured traces with the exact battery manufacturer's or BMS limits.",
            "Confirm battery identity and evidence provenance; obtain calibrated analysis before making an effectiveness claim.",
        ],
        "limitations": "This is an advisory suggestion, not verified eligibility, a safety clearance, or a calibrated SOH/degradation benefit.",
    }


def _validate_snapshot(snapshot: object, battery_id: str) -> dict:
    if not isinstance(snapshot, dict):
        raise ValueError("TwinManager returned an invalid snapshot.")
    if snapshot.get("battery_id") != battery_id:
        raise ValueError("Twin snapshot belongs to another battery.")
    if type(snapshot.get("version")) is not int:
        raise ValueError("Twin snapshot version is invalid.")
    state = snapshot.get("state")
    history = snapshot.get("history")
    if not isinstance(state, dict) or not isinstance(history, dict):
        raise ValueError("Twin snapshot is missing state or history.")
    if (
        state.get("battery_id") != battery_id
        or state.get("state_source") != "cnn_prediction"
        or history.get("battery_id") != battery_id
        or history.get("state_source") != "cnn_prediction"
    ):
        raise ValueError("Twin snapshot identity or CNN provenance is invalid.")
    twin_state = state.get("twin_state")
    if not isinstance(twin_state, dict) or twin_state.get("battery_id") != battery_id:
        raise ValueError("Twin snapshot operational state is inconsistent.")
    if not _valid_fraction(twin_state.get("soh")):
        raise ValueError("Twin snapshot SOH is invalid.")
    count = state.get("prediction_count")
    predictions = history.get("prediction_history")
    if (
        type(count) is not int
        or count < 1
        or not isinstance(predictions, list)
        or len(predictions) != count
    ):
        raise ValueError("Twin snapshot prediction history is inconsistent.")
    index = state.get("last_observation_index")
    if index is not None and (type(index) is not int or index < 0):
        raise ValueError("Twin snapshot observation index is invalid.")
    return snapshot


def _trend(snapshot: dict) -> tuple[Optional[float], str]:
    """Return the existing TwinManager trend, without fitting a new estimator."""
    state = snapshot["state"]
    history = snapshot["history"]
    predictions = history["prediction_history"]
    count = state["prediction_count"]
    if count < 3 or len(predictions) < 3:
        return None, "unknown"
    prediction_soh = []
    for prediction in predictions:
        if not isinstance(prediction, dict):
            return None, "unknown"
        soh = prediction.get("predicted_soh")
        if (
            isinstance(soh, bool)
            or not isinstance(soh, (int, float))
            or not math.isfinite(soh)
            or not 0.0 <= soh <= 1.0
        ):
            return None, "unknown"
        prediction_soh.append(soh)
    degradation = state.get("degradation")
    if not isinstance(degradation, dict):
        return None, "unknown"
    value = degradation.get("trend_per_sample")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return None, "unknown"
    # DegradationEstimator.estimate() reports the full history length, the
    # fitting window, its latest (six-decimal) SOH, and historical/forecast
    # flags. Require those values to describe this same atomic snapshot.
    observation_count = degradation.get("observation_count")
    window_size_used = degradation.get("window_size_used")
    latest_soh = degradation.get("latest_observed_soh")
    if (
        type(observation_count) is not int
        or observation_count != count
        or type(window_size_used) is not int
        or not 3 <= window_size_used <= count
        or isinstance(latest_soh, bool)
        or not isinstance(latest_soh, (int, float))
        or not math.isfinite(latest_soh)
        or abs(latest_soh - round(prediction_soh[-1], 6)) > 1e-12
        or degradation.get("is_historical_estimate") is not True
        or degradation.get("is_future_forecast") is not False
    ):
        return None, "unknown"
    # DegradationEstimator fits SOH ordered oldest-to-newest; negative slope declines.
    return float(value), "declining" if value < 0 else "not_declining"


def _has_diagnostic_trigger(evidence: dict) -> bool:
    return any(
        (
            evidence.get("thermal_alert", False),
            bool(evidence.get("bms_fault_codes", [])),
            evidence.get("cell_voltage_imbalance", False),
            evidence.get("charging_anomaly", False),
            evidence.get("confirmed_fault", False),
        )
    )


def _select_path(goal: GoalSpec, snapshot: dict, trend_status: str) -> str:
    if goal.assessment_scope == "baseline_only":
        return "baseline_only"
    if goal.assessment_scope == "counterfactual_comparison":
        return "counterfactual_comparison"
    current_soh = snapshot["state"]["twin_state"]["soh"]
    if goal.target_soh is not None and current_soh < goal.target_soh:
        return "counterfactual_comparison"
    if trend_status == "declining":
        return "counterfactual_comparison"
    if _has_diagnostic_trigger(goal.diagnostic_evidence or {}):
        return "counterfactual_comparison"
    return "baseline_only"


def _snapshot_metadata(snapshot: dict, trend: Optional[float], trend_status: str) -> dict:
    state = snapshot["state"]
    return {
        "version": snapshot["version"],
        "state_source": state["state_source"],
        "history_state_source": snapshot["history"]["state_source"],
        "observation_index": state["last_observation_index"],
        "prediction_count": state["prediction_count"],
        "current_soh": state["twin_state"]["soh"],
        "trend_per_sample": trend,
        "trend_status": trend_status,
    }


def _available_evidence(goal: GoalSpec, trend: Optional[float], trend_status: str) -> list:
    evidence = [
        {
            "type": "trend",
            "status": trend_status,
            "trend_per_sample": trend,
            "unit": "SOH_fraction_per_prediction_sample",
        }
    ]
    for key, value in (goal.diagnostic_evidence or {}).items():
        if value:
            evidence.append({"type": "diagnostic", "field": key, "value": value})
    return evidence


def _validate_baseline_result(
    result: object,
    snapshot: dict,
    requested_horizon: int,
    config: PlannerConfig,
) -> dict:
    if not isinstance(result, dict):
        raise ValueError("Baseline assessment did not return a result dictionary.")
    if result.get("scenario") != "No maintenance":
        raise ValueError("Baseline assessment returned an unexpected scenario.")
    if type(result.get("snapshot_version")) is not int or result[
        "snapshot_version"
    ] != snapshot["version"]:
        raise ValueError("Baseline assessment snapshot version is inconsistent.")
    if type(result.get("additional_cycles")) is not int or result[
        "additional_cycles"
    ] != requested_horizon:
        raise ValueError("Baseline assessment horizon is inconsistent.")
    initial = result.get("initial_soh")
    projected = result.get("projected_soh")
    if not _valid_fraction(initial) or not _valid_fraction(projected):
        raise ValueError("Baseline assessment contains invalid SOH values.")
    snapshot_soh = snapshot["state"]["twin_state"]["soh"]
    if abs(initial - snapshot_soh) > config.scenario_soh_rounding_tolerance + 1e-12:
        raise ValueError("Baseline initial SOH does not match the snapshot.")
    recovery = result.get("recovery_assumption")
    if (
        isinstance(recovery, bool)
        or not isinstance(recovery, (int, float))
        or not math.isfinite(recovery)
        or abs(recovery) > config.recovery_assumption_tolerance
    ):
        raise ValueError("Baseline recovery assumption is inconsistent.")
    delta = result.get("difference_vs_baseline")
    if (
        isinstance(delta, bool)
        or not isinstance(delta, (int, float))
        or not math.isfinite(delta)
        or abs(delta) > config.baseline_delta_consistency_tolerance
    ):
        raise ValueError("Baseline delta is inconsistent.")
    return result


def _target_status(goal: GoalSpec, projected_soh: float) -> str:
    if goal.target_soh is None:
        return "target_unavailable"
    return "goal_met" if projected_soh >= goal.target_soh else "goal_unmet"


def _error_result(
    battery_id: str,
    status: str,
    code: str,
    message: str,
    *,
    assessment_path: str = "baseline_only",
    snapshot_metadata: Optional[dict] = None,
    tool_outcomes: Optional[list] = None,
) -> ExperimentalDecisionResult:
    return _new_result(
        battery_id,
        assessment_path=assessment_path,
        termination_status=status,
        snapshot_metadata=snapshot_metadata or {},
        errors=[{"code": code, "message": message}],
        explanation=[message],
        tool_outcomes=tool_outcomes or [],
    )


def _tool_plan(assessment_path: Optional[str] = None) -> tuple[str, ...]:
    """Return the ordered registry dispatch plan for a selected path."""
    snapshot_and_baseline = (
        "registered_twin_snapshot",
        "baseline_assessment",
    )
    if assessment_path == "counterfactual_comparison":
        return snapshot_and_baseline + (
            "intervention_assessment",
        )
    return snapshot_and_baseline if assessment_path == "baseline_only" else (
        "registered_twin_snapshot",
    )


def _record_plan(
    plan_recorder: Optional[Callable[[tuple[str, ...]], None]],
    plan: tuple[str, ...],
) -> None:
    """Report an immutable plan without allowing the observer to affect execution."""
    if plan_recorder is None:
        return
    try:
        plan_recorder(plan)
    except Exception:
        # Plan recording is auxiliary evidence and must never alter a decision.
        return


def run_goal_directed_orchestrator(
    battery_id: str,
    goal: GoalSpec,
    minimum_acceptable_soh: float = 0.80,
    twin_registry=None,
    config: PlannerConfig = DEFAULT_PLANNER_CONFIG,
    *,
    plan_recorder: Optional[Callable[[tuple[str, ...]], None]] = None,
    captured_snapshot: Optional[dict] = None,
    demo_feasibility_context: Optional[dict[str, Any]] = None,
    intervention_evidence: Optional[dict[str, Any]] = None,
) -> ExperimentalDecisionResult:
    """Execute a goal-directed decision through the allowlisted tool registry."""
    outcomes = []
    try:
        validated_goal = _validate_goal(goal, config)
    except (AttributeError, TypeError, ValueError) as exc:
        return _error_result(battery_id, "invalid_goal", "invalid_goal", str(exc))
    if not isinstance(battery_id, str) or not battery_id.strip():
        return _error_result(battery_id, "invalid_snapshot", "invalid_battery_id", "Battery ID cannot be empty.")
    registry = shared_twin_registry if twin_registry is None else twin_registry

    def execute(name, arguments):
        outcome = planner_tool_registry.execute_planner_tool(
            name, arguments, execution_order=len(outcomes) + 1
        )
        outcomes.append(outcome)
        return outcome

    snapshot_plan = _tool_plan()
    snapshot_arguments = {"twin_registry": registry, "battery_id": battery_id}
    if captured_snapshot is not None:
        snapshot_arguments["state_snapshot"] = captured_snapshot
    snapshot_outcome = execute(snapshot_plan[0], snapshot_arguments)
    if snapshot_outcome.status != "success":
        _record_plan(plan_recorder, snapshot_plan)
        return _error_result(
            battery_id, "invalid_snapshot", snapshot_outcome.error["code"],
            snapshot_outcome.error["message"], tool_outcomes=outcomes,
        )
    snapshot = snapshot_outcome.result
    try:
        snapshot = _validate_snapshot(snapshot, battery_id)
    except (TypeError, ValueError) as exc:
        _record_plan(plan_recorder, snapshot_plan)
        snapshot_outcome.status = "invalid_result"
        snapshot_outcome.error = {"code": "invalid_snapshot", "message": str(exc)}
        snapshot_outcome.result = None
        return _error_result(
            battery_id, "invalid_snapshot", "invalid_snapshot", str(exc),
            tool_outcomes=outcomes,
        )
    # The full snapshot stays local to this run. Never duplicate histories in the result.
    snapshot_outcome.result = {
        "battery_id": snapshot["battery_id"],
        "version": snapshot["version"],
        "state_source": snapshot["state"]["state_source"],
        "prediction_count": snapshot["state"]["prediction_count"],
    }

    trend_per_sample, trend_status = _trend(snapshot)
    path = _select_path(validated_goal, snapshot, trend_status)
    tool_plan = _tool_plan(path)
    _record_plan(plan_recorder, tool_plan)
    metadata = _snapshot_metadata(snapshot, trend_per_sample, trend_status)
    available_evidence = _available_evidence(validated_goal, trend_per_sample, trend_status)
    current_soh = snapshot["state"]["twin_state"]["soh"]
    diagnostic_evidence = validated_goal.diagnostic_evidence or {}
    if demo_feasibility_context is not None:
        if not isinstance(demo_feasibility_context, dict) or set(
            demo_feasibility_context
        ) != {"definitions", "evidence", "candidate_labels"}:
            return _error_result(
                battery_id, "invalid_goal", "invalid_demo_feasibility_context",
                "The illustrative demo feasibility context is invalid.",
                assessment_path=path, snapshot_metadata=metadata,
                tool_outcomes=outcomes,
            )
        demo_definitions = demo_feasibility_context["definitions"]
        demo_evidence = demo_feasibility_context["evidence"]
        demo_candidate_labels = demo_feasibility_context["candidate_labels"]
        if (
            not isinstance(demo_definitions, dict)
            or not isinstance(demo_evidence, dict)
            or not isinstance(demo_candidate_labels, dict)
        ):
            return _error_result(
                battery_id, "invalid_goal", "invalid_demo_feasibility_context",
                "The illustrative demo feasibility context is invalid.",
                assessment_path=path, snapshot_metadata=metadata,
                tool_outcomes=outcomes,
            )
    else:
        demo_definitions = DOCUMENTED_INTERVENTION_RULES
        demo_evidence = {
            key: {
                "value": value,
                "provenance": {"source": "user_provided", "verification": "unverified"},
            }
            for key, value in diagnostic_evidence.items()
        }
        demo_candidate_labels = {}

    baseline_outcome = execute(
        tool_plan[1],
        {
            "twin_registry": registry,
            "battery_id": battery_id,
            "additional_cycles": validated_goal.horizon_cycles,
            "state_snapshot": snapshot,
        },
    )
    if baseline_outcome.status != "success":
        return _error_result(
            battery_id, "service_failure", "baseline_assessment_failed",
            baseline_outcome.error["message"], assessment_path=path,
            snapshot_metadata=metadata, tool_outcomes=outcomes,
        )
    try:
        baseline = _validate_baseline_result(
            baseline_outcome.result, snapshot, validated_goal.horizon_cycles, config
        )
    except (TypeError, ValueError) as exc:
        baseline_outcome.status = "invalid_result"
        baseline_outcome.error = {"code": "invalid_baseline_result", "message": str(exc)}
        baseline_outcome.result = None
        return _error_result(
            battery_id, "invalid_service_result", "invalid_baseline_result", str(exc),
            assessment_path=path, snapshot_metadata=metadata, tool_outcomes=outcomes,
        )

    if path == "baseline_only":
        projected = float(baseline["projected_soh"])
        target_status = _target_status(validated_goal, projected)
        candidate = {
            "scenario": "No maintenance", "initial_soh": baseline["initial_soh"],
            "projected_soh": projected, "additional_cycles": baseline["additional_cycles"],
            "target_attainment": validated_goal.target_attainment(projected),
            "eligibility": "baseline_comparator",
        }
        return _new_result(
            battery_id, assessment_path=path,
            termination_status="goal_unmet" if target_status == "goal_unmet" else "completed",
            goal_status=target_status, selected_action="no_intervention_selected",
            available_evidence=available_evidence, candidate_evaluations=[candidate],
            policy_comparison={"status": "not_applicable_baseline_only", "comparison_status": "not_applicable", "policy_availability": "not_invoked"},
            explanation=["Baseline projection was assessed from one captured snapshot.", "No intervention utility was calculated or intervention selected."],
            snapshot_metadata={**metadata, "snapshot_version": baseline["snapshot_version"]},
            tool_outcomes=outcomes,
        )

    intervention_outcome = execute(
        tool_plan[2],
        {
            "twin_registry": registry,
            "battery_id": battery_id,
            "additional_cycles": validated_goal.horizon_cycles,
            "state_snapshot": snapshot,
            "intervention_evidence": intervention_evidence,
        },
    )
    if intervention_outcome.status != "success":
        status = (
            "invalid_scenario_evidence"
            if intervention_outcome.status == "invalid_arguments"
            else "service_failure"
        )
        return _error_result(
            battery_id, status,
            "invalid_intervention_evidence" if status == "invalid_scenario_evidence" else "intervention_assessment_failed",
            intervention_outcome.error["message"],
            assessment_path=path,
            snapshot_metadata=metadata,
            tool_outcomes=outcomes,
        )

    assessment = intervention_outcome.result
    try:
        if not isinstance(assessment, dict):
            raise ValueError("Intervention assessment must be an object.")
        if assessment.get("battery_id") != battery_id or assessment.get("snapshot_version") != snapshot["version"]:
            raise ValueError("Intervention assessment snapshot identity is inconsistent.")
        if assessment.get("state_source") != "cnn_prediction":
            raise ValueError("Intervention assessment lacks CNN snapshot provenance.")
        assessment_baseline = assessment.get("baseline")
        if not isinstance(assessment_baseline, dict):
            raise ValueError("Intervention assessment is missing the baseline.")
        if (
            assessment_baseline.get("snapshot_version") != snapshot["version"]
            or assessment_baseline.get("scenario") != "No maintenance"
            or type(assessment_baseline.get("additional_cycles")) is not int
            or assessment_baseline["additional_cycles"] != validated_goal.horizon_cycles
            or abs(float(assessment_baseline.get("initial_soh")) - float(baseline["initial_soh"])) > config.scenario_soh_rounding_tolerance + 1e-12
            or abs(float(assessment_baseline.get("projected_soh")) - float(baseline["projected_soh"])) > config.baseline_delta_consistency_tolerance + 1e-12
        ):
            raise ValueError("Intervention assessment baseline differs from the mandatory baseline result.")
        model_results = assessment.get("interventions")
        expected_model_ids = {
            "btms_inspection_optimization",
            "adaptive_charging_profile_optimization",
        }
        if not isinstance(model_results, dict) or set(model_results) != expected_model_ids:
            raise ValueError("Intervention assessment is missing a required model result.")
        for model_id, model_result in model_results.items():
            if (
                not isinstance(model_result, dict)
                or model_result.get("intervention_id") != model_id
                or model_result.get("battery_id") != battery_id
                or model_result.get("snapshot_version") != snapshot["version"]
                or model_result.get("eligibility_status") not in {"feasible", "infeasible", "unknown"}
                or model_result.get("degradation_impact") is not None
            ):
                raise ValueError("Intervention model result identity or degradation claim is invalid.")
    except (TypeError, ValueError, KeyError) as exc:
        intervention_outcome.status = "invalid_result"
        intervention_outcome.error = {"code": "invalid_intervention_assessment", "message": str(exc)}
        intervention_outcome.result = None
        return _error_result(
            battery_id, "invalid_scenario_evidence", "invalid_intervention_assessment", str(exc),
            assessment_path=path, snapshot_metadata=metadata, tool_outcomes=outcomes,
        )

    candidate_names = {
        "btms_inspection_optimization": "Maintenance A: BTMS thermal-management optimization",
        "adaptive_charging_profile_optimization": "Maintenance B: battery-aware charging optimization",
    }
    intervention_feasibility = {}
    candidate_evaluations = [{
        "scenario": "No maintenance",
        "initial_soh": baseline["initial_soh"],
        "projected_soh": baseline["projected_soh"],
        "additional_cycles": validated_goal.horizon_cycles,
        "eligibility": "baseline_comparator",
        "feasibility_status": "not_applicable_baseline_comparator",
    }]
    for model_id, model_result in model_results.items():
        candidate_name = candidate_names[model_id]
        evidence_for_model = {
            key: value for key, value in model_result.get("inputs", {}).items()
            if isinstance(value, dict) and "value" in value
        }
        definition_name = "Maintenance A" if model_id == "btms_inspection_optimization" else "Maintenance B"
        if demo_feasibility_context is not None:
            definition = demo_definitions.get(definition_name)
            evidence = demo_evidence
        else:
            definition = DOCUMENTED_INTERVENTION_RULES.get(model_id)
            evidence = evidence_for_model
        feasibility = assess_intervention_feasibility(candidate_name, definition, evidence)
        if demo_feasibility_context is not None:
            feasibility["definition_classification"] = "illustrative_demo_non_production"
        intervention_feasibility[candidate_name] = feasibility
        candidate_evaluations.append({
            "scenario": candidate_name,
            "intervention_id": model_id,
            "projected_soh": None,
            "degradation_impact": None,
            "eligibility": feasibility["status"],
            "feasibility_status": feasibility["status"],
            "feasibility": feasibility,
            "model_assessment": model_result,
        })

    final_recommendation = recommend_highest_utility_feasible({}, intervention_feasibility)
    final_recommendation["advisory"] = _advisory_recommendation(model_results, baseline)
    explanation = [
        "The baseline SOH is the existing experimental Digital Twin projection.",
        "BTMS and charging outputs are separate model results and are not converted into SOH improvements.",
        "No intervention recommendation is made without a calibrated comparable degradation outcome and documented eligibility rules.",
        final_recommendation["reason"],
        "Advisory next step: " + final_recommendation["advisory"]["suggestion"],
        final_recommendation["advisory"]["limitations"],
    ]
    if demo_feasibility_context is not None:
        explanation.append("Illustrative demo evidence is synthetic software-only input and is excluded from production eligibility.")
    return _new_result(
        battery_id,
        assessment_path=path,
        termination_status="goal_unmet" if _target_status(validated_goal, float(baseline["projected_soh"])) == "goal_unmet" else "completed",
        goal_status=_target_status(validated_goal, float(baseline["projected_soh"])),
        selected_action=None,
        available_evidence=available_evidence,
        candidate_evaluations=candidate_evaluations,
        intervention_feasibility=intervention_feasibility,
        final_recommendation=final_recommendation,
        policy_comparison={"status": "not_applicable_uncalibrated_degradation", "comparison_status": "not_applicable", "policy_availability": "not_invoked"},
        explanation=explanation,
        snapshot_metadata={
            **metadata,
            "snapshot_version": snapshot["version"],
            "is_simulation": True,
            "is_physically_validated": False,
            "degradation_impact_available": False,
        },
        tool_outcomes=outcomes,
    )
