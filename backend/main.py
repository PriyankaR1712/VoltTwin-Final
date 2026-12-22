
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator
import torch
from models.soh_predictor import SOHPredictor
from digital_twin.historical_degradation import analyze_xjtu_workbook
from digital_twin.degradation_estimator import DegradationEstimator
from pathlib import Path
from digital_twin.sequential_replay import replay_battery
from backend.twin_registry import twin_registry
from backend.features_api import router as features_router
from digital_twin.counterfactual_service import (
    CounterfactualStateUnavailable,
)
from digital_twin.interventions.evidence_parser import parse_intervention_evidence
from digital_twin.interventions.intervention_service import assess_registered_interventions
from backend.streaming.stream_routes import router as streaming_router
from backend import agent_api
from backend.agent_api import router as agent_router


@asynccontextmanager
async def app_lifespan(_app):
    agent_api.initialize_adaptive_service_if_configured()
    yield


app = FastAPI(
    title="VoltTwin API",
    description="API for EV battery SOH simulation and maintenance scenarios.",
    version="0.1.0",
    lifespan=app_lifespan,
)
app.include_router(features_router)
app.include_router(streaming_router)
app.include_router(agent_router)

class SOHFeatureInput(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=67,
        max_length=67,
        description="Exactly 67 handcrafted battery features",
    )
class TwinInitializeInput(BaseModel):
    initial_soh: float = Field(default=1.0, ge=0.0, le=1.0)


class TwinObservationInput(SOHFeatureInput):
    observation_index: int = Field(ge=0)


class CounterfactualInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    additional_cycles: int = Field(
        default=100,
        ge=0,
        le=100000,
        strict=True,
    )


class InterventionAssessmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    battery_id: str = Field(min_length=1, max_length=100, strict=True)
    additional_cycles: int = Field(default=100, ge=0, le=100000, strict=True)
    intervention_evidence: dict | None = None


class BatteryFeatureSimulationInput(SOHFeatureInput):
    battery_id: str = Field(min_length=1, max_length=100)
    cycle_count: int = Field(ge=0)
    additional_cycles: int = Field(default=100, ge=0, le=100000)


class SOHHistoryInput(BaseModel):
    observed_soh: list[float] = Field(
        ...,
        min_length=3,
        max_length=10000,
        description="Historical SOH observations as fractions between 0 and 1",
    )
    future_samples: int = Field(
        default=25,
        ge=0,
        le=10000,
        description="Number of future observation samples for experimental projection",
    )
    window_size: int = Field(
        default=25,
        ge=3,
        le=1000,
        description="Number of recent observations used to estimate the trend",
    )
    @field_validator("observed_soh")
    @classmethod
    def validate_observed_soh(cls, values):
        if any(not 0.0 <= value <= 1.0 for value in values):
            raise ValueError(
                "Every SOH observation must be between 0.0 and 1.0."
            )
        return values


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "https://volttwin-zeta.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class BatteryInput(BaseModel):
    battery_id: str = Field(min_length=1, max_length=100)
    soh: float = Field(ge=0.0, le=1.0)
    cycle_count: int = Field(ge=0)
    additional_cycles: int = Field(default=100, ge=0, le=100000)


@app.get("/")
def root():
    return {
        "message": "Welcome to VoltTwin API",
        "status": "running",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/twin/{battery_id}/initialize")
def initialize_twin(
    battery_id: str,
    request: TwinInitializeInput,
):
    if twin_registry.exists(battery_id):
        raise HTTPException(
            status_code=409,
            detail=f"Twin already exists for battery '{battery_id}'.",
        )

    try:
        manager = twin_registry.initialize(
            battery_id=battery_id,
            initial_soh=request.initial_soh,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return {
        "message": "Digital Twin initialized successfully.",
        "battery_id": battery_id,
        "state": manager.get_state(),
    }
@app.post("/twin/{battery_id}/observation")
def process_twin_observation(
    battery_id: str,
    request: TwinObservationInput,
):
    try:
        manager = twin_registry.get(battery_id)

        result = manager.process_observation(
            feature_values=request.features,
            observation_index=request.observation_index,
        )

        return {
            "message": "Battery observation processed successfully.",
            **result,
        }

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
@app.get("/twin/{battery_id}/state")
def get_twin_state(battery_id: str):
    try:
        manager = twin_registry.get(battery_id)
        return manager.get_state()

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


@app.get("/twin/{battery_id}/snapshot")
def get_twin_snapshot_metadata(battery_id: str):
    """Expose an evidence-binding watermark without returning internal history."""
    try:
        snapshot = twin_registry.get(battery_id).get_snapshot()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "battery_id": snapshot["battery_id"],
        "version": snapshot["version"],
        "state_source": snapshot["state"]["state_source"],
        "prediction_count": snapshot["state"]["prediction_count"],
        "last_observation_index": snapshot["state"]["last_observation_index"],
    }


@app.post("/api/interventions/assess")
def assess_interventions(request: InterventionAssessmentInput):
    """Assess intervention models against one atomic registered Twin snapshot."""
    try:
        manager = twin_registry.get(request.battery_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    snapshot = manager.get_snapshot()
    try:
        evidence = parse_intervention_evidence(
            request.intervention_evidence,
            battery_id=request.battery_id,
            snapshot_version=snapshot["version"],
        )
        result = assess_registered_interventions(
            twin_registry=twin_registry,
            battery_id=request.battery_id,
            additional_cycles=request.additional_cycles,
            state_snapshot=snapshot,
            **evidence,
        )
    except CounterfactualStateUnavailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result


@app.post("/twin/{battery_id}/counterfactual")
def run_twin_counterfactual(
    battery_id: str,
    request: CounterfactualInput,
):
    try:
        manager = twin_registry.get(battery_id)
        snapshot = manager.get_snapshot()
        assessment = assess_registered_interventions(
            twin_registry=twin_registry,
            battery_id=battery_id,
            additional_cycles=request.additional_cycles,
            state_snapshot=snapshot,
        )
        baseline = assessment["baseline"]
        return {
            "battery_id": assessment["battery_id"],
            "snapshot_soh": assessment["snapshot_soh"],
            "snapshot_soh_percent": round(assessment["snapshot_soh"] * 100, 2),
            "state_source": assessment["state_source"],
            "latest_observation_index": assessment["latest_observation_index"],
            "prediction_count": assessment["prediction_count"],
            "is_simulation": True,
            "is_physically_validated": False,
            "deprecated": True,
            "baseline": baseline,
            "scenarios": [
                {"scenario": "No maintenance", **baseline},
                {"scenario": "Maintenance A", "initial_soh": baseline["initial_soh"], "projected_soh": None, "recovery_assumption": None, "comparison_status": "unavailable_model_outcome_has_no_soh_delta"},
                {"scenario": "Maintenance B", "initial_soh": baseline["initial_soh"], "projected_soh": None, "recovery_assumption": None, "comparison_status": "unavailable_model_outcome_has_no_soh_delta"},
            ],
            "interventions": assessment["interventions"],
            "degradation_impact_available": False,
            "notice": "Deprecated compatibility envelope. The illustrative baseline is experimental; A/B are model assessments with no SOH delta or maintenance-effect claim.",
        }
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc
    except CounterfactualStateUnavailable as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/twin/{battery_id}/history")
def get_twin_history(battery_id: str):
    try:
        manager = twin_registry.get(battery_id)
        return manager.get_history()

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

@app.post("/predict-soh")
def predict_soh(request: SOHFeatureInput):
    predictor = SOHPredictor()

    features = torch.tensor(
        [request.features],
        dtype=torch.float32,
    )

    prediction = predictor.predict(features)
    soh = float(prediction.item())

    return {
        "predicted_soh": soh,
        "predicted_soh_percent": round(soh * 100, 2),
        "model": "Clean CNN trained on XJTU batch-1",
        "input_feature_count": len(request.features),
        "is_prediction": True,
    }

@app.post("/simulate")
def simulate_battery(data: BatteryInput):
    from digital_twin.battery_twin import (
        BatteryState,
        BatteryTwin,
        SimulationAssumptions,
    )

    twin = BatteryTwin(
        state=BatteryState(
            battery_id=data.battery_id,
            soh=data.soh,
            cycle_count=data.cycle_count,
        ),
        assumptions=SimulationAssumptions(
            degradation_per_cycle=0.0001
        ),
    )

    baseline = twin.simulate(data.additional_cycles)
    results = [
        {"scenario": "No maintenance", **baseline, "comparison_status": "experimental_baseline"},
        {"scenario": "Maintenance A", "projected_soh": None, "recovery_assumption": None, "comparison_status": "unavailable_missing_thermal_evidence"},
        {"scenario": "Maintenance B", "projected_soh": None, "recovery_assumption": None, "comparison_status": "unavailable_missing_charging_session_evidence"},
    ]

    return {
        "battery": twin.get_state(),
        "scenarios": results,
        "recommendation": None,
        "selected_scenario": None,
        "selected_action": None,
        "deprecated": True,
        "notice": (
            "This legacy endpoint is deprecated for intervention comparisons. "
            "Only the experimental no-maintenance baseline is projected; "
            "intervention outcomes and recommendations are unavailable without evidence."
        ),
    }

@app.post("/simulate-from-features")
def simulate_from_features(data: BatteryFeatureSimulationInput):
    from digital_twin.battery_twin import (
        BatteryState,
        BatteryTwin,
        SimulationAssumptions,
    )

    # Step 1: Predict SOH from the 67 input features.
    predictor = SOHPredictor()
    features = torch.tensor(
        [data.features],
        dtype=torch.float32,
    )
    predicted_soh = float(predictor.predict(features).item())

    # Step 2: Initialize the Digital Twin with predicted SOH.
    twin = BatteryTwin(
        state=BatteryState(
            battery_id=data.battery_id,
            soh=predicted_soh,
            cycle_count=data.cycle_count,
        ),
        assumptions=SimulationAssumptions(
            degradation_per_cycle=0.0001,
        ),
    )

    baseline = twin.simulate(data.additional_cycles)
    results = [
        {"scenario": "No maintenance", **baseline, "comparison_status": "experimental_baseline"},
        {"scenario": "Maintenance A", "projected_soh": None, "recovery_assumption": None, "comparison_status": "unavailable_missing_thermal_evidence"},
        {"scenario": "Maintenance B", "projected_soh": None, "recovery_assumption": None, "comparison_status": "unavailable_missing_charging_session_evidence"},
    ]

    return {
        "battery": twin.get_state(),
        "predicted_soh": predicted_soh,
        "predicted_soh_percent": round(predicted_soh * 100, 2),
        "scenarios": results,
        "recommendation": None,
        "selected_scenario": None,
        "selected_action": None,
        "deprecated": True,
        "notice": (
            "SOH is predicted by the trained CNN. This legacy endpoint is deprecated "
            "for intervention comparisons. Only an experimental no-maintenance "
            "baseline is projected; intervention outcomes are unavailable without evidence."
        ),
    }

@app.get("/historical-analysis")
def historical_analysis():
    project_root = Path(__file__).resolve().parent.parent

    workbook_path = (
        project_root
        / "reference"
        / "SOHbenchmark"
        / "data"
        / "XJTU"
        / "handcraft_features"
        / "batch-1_features.xlsx"
    )

    result = analyze_xjtu_workbook(workbook_path)

    return result

@app.post("/estimate-degradation")
def estimate_degradation(request: SOHHistoryInput):
    estimator = DegradationEstimator(window_size=request.window_size)

    result = estimator.project(
        observed_soh=request.observed_soh,
        future_samples=request.future_samples,
    )

    return {
        "battery_id": None,
        "analysis_type": "historical_trend_and_experimental_projection",
        **result,
        "notice": (
            "The trend is estimated from observed SOH samples. "
            "Future SOH is an experimental linear extrapolation, "
            "not a physically validated battery forecast. "
            "Sample indices are not verified physical cycle counts."
        ),
    }

class SequentialReplayInput(BaseModel):
    sheet_name: str = Field(min_length=1, max_length=100)
    battery_id: str = Field(min_length=1, max_length=100)

class AdaptiveMaintenanceInput(SequentialReplayInput):
    diagnostic_evidence: dict = Field(default_factory=dict)


@app.post("/replay-battery")
def replay_battery_endpoint(request: SequentialReplayInput):
    project_root = Path(__file__).resolve().parent.parent

    workbook_path = (
        project_root
        / "reference"
        / "SOHbenchmark"
        / "data"
        / "XJTU"
        / "handcraft_features"
        / "batch-1_features.xlsx"
    )

    return replay_battery(
        workbook_path=workbook_path,
        sheet_name=request.sheet_name,
        battery_id=request.battery_id,
    )



@app.post("/adaptive-maintenance")
def adaptive_maintenance(request: AdaptiveMaintenanceInput):
    project_root = Path(__file__).resolve().parent.parent
    workbook_path = (
        project_root
        / "reference"
        / "SOHbenchmark"
        / "data"
        / "XJTU"
        / "handcraft_features"
        / "batch-1_features.xlsx"
    )

    # 1. Replay historical battery observations.
    replay = replay_battery(
        workbook_path=workbook_path,
        sheet_name=request.sheet_name,
        battery_id=request.battery_id,
    )

    observed_soh = [
        observation["actual_soh"]
        for observation in replay["observations"]
    ]

    # 2. Estimate the recent degradation trend.
    estimator = DegradationEstimator(window_size=25)
    trend = estimator.estimate(observed_soh)

    current_soh = replay["final_twin_state"]["soh"]

    # Keep replay and trend fields for legacy readers. Replay evidence is not
    # translated into physical-cycle or intervention-effect evidence.
    scenarios = [
        {"scenario": "No maintenance", "projected_soh": current_soh, "comparison_status": "observed_replay_state_no_future_projection"},
        {"scenario": "Maintenance A", "projected_soh": None, "comparison_status": "unavailable_registered_snapshot_and_thermal_evidence_required"},
        {"scenario": "Maintenance B", "projected_soh": None, "comparison_status": "unavailable_registered_snapshot_and_charging_session_evidence_required"},
    ]
    return {
        "battery": replay["final_twin_state"],
        "replay": replay,
        "degradation_trend": trend,
        "interventions": [{"name": "Maintenance A"}, {"name": "Maintenance B"}],
        "scenarios": scenarios,
        "selected_scenario": None,
        "selected_action": None,
        "recommendation": None,
        "controller_type": "deprecated_replay_only",
        "hybrid_projection": None,
        "maintenance_effects_validated": False,
        "deprecated": True,
        "notice": (
            "The CNN predictions are evaluated against recorded labels. "
            "The degradation trend uses observation indices, not verified "
            "physical cycles. No intervention effect or future-cycle "
            "counterfactual is estimated from replay aggregates. Use the "
            "registered Twin intervention assessment endpoint with matching "
            "physical evidence for model outputs."
        ),
    }
@app.get("/sample-battery/{battery_number}")
def get_sample_battery(battery_number: int):
    import pandas as pd

    if battery_number < 1 or battery_number > 8:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=400,
            detail="Battery number must be between 1 and 8."
        )

    project_root = Path(__file__).resolve().parent.parent

    workbook_path = (
        project_root
        / "reference"
        / "SOHbenchmark"
        / "data"
        / "XJTU"
        / "handcraft_features"
        / "batch-1_features.xlsx"
    )

    sheet_name = f"Sheet{battery_number}"
    df = pd.read_excel(workbook_path, sheet_name=sheet_name)

    if df.empty:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=400,
            detail="Selected battery sheet is empty."
        )

    # The workbook should contain 67 feature columns and one label column.
    if len(df.columns) != 68:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=500,
            detail=f"Expected 68 columns (67 features + label), found {len(df.columns)}."
        )

    row = df.iloc[-1]
    features = row.iloc[:67].tolist()

    if not all(pd.notna(value) for value in features):
        from fastapi import HTTPException
        raise HTTPException(
            status_code=500,
            detail="The selected row contains missing feature values."
        )

    return {
        "battery_id": f"XJTU-Battery-{battery_number}",
        "features": [float(value) for value in features],
        "row_number": len(df),
    }
