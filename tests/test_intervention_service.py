import copy

import pytest
import torch
from fastapi.testclient import TestClient

from digital_twin.interventions.intervention_service import assess_registered_interventions
from digital_twin.twin_manager import TwinManager
from backend.main import app
from backend.twin_registry import twin_registry
from digital_twin import twin_manager as twin_manager_module


class Predictor:
    def predict(self, _features):
        return torch.tensor([0.91])


class Registry:
    def __init__(self, manager):
        self.manager = manager

    def get(self, battery_id):
        if battery_id != self.manager.twin.state.battery_id:
            raise KeyError(battery_id)
        return self.manager


def ready_registry():
    manager = TwinManager("service-battery", predictor=Predictor())
    manager.process_observation([0.2] * 67, observation_index=4)
    return Registry(manager), manager


def test_both_interventions_and_baseline_share_one_immutable_snapshot():
    registry, manager = ready_registry()
    before = manager.get_snapshot()

    result = assess_registered_interventions(
        registry,
        "service-battery",
        80,
        before,
    )

    assert result["battery_id"] == "service-battery"
    assert result["snapshot_version"] == before["version"]
    assert result["state_source"] == "cnn_prediction"
    assert result["baseline"]["snapshot_version"] == before["version"]
    assert set(result["interventions"]) == {
        "btms_inspection_optimization",
        "adaptive_charging_profile_optimization",
    }
    assert all(x["eligibility_status"] == "unknown" for x in result["interventions"].values())
    assert all(x["degradation_impact"] is None for x in result["interventions"].values())
    assert manager.get_snapshot() == before


@pytest.mark.parametrize("version", [0, 2])
def test_model_evidence_must_match_registered_snapshot_version(version):
    registry, manager = ready_registry()
    snapshot = manager.get_snapshot()
    from digital_twin.interventions.thermal_management import ThermalModelInput

    inputs = ThermalModelInput(
        battery_id="service-battery",
        snapshot_version=version,
        initial_temperature=None,
        thermal_capacity=None,
        heat_generation=None,
        baseline_heat_removed=None,
        intervention_heat_removed=None,
        duration=None,
    )
    with pytest.raises(ValueError, match="snapshot version"):
        assess_registered_interventions(
            registry,
            "service-battery",
            80,
            snapshot,
            thermal_input=inputs,
        )


def test_unavailable_model_inputs_do_not_synthesize_telemetry():
    registry, manager = ready_registry()
    snapshot = manager.get_snapshot()
    result = assess_registered_interventions(
        registry,
        "service-battery",
        80,
        snapshot,
    )

    thermal = result["interventions"]["btms_inspection_optimization"]
    charging = result["interventions"]["adaptive_charging_profile_optimization"]
    assert thermal["baseline_outcome"] is None
    assert "initial_temperature" in thermal["missing_inputs"]
    assert charging["baseline_outcome"] is None
    assert "baseline_trace_samples" in charging["missing_inputs"]
    assert result["degradation_impact_available"] is False


def test_intervention_api_exposes_snapshot_and_unknown_results_without_mutation(monkeypatch):
    monkeypatch.setattr(
        twin_manager_module,
        "SOHPredictor",
        lambda checkpoint_path=None: Predictor(),
    )
    twin_registry._twins.clear()
    battery_id = "intervention-api-battery"
    with TestClient(app) as client:
        assert client.post(f"/twin/{battery_id}/initialize", json={}).status_code == 200
        assert client.post(
            f"/twin/{battery_id}/observation",
            json={"features": [0.3] * 67, "observation_index": 8},
        ).status_code == 200
        manager = twin_registry.get(battery_id)
        before = manager.get_snapshot()
        snapshot_response = client.get(f"/twin/{battery_id}/snapshot")
        response = client.post(
            "/api/interventions/assess",
            json={"battery_id": battery_id, "additional_cycles": 12},
        )
        mismatch = client.post(
            "/api/interventions/assess",
            json={
                "battery_id": battery_id,
                "additional_cycles": 12,
                "intervention_evidence": {"battery_id": battery_id, "snapshot_version": before["version"] - 1},
            },
        )
        assert mismatch.status_code == 422
        assert snapshot_response.status_code == 200
        snapshot_payload = snapshot_response.json()
        assert snapshot_payload["battery_id"] == battery_id
        assert snapshot_payload["version"] == before["version"]
        assert response.status_code == 200
        payload = response.json()
        assert payload["snapshot_version"] == before["version"]
        assert payload["baseline"]["projection_status"] == "experimental_baseline"
        assert all(value["eligibility_status"] == "unknown" for value in payload["interventions"].values())
        assert all(value["degradation_impact"] is None for value in payload["interventions"].values())
        assert manager.get_snapshot() == before
    twin_registry._twins.clear()
