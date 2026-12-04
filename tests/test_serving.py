from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mlops_project.api import PredictionRequest, create_app
from mlops_project.model_store import publish_version, require_go_version
from mlops_project.schemas import PredictionInput
from mlops_project.smoke import HIGH_RISK_BOOKING, LOW_RISK_BOOKING, run_smoke


class ConstantProbabilityModel:
    def __init__(self, probability: float):
        self.probability = probability

    def predict_proba(self, matrix):
        return np.tile(
            [1.0 - self.probability, self.probability],
            (len(matrix), 1),
        )


class LeadTimeProbabilityModel:
    def predict_proba(self, matrix):
        probability = np.where(matrix[:, 0] >= 100, 0.9, 0.1)
        return np.column_stack((1.0 - probability, probability))


def _write_release_files(
    root: Path,
    probability: float | None,
    gate_status: str = "pass",
) -> Path:
    model_dir = root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"
    model = (
        LeadTimeProbabilityModel()
        if probability is None
        else ConstantProbabilityModel(probability)
    )
    joblib.dump(model, model_path)

    numeric = [
        "lead_time", "arrival_date_year", "arrival_date_week_number",
        "arrival_date_day_of_month", "stays_in_weekend_nights",
        "stays_in_week_nights", "adults", "children", "babies",
        "is_repeated_guest", "previous_cancellations",
        "previous_bookings_not_canceled", "booking_changes", "agent",
        "company", "days_in_waiting_list", "adr",
        "required_car_parking_spaces", "total_of_special_requests",
        "total_guests",
    ]
    categorical = [
        "hotel", "arrival_date_month", "meal", "country", "market_segment",
        "distribution_channel", "reserved_room_type", "assigned_room_type",
        "deposit_type", "customer_type",
    ]
    encoding = {
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "numeric_medians": {column: 0.0 for column in numeric},
        "categories": {column: ["unknown"] for column in categorical},
    }
    (model_dir / "feature_encoding.json").write_text(
        json.dumps(encoding), encoding="utf-8"
    )
    (root / "reports").mkdir(exist_ok=True)
    (root / "reports" / "gate.json").write_text(
        json.dumps({"status": gate_status, "criteria_version": "test-v1"}),
        encoding="utf-8",
    )
    (root / "reports" / "latest_run.json").write_text(
        json.dumps({"run_id": "test-run-id"}), encoding="utf-8"
    )
    (root / "reports" / "training_record.json").write_text(
        json.dumps({"model_params": {"max_iter": 1}, "metrics": {"f1": 0.1}}),
        encoding="utf-8",
    )
    (model_dir / "provenance.json").write_text(
        json.dumps(
            {
                "model_version": "working-tree",
                "run_id": "test-run-id",
                "gate_verdict": "GO" if gate_status == "pass" else "NO-GO",
            }
        ),
        encoding="utf-8",
    )
    return model_path


def test_request_fields_match_prediction_contract():
    schema_features = set(PredictionInput.to_schema().columns) - {
        "is_canceled",
        "total_guests",
    }
    assert set(PredictionRequest.model_fields) == schema_features


def test_health_is_unavailable_until_model_artifacts_are_loaded(tmp_path):
    app = create_app(model_path=tmp_path / "missing" / "model.pkl")
    response = TestClient(app).get("/health")
    assert response.status_code == 503
    assert "not ready" in response.json()["detail"]


def test_prediction_validates_and_returns_provenance(tmp_path):
    model_path = _write_release_files(tmp_path, 0.8)
    app = create_app(model_path=model_path)
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_version"] == "working-tree"
    assert response.json()["run_id"] == "test-run-id"
    assert response.json()["gate_verdict"] == "GO"

    prediction = client.post("/predict", json=LOW_RISK_BOOKING)
    assert prediction.status_code == 200, prediction.text
    assert prediction.json()["prediction"] == 1
    assert prediction.json()["run_id"] == "test-run-id"


def test_invalid_model_input_returns_named_422(tmp_path):
    model_path = _write_release_files(tmp_path, 0.8)
    response = TestClient(create_app(model_path=model_path)).post(
        "/predict",
        json={**LOW_RISK_BOOKING, "adr": -1},
    )
    assert response.status_code == 422
    assert "greater_than_or_equal_to(0)" in str(response.json()["detail"])


def test_unknown_paths_share_one_bounded_metric_series(tmp_path):
    model_path = _write_release_files(tmp_path, 0.8)
    client = TestClient(create_app(model_path=model_path))
    client.get("/not-found/one")
    client.get("/another-missing/path")
    exposition = client.get("/metrics").text

    series = [
        line
        for line in exposition.splitlines()
        if line.startswith("http_requests_total{")
        and 'route="__unmatched__"' in line
        and 'status_code="404"' in line
    ]
    assert len(series) == 1
    assert series[0].endswith(" 2.0")
    assert "/not-found/one" not in exposition
    assert "/another-missing/path" not in exposition


def test_forced_no_go_model_fails_smoke_identity_and_behaviour(tmp_path, monkeypatch):
    model_path = _write_release_files(tmp_path, probability=0.1, gate_status="fail")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="REFUSING to publish vbad"):
        publish_version("vbad")

    publish_version("vbad", force=True)
    app = create_app(model_path=Path("model-store/vbad/model.pkl"))
    report = run_smoke(TestClient(app), expected_version="vbad")
    failed = {check["name"] for check in report["checks"] if not check["passed"]}

    assert report["verdict"] == "FAIL"
    assert "identity.gate" in failed
    assert "behaviour.high_risk_booking" in failed


def test_promotion_requires_a_go_model_store_version(tmp_path):
    _write_release_files(tmp_path, 0.1, gate_status="fail")
    publish_version("vbad", root=tmp_path, force=True)
    with pytest.raises(RuntimeError, match="REFUSING to promote vbad"):
        require_go_version("vbad", root=tmp_path)

    _write_release_files(tmp_path, 0.8)
    publish_version("vgood", root=tmp_path)
    assert require_go_version("vgood", root=tmp_path)["gate_verdict"] == "GO"


def test_good_model_passes_local_smoke(tmp_path):
    model_path = _write_release_files(tmp_path, probability=None)
    provenance = {
        "model_version": "v1",
        "store_version": "v1",
        "run_id": "test-run-id",
        "gate_verdict": "GO",
    }
    (model_path.parent / "provenance.json").write_text(
        json.dumps(provenance), encoding="utf-8"
    )
    report = run_smoke(TestClient(create_app(model_path=model_path)), "v1")
    assert report["verdict"] == "PASS"
    assert report["failed"] == 0
