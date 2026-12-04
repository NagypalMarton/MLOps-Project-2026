from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from pandera.errors import SchemaError, SchemaErrors

from .data import transform_features
from .schemas import PredictionInput, validate_prediction_input

SCHEMA_VERSION = "hotel-model-input/1"
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
HTTP_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}


class PredictionRequest(BaseModel):
    """The cleaned booking fields accepted by the model-input contract."""

    model_config = ConfigDict(extra="forbid")

    hotel: str
    lead_time: int
    arrival_date_year: int
    arrival_date_month: str
    arrival_date_week_number: int
    arrival_date_day_of_month: int
    stays_in_weekend_nights: int
    stays_in_week_nights: int
    adults: int
    children: float | None = Field(...)
    babies: int
    meal: str
    country: str | None = Field(...)
    market_segment: str
    distribution_channel: str
    is_repeated_guest: int
    previous_cancellations: int
    previous_bookings_not_canceled: int
    reserved_room_type: str
    assigned_room_type: str
    booking_changes: int
    deposit_type: str
    agent: float | None = Field(...)
    company: float | None = Field(...)
    days_in_waiting_list: int
    customer_type: str
    adr: float
    required_car_parking_spaces: int
    total_of_special_requests: int


class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    model_version: str
    run_id: str
    gate_verdict: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    run_id: str
    gate_verdict: str
    store_version: str | None = None


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _prepare_request(payload: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame([payload])
    frame["children"] = frame["children"].fillna(0.0)
    frame["country"] = frame["country"].fillna("NULL")
    frame["agent"] = frame["agent"].fillna(0.0)
    frame["company"] = frame["company"].fillna(0.0)
    frame["total_guests"] = frame["adults"] + frame["children"] + frame["babies"]
    return frame


def _contract_failure(error: SchemaError | SchemaErrors) -> dict[str, Any]:
    failure_cases = getattr(error, "failure_cases", None)
    failures: list[dict[str, Any]] = []
    if failure_cases is not None:
        for row in failure_cases.to_dict(orient="records"):
            failures.append(
                {
                    key: None if pd.isna(value) else str(value)
                    for key, value in row.items()
                }
            )
    return {"message": str(error), "failures": failures}


def create_app(
    model_path: Path | None = None,
    *,
    registry: CollectorRegistry | None = None,
) -> FastAPI:
    path = Path(model_path or os.getenv("MODEL_PATH", "model/model.pkl"))
    encoding_path = path.parent / "feature_encoding.json"
    provenance_path = path.parent / "provenance.json"
    model = joblib.load(path) if path.is_file() else None
    encoding = _read_json(encoding_path)
    provenance = _read_json(provenance_path)

    app = FastAPI(title="Hotel Booking Cancellation API", version=SCHEMA_VERSION)
    app.state.model = model
    app.state.encoding = encoding
    app.state.provenance = provenance

    metrics_registry = registry or CollectorRegistry()
    request_counter = Counter(
        "http_requests_total",
        "HTTP requests served by this process.",
        ("method", "route", "status_code"),
        registry=metrics_registry,
    )
    request_latency = Histogram(
        "http_request_duration_seconds",
        "HTTP request latency in seconds.",
        ("method", "route"),
        buckets=LATENCY_BUCKETS,
        registry=metrics_registry,
    )

    @app.middleware("http")
    async def record_request(request: Request, call_next):
        started = time.perf_counter()
        status_code = 500
        method = request.method if request.method in HTTP_METHODS else "OTHER"
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            route_object = request.scope.get("route")
            route = getattr(route_object, "path", "__unmatched__")
            request_counter.labels(method, route, str(status_code)).inc()
            request_latency.labels(method, route).observe(time.perf_counter() - started)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        info = app.state.provenance
        if app.state.model is None or app.state.encoding is None or info is None:
            raise HTTPException(
                status_code=503,
                detail="model not ready: model, feature encoding, or provenance is missing",
            )
        return HealthResponse(
            status="ok",
            model_version=str(info["model_version"]),
            run_id=str(info["run_id"]),
            gate_verdict=str(info["gate_verdict"]),
            store_version=info.get("store_version"),
        )

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        if app.state.model is None or app.state.encoding is None or app.state.provenance is None:
            raise HTTPException(status_code=503, detail="model not ready")
        payload = request.model_dump()
        frame = _prepare_request(payload)
        try:
            validated = validate_prediction_input(frame)
        except (SchemaError, SchemaErrors) as error:
            raise HTTPException(status_code=422, detail=_contract_failure(error)) from error

        matrix = transform_features(
            validated.drop(columns=["is_canceled"], errors="ignore"),
            app.state.encoding,
        )
        probability = float(app.state.model.predict_proba(matrix)[0, 1])
        info = app.state.provenance
        return PredictionResponse(
            prediction=int(probability >= 0.5),
            probability=round(probability, 4),
            model_version=str(info["model_version"]),
            run_id=str(info["run_id"]),
            gate_verdict=str(info["gate_verdict"]),
        )

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(
            content=generate_latest(metrics_registry),
            media_type=CONTENT_TYPE_LATEST,
        )

    return app


app = create_app()
