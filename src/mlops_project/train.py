from __future__ import annotations

import json
import os
import joblib
import pandas as pd
import yaml
from dataclasses import replace
from pathlib import Path

from sklearn.pipeline import Pipeline

from .config import Settings, load_settings
from .model import build_model, evaluate_model
from .cli import log_mlflow_run
from .provenance import read_training_record


def train_model(
    X_train,
    y_train,
    settings: Settings | None = None,
    model_output_path: str = "model/model.pkl",
) -> Pipeline:
    if settings is None:
        settings = load_settings()
    if os.path.exists("params.yaml"):
        with open("params.yaml", encoding="utf-8") as file:
            params = yaml.safe_load(file) or {}
        max_iter = params.get("model", {}).get("max_iter")
        if max_iter is not None:
            settings = replace(settings, max_iter=int(max_iter))
    
    model = build_model(settings)
    model.fit(X_train, y_train)
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    joblib.dump(model, model_output_path)
    
    return model


def _load_prepared_data(filepath: str = "data/prepared.csv"):
    prepared = pd.read_csv(filepath)
    train = prepared[prepared["split"] == "train"]
    feature_columns = [column for column in prepared.columns if column.startswith("feature_")]
    test = prepared[prepared["split"] == "test"]
    return (
        train[feature_columns].to_numpy(),
        train["target"].to_numpy(),
        test[feature_columns].to_numpy(),
        test["target"].to_numpy(),
    )


def train_pipeline(
    config_record: dict | None = None,
    flow_run_id: str | None = None,
) -> dict:
    settings = load_settings()
    if config_record is None:
        config_record = read_training_record(scheduled=False)
    if flow_run_id is not None:
        config_record = {**config_record, "flow_run_id": flow_run_id}

    max_iter = config_record["model_params"].get("max_iter")
    if max_iter is not None:
        settings = replace(settings, max_iter=int(max_iter))

    X_train, y_train, X_test, y_test = _load_prepared_data()
    model = train_model(X_train, y_train, settings)
    metrics = evaluate_model(model, X_test, y_test, settings)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    run_id = log_mlflow_run(
        settings,
        model,
        metrics,
        y_test,
        predictions,
        probabilities,
        run_metadata=config_record,
    )
    record = {
        **config_record,
        "mlflow_run_id": run_id,
        "metrics": metrics,
    }
    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/training_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    Path("model/feature_encoding.json").write_text(
        Path("data/feature_encoding.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return record


if __name__ == "__main__":
    train_pipeline()