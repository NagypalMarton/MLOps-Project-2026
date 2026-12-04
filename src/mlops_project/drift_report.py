from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from .config import load_settings
from .data import _clean_for_model, load_dataframe
from .schemas import ModelInput, validate_model_input


def _dataset_md5(pointer_path: Path) -> str:
    pointer = yaml.safe_load(pointer_path.read_text(encoding="utf-8"))
    outputs = pointer.get("outs", [])
    if not outputs or not outputs[0].get("md5"):
        raise ValueError(f"No dataset md5 found in DVC pointer {pointer_path}.")
    return str(outputs[0]["md5"])


def make_windows() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    settings = load_settings()
    raw = load_dataframe(settings)
    cleaned = validate_model_input(_clean_for_model(raw))
    train, current = train_test_split(
        cleaned,
        test_size=settings.test_size,
        random_state=settings.random_seed,
        stratify=cleaned[settings.target_column],
    )
    feature_columns = [
        column
        for column in ModelInput.to_schema().columns
        if column != settings.target_column
    ]
    return (
        train[feature_columns].reset_index(drop=True),
        current[feature_columns].reset_index(drop=True),
        _dataset_md5(Path("data/hotel_bookings.csv.dvc")),
    )


def calculate_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    dataset_md5: str,
    threshold: float = 0.2,
    html_path: Path | None = None,
) -> dict[str, Any]:
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.metrics import ValueDrift
    except ImportError as error:
        raise ImportError(
            "Evidently is required for the batch drift report. Install it with "
            "`uv sync --locked --all-groups`."
        ) from error

    categorical = [
        column
        for column in reference.columns
        if pd.api.types.is_object_dtype(reference[column].dtype)
    ]
    numerical = [column for column in reference.columns if column not in categorical]
    definition = DataDefinition(
        numerical_columns=numerical,
        categorical_columns=categorical,
    )
    reference_dataset = Dataset.from_pandas(reference, data_definition=definition)
    current_dataset = Dataset.from_pandas(current, data_definition=definition)
    report = Report(
        [ValueDrift(column=column, method="psi") for column in reference.columns]
    ).run(current_dataset, reference_dataset)

    feature_values: dict[str, float] = {}
    for metric in report.dict().get("metrics", []):
        column = (metric.get("config") or {}).get("column")
        if column in reference.columns:
            value = metric.get("value")
            if isinstance(value, dict):
                value = value.get("value")
            if value is not None:
                feature_values[str(column)] = float(value)

    missing = sorted(set(reference.columns) - feature_values.keys())
    if missing:
        raise RuntimeError(f"Evidently did not return PSI values for {missing}.")

    features = [
        {
            "column": column,
            "method": "psi",
            "value": round(feature_values[column], 6),
            "threshold": threshold,
            "drifted": feature_values[column] > threshold,
        }
        for column in reference.columns
    ]
    result = {
        "method": "Evidently ValueDrift with PSI per feature",
        "threshold": threshold,
        "reference": {
            "dataset_md5": dataset_md5,
            "window": "cleaned, stratified training partition",
            "rows": len(reference),
        },
        "current": {
            "window": "cleaned, stratified held-out test partition",
            "rows": len(current),
        },
        "features": features,
        "drifted_features": [row["column"] for row in features if row["drifted"]],
        "verdict": (
            "DRIFT"
            if any(row["drifted"] for row in features)
            else "NO_DRIFT"
        ),
    }
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(html_path))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare training and held-out booking windows.")
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--json", type=Path, default=Path("reports/drift.json"))
    parser.add_argument("--html", type=Path, default=Path("reports/drift.html"))
    args = parser.parse_args()
    reference, current, dataset_md5 = make_windows()
    result = calculate_drift(
        reference,
        current,
        dataset_md5=dataset_md5,
        threshold=args.threshold,
        html_path=args.html,
    )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"{result['verdict']}: method=PSI threshold={args.threshold} "
        f"reference_n={len(reference)} current_n={len(current)} "
        f"dvc_md5={dataset_md5}"
    )
    for feature in result["features"]:
        status = "DRIFT" if feature["drifted"] else "within threshold"
        print(
            f"{feature['column']:<34} PSI={feature['value']:.6f} "
            f"threshold={args.threshold:.3f} {status}"
        )
    print(f"JSON: {args.json}; HTML: {args.html}")


if __name__ == "__main__":
    main()
