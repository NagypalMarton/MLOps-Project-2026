from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from .config import Settings
from .schemas import validate_ingestion, validate_model_input


def load_dataframe(settings: Settings) -> pd.DataFrame:
    """Load the hotel bookings dataset."""
    if not settings.data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {settings.data_path}\n"
            "Place your dataset under data/ and set DATA_PATH in .env."
        )
    return pd.read_csv(settings.data_path)


def feature_encoding(df: pd.DataFrame) -> dict:
    """Fit the deterministic feature transforms used by training and serving."""
    df = df.copy()
    for col in ("reservation_status", "reservation_status_date"):
        if col in df.columns:
            df = df.drop(columns=[col])

    numeric_cols = list(df.select_dtypes(include=["int64", "float64"]).columns)
    categorical_cols = list(df.select_dtypes(include=["object", "bool"]).columns)
    return {
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "numeric_medians": {
            col: float(df[col].median()) for col in numeric_cols
        },
        "categories": {
            col: LabelEncoder()
            .fit(df[col].fillna("missing").to_numpy(dtype=str))
            .classes_.tolist()
            for col in categorical_cols
        },
    }


def transform_features(df: pd.DataFrame, encoding: dict) -> np.ndarray:
    """Apply a saved training-time encoding to one or more feature rows."""
    df = df.copy()
    arrays = []
    for col in encoding["numeric_columns"]:
        values = pd.to_numeric(df[col], errors="raise")
        values = values.fillna(encoding["numeric_medians"][col])
        arrays.append(values.to_numpy(dtype=float).reshape(-1, 1))

    for col in encoding["categorical_columns"]:
        categories = {
            value: index
            for index, value in enumerate(encoding["categories"][col])
        }
        values = df[col].fillna("missing").astype(str)
        encoded = values.map(categories).fillna(-1).to_numpy(dtype=float)
        arrays.append(encoded.reshape(-1, 1))

    return np.hstack(arrays) if arrays else np.empty((len(df), 0))


def _preprocess_features(df: pd.DataFrame) -> np.ndarray:
    """
    Preprocess features to a numeric numpy array.
    - Drops known leakage columns.
    - Separates numeric and categorical columns.
    - Numeric: fill missing with median.
    - Categorical: fill missing with 'missing' then label encode.
    Returns a 2D numpy array (n_samples, n_features).
    """
    encoding = feature_encoding(df)
    return transform_features(df, encoding)


def _clean_for_model(frame: pd.DataFrame) -> pd.DataFrame:
        cleaned = frame.drop(
            columns=["reservation_status", "reservation_status_date"]
        ).copy()
        cleaned["children"] = cleaned["children"].fillna(0.0)
        cleaned["country"] = cleaned["country"].fillna("NULL")
        cleaned["agent"] = cleaned["agent"].fillna(0.0)
        cleaned["company"] = cleaned["company"].fillna(0.0)
        cleaned["adr"] = cleaned["adr"].clip(lower=0.0)
        cleaned["total_guests"] = (
            cleaned["adults"] + cleaned["children"] + cleaned["babies"]
        )
        return cleaned.loc[cleaned["total_guests"] > 0].reset_index(drop=True)


def build_dataset(settings: Settings, frame: pd.DataFrame | None = None):
    """Preprocess and stratified-split the dataset."""
    frame = load_dataframe(settings) if frame is None else frame
    validate_ingestion(frame)
    if settings.target_column not in frame.columns:
        raise KeyError(
            f"Target column '{settings.target_column}' not in data "
            f"(columns: {list(frame.columns)}). Set TARGET_COLUMN in .env."
        )
    # Separate features and target
    frame = validate_model_input(_clean_for_model(frame))
    y = frame[settings.target_column]
    X = frame.drop(columns=[settings.target_column])
    # Preprocess features to numeric array
    X_processed = _preprocess_features(X)
    labels = y.to_numpy()
    return train_test_split(
        X_processed,
        labels,
        test_size=settings.test_size,
        random_state=settings.random_seed,
        stratify=labels,
    )
