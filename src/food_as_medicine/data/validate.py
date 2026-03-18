from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd

from food_as_medicine.config import (
    ALLOWED_CONDITIONS,
    ALLOWED_DIET_TYPES,
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from food_as_medicine.data.schema import (
    DatasetValidationError,
    REQUIRED_INFERENCE_COLUMNS,
    REQUIRED_TRAINING_COLUMNS,
)


def _canonicalize_label(value: object, mapping: dict[str, str], field_name: str) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise DatasetValidationError(f"Missing value in '{field_name}'.")

    normalized = " ".join(str(value).strip().split()).lower()
    if normalized not in mapping:
        allowed = ", ".join(sorted(mapping.values()))
        raise DatasetValidationError(
            f"Unsupported value '{value}' in '{field_name}'. Allowed values: {allowed}."
        )
    return mapping[normalized]


def validate_columns(df: pd.DataFrame, require_target: bool = True) -> None:
    required = REQUIRED_TRAINING_COLUMNS if require_target else REQUIRED_INFERENCE_COLUMNS
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise DatasetValidationError(
            f"Dataset is missing required columns: {', '.join(missing)}."
        )


def clean_dataframe(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(column).strip() for column in cleaned.columns]
    validate_columns(cleaned, require_target=require_target)

    for column in NUMERIC_FEATURES:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    if cleaned[NUMERIC_FEATURES].isnull().any().any():
        bad_columns = cleaned[NUMERIC_FEATURES].columns[
            cleaned[NUMERIC_FEATURES].isnull().any()
        ]
        raise DatasetValidationError(
            "Numeric parsing failed for columns: " + ", ".join(bad_columns)
        )

    for column in CATEGORICAL_FEATURES:
        cleaned[column] = cleaned[column].map(
            lambda value: _canonicalize_label(value, ALLOWED_DIET_TYPES, column)
        )

    if require_target:
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map(
            lambda value: _canonicalize_label(value, ALLOWED_CONDITIONS, TARGET_COLUMN)
        )

    if ID_COLUMN in cleaned.columns:
        cleaned[ID_COLUMN] = pd.to_numeric(cleaned[ID_COLUMN], errors="coerce")
        if require_target and cleaned[ID_COLUMN].isnull().any():
            raise DatasetValidationError("Invalid patient_id values detected.")

    expected = REQUIRED_TRAINING_COLUMNS if require_target else REQUIRED_INFERENCE_COLUMNS
    return cleaned.loc[:, expected].reset_index(drop=True)


def validate_feature_columns(columns: Sequence[str]) -> None:
    missing = [column for column in REQUIRED_INFERENCE_COLUMNS if column not in columns]
    if missing:
        raise DatasetValidationError(
            "Prediction input is missing required feature columns: " + ", ".join(missing)
        )


def ensure_non_empty(records: Iterable[object]) -> None:
    if not list(records):
        raise DatasetValidationError("At least one record is required.")
