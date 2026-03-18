"""SHAP-based model explainability for the Food as Medicine MVP."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import shap


def compute_shap_values(
    model_pipeline: object,
    X_train: pd.DataFrame,
    X_explain: pd.DataFrame,
) -> Tuple[Any, np.ndarray, Any]:
    """Compute SHAP values for the given samples.

    Returns (shap_values, feature_names, expected_value).
    """
    preprocessor = model_pipeline.named_steps["preprocessor"]
    classifier = model_pipeline.named_steps["classifier"]

    X_train_transformed = preprocessor.transform(X_train)
    X_explain_transformed = preprocessor.transform(X_explain)

    feature_names = list(preprocessor.get_feature_names_out())

    # TreeExplainer works for all tree-based models in the candidate pool.
    # Falls back to LinearExplainer for logistic regression.
    try:
        explainer = shap.TreeExplainer(classifier)
    except Exception:
        explainer = shap.LinearExplainer(classifier, X_train_transformed)

    shap_values = explainer.shap_values(X_explain_transformed)
    return shap_values, feature_names, explainer.expected_value


def _flatten_mean_abs(shap_values) -> np.ndarray:
    """Compute mean |SHAP| across samples, handling both list-of-arrays and 3D array formats."""
    if isinstance(shap_values, list):
        # List of arrays (one per class), each shape (n_samples, n_features)
        stacked = np.array([np.abs(sv).mean(axis=0) for sv in shap_values])
        result = stacked.mean(axis=0)
    elif shap_values.ndim == 3:
        # 3D array: (n_samples, n_features, n_classes) or (n_classes, n_samples, n_features)
        result = np.abs(shap_values).mean(axis=(0, -1)) if shap_values.shape[0] > shap_values.shape[-1] \
            else np.abs(shap_values).mean(axis=(0, 1))
    else:
        result = np.abs(shap_values).mean(axis=0)

    return np.ravel(result)


def compute_global_importance(
    model_pipeline: object,
    X_train: pd.DataFrame,
    sample_size: int = 200,
) -> pd.DataFrame:
    """Return mean |SHAP| importance across a sample of the training set."""
    if len(X_train) > sample_size:
        X_sample = X_train.sample(sample_size, random_state=42)
    else:
        X_sample = X_train

    shap_values, feature_names, _ = compute_shap_values(
        model_pipeline, X_train, X_sample
    )

    mean_abs = _flatten_mean_abs(shap_values)

    # Ensure feature_names and mean_abs have matching lengths
    n_features = len(feature_names)
    if len(mean_abs) > n_features:
        mean_abs = mean_abs[:n_features]

    importance_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return importance_df


def single_patient_top_drivers(
    model_pipeline: object,
    X_train: pd.DataFrame,
    patient_row: pd.DataFrame,
    predicted_class_index: int,
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """Return the top N features driving a single patient's prediction."""
    shap_values, feature_names, _ = compute_shap_values(
        model_pipeline, X_train, patient_row
    )

    # Extract per-feature SHAP values for the predicted class
    if isinstance(shap_values, list):
        # List of arrays (one per class)
        values = np.ravel(shap_values[predicted_class_index])
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        values = np.ravel(shap_values[0, :, predicted_class_index])
    else:
        values = np.ravel(shap_values)

    # Trim to feature count
    n_features = len(feature_names)
    values = values[:n_features]

    # Sort by absolute magnitude
    indices = np.argsort(-np.abs(values))[:top_n]

    drivers = []
    for idx in indices:
        val = float(values[idx])
        drivers.append(
            {
                "feature": str(feature_names[idx]),
                "shap_value": round(val, 4),
                "direction": "increases risk" if val > 0 else "decreases risk",
            }
        )
    return drivers
