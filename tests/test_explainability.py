"""Tests for the SHAP explainability module."""

from __future__ import annotations

from food_as_medicine.data.loader import split_features_target
from food_as_medicine.data.validate import clean_dataframe
from food_as_medicine.models.pipeline import build_model_pipeline, build_candidate_model_specs


def test_compute_global_importance(sample_training_frame) -> None:
    from food_as_medicine.models.explainability import compute_global_importance

    cleaned = clean_dataframe(sample_training_frame, require_target=True)
    features, target = split_features_target(cleaned)

    # Use random_forest for a reliable tree-based test
    specs = build_candidate_model_specs()
    rf_spec = next(s for s in specs if s.name == "random_forest")
    pipeline = build_model_pipeline(rf_spec.estimator)
    pipeline.fit(features, target)

    importance = compute_global_importance(pipeline, features, sample_size=10)

    assert len(importance) > 0
    assert "feature" in importance.columns
    assert "mean_abs_shap" in importance.columns
    assert importance["mean_abs_shap"].iloc[0] >= 0


def test_single_patient_top_drivers(sample_training_frame) -> None:
    from food_as_medicine.models.explainability import single_patient_top_drivers

    cleaned = clean_dataframe(sample_training_frame, require_target=True)
    features, target = split_features_target(cleaned)

    specs = build_candidate_model_specs()
    rf_spec = next(s for s in specs if s.name == "random_forest")
    pipeline = build_model_pipeline(rf_spec.estimator)
    pipeline.fit(features, target)

    patient = features.iloc[[0]]
    drivers = single_patient_top_drivers(pipeline, features, patient, predicted_class_index=0, top_n=3)

    assert len(drivers) == 3
    assert "feature" in drivers[0]
    assert "shap_value" in drivers[0]
    assert "direction" in drivers[0]
