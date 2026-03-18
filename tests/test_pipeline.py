from __future__ import annotations

import pytest

from food_as_medicine.data.loader import split_features_target
from food_as_medicine.data.validate import clean_dataframe
from food_as_medicine.models.pipeline import (
    build_model_pipeline,
    build_candidate_model_specs,
    _HAS_CATBOOST,
    _HAS_XGBOOST,
    _HAS_LIGHTGBM,
)
from food_as_medicine.models.predict import predict_records


def test_model_pipeline_can_fit_and_predict(sample_training_frame) -> None:
    cleaned = clean_dataframe(sample_training_frame, require_target=True)
    features, target = split_features_target(cleaned)

    model = build_model_pipeline(build_candidate_model_specs()[0].estimator)
    model.fit(features, target)

    results = predict_records(model, [features.iloc[0].to_dict(), features.iloc[1].to_dict()])

    assert len(results) == 2
    assert results[0].predicted_condition in {
        "Healthy",
        "Inflammation Risk",
        "Gut Dysbiosis",
        "Metabolic Syndrome",
    }
    assert 0.0 <= results[0].gut_health_score <= 100.0
    assert results[0].recommendation_title


def test_baseline_model_candidates_always_present() -> None:
    specs = build_candidate_model_specs()
    names = {s.name for s in specs}
    # These 3 are always available (scikit-learn only)
    assert "logistic_regression" in names
    assert "random_forest" in names
    assert "extra_trees" in names
    assert len(specs) >= 3


def test_gradient_boosting_candidates_match_availability() -> None:
    specs = build_candidate_model_specs()
    names = {s.name for s in specs}
    if _HAS_CATBOOST:
        assert "catboost" in names
    if _HAS_XGBOOST:
        assert "xgboost" in names
    if _HAS_LIGHTGBM:
        assert "lightgbm" in names


def _available_model_names():
    return [s.name for s in build_candidate_model_specs()]


@pytest.mark.parametrize("model_name", _available_model_names())
def test_each_candidate_can_fit_and_predict(sample_training_frame, model_name) -> None:
    cleaned = clean_dataframe(sample_training_frame, require_target=True)
    features, target = split_features_target(cleaned)

    specs = build_candidate_model_specs()
    spec = next(s for s in specs if s.name == model_name)

    pipeline = build_model_pipeline(spec.estimator)
    pipeline.fit(features, target)

    results = predict_records(pipeline, [features.iloc[0].to_dict()])
    assert len(results) == 1
    assert results[0].predicted_condition in {
        "Healthy", "Inflammation Risk", "Gut Dysbiosis", "Metabolic Syndrome",
    }



