from __future__ import annotations

import numpy as np

from food_as_medicine.data.loader import split_features_target
from food_as_medicine.data.preprocess import build_preprocessor
from food_as_medicine.data.validate import clean_dataframe


def test_preprocessor_outputs_dense_numeric_matrix(sample_training_frame) -> None:
    cleaned = clean_dataframe(sample_training_frame, require_target=True)
    features, _ = split_features_target(cleaned)

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)

    assert transformed.shape[0] == len(features)
    assert transformed.shape[1] >= 13
    assert np.isfinite(transformed).all()

