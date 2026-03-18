from __future__ import annotations

from dataclasses import dataclass
from typing import List

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from food_as_medicine.config import RANDOM_SEED
from food_as_medicine.data.preprocess import build_preprocessor

# Conditional imports – gracefully handle missing native libs (e.g. libomp)
try:
    from catboost import CatBoostClassifier
    _HAS_CATBOOST = True
except Exception:
    _HAS_CATBOOST = False

try:
    from xgboost import XGBClassifier
    _HAS_XGBOOST = True
except Exception:
    _HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier
    _HAS_LIGHTGBM = True
except Exception:
    _HAS_LIGHTGBM = False


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: object


def build_model_pipeline(estimator: object) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def build_candidate_model_specs() -> List[ModelSpec]:
    specs: List[ModelSpec] = [
        ModelSpec(
            name="logistic_regression",
            estimator=LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
        ),
        ModelSpec(
            name="random_forest",
            estimator=RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ),
        ModelSpec(
            name="extra_trees",
            estimator=ExtraTreesClassifier(
                n_estimators=700,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ),
    ]

    if _HAS_CATBOOST:
        specs.append(
            ModelSpec(
                name="catboost",
                estimator=CatBoostClassifier(
                    iterations=500,
                    depth=6,
                    learning_rate=0.1,
                    auto_class_weights="Balanced",
                    random_seed=RANDOM_SEED,
                    verbose=0,
                ),
            )
        )

    if _HAS_XGBOOST:
        specs.append(
            ModelSpec(
                name="xgboost",
                estimator=XGBClassifier(
                    n_estimators=500,
                    max_depth=6,
                    learning_rate=0.1,
                    eval_metric="mlogloss",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                    verbosity=0,
                ),
            )
        )

    if _HAS_LIGHTGBM:
        specs.append(
            ModelSpec(
                name="lightgbm",
                estimator=LGBMClassifier(
                    n_estimators=500,
                    max_depth=6,
                    learning_rate=0.1,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                    verbose=-1,
                ),
            )
        )

    return specs


