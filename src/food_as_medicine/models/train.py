from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from food_as_medicine.config import (
    ARTIFACTS_DIR,
    CV_FOLDS,
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    METRICS_ARTIFACT_PATH,
    MODEL_ARTIFACT_PATH,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
)
from food_as_medicine.data.loader import load_dataset, split_features_target
from food_as_medicine.models.evaluate import evaluate_classifier
from food_as_medicine.models.pipeline import (
    ModelSpec,
    build_candidate_model_specs,
    build_model_pipeline,
)


@dataclass
class TrainingResult:
    selected_model: str
    test_metrics: Dict[str, Any]
    candidate_metrics: Dict[str, Dict[str, float]]
    training_rows: int
    test_rows: int


def _cross_validate_model(
    spec: ModelSpec,
    features: pd.DataFrame,
    target: pd.Series,
) -> Dict[str, float]:
    pipeline = build_model_pipeline(spec.estimator)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scores = cross_validate(
            pipeline,
            features,
            target,
            cv=cv,
            scoring={
                "macro_f1": "f1_macro",
                "weighted_f1": "f1_weighted",
            },
            n_jobs=1,
        )
    return {
        "cv_macro_f1_mean": float(scores["test_macro_f1"].mean()),
        "cv_macro_f1_std": float(scores["test_macro_f1"].std()),
        "cv_weighted_f1_mean": float(scores["test_weighted_f1"].mean()),
        "cv_weighted_f1_std": float(scores["test_weighted_f1"].std()),
    }


def train_best_model(dataset_path: Path | str = DEFAULT_DATASET_PATH) -> TrainingResult:
    dataframe = load_dataset(dataset_path, require_target=True)
    features, target = split_features_target(dataframe)
    labels = sorted(target.unique().tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=target,
    )

    candidate_metrics: Dict[str, Dict[str, float]] = {}
    best_spec: ModelSpec | None = None
    best_macro_f1 = float("-inf")

    for spec in build_candidate_model_specs():
        try:
            metrics = _cross_validate_model(spec, X_train, y_train)
        except Exception as exc:  # pragma: no cover - defensive path
            candidate_metrics[spec.name] = {"error": str(exc)}
            continue

        candidate_metrics[spec.name] = metrics
        if metrics["cv_macro_f1_mean"] > best_macro_f1:
            best_spec = spec
            best_macro_f1 = metrics["cv_macro_f1_mean"]

    if best_spec is None:
        raise RuntimeError("No model candidates were evaluated.")

    best_pipeline = build_model_pipeline(best_spec.estimator)
    best_pipeline.fit(X_train, y_train)

    test_metrics = evaluate_classifier(best_pipeline, X_test, y_test, labels=labels)
    test_metrics["selected_model"] = best_spec.name

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_ARTIFACT_PATH)

    metrics_payload = {
        "selected_model": best_spec.name,
        "dataset_path": str(Path(dataset_path)),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "label_distribution": target.value_counts().sort_index().to_dict(),
        "candidate_metrics": candidate_metrics,
        "test_metrics": test_metrics,
    }

    with METRICS_ARTIFACT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)

    return TrainingResult(
        selected_model=best_spec.name,
        test_metrics=test_metrics,
        candidate_metrics=candidate_metrics,
        training_rows=int(len(X_train)),
        test_rows=int(len(X_test)),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Food as Medicine condition classifier."
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the training CSV dataset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_best_model(args.dataset_path)
    print(
        json.dumps(
            {
                "selected_model": result.selected_model,
                "training_rows": result.training_rows,
                "test_rows": result.test_rows,
                "candidate_metrics": result.candidate_metrics,
                "test_metrics": result.test_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
