from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import joblib
import pandas as pd

from food_as_medicine.config import DEFAULT_DATASET_PATH, MODEL_ARTIFACT_PATH
from food_as_medicine.data.loader import records_to_dataframe
from food_as_medicine.data.validate import clean_dataframe
from food_as_medicine.recommendations.rules import build_recommendation
from food_as_medicine.scoring.gut_health import build_risk_profile


@dataclass(frozen=True)
class PredictionResult:
    predicted_condition: str
    probabilities: Dict[str, float]
    gut_health_score: float
    inflammation_risk: float
    dysbiosis_risk: float
    metabolic_risk: float
    recommendation_title: str
    recommendation_summary: str


def load_model(model_path: Path | str = MODEL_ARTIFACT_PATH):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run training first."
        )
    return joblib.load(path)


def _probability_map(model: object, features: pd.DataFrame) -> list[Dict[str, float]]:
    probabilities = model.predict_proba(features)
    labels = list(model.classes_)
    return [
        {label: float(probability) for label, probability in zip(labels, row)}
        for row in probabilities
    ]


def predict_records(
    model: object,
    records: Iterable[Mapping[str, Any]],
) -> list[PredictionResult]:
    import numpy as np

    features = records_to_dataframe(records)
    raw_predictions = model.predict(features)
    # CatBoost may return 2D arrays; flatten to 1D list of strings
    predicted_conditions = [str(c) for c in np.ravel(raw_predictions)]
    probability_maps = _probability_map(model, features)

    results: list[PredictionResult] = []
    for record, predicted_condition, probabilities in zip(
        features.to_dict(orient="records"),
        predicted_conditions,
        probability_maps,
    ):
        risk_profile = build_risk_profile(record, probabilities)
        recommendation = build_recommendation(predicted_condition, record, risk_profile)
        results.append(
            PredictionResult(
                predicted_condition=str(predicted_condition),
                probabilities=probabilities,
                gut_health_score=risk_profile.gut_health_score,
                inflammation_risk=risk_profile.inflammation_risk.score,
                dysbiosis_risk=risk_profile.dysbiosis_risk.score,
                metabolic_risk=risk_profile.metabolic_risk.score,
                recommendation_title=recommendation.title,
                recommendation_summary=recommendation.summary,
            )
        )
    return results


def predict_dataframe(model: object, dataframe: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_dataframe(dataframe, require_target=False)
    results = predict_records(model, cleaned.to_dict(orient="records"))

    output = dataframe.copy().reset_index(drop=True)
    output["predicted_condition"] = [result.predicted_condition for result in results]
    output["prediction_confidence"] = [
        max(result.probabilities.values()) for result in results
    ]
    output["gut_health_score"] = [result.gut_health_score for result in results]
    output["inflammation_risk"] = [result.inflammation_risk for result in results]
    output["dysbiosis_risk"] = [result.dysbiosis_risk for result in results]
    output["metabolic_risk"] = [result.metabolic_risk for result in results]
    output["recommendation_title"] = [result.recommendation_title for result in results]
    output["recommendation_summary"] = [
        result.recommendation_summary for result in results
    ]
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run batch prediction for the Food as Medicine model."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="CSV file containing feature columns for inference.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("predictions.csv"),
        help="Where to write the prediction results.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_ARTIFACT_PATH,
        help="Model artifact created by training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_model(args.model_path)
    dataframe = pd.read_csv(args.input_csv)
    predictions = predict_dataframe(model, dataframe)
    predictions.to_csv(args.output_csv, index=False)
    print(
        json.dumps(
            {
                "rows": int(len(predictions)),
                "output_csv": str(args.output_csv),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

