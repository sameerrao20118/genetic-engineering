from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = Path(
    os.environ.get(
        "FAM_DATASET_PATH",
        "/Users/sameera/Downloads/food_medicine_mvp_dataset.csv",
    )
)
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_ARTIFACT_PATH = Path(
    os.environ.get("FAM_MODEL_PATH", str(ARTIFACTS_DIR / "model.joblib"))
)
METRICS_ARTIFACT_PATH = Path(
    os.environ.get("FAM_METRICS_PATH", str(ARTIFACTS_DIR / "metrics.json"))
)

RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

TARGET_COLUMN = "condition"
ID_COLUMN = "patient_id"

NUMERIC_FEATURES = [
    "age",
    "bmi",
    "faecalibacterium",
    "akkermansia",
    "bacteroides",
    "butyrate",
    "acetate",
    "propionate",
]
CATEGORICAL_FEATURES = ["diet_type"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ALLOWED_DIET_TYPES = {
    "balanced": "Balanced",
    "high carb": "High Carb",
    "high protein": "High Protein",
    "vegetarian": "Vegetarian",
    "western": "Western",
}

ALLOWED_CONDITIONS = {
    "healthy": "Healthy",
    "inflammation risk": "Inflammation Risk",
    "gut dysbiosis": "Gut Dysbiosis",
    "metabolic syndrome": "Metabolic Syndrome",
}

