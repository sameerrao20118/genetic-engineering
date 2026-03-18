from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture()
def sample_training_frame() -> pd.DataFrame:
    rows = [
        [1, 28, 22.1, "Balanced", 0.88, 0.82, 0.50, 8.6, 5.5, 5.0, "Healthy"],
        [2, 35, 24.0, "Vegetarian", 0.80, 0.76, 0.44, 7.8, 5.1, 4.8, "Healthy"],
        [3, 42, 25.2, "Balanced", 0.74, 0.69, 0.58, 7.2, 5.7, 5.3, "Healthy"],
        [13, 30, 21.5, "Balanced", 0.85, 0.78, 0.42, 8.1, 5.3, 5.1, "Healthy"],
        [14, 38, 23.2, "Vegetarian", 0.79, 0.72, 0.48, 7.5, 5.0, 4.9, "Healthy"],
        [15, 44, 22.8, "Balanced", 0.82, 0.75, 0.51, 7.9, 5.6, 5.2, "Healthy"],
        [4, 31, 27.8, "Western", 0.18, 0.34, 0.72, 1.8, 3.2, 3.9, "Inflammation Risk"],
        [5, 47, 29.1, "High Carb", 0.22, 0.28, 0.68, 2.1, 2.9, 4.1, "Inflammation Risk"],
        [6, 39, 26.4, "Western", 0.27, 0.31, 0.60, 2.4, 3.5, 4.3, "Inflammation Risk"],
        [16, 36, 28.5, "Western", 0.15, 0.30, 0.74, 1.6, 3.0, 3.7, "Inflammation Risk"],
        [17, 50, 30.0, "High Carb", 0.20, 0.25, 0.71, 2.0, 2.8, 4.0, "Inflammation Risk"],
        [18, 41, 27.0, "Western", 0.25, 0.33, 0.65, 2.2, 3.3, 4.2, "Inflammation Risk"],
        [7, 33, 24.9, "High Protein", 0.40, 0.45, 0.15, 2.2, 4.0, 4.6, "Gut Dysbiosis"],
        [8, 50, 26.1, "Vegetarian", 0.36, 0.48, 0.18, 1.9, 4.5, 4.8, "Gut Dysbiosis"],
        [9, 45, 25.8, "Balanced", 0.41, 0.43, 0.22, 2.5, 4.2, 4.4, "Gut Dysbiosis"],
        [19, 29, 23.5, "High Protein", 0.38, 0.42, 0.16, 2.0, 3.8, 4.5, "Gut Dysbiosis"],
        [20, 53, 27.0, "Vegetarian", 0.34, 0.46, 0.20, 1.7, 4.3, 4.7, "Gut Dysbiosis"],
        [21, 48, 26.5, "Balanced", 0.39, 0.41, 0.19, 2.3, 4.0, 4.3, "Gut Dysbiosis"],
        [10, 52, 33.6, "High Carb", 0.19, 0.06, 0.65, 1.5, 6.7, 7.1, "Metabolic Syndrome"],
        [11, 58, 34.4, "Western", 0.16, 0.08, 0.63, 1.2, 6.4, 6.8, "Metabolic Syndrome"],
        [12, 49, 31.8, "High Protein", 0.24, 0.11, 0.70, 1.7, 6.1, 6.4, "Metabolic Syndrome"],
        [22, 55, 35.0, "High Carb", 0.17, 0.05, 0.67, 1.3, 6.9, 7.3, "Metabolic Syndrome"],
        [23, 60, 33.0, "Western", 0.14, 0.09, 0.62, 1.1, 6.2, 6.6, "Metabolic Syndrome"],
        [24, 51, 32.5, "High Protein", 0.22, 0.10, 0.68, 1.6, 6.3, 6.5, "Metabolic Syndrome"],
    ]
    columns = [
        "patient_id", "age", "bmi", "diet_type",
        "faecalibacterium", "akkermansia", "bacteroides",
        "butyrate", "acetate", "propionate", "condition",
    ]
    return pd.DataFrame(rows, columns=columns)


