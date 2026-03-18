from __future__ import annotations

from pathlib import Path

from food_as_medicine.data.loader import load_dataset, split_features_target


def test_load_dataset_normalizes_schema(sample_training_frame, tmp_path: Path) -> None:
    csv_path = tmp_path / "dataset.csv"
    sample_training_frame.to_csv(csv_path, index=False)

    loaded = load_dataset(csv_path)
    features, target = split_features_target(loaded)

    assert loaded.shape == (24, 11)
    assert "patient_id" in loaded.columns
    assert list(features.columns) == [
        "age",
        "bmi",
        "faecalibacterium",
        "akkermansia",
        "bacteroides",
        "butyrate",
        "acetate",
        "propionate",
        "diet_type",
    ]
    assert sorted(target.unique().tolist()) == [
        "Gut Dysbiosis",
        "Healthy",
        "Inflammation Risk",
        "Metabolic Syndrome",
    ]

