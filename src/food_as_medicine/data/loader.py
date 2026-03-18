from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd

from food_as_medicine.config import DEFAULT_DATASET_PATH, FEATURE_COLUMNS, TARGET_COLUMN
from food_as_medicine.data.validate import clean_dataframe


def load_dataset(
    path: Path | str = DEFAULT_DATASET_PATH,
    require_target: bool = True,
) -> pd.DataFrame:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    dataframe = pd.read_csv(dataset_path)
    return clean_dataframe(dataframe, require_target=require_target)


def split_features_target(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features = dataframe.loc[:, FEATURE_COLUMNS].copy()
    target = dataframe.loc[:, TARGET_COLUMN].copy()
    return features, target


def records_to_dataframe(records: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    return clean_dataframe(pd.DataFrame(list(records)), require_target=False)

