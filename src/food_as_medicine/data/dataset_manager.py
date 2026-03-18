"""Dataset management for the Food as Medicine MVP.

Supports loading, appending, and versioning the canonical dataset.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from food_as_medicine.config import DEFAULT_DATASET_PATH
from food_as_medicine.data.validate import clean_dataframe


def load_canonical_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the canonical dataset from the given or default path."""
    dataset_path = path or DEFAULT_DATASET_PATH
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")
    return pd.read_csv(dataset_path)


def append_records(
    new_data: pd.DataFrame,
    dataset_path: Optional[Path] = None,
    backup: bool = True,
) -> int:
    """Append new records to the canonical dataset.

    Returns the number of rows appended.
    """
    target_path = Path(dataset_path or DEFAULT_DATASET_PATH)

    # Validate new data has correct schema
    cleaned = clean_dataframe(new_data, require_target=True)

    if target_path.exists():
        existing = pd.read_csv(target_path)

        if backup:
            _create_backup(target_path)

        combined = pd.concat([existing, cleaned], ignore_index=True)
    else:
        combined = cleaned

    combined.to_csv(target_path, index=False)
    return len(cleaned)


def get_dataset_stats(path: Optional[Path] = None) -> dict:
    """Return summary statistics about the canonical dataset."""
    dataset_path = path or DEFAULT_DATASET_PATH
    if not dataset_path.exists():
        return {"exists": False}

    df = pd.read_csv(dataset_path)
    return {
        "exists": True,
        "rows": len(df),
        "columns": list(df.columns),
        "condition_distribution": df["condition"].value_counts().to_dict()
        if "condition" in df.columns
        else {},
        "file_path": str(dataset_path),
    }


def _create_backup(path: Path) -> Path:
    """Create a timestamped backup of the dataset."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_dir = path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / f"{path.stem}_{timestamp}{path.suffix}"
    shutil.copy2(path, backup_path)
    return backup_path
