from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from food_as_medicine.config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN


REQUIRED_TRAINING_COLUMNS = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
REQUIRED_INFERENCE_COLUMNS = [*FEATURE_COLUMNS]


class DatasetValidationError(ValueError):
    """Raised when a dataset does not match the expected contract."""


@dataclass(frozen=True)
class PatientFeatures:
    age: float
    bmi: float
    diet_type: str
    faecalibacterium: float
    akkermansia: float
    bacteroides: float
    butyrate: float
    acetate: float
    propionate: float

    def to_record(self) -> Dict[str, Any]:
        return {
            "age": self.age,
            "bmi": self.bmi,
            "diet_type": self.diet_type,
            "faecalibacterium": self.faecalibacterium,
            "akkermansia": self.akkermansia,
            "bacteroides": self.bacteroides,
            "butyrate": self.butyrate,
            "acetate": self.acetate,
            "propionate": self.propionate,
        }

