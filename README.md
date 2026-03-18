# Food as Medicine MVP

Production-oriented Python codebase for:

- multiclass condition classification from CSV-based patient and biomarker data
- heuristic gut health scoring and risk indicators
- rule-based dietary recommendations
- a Streamlit dashboard for single-patient and batch prediction workflows

## Requirements

- Python 3.9+
- input dataset in the current CSV schema

Default dataset path:

- `/Users/sameera/Downloads/food_medicine_mvp_dataset.csv`

You can override it with `FAM_DATASET_PATH`.

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install ".[dev]"
```

Train the model:

```bash
export FAM_DATASET_PATH="/Users/sameera/Downloads/food_medicine_mvp_dataset.csv"
.venv/bin/fam-train
```

Run the dashboard:

```bash
.venv/bin/streamlit run src/food_as_medicine/app/dashboard.py
```

Run tests:

```bash
.venv/bin/pytest
```

## Training Output

Training writes artifacts to `artifacts/`:

- `model.joblib`
- `metrics.json`

## CLI Prediction

Predict from a feature-only CSV:

```bash
.venv/bin/fam-predict --input-csv path/to/input.csv --output-csv path/to/predictions.csv
```

Required feature columns:

- `age`
- `bmi`
- `diet_type`
- `faecalibacterium`
- `akkermansia`
- `bacteroides`
- `butyrate`
- `acetate`
- `propionate`

## Notes

- `patient_id` is treated as an identifier and is excluded from training.
- The current dataset is appropriate for MVP development, not clinical validation.
- Recommendations and scores are heuristic support layers and must not be presented as medical advice.
- If you specifically want editable installs for development, upgrade `pip` in the virtualenv first and then use `-e`.
# genetic-engineering
# genetic-engineering
