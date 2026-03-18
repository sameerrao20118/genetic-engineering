# Food as Medicine MVP — Setup Guide

Quick-start guide to install, train, and launch the enhanced Food as Medicine MVP.

## Prerequisites

| Requirement | Version |
|------------|---------|
| Python | 3.9+ |
| pip | 21+ (auto-upgraded during install) |
| libomp | **Required for XGBoost/LightGBM** — `brew install libomp` on macOS. Without it, the platform gracefully falls back to scikit-learn + CatBoost models. |

## 1. Clone and Install

```bash
cd /Users/sameera/code/geneticEngineering

# Create venv (if not already present)
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip and install project + all dependencies
pip install --upgrade pip
pip install -e ".[dev]"
```

This installs:
- **Core ML**: scikit-learn, catboost, xgboost, lightgbm
- **Explainability**: shap
- **Dashboard**: streamlit, plotly
- **Dev tools**: pytest

## 2. Train Models

```bash
source .venv/bin/activate
python -m food_as_medicine.models.train
```

This will:
- Load the 1,000‑row canonical dataset from `data/food_as_medicine_dataset.csv`
- Evaluate up to 6 candidate classifiers via 5‑fold stratified CV
- Select the best by macro F1 and save the model artifact to `artifacts/model.pkl`
- Write evaluation metrics to `artifacts/metrics.json`

**Expected output** shows candidate scores and the winner — typically CatBoost or Random Forest.

## 3. Run Tests

```bash
source .venv/bin/activate
python -m pytest tests/ -v
```

All 13 tests should pass, covering pipeline, SHAP explainability, data loading, scoring, and recommendations.

## 4. Launch the Dashboard

```bash
source .venv/bin/activate
streamlit run src/food_as_medicine/app/dashboard.py
```

Opens in browser at **http://localhost:8501** with 6 tabs:

| Tab | Purpose |
|-----|---------|
| 🧑‍⚕️ Patient Studio | Enter biomarkers → get condition prediction, gut health score, risk indicators, dietary recommendation, SHAP drivers |
| 📋 Batch Scoring | Upload CSV → score all rows → download enriched predictions |
| 📑 Model Card | View active model details, candidate comparison, ROC‑AUC per class |
| 🔬 Model Training Lab | Retrain models interactively — select which models, use default or uploaded dataset |
| 📊 Model Evaluation | Confusion matrix heatmap, per‑class precision/recall/F1, ROC‑AUC charts, training durations |
| 🧬 SHAP Explainability | Global feature importance bar chart (mean \|SHAP\|) |

## 5. Retrain with New Data

Two options:

**From the UI:** Go to the **Model Training Lab** tab → select models → optionally upload a new CSV → click "Train models"

**From CLI:**
```bash
python -m food_as_medicine.models.train --dataset-path path/to/new_data.csv
```

## 6. Batch Predict from CLI

```bash
python -m food_as_medicine.models.predict \
  --input-csv data/food_as_medicine_dataset.csv \
  --output-csv predictions.csv
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `XGBoostError: libomp.dylib could not be loaded` | Run `brew install libomp` (macOS). The platform works without it, using CatBoost + scikit-learn models. |
| `ModuleNotFoundError: No module named 'catboost'` | Run `pip install -e ".[dev]"` to install all dependencies. |
| `FileNotFoundError: Model artifact not found` | Run `python -m food_as_medicine.models.train` first. |
| Tests fail with import errors | Ensure you're in the venv: `source .venv/bin/activate` |
