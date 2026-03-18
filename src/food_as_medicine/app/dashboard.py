from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from food_as_medicine.config import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    METRICS_ARTIFACT_PATH,
    MODEL_ARTIFACT_PATH,
    ARTIFACTS_DIR,
)
from food_as_medicine.data.loader import load_dataset, split_features_target
from food_as_medicine.data.dataset_manager import (
    append_records,
    get_dataset_stats,
    load_canonical_dataset,
)
from food_as_medicine.models.predict import load_model, predict_dataframe, predict_records
from food_as_medicine.recommendations.rules import build_recommendation
from food_as_medicine.scoring.gut_health import RiskIndicator, RiskProfile, build_risk_profile


st.set_page_config(
    page_title="Food as Medicine MVP",
    page_icon="🥗",
    layout="wide",
)


DIET_OPTIONS = ["Balanced", "High Carb", "High Protein", "Vegetarian", "Western"]
FORM_FIELD_ORDER = [
    "age", "bmi", "diet_type",
    "faecalibacterium", "akkermansia", "bacteroides",
    "butyrate", "acetate", "propionate",
]
EXAMPLE_PROFILES: Dict[str, Dict[str, float | str]] = {
    "Healthy": {
        "age": 35.0, "bmi": 22.8, "diet_type": "Balanced",
        "faecalibacterium": 0.82, "akkermansia": 0.74, "bacteroides": 0.46,
        "butyrate": 7.8, "acetate": 5.2, "propionate": 5.0,
    },
    "Inflammation Risk": {
        "age": 41.0, "bmi": 28.7, "diet_type": "Western",
        "faecalibacterium": 0.20, "akkermansia": 0.29, "bacteroides": 0.70,
        "butyrate": 2.0, "acetate": 3.1, "propionate": 4.0,
    },
    "Gut Dysbiosis": {
        "age": 34.0, "bmi": 26.2, "diet_type": "High Protein",
        "faecalibacterium": 0.37, "akkermansia": 0.49, "bacteroides": 0.18,
        "butyrate": 2.2, "acetate": 4.4, "propionate": 4.9,
    },
    "Metabolic Syndrome": {
        "age": 52.0, "bmi": 33.5, "diet_type": "High Carb",
        "faecalibacterium": 0.18, "akkermansia": 0.07, "bacteroides": 0.68,
        "butyrate": 1.4, "acetate": 6.8, "propionate": 7.0,
    },
}


# ---------------------------------------------------------------------------
# CSS injection
# ---------------------------------------------------------------------------

def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(250, 230, 196, 0.55), transparent 32%),
                radial-gradient(circle at 85% 0%, rgba(186, 216, 182, 0.55), transparent 28%),
                linear-gradient(180deg, #fbf7ef 0%, #f3ebdb 100%);
        }
        .block-container { max-width: 1240px; padding-top: 2rem; padding-bottom: 3rem; }
        h1, h2, h3 { font-family: "Avenir Next", "Trebuchet MS", sans-serif; letter-spacing: -0.02em; color: #16362d; }
        p, li, .stMarkdown, .stCaption, label { font-family: "Iowan Old Style", "Georgia", serif; color: #2b312c; }

        .hero-panel {
            border: 1px solid rgba(58, 96, 79, 0.16);
            background: linear-gradient(135deg, rgba(248, 240, 223, 0.92), rgba(230, 241, 223, 0.88));
            border-radius: 28px; padding: 1.75rem 1.8rem;
            box-shadow: 0 18px 40px rgba(53, 74, 59, 0.08);
        }
        .hero-kicker { text-transform: uppercase; letter-spacing: 0.14em; font-size: 0.76rem; color: #6f7d5f; margin-bottom: 0.6rem; font-family: "Avenir Next", sans-serif; }
        .hero-title { font-size: 2.55rem; line-height: 1.02; margin-bottom: 0.6rem; color: #173b31; font-family: "Avenir Next", sans-serif; }
        .hero-copy { max-width: 58rem; font-size: 1.02rem; color: #384138; }

        .metric-card, .detail-card {
            border: 1px solid rgba(58, 96, 79, 0.16);
            background: rgba(255, 250, 240, 0.86);
            border-radius: 22px; padding: 1rem 1.05rem;
            box-shadow: 0 12px 24px rgba(53, 74, 59, 0.05);
            height: 100%;
        }
        .metric-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.12em; color: #6d7966; margin-bottom: 0.35rem; font-family: "Avenir Next", sans-serif; }
        .metric-value { font-size: 1.8rem; line-height: 1.05; color: #14372d; font-family: "Avenir Next", sans-serif; }
        .metric-caption { margin-top: 0.4rem; color: #586257; font-size: 0.92rem; }

        .chip-row { display: flex; flex-wrap: wrap; gap: 0.55rem; margin-top: 0.8rem; }
        .chip { display: inline-flex; align-items: center; border-radius: 999px; border: 1px solid rgba(47, 78, 64, 0.18); background: rgba(255, 255, 255, 0.62); padding: 0.45rem 0.8rem; font-size: 0.82rem; color: #2f4e40; font-family: "Avenir Next", sans-serif; }

        .detail-title { font-size: 1.12rem; margin-bottom: 0.35rem; color: #173b31; font-family: "Avenir Next", sans-serif; }
        .pill { display: inline-block; padding: 0.28rem 0.65rem; border-radius: 999px; font-size: 0.78rem; margin-left: 0.45rem; font-family: "Avenir Next", sans-serif; border: 1px solid rgba(49, 78, 63, 0.16); }
        .pill.low { background: #e7f6ea; color: #205835; }
        .pill.moderate { background: #fff0d2; color: #815618; }
        .pill.high { background: #fbe0d9; color: #8c3725; }

        div[data-testid="stMetric"] { background: rgba(255, 251, 244, 0.7); border: 1px solid rgba(58, 96, 79, 0.14); border-radius: 18px; padding: 0.85rem 1rem; }
        div[data-testid="stFileUploader"] { background: rgba(255, 251, 244, 0.72); border: 1px dashed rgba(58, 96, 79, 0.25); border-radius: 18px; padding: 0.8rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_model():
    return load_model(MODEL_ARTIFACT_PATH)


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame | None:
    try:
        return load_dataset(DEFAULT_DATASET_PATH)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def get_model_metrics() -> Dict[str, Any] | None:
    if not METRICS_ARTIFACT_PATH.exists():
        return None
    return json.loads(METRICS_ARTIFACT_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_dataset_defaults() -> Dict[str, Any]:
    dataset = get_dataset()
    if dataset is None or dataset.empty:
        return {
            "age": 45.0, "bmi": 27.0, "diet_type": "Balanced",
            "faecalibacterium": 0.5, "akkermansia": 0.5, "bacteroides": 0.5,
            "butyrate": 5.0, "acetate": 5.0, "propionate": 5.0,
        }
    medians = dataset.median(numeric_only=True).to_dict()
    return {
        "age": float(medians["age"]), "bmi": float(medians["bmi"]),
        "diet_type": str(dataset["diet_type"].mode().iloc[0]),
        "faecalibacterium": float(medians["faecalibacterium"]),
        "akkermansia": float(medians["akkermansia"]),
        "bacteroides": float(medians["bacteroides"]),
        "butyrate": float(medians["butyrate"]),
        "acetate": float(medians["acetate"]),
        "propionate": float(medians["propionate"]),
    }


@st.cache_data(show_spinner=False)
def get_reference_medians() -> Dict[str, float]:
    dataset = get_dataset()
    if dataset is None or dataset.empty:
        defaults = get_dataset_defaults()
        return {key: float(value) for key, value in defaults.items() if key != "diet_type"}
    medians = dataset.median(numeric_only=True).to_dict()
    return {key: float(value) for key, value in medians.items()}


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------

def state_key(field_name: str) -> str:
    return f"input_{field_name}"


def bootstrap_form_state() -> None:
    defaults = get_dataset_defaults()
    for field_name, value in defaults.items():
        st.session_state.setdefault(state_key(field_name), value)


def load_profile(profile_name: str) -> None:
    profile = EXAMPLE_PROFILES[profile_name]
    for field_name, value in profile.items():
        st.session_state[state_key(field_name)] = value


def reset_to_defaults() -> None:
    defaults = get_dataset_defaults()
    for field_name, value in defaults.items():
        st.session_state[state_key(field_name)] = value


def current_record() -> Dict[str, Any]:
    return {
        "age": float(st.session_state[state_key("age")]),
        "bmi": float(st.session_state[state_key("bmi")]),
        "diet_type": str(st.session_state[state_key("diet_type")]),
        "faecalibacterium": float(st.session_state[state_key("faecalibacterium")]),
        "akkermansia": float(st.session_state[state_key("akkermansia")]),
        "bacteroides": float(st.session_state[state_key("bacteroides")]),
        "butyrate": float(st.session_state[state_key("butyrate")]),
        "acetate": float(st.session_state[state_key("acetate")]),
        "propionate": float(st.session_state[state_key("propionate")]),
    }


def risk_class_name(indicator: RiskIndicator) -> str:
    return indicator.label.lower()


# ---------------------------------------------------------------------------
# Reusable renderers
# ---------------------------------------------------------------------------

def render_html_metric(label: str, value: str, caption: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_card(title: str, indicator: RiskIndicator) -> None:
    st.markdown(
        f"""
        <div class="detail-card">
            <div class="detail-title">{title}</div>
            <div class="metric-value">{indicator.score:.1f}</div>
            <span class="pill {risk_class_name(indicator)}">{indicator.label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_marker_table(record: Dict[str, Any], medians: Dict[str, float]) -> pd.DataFrame:
    labels = {
        "age": "Age", "bmi": "BMI",
        "faecalibacterium": "Faecalibacterium", "akkermansia": "Akkermansia",
        "bacteroides": "Bacteroides", "butyrate": "Butyrate",
        "acetate": "Acetate", "propionate": "Propionate",
    }
    rows = []
    for field_name, label in labels.items():
        patient_value = float(record[field_name])
        cohort_median = float(medians[field_name])
        delta = round(patient_value - cohort_median, 2)
        rows.append({
            "marker": label, "patient_value": round(patient_value, 2),
            "cohort_median": round(cohort_median, 2), "delta_vs_median": delta,
        })
    return pd.DataFrame(rows)


def build_signal_summary(record: Dict[str, Any], medians: Dict[str, float]) -> list[str]:
    notes: list[str] = []
    if float(record["bmi"]) > medians["bmi"] + 3:
        notes.append("BMI sits materially above the cohort midpoint, which amplifies metabolic risk.")
    if float(record["faecalibacterium"]) < medians["faecalibacterium"] - 0.15:
        notes.append("Faecalibacterium is below the cohort midpoint, which weakens the anti-inflammatory profile.")
    if float(record["akkermansia"]) < medians["akkermansia"] - 0.15:
        notes.append("Akkermansia is below the cohort midpoint, which increases metabolic concern in this model.")
    if float(record["butyrate"]) < medians["butyrate"] - 1.5:
        notes.append("Butyrate is well below the cohort midpoint, reducing short-chain-fatty-acid support.")
    if float(record["bacteroides"]) > medians["bacteroides"] + 0.2:
        notes.append("Bacteroides is noticeably elevated relative to the cohort midpoint, which can coincide with a narrower dietary pattern.")
    if not notes:
        notes.append("Most biomarkers are near or better than the cohort midpoint, which supports a healthier profile.")
    return notes


# ---------------------------------------------------------------------------
# Hero and Sidebar
# ---------------------------------------------------------------------------

def render_hero(metrics: Dict[str, Any] | None) -> None:
    algorithm = metrics["selected_model"].replace("_", " ").title() if metrics else "Model artifact pending"
    macro_f1 = (
        f"{metrics['test_metrics']['macro_f1']:.3f}"
        if metrics and "test_metrics" in metrics else "Not trained"
    )
    st.markdown(
        f"""
        <div class="hero-panel">
            <div class="hero-kicker">Food as Medicine Enablement Layer</div>
            <div class="hero-title">Interactive precision nutrition workspace.</div>
            <div class="hero-copy">
                Use the trained model to profile a patient, see the predicted condition, inspect the biomarker story,
                and translate that output into food-based action. The currently active prediction algorithm is
                <strong>{algorithm}</strong>.
            </div>
            <div class="chip-row">
                <span class="chip">CSV-first workflow</span>
                <span class="chip">Classifier target: condition</span>
                <span class="chip">Current model: {algorithm}</span>
                <span class="chip">Test macro F1: {macro_f1}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(metrics: Dict[str, Any] | None) -> None:
    st.sidebar.title("Platform Status")
    st.sidebar.write("Use the trained artifact to interact with the Food as Medicine MVP.")
    st.sidebar.write(f"Dataset path: `{DEFAULT_DATASET_PATH}`")
    st.sidebar.write(f"Model path: `{MODEL_ARTIFACT_PATH}`")

    if metrics:
        st.sidebar.metric("Algorithm", metrics["selected_model"].replace("_", " ").title())
        st.sidebar.metric("Macro F1", f"{metrics['test_metrics']['macro_f1']:.3f}")
        st.sidebar.metric("Weighted F1", f"{metrics['test_metrics']['weighted_f1']:.3f}")
    else:
        st.sidebar.warning("Training metrics not found. Run `fam-train` or use the Model Training Lab tab.")

    st.sidebar.markdown("---")
    stats = get_dataset_stats()
    if stats.get("exists"):
        st.sidebar.metric("Dataset rows", stats["rows"])
    else:
        st.sidebar.warning("Dataset not found.")

    st.sidebar.caption(
        "Models available: Logistic Regression, Random Forest, Extra Trees, CatBoost, XGBoost, LightGBM. "
        "Best selected by cross-validated macro F1."
    )


# ---------------------------------------------------------------------------
# Tab 1: Patient Studio
# ---------------------------------------------------------------------------

def render_profile_loader() -> None:
    st.markdown("#### Quick-start profiles")
    profile_columns = st.columns(5)
    for column, label in zip(profile_columns[:4], EXAMPLE_PROFILES.keys()):
        if column.button(label, use_container_width=True):
            load_profile(label)
            st.rerun()
    if profile_columns[4].button("Cohort median", use_container_width=True):
        reset_to_defaults()
        st.rerun()


def render_form_panel() -> bool:
    st.markdown("#### Input studio")
    with st.form("single_patient_form"):
        col1, col2, col3 = st.columns(3)
        col1.number_input("Age", min_value=18.0, max_value=95.0, step=1.0, key=state_key("age"))
        col2.number_input("BMI", min_value=10.0, max_value=60.0, step=0.1, key=state_key("bmi"))
        col3.selectbox("Diet Type", options=DIET_OPTIONS, key=state_key("diet_type"))

        col4, col5, col6 = st.columns(3)
        col4.number_input("Faecalibacterium", min_value=0.0, max_value=1.0, step=0.01, key=state_key("faecalibacterium"))
        col5.number_input("Akkermansia", min_value=0.0, max_value=1.0, step=0.01, key=state_key("akkermansia"))
        col6.number_input("Bacteroides", min_value=0.0, max_value=1.0, step=0.01, key=state_key("bacteroides"))

        col7, col8, col9 = st.columns(3)
        col7.number_input("Butyrate", min_value=0.0, max_value=10.0, step=0.1, key=state_key("butyrate"))
        col8.number_input("Acetate", min_value=0.0, max_value=10.0, step=0.1, key=state_key("acetate"))
        col9.number_input("Propionate", min_value=0.0, max_value=10.0, step=0.1, key=state_key("propionate"))

        return st.form_submit_button("Generate health profile", use_container_width=True)


def render_algorithm_panel(metrics: Dict[str, Any] | None) -> None:
    st.markdown("#### Model card")
    selected_model = metrics["selected_model"].replace("_", " ").title() if metrics else "Not trained"
    candidate_summary = []
    if metrics:
        for name, result in metrics["candidate_metrics"].items():
            if "cv_macro_f1_mean" in result:
                candidate_summary.append(f"{name.replace('_', ' ').title()}: {result['cv_macro_f1_mean']:.3f}")

    st.markdown(
        f"""
        <div class="detail-card">
            <div class="detail-title">Prediction algorithm</div>
            <p><strong>{selected_model}</strong> is the active model used for output prediction.</p>
            <p>The training job compares Logistic Regression, Random Forest, Extra Trees, CatBoost, XGBoost, and LightGBM,
            then keeps the candidate with the highest cross-validated macro F1.</p>
            <p><strong>Features used:</strong> {', '.join(FEATURE_COLUMNS)}</p>
            <p><strong>Candidate scores:</strong> {' | '.join(candidate_summary) if candidate_summary else 'Metrics not available yet.'}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_single_patient_tab(model, metrics: Dict[str, Any] | None) -> None:
    render_profile_loader()
    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        submitted = render_form_panel()
    with right:
        render_algorithm_panel(metrics)

    if submitted:
        record = current_record()
        result = predict_records(model, [record])[0]
        risk_profile = build_risk_profile(record, result.probabilities)
        recommendation = build_recommendation(result.predicted_condition, record, risk_profile)
        st.session_state["last_prediction"] = {
            "record": record,
            "predicted_condition": result.predicted_condition,
            "probabilities": result.probabilities,
            "risk_profile": risk_profile,
            "recommendation": recommendation,
        }

    payload = st.session_state.get("last_prediction")
    if not payload:
        st.info("Load a quick-start profile or enter biomarker values, then generate a profile.")
        return

    record = payload["record"]
    probabilities = payload["probabilities"]
    risk_profile: RiskProfile = payload["risk_profile"]
    recommendation = payload["recommendation"]
    medians = get_reference_medians()

    st.markdown("#### Decision passport")
    summary_columns = st.columns(4)
    with summary_columns[0]:
        render_html_metric("Predicted condition", payload["predicted_condition"], "Most likely output class from the trained model.")
    with summary_columns[1]:
        render_html_metric("Gut health score", f"{risk_profile.gut_health_score:.1f}/100", "Composite heuristic score for interaction and trend tracking.")
    with summary_columns[2]:
        render_html_metric("Top confidence", f"{max(probabilities.values()) * 100:.1f}%", "Highest class probability from the current prediction.")
    with summary_columns[3]:
        render_html_metric("Diet profile", str(record["diet_type"]), "Current dietary pattern used as a model feature.")

    risk_columns = st.columns(3)
    with risk_columns[0]:
        render_risk_card("Inflammation risk", risk_profile.inflammation_risk)
    with risk_columns[1]:
        render_risk_card("Dysbiosis risk", risk_profile.dysbiosis_risk)
    with risk_columns[2]:
        render_risk_card("Metabolic risk", risk_profile.metabolic_risk)

    detail_left, detail_right = st.columns([1.05, 0.95], gap="large")
    with detail_left:
        st.markdown("#### Condition probabilities")
        prob_df = pd.DataFrame({
            "Condition": list(probabilities.keys()),
            "Probability": [round(v, 4) for v in probabilities.values()],
        })
        fig = px.bar(prob_df, x="Condition", y="Probability", color="Condition",
                     color_discrete_sequence=["#2d6a4f", "#e76f51", "#e9c46a", "#264653"])
        fig.update_layout(showlegend=False, height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Marker comparison to cohort")
        st.dataframe(build_marker_table(record, medians), use_container_width=True, hide_index=True)

    with detail_right:
        st.markdown("#### Recommendation")
        st.markdown(
            f"""
            <div class="detail-card">
                <div class="detail-title">{recommendation.title}</div>
                <p>{recommendation.summary}</p>
                <p><strong>Why:</strong> {recommendation.rationale}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        focus_column, limit_column = st.columns(2)
        with focus_column:
            st.markdown("**Focus foods**")
            st.dataframe(pd.DataFrame({"items": recommendation.focus_foods}), use_container_width=True, hide_index=True)
        with limit_column:
            st.markdown("**Limit foods**")
            st.dataframe(pd.DataFrame({"items": recommendation.limit_foods}), use_container_width=True, hide_index=True)
        if recommendation.personalized_notes:
            st.markdown("**Personalized notes**")
            st.dataframe(pd.DataFrame({"items": recommendation.personalized_notes}), use_container_width=True, hide_index=True)

    # SHAP drivers for this patient
    _render_patient_shap_drivers(model, record)

    st.markdown("#### Driver summary")
    signal_notes = build_signal_summary(record, medians)
    for note in signal_notes:
        st.markdown(f"- {note}")


def _render_patient_shap_drivers(model, record: Dict[str, Any]) -> None:
    """Show top SHAP-derived drivers for the current patient prediction."""
    try:
        from food_as_medicine.models.explainability import single_patient_top_drivers

        dataset = get_dataset()
        if dataset is None:
            return

        features, _ = split_features_target(dataset)
        patient_df = pd.DataFrame([record])[FEATURE_COLUMNS]

        predicted = model.predict(patient_df)
        labels = list(model.classes_)
        pred_idx = labels.index(predicted[0]) if predicted[0] in labels else 0

        drivers = single_patient_top_drivers(model, features, patient_df, pred_idx, top_n=5)

        st.markdown("#### Top prediction drivers (SHAP)")
        driver_df = pd.DataFrame(drivers)
        driver_df.columns = ["Feature", "SHAP Value", "Direction"]
        st.dataframe(driver_df, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.caption(f"SHAP analysis not available: {exc}")


# ---------------------------------------------------------------------------
# Tab 2: Batch Scoring
# ---------------------------------------------------------------------------

def render_batch_tab(model) -> None:
    st.markdown("#### Batch cohort scoring")
    st.write("Upload a CSV with the same feature schema to score multiple rows, preview the output, and download an enriched file.")
    upload = st.file_uploader("Upload a CSV for batch prediction", type=["csv"])
    if upload is None:
        st.caption("Required columns: age, bmi, diet_type, faecalibacterium, akkermansia, bacteroides, butyrate, acetate, propionate.")
        return

    try:
        dataframe = pd.read_csv(upload)
        output = predict_dataframe(model, dataframe)
    except Exception as exc:
        st.error(f"Unable to score the uploaded CSV: {exc}")
        return

    summary_columns = st.columns(3)
    summary_columns[0].metric("Rows scored", int(len(output)))
    summary_columns[1].metric("Average gut health score", f"{output['gut_health_score'].mean():.1f}")
    summary_columns[2].metric("Most frequent condition", output["predicted_condition"].value_counts().idxmax())

    cond_counts = output["predicted_condition"].value_counts().reset_index()
    cond_counts.columns = ["Condition", "Count"]
    fig = px.bar(cond_counts, x="Condition", y="Count", color="Condition",
                 color_discrete_sequence=["#2d6a4f", "#e76f51", "#e9c46a", "#264653"])
    fig.update_layout(showlegend=False, height=300, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(output, use_container_width=True)

    buffer = io.StringIO()
    output.to_csv(buffer, index=False)
    st.download_button(label="Download scored CSV", data=buffer.getvalue(),
                       file_name="food_as_medicine_predictions.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# Tab 3: Model Card
# ---------------------------------------------------------------------------

def render_model_tab(metrics: Dict[str, Any] | None) -> None:
    st.markdown("#### Model and recommendation logic")
    if not metrics:
        st.warning("Metrics artifact not found. Train the model first to populate this tab.")
        return

    left, right = st.columns([0.9, 1.1], gap="large")
    with left:
        render_html_metric("Active algorithm", metrics["selected_model"].replace("_", " ").title(),
                           "Selected from multiple candidates using cross-validated macro F1.")
        render_html_metric("Macro F1", f"{metrics['test_metrics']['macro_f1']:.3f}",
                           "Measured on the held-out test split after model selection.")
        render_html_metric("Weighted F1", f"{metrics['test_metrics']['weighted_f1']:.3f}",
                           "Weighted by class support to reflect overall classification stability.")
        if "roc_auc_macro" in metrics.get("test_metrics", {}):
            render_html_metric("ROC-AUC (macro)", f"{metrics['test_metrics']['roc_auc_macro']:.3f}",
                               "One-vs-rest macro average of area under the ROC curve.")

    with right:
        st.markdown(
            """
            <div class="detail-card">
                <div class="detail-title">How output prediction works</div>
                <p>The training pipeline standardizes numeric biomarker inputs, one-hot encodes the diet category,
                and evaluates six tabular classifiers: Logistic Regression, Random Forest, Extra Trees,
                CatBoost, XGBoost, and LightGBM.</p>
                <p>The final deployed predictor is whichever candidate delivers the strongest cross-validated macro F1.</p>
                <p>After prediction, the app adds a heuristic gut health score, three risk indicators, and a rule-based
                dietary recommendation layer.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Candidate model comparison")
    comparison = []
    for model_name, result in metrics["candidate_metrics"].items():
        if "cv_macro_f1_mean" not in result:
            continue
        row = {
            "model": model_name.replace("_", " ").title(),
            "cv_macro_f1_mean": round(result["cv_macro_f1_mean"], 4),
            "cv_weighted_f1_mean": round(result["cv_weighted_f1_mean"], 4),
        }
        comparison.append(row)

    comp_df = pd.DataFrame(comparison)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    if len(comp_df) > 1:
        fig = px.bar(comp_df, x="model", y=["cv_macro_f1_mean", "cv_weighted_f1_mean"],
                     barmode="group", labels={"value": "F1 Score", "model": "Model"},
                     color_discrete_sequence=["#2d6a4f", "#e9c46a"])
        fig.update_layout(height=350, margin=dict(t=10, b=10), legend_title_text="Metric")
        st.plotly_chart(fig, use_container_width=True)

    # ROC-AUC per class
    if "roc_auc_per_class" in metrics.get("test_metrics", {}):
        st.markdown("#### ROC-AUC per class")
        roc_data = metrics["test_metrics"]["roc_auc_per_class"]
        roc_df = pd.DataFrame({"Class": list(roc_data.keys()), "ROC-AUC": list(roc_data.values())})
        fig = px.bar(roc_df, x="Class", y="ROC-AUC", color="Class",
                     color_discrete_sequence=["#2d6a4f", "#e76f51", "#e9c46a", "#264653"])
        fig.update_layout(showlegend=False, height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Recommendation mapping")
    rules_frame = pd.DataFrame([
        {"condition": "Inflammation Risk", "intervention": "High fiber and prebiotic-focused plan"},
        {"condition": "Metabolic Syndrome", "intervention": "Lower-carb pattern with Akkermansia support"},
        {"condition": "Gut Dysbiosis", "intervention": "Diversity-focused microbiome restoration"},
        {"condition": "Healthy", "intervention": "Maintenance and prevention guidance"},
    ])
    st.dataframe(rules_frame, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Tab 4: Model Training Lab
# ---------------------------------------------------------------------------

def render_training_lab_tab() -> None:
    st.markdown("#### Model Training Lab")
    st.write("Train or retrain the condition classifier directly from this interface.")

    st.markdown("##### Select models to train")
    all_models = ["logistic_regression", "random_forest", "extra_trees", "catboost", "xgboost", "lightgbm"]
    model_labels = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "extra_trees": "Extra Trees",
        "catboost": "CatBoost",
        "xgboost": "XGBoost",
        "lightgbm": "LightGBM",
    }

    cols = st.columns(3)
    selected_models = []
    for i, model_key in enumerate(all_models):
        with cols[i % 3]:
            if st.checkbox(model_labels[model_key], value=True, key=f"train_cb_{model_key}"):
                selected_models.append(model_key)

    st.markdown("##### Dataset")
    dataset_source = st.radio("Dataset source", ["Default dataset", "Upload CSV"], horizontal=True)
    upload = None
    if dataset_source == "Upload CSV":
        upload = st.file_uploader("Upload training CSV", type=["csv"], key="training_upload")

    if st.button("Train models", type="primary", use_container_width=True):
        if not selected_models:
            st.error("Select at least one model to train.")
            return

        with st.spinner("Training in progress..."):
            try:
                from food_as_medicine.models.pipeline import build_candidate_model_specs, build_model_pipeline
                from food_as_medicine.models.evaluate import evaluate_classifier
                from food_as_medicine.data.loader import load_dataset as _load_dataset, split_features_target as _split
                from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
                from food_as_medicine.config import CV_FOLDS, RANDOM_SEED, TEST_SIZE
                import warnings

                # Load dataset
                if upload is not None:
                    dataset_df = pd.read_csv(upload)
                    from food_as_medicine.data.validate import clean_dataframe
                    dataset_df = clean_dataframe(dataset_df, require_target=True)
                else:
                    dataset_df = _load_dataset(DEFAULT_DATASET_PATH, require_target=True)

                features, target = _split(dataset_df)
                labels = sorted(target.unique().tolist())

                X_train, X_test, y_train, y_test = train_test_split(
                    features, target, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=target,
                )

                all_specs = build_candidate_model_specs()
                specs_to_train = [s for s in all_specs if s.name in selected_models]

                progress_bar = st.progress(0)
                candidate_metrics = {}
                timings = {}
                best_spec = None
                best_macro_f1 = float("-inf")

                for i, spec in enumerate(specs_to_train):
                    st.text(f"Training {model_labels.get(spec.name, spec.name)}...")
                    start_time = time.time()

                    try:
                        pipeline = build_model_pipeline(spec.estimator)
                        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            scores = cross_validate(
                                pipeline, X_train, y_train, cv=cv,
                                scoring={"macro_f1": "f1_macro", "weighted_f1": "f1_weighted"},
                                n_jobs=1,
                            )
                        metrics = {
                            "cv_macro_f1_mean": float(scores["test_macro_f1"].mean()),
                            "cv_macro_f1_std": float(scores["test_macro_f1"].std()),
                            "cv_weighted_f1_mean": float(scores["test_weighted_f1"].mean()),
                            "cv_weighted_f1_std": float(scores["test_weighted_f1"].std()),
                        }
                        candidate_metrics[spec.name] = metrics
                        elapsed = time.time() - start_time
                        timings[spec.name] = round(elapsed, 2)

                        if metrics["cv_macro_f1_mean"] > best_macro_f1:
                            best_spec = spec
                            best_macro_f1 = metrics["cv_macro_f1_mean"]
                    except Exception as exc:
                        candidate_metrics[spec.name] = {"error": str(exc)}
                        timings[spec.name] = 0

                    progress_bar.progress((i + 1) / len(specs_to_train))

                if best_spec is None:
                    st.error("No model was successfully trained.")
                    return

                # Fit the winner on full training set and evaluate on test
                st.text(f"Fitting final model: {model_labels.get(best_spec.name, best_spec.name)}...")
                best_pipeline = build_model_pipeline(best_spec.estimator)
                best_pipeline.fit(X_train, y_train)
                test_metrics = evaluate_classifier(best_pipeline, X_test, y_test, labels=labels)
                test_metrics["selected_model"] = best_spec.name

                # Save artifacts
                import joblib
                from datetime import datetime, timezone
                ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
                joblib.dump(best_pipeline, MODEL_ARTIFACT_PATH)

                metrics_payload = {
                    "selected_model": best_spec.name,
                    "dataset_path": str(DEFAULT_DATASET_PATH),
                    "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                    "feature_columns": FEATURE_COLUMNS,
                    "target_column": "condition",
                    "training_rows": int(len(X_train)),
                    "test_rows": int(len(X_test)),
                    "label_distribution": target.value_counts().sort_index().to_dict(),
                    "candidate_metrics": candidate_metrics,
                    "test_metrics": test_metrics,
                    "training_timings": timings,
                }
                with METRICS_ARTIFACT_PATH.open("w", encoding="utf-8") as handle:
                    json.dump(metrics_payload, handle, indent=2)

                # Clear caches so dashboard picks up new model
                get_model.clear()
                get_model_metrics.clear()
                get_dataset.clear()

                st.success(f"Training complete! Winner: **{model_labels.get(best_spec.name, best_spec.name)}** "
                           f"(macro F1: {best_macro_f1:.4f})")

                # Show results
                st.markdown("##### Candidate comparison")
                comp_rows = []
                for name, result in candidate_metrics.items():
                    if "cv_macro_f1_mean" in result:
                        comp_rows.append({
                            "Model": model_labels.get(name, name),
                            "CV Macro F1": round(result["cv_macro_f1_mean"], 4),
                            "CV Weighted F1": round(result["cv_weighted_f1_mean"], 4),
                            "Time (s)": timings.get(name, ""),
                            "Winner": "✅" if name == best_spec.name else "",
                        })
                st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

                st.markdown("##### Test set metrics")
                test_cols = st.columns(4)
                test_cols[0].metric("Macro F1", f"{test_metrics['macro_f1']:.4f}")
                test_cols[1].metric("Weighted F1", f"{test_metrics['weighted_f1']:.4f}")
                test_cols[2].metric("Macro Precision", f"{test_metrics['macro_precision']:.4f}")
                test_cols[3].metric("Macro Recall", f"{test_metrics['macro_recall']:.4f}")

            except Exception as exc:
                st.error(f"Training failed: {exc}")
                import traceback
                st.code(traceback.format_exc())


# ---------------------------------------------------------------------------
# Tab 5: Model Evaluation
# ---------------------------------------------------------------------------

def render_evaluation_tab(metrics: Dict[str, Any] | None) -> None:
    st.markdown("#### Model Evaluation")
    if not metrics:
        st.warning("No metrics found. Train a model first using the Model Training Lab.")
        return

    test = metrics["test_metrics"]
    labels = test.get("labels", [])

    # Key metrics row
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Macro F1", f"{test['macro_f1']:.4f}")
    kpi_cols[1].metric("Weighted F1", f"{test['weighted_f1']:.4f}")
    kpi_cols[2].metric("Precision (macro)", f"{test['macro_precision']:.4f}")
    kpi_cols[3].metric("Recall (macro)", f"{test['macro_recall']:.4f}")

    # Confusion matrix
    st.markdown("##### Confusion matrix")
    cm = test.get("confusion_matrix", [])
    if cm and labels:
        cm_array = np.array(cm)
        fig = px.imshow(
            cm_array, x=labels, y=labels, text_auto=True,
            color_continuous_scale="Greens",
            labels=dict(x="Predicted", y="Actual", color="Count"),
        )
        fig.update_layout(height=400, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # Per-class metrics
    st.markdown("##### Per-class performance")
    report = test.get("classification_report", {})
    per_class_rows = []
    for lbl in labels:
        if lbl in report:
            per_class_rows.append({
                "Class": lbl,
                "Precision": round(report[lbl]["precision"], 4),
                "Recall": round(report[lbl]["recall"], 4),
                "F1-Score": round(report[lbl]["f1-score"], 4),
                "Support": int(report[lbl]["support"]),
            })
    if per_class_rows:
        pc_df = pd.DataFrame(per_class_rows)
        st.dataframe(pc_df, use_container_width=True, hide_index=True)

        fig = px.bar(pc_df, x="Class", y=["Precision", "Recall", "F1-Score"],
                     barmode="group", color_discrete_sequence=["#2d6a4f", "#e9c46a", "#e76f51"])
        fig.update_layout(height=350, margin=dict(t=10, b=10), legend_title_text="Metric")
        st.plotly_chart(fig, use_container_width=True)

    # ROC-AUC per class
    if "roc_auc_per_class" in test:
        st.markdown("##### ROC-AUC per class")
        roc_data = test["roc_auc_per_class"]
        roc_df = pd.DataFrame({"Class": list(roc_data.keys()), "ROC-AUC": list(roc_data.values())})
        st.dataframe(roc_df, use_container_width=True, hide_index=True)

        fig = px.bar(roc_df, x="Class", y="ROC-AUC", color="Class",
                     color_discrete_sequence=["#2d6a4f", "#e76f51", "#e9c46a", "#264653"])
        fig.update_layout(showlegend=False, height=300, margin=dict(t=10, b=10),
                          yaxis=dict(range=[0, 1]))
        st.plotly_chart(fig, use_container_width=True)

        if "roc_auc_macro" in test:
            st.metric("Macro ROC-AUC", f"{test['roc_auc_macro']:.4f}")

    # Confidence distribution
    st.markdown("##### Prediction confidence")
    if "mean_confidence" in test:
        st.metric("Mean confidence", f"{test['mean_confidence']:.4f}")

    # Training timings
    timings = metrics.get("training_timings", {})
    if timings:
        st.markdown("##### Training duration per model")
        timing_df = pd.DataFrame({
            "Model": [k.replace("_", " ").title() for k in timings.keys()],
            "Seconds": list(timings.values()),
        })
        fig = px.bar(timing_df, x="Model", y="Seconds", color="Model",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(showlegend=False, height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 6: SHAP Explainability
# ---------------------------------------------------------------------------

def render_shap_tab(model) -> None:
    st.markdown("#### SHAP Explainability")
    st.write("Understand which features drive the model's predictions using SHAP (SHapley Additive exPlanations).")

    dataset = get_dataset()
    if dataset is None:
        st.warning("Dataset not loaded. Cannot compute SHAP values.")
        return

    try:
        from food_as_medicine.models.explainability import compute_global_importance
        features, _ = split_features_target(dataset)

        with st.spinner("Computing SHAP global feature importance (this may take a moment)..."):
            importance_df = compute_global_importance(model, features, sample_size=200)

        st.markdown("##### Global feature importance")
        st.write("Mean absolute SHAP value across a sample of the training set. Higher values mean the feature has more influence on predictions.")

        fig = px.bar(importance_df, x="mean_abs_shap", y="feature", orientation="h",
                     color="mean_abs_shap", color_continuous_scale="Greens",
                     labels={"mean_abs_shap": "Mean |SHAP|", "feature": "Feature"})
        fig.update_layout(
            height=max(300, len(importance_df) * 30),
            margin=dict(t=10, b=10),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(importance_df, use_container_width=True, hide_index=True)

        # Per-patient analysis
        st.markdown("##### Single-patient SHAP analysis")
        st.write("Enter a patient profile above (in the Patient Studio tab) and the SHAP drivers will appear there.")
        st.info("The top prediction drivers for the current patient are shown in the Patient Studio tab below the recommendation section.")

    except Exception as exc:
        st.error(f"SHAP computation failed: {exc}")
        import traceback
        st.code(traceback.format_exc())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    inject_styles()
    bootstrap_form_state()
    metrics = get_model_metrics()

    model_available = MODEL_ARTIFACT_PATH.exists()

    render_sidebar(metrics)
    render_hero(metrics)

    if model_available:
        model = get_model()
        tabs = st.tabs([
            "🧑‍⚕️ Patient Studio",
            "📋 Batch Scoring",
            "📑 Model Card",
            "🔬 Model Training Lab",
            "📊 Model Evaluation",
            "🧬 SHAP Explainability",
        ])
        with tabs[0]:
            render_single_patient_tab(model, metrics)
        with tabs[1]:
            render_batch_tab(model)
        with tabs[2]:
            render_model_tab(metrics)
        with tabs[3]:
            render_training_lab_tab()
        with tabs[4]:
            render_evaluation_tab(metrics)
        with tabs[5]:
            render_shap_tab(model)
    else:
        st.warning("No trained model found. Use the Model Training Lab below to train your first model.")
        tabs = st.tabs(["🔬 Model Training Lab"])
        with tabs[0]:
            render_training_lab_tab()


if __name__ == "__main__":
    main()
