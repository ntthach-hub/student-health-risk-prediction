"""Streamlit Live Demo — Student Health Risk Prediction (CatBoost + Exact TreeSHAP).

Interactive app allowing users to enter lifestyle & health metrics — or leave any
field blank to trigger the MNAR (`_is_missing`) signal discovered during EDA —
and inspect the 3-class risk probabilities plus a real-time local TreeSHAP
waterfall explanation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features import (
    CLASS_NAMES,
    FEATURE_COLUMNS,
    FEATURE_DISPLAY_NAMES,
)
from src.predict import HealthRiskPredictor

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGES_DIR = PROJECT_ROOT / "docs" / "images"

MISSING_OPTION = "— Not reported (Leave blank → _is_missing = 1) —"

CLASS_META = {
    "fit": {
        "label": "FIT (Low Risk)",
        "color": "#10B981",
        "bg": "#ECFDF5",
        "border": "#6EE7B7",
        "summary": "Lifestyle and health indicators align strongly with a healthy student profile.",
    },
    "at-risk": {
        "label": "AT-RISK (Moderate Risk)",
        "color": "#D97706",
        "bg": "#FFFBEB",
        "border": "#FCD34D",
        "summary": "Several lifestyle signals suggest preventive coaching on sleep, stress, or activity.",
    },
    "unhealthy": {
        "label": "UNHEALTHY (High Risk)",
        "color": "#DC2626",
        "bg": "#FEF2F2",
        "border": "#FCA5A5",
        "summary": "High-risk profile detected — prioritized for proactive student wellness outreach.",
    },
}

PRESETS: dict[str, dict[str, Any]] = {
    "fit": {
        "sleep_duration": 8.2,
        "heart_rate": 64.0,
        "bmi": 21.4,
        "calorie_expenditure": 2650.0,
        "step_count": 12400.0,
        "exercise_duration": 55.0,
        "water_intake": 2.8,
        "stress_level": "low",
        "sleep_quality": "good",
        "physical_activity_level": "active",
        "diet_type": "balanced",
        "smoking_alcohol": "no",
        "gender": "female",
    },
    "unhealthy_mnar": {
        "sleep_duration": 4.4,
        "heart_rate": 89.0,
        "bmi": 29.8,
        "calorie_expenditure": 1520.0,
        "step_count": 2400.0,
        "exercise_duration": 8.0,
        "water_intake": 1.1,
        "stress_level": None,       # Left blank -> stress_level_is_missing = 1!
        "sleep_quality": None,      # Left blank -> sleep_quality_is_missing = 1!
        "physical_activity_level": "sedentary",
        "diet_type": "non-veg",
        "smoking_alcohol": "yes",
        "gender": "male",
    },
    "at_risk": {
        "sleep_duration": 6.4,
        "heart_rate": 76.0,
        "bmi": 24.5,
        "calorie_expenditure": 2150.0,
        "step_count": 7200.0,
        "exercise_duration": 30.0,
        "water_intake": 2.0,
        "stress_level": "medium",
        "sleep_quality": "average",
        "physical_activity_level": "moderate",
        "diet_type": "veg",
        "smoking_alcohol": "occasional",
        "gender": "male",
    },
    "blank_mnar": {
        "sleep_duration": None,
        "heart_rate": 78.0,
        "bmi": 26.0,
        "calorie_expenditure": None,
        "step_count": 5000.0,
        "exercise_duration": 20.0,
        "water_intake": None,
        "stress_level": None,
        "sleep_quality": None,
        "physical_activity_level": None,
        "diet_type": None,
        "smoking_alcohol": None,
        "gender": None,
    },
}


@st.cache_resource(show_spinner="Loading trained CatBoost model...")
def get_predictor() -> HealthRiskPredictor:
    return HealthRiskPredictor()


def apply_preset(preset_key: str) -> None:
    """Write preset values directly into Streamlit session_state widget keys."""
    p = PRESETS[preset_key]
    for field, val in p.items():
        if field in (
            "stress_level",
            "sleep_quality",
            "physical_activity_level",
            "diet_type",
            "smoking_alcohol",
            "gender",
        ):
            st.session_state[f"in_{field}"] = MISSING_OPTION if val is None else val
        else:
            st.session_state[f"in_{field}"] = val


def init_session_state() -> None:
    if "in_sleep_duration" not in st.session_state:
        apply_preset("unhealthy_mnar")


def build_probability_chart(probabilities: dict[str, float]) -> go.Figure:
    classes = ["fit", "at-risk", "unhealthy"]
    labels = ["Fit", "At-Risk", "Unhealthy"]
    probs_pct = [probabilities[c] * 100 for c in classes]
    colors = [CLASS_META[c]["color"] for c in classes]

    fig = go.Figure(
        go.Bar(
            x=probs_pct,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in probs_pct],
            textposition="outside",
            textfont=dict(size=13, color="#0F172A"),
        )
    )
    fig.update_layout(
        xaxis=dict(range=[0, 114], title="Predicted Probability (%)", showgrid=True, gridcolor="#E2E8F0"),
        yaxis=dict(autorange="reversed"),
        height=210,
        margin=dict(l=10, r=35, t=10, b=35),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    return fig


def build_local_shap_waterfall(
    shap_dict: dict[str, float],
    base_val: float,
    raw_profile: dict[str, Any],
    engineered: dict[str, float],
    target_class: str,
    top_k: int = 8,
) -> go.Figure:
    """Interactive Plotly waterfall showing exact TreeSHAP contributions for one student."""
    ranked = sorted(FEATURE_COLUMNS, key=lambda f: abs(shap_dict[f]), reverse=True)
    top_feats = ranked[:top_k]
    other_feats = ranked[top_k:]

    y_labels = []
    values = []
    measures = []
    text_labels = []

    # Start from Base Value E[f(x)]
    y_labels.append("Base Value E[f(x)]")
    values.append(base_val)
    measures.append("absolute")
    text_labels.append(f"{base_val:.2f}")

    # Remaining features grouped
    other_sum = sum(shap_dict[f] for f in other_feats)
    y_labels.append(f"Other {len(other_feats)} features")
    values.append(other_sum)
    measures.append("relative")
    text_labels.append(f"{other_sum:+.2f}")

    # Top-K features ordered smallest-to-largest |SHAP| so largest is near final total
    for feat in reversed(top_feats):
        disp = FEATURE_DISPLAY_NAMES.get(feat, feat)
        if feat.endswith("_is_missing"):
            val_tag = "MISSING (1)" if int(engineered[feat]) == 1 else "reported (0)"
        elif feat in raw_profile and raw_profile[feat] is None:
            val_tag = f"imputed={engineered[feat]:.1f}"
        elif feat in ("stress_level", "sleep_quality", "physical_activity_level"):
            val_tag = f"{raw_profile.get(feat, engineered[feat])}"
        elif feat.startswith(("diet_type_", "smoking_alcohol_", "gender_")):
            val_tag = "Yes" if int(engineered[feat]) == 1 else "No"
        else:
            val_tag = f"{engineered[feat]:.1f}"

        sv = shap_dict[feat]
        y_labels.append(f"{disp} ({val_tag})")
        values.append(sv)
        measures.append("relative")
        text_labels.append(f"{sv:+.2f}")

    final_val = base_val + sum(shap_dict.values())
    y_labels.append(f"Final Log-Odds f(x)")
    values.append(0.0)
    measures.append("total")
    text_labels.append(f"{final_val:.2f}")

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures,
            y=y_labels,
            x=values,
            text=text_labels,
            textposition="outside",
            connector=dict(line=dict(color="#94A3B8", width=1, dash="dot")),
            increasing=dict(marker=dict(color="#FF0051")),
            decreasing=dict(marker=dict(color="#008BFB")),
            totals=dict(marker=dict(color="#334155")),
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Exact TreeSHAP Waterfall for '{target_class}' Class (Red = pushes toward, Blue = pushes away)",
            font=dict(size=13.5),
        ),
        xaxis=dict(title="Log-Odds Impact (TreeSHAP)", showgrid=True, gridcolor="#E2E8F0", zeroline=True, zerolinecolor="#64748B"),
        yaxis=dict(automargin=True),
        height=430,
        margin=dict(l=10, r=55, t=42, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
    )
    return fig


def render_plain_english_summary(result_dict: dict[str, Any], pred_class: str) -> None:
    """Translate top SHAP factors into concise, non-technical bullets."""
    drivers = result_dict["top_drivers"]
    pos = [d for d in drivers if d["shap_value"] > 0][:3]
    neg = [d for d in drivers if d["shap_value"] < 0][:2]

    st.markdown(f"**Plain-English Explanation (Why `{pred_class}`?):**")
    if pos:
        items = []
        for d in pos:
            if d["feature"].endswith("_is_missing") and int(d["value"]) == 1:
                base_col = d["feature"].replace("_is_missing", "").replace("_", " ")
                items.append(
                    f"**Skipped `{base_col}` field** (`_is_missing = 1`, SHAP `{d['shap_value']:+.2f}`) — "
                    "non-response on this self-reported question strongly shifts the prediction."
                )
            else:
                items.append(
                    f"**{d['display_name']}** (SHAP `{d['shap_value']:+.2f}`) pushes the prediction toward `{pred_class}`."
                )
        for line in items:
            st.markdown(f"- 🔴 {line}")

    if neg:
        for d in neg:
            st.markdown(
                f"- 🔵 **{d['display_name']}** (SHAP `{d['shap_value']:+.2f}`) pulls against `{pred_class}`."
            )


def main() -> None:
    st.set_page_config(
        page_title="Student Health Risk Predictor — CatBoost + SHAP",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()

    st.markdown(
        """
        <style>
        .risk-card {
            padding: 1.1rem 1.25rem;
            border-radius: 12px;
            border: 1.5px solid;
            margin-bottom: 0.75rem;
        }
        .metric-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            margin-right: 0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Header
    st.title("🩺 Student Health Risk Prediction & SHAP Explainability")
    st.markdown(
        '<span class="metric-pill">Kaggle Playground S6E7</span>'
        '<span class="metric-pill">Public LB: 0.94984 Balanced Accuracy</span>'
        '<span class="metric-pill">5-Fold CV: 0.94930</span>'
        '<span class="metric-pill">CatBoost + MNAR Flags + TreeSHAP</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Leave ANY field empty or set it to 'Not reported' to see how Missing-Not-At-Random (MNAR) "
        "`_is_missing` flags (+3.75 pts CV boost) influence the prediction in real time."
    )

    predictor = get_predictor()

    # Sidebar: Presets & Model Card
    with st.sidebar:
        st.header("⚡ Quick Test Profiles")
        st.caption("Click a preset to see how lifestyle signals and missing survey answers affect risk:")
        if st.button("🔴 High-Risk + Skipped Survey (MNAR)", width="stretch"):
            apply_preset("unhealthy_mnar")
            st.rerun()
        if st.button("🟢 Healthy Student (Fit)", width="stretch"):
            apply_preset("fit")
            st.rerun()
        if st.button("🟡 Moderate Student (At-Risk)", width="stretch"):
            apply_preset("at_risk")
            st.rerun()
        if st.button("⬜ Mostly Blank (Test MNAR Flags)", width="stretch"):
            apply_preset("blank_mnar")
            st.rerun()

        st.divider()
        st.subheader("📊 Model Summary")
        st.markdown(
            """
            - **Model:** Tuned `CatBoostClassifier` (`depth=8`, `lr=0.03`, `auto_class_weights='Balanced'`)
            - **Training Data:** 690,088 students (13 raw features → 29 engineered features)
            - **Class Balance:** `at-risk` 85.9% · `unhealthy` 8.4% · `fit` 5.8%
            - **Explainability:** Exact C++ TreeSHAP computed live per prediction
            """
        )
        st.info(
            "💡 **Why allow blank fields?** Self-reported fields like `stress_level` (12% missing) "
            "and `sleep_duration` (11% missing) follow an MNAR pattern — skipping them is itself a "
            "high-signal health risk indicator."
        )

    tab_demo, tab_insights = st.tabs(
        ["🔮 Live Predictor & Local SHAP", "📈 Global SHAP & Model Evaluation"]
    )

    with tab_demo:
        col_form, col_result = st.columns([1.05, 1.25], gap="large")

        with col_form:
            st.subheader("Student Profile Inputs")
            st.caption("Clear any number box or select 'Not reported' to trigger its `_is_missing = 1` flag.")

            with st.expander("😴 Sleep & Mental Stress (Top MNAR Signals)", expanded=True):
                c1, c2 = st.columns(2)
                sleep_duration = c1.number_input(
                    "Sleep Duration (hours/night)",
                    min_value=3.0,
                    max_value=12.0,
                    step=0.1,
                    format="%.1f",
                    placeholder="Empty → _is_missing=1",
                    key="in_sleep_duration",
                )
                stress_sel = c2.selectbox(
                    "Stress Level",
                    options=[MISSING_OPTION, "low", "medium", "high"],
                    key="in_stress_level",
                )
                sleep_qual_sel = st.selectbox(
                    "Sleep Quality",
                    options=[MISSING_OPTION, "poor", "average", "good"],
                    key="in_sleep_quality",
                )

            with st.expander("❤️ Vitals & Nutrition", expanded=True):
                c1, c2 = st.columns(2)
                bmi = c1.number_input(
                    "BMI (kg/m²)",
                    min_value=14.0,
                    max_value=45.0,
                    step=0.1,
                    format="%.1f",
                    placeholder="Empty → _is_missing=1",
                    key="in_bmi",
                )
                heart_rate = c2.number_input(
                    "Resting Heart Rate (bpm)",
                    min_value=45.0,
                    max_value=120.0,
                    step=1.0,
                    format="%.1f",
                    placeholder="Empty → _is_missing=1",
                    key="in_heart_rate",
                )
                water_intake = c1.number_input(
                    "Water Intake (L/day)",
                    min_value=0.3,
                    max_value=6.0,
                    step=0.1,
                    format="%.1f",
                    placeholder="Empty → _is_missing=1",
                    key="in_water_intake",
                )
                calorie_expenditure = c2.number_input(
                    "Calorie Expenditure (kcal/day)",
                    min_value=1000.0,
                    max_value=4000.0,
                    step=50.0,
                    format="%.0f",
                    placeholder="Empty → _is_missing=1",
                    key="in_calorie_expenditure",
                )
                diet_sel = st.selectbox(
                    "Diet Type",
                    options=[MISSING_OPTION, "balanced", "veg", "non-veg"],
                    key="in_diet_type",
                )

            with st.expander("🏃 Activity & Demographics", expanded=True):
                c1, c2 = st.columns(2)
                step_count = c1.number_input(
                    "Daily Step Count",
                    min_value=0.0,
                    max_value=25000.0,
                    step=250.0,
                    format="%.0f",
                    placeholder="Empty → _is_missing=1",
                    key="in_step_count",
                )
                exercise_duration = c2.number_input(
                    "Exercise Duration (min/day)",
                    min_value=0.0,
                    max_value=150.0,
                    step=5.0,
                    format="%.0f",
                    placeholder="Empty → _is_missing=1",
                    key="in_exercise_duration",
                )
                activity_sel = c1.selectbox(
                    "Physical Activity Level",
                    options=[MISSING_OPTION, "sedentary", "moderate", "active"],
                    key="in_physical_activity_level",
                )
                smoking_sel = c2.selectbox(
                    "Smoking / Alcohol",
                    options=[MISSING_OPTION, "no", "occasional", "yes"],
                    key="in_smoking_alcohol",
                )
                gender_sel = st.selectbox(
                    "Gender",
                    options=[MISSING_OPTION, "female", "male", "other"],
                    key="in_gender",
                )

        raw_profile: dict[str, Any] = {
            "sleep_duration": sleep_duration,
            "heart_rate": heart_rate,
            "bmi": bmi,
            "calorie_expenditure": calorie_expenditure,
            "step_count": step_count,
            "exercise_duration": exercise_duration,
            "water_intake": water_intake,
            "stress_level": None if stress_sel == MISSING_OPTION else stress_sel,
            "sleep_quality": None if sleep_qual_sel == MISSING_OPTION else sleep_qual_sel,
            "physical_activity_level": None if activity_sel == MISSING_OPTION else activity_sel,
            "diet_type": None if diet_sel == MISSING_OPTION else diet_sel,
            "smoking_alcohol": None if smoking_sel == MISSING_OPTION else smoking_sel,
            "gender": None if gender_sel == MISSING_OPTION else gender_sel,
        }

        result = predictor.predict_one(raw_profile, top_k=10)
        pred_cls = result.predicted_class
        meta = CLASS_META[pred_cls]
        conf = result.probabilities[pred_cls] * 100

        with col_result:
            st.subheader("Prediction & Local TreeSHAP Explanation")

            # Highlighted Prediction Card
            st.markdown(
                f"""
                <div class="risk-card" style="background:{meta['bg']}; border-color:{meta['border']};">
                    <div style="font-size:0.85rem; color:#475569; font-weight:600; text-transform:uppercase;">
                        Predicted Health Condition
                    </div>
                    <div style="font-size:1.75rem; font-weight:800; color:{meta['color']}; margin:0.15rem 0;">
                        {meta['label']} &nbsp;·&nbsp; {conf:.1f}% confidence
                    </div>
                    <div style="font-size:0.93rem; color:#334155;">
                        {meta['summary']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Active MNAR flags status
            if result.missing_features:
                flags_str = ", ".join(f"`{c}_is_missing=1`" for c in result.missing_features)
                st.warning(
                    f"**MNAR Flags Active ({len(result.missing_features)}/13):** {flags_str} "
                    "(imputed with training median/mode after flagging)."
                )
            else:
                st.success("**All 13 fields reported** — all `_is_missing` flags are `0`.")

            # 3-Class Probabilities
            st.plotly_chart(
                build_probability_chart(result.probabilities),
                width="stretch",
                config={"displayModeBar": False},
            )

            # Class selector for Local SHAP Waterfall
            explain_class = st.radio(
                "Inspect Local SHAP Waterfall for class:",
                options=CLASS_NAMES,
                index=result.predicted_class_idx,
                horizontal=True,
            )

            st.plotly_chart(
                build_local_shap_waterfall(
                    shap_dict=result.shap_values[explain_class],
                    base_val=result.base_values[explain_class],
                    raw_profile=raw_profile,
                    engineered=result.engineered_features,
                    target_class=explain_class,
                    top_k=8,
                ),
                width="stretch",
                config={"displayModeBar": False},
            )

            render_plain_english_summary(result.to_dict(), pred_cls)

    with tab_insights:
        st.subheader("Model Progression — Disciplined Iteration (+9.1 pts Balanced Accuracy)")
        prog_df = pd.DataFrame(
            [
                {"Stage": "1. Baseline preprocessing (unweighted)", "5-Fold CV Balanced Acc": "0.859", "Public LB": "—", "Key Finding": "Majority class (`at-risk` 85.9%) dominated plain accuracy"},
                {"Stage": "2. + Balanced class weights (CatBoost)", "5-Fold CV Balanced Acc": "0.9086", "Public LB": "0.9059", "Key Finding": "Beat RF+LGBM+CB ensemble (correlated tree errors)"},
                {"Stage": "3. + Top-3 MNAR `_is_missing` flags", "5-Fold CV Balanced Acc": "0.9461", "Public LB": "—", "Key Finding": "+3.75 pts jump; minority recall 0.70 → 0.95"},
                {"Stage": "4. + All 13 MNAR `_is_missing` flags", "5-Fold CV Balanced Acc": "0.9492", "Public LB": "—", "Key Finding": "Beat all manual interaction & BMI-bucket features"},
                {"Stage": "5. + Light hyperparameter tuning (`depth=8, lr=0.03`)", "5-Fold CV Balanced Acc": "0.94930", "Public LB": "0.949", "Key Finding": "Tight CV-LB gap (0.0003) confirms zero leakage"},
                {"Stage": "6. + 3-Seed Probability Averaging (Final)", "5-Fold CV Balanced Acc": "—", "Public LB": "0.94984", "Key Finding": "Lower variance; cross-family ensemble ruled out"},
            ]
        )
        st.dataframe(prog_df, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Global SHAP Explainability (All 3 Classes + Unhealthy Beeswarm)")
        shap_global_img = IMAGES_DIR / "shap_summary_global.png"
        if shap_global_img.exists():
            st.image(str(shap_global_img), width="stretch")
        else:
            st.info("Run `python -m src.explain` to generate `docs/images/shap_summary_global.png`.")

        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            st.subheader("5-Fold OOF Confusion Matrix")
            cm_img = IMAGES_DIR / "confusion_matrix.png"
            if cm_img.exists():
                st.image(str(cm_img), width="stretch")
        with col_b:
            st.subheader("Example Local SHAP Waterfall (`unhealthy`)")
            wf_img = IMAGES_DIR / "shap_waterfall_unhealthy.png"
            if wf_img.exists():
                st.image(str(wf_img), width="stretch")


if __name__ == "__main__":
    main()
