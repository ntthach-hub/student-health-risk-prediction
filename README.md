# Predicting Student Health Risk — End-to-End ML & Explainability

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://student-health-risk-prediction.streamlit.app)
[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Playground%20S6E7-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/playground-series-s6e7)
[![Balanced Accuracy](https://img.shields.io/badge/Public%20LB%20Balanced%20Acc-0.94984-10B981)](#model-progression)
[![5-Fold CV](https://img.shields.io/badge/5--Fold%20CV-0.94930-2563EB)](#model-progression)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)

> **Live Interactive Demo:** Try the deployed app on Streamlit Community Cloud *(deploy `app.py` from this repo and update the badge URL above with your live link)* — leave **any** survey field blank to watch the MNAR `_is_missing` flags and live TreeSHAP waterfall respond in real time.

---

## Executive Summary

**Business Problem:** Classify student health risk into **`fit`**, **`at-risk`**, or **`unhealthy`** from 13 self-reported lifestyle and biometric features (`N = 690,088` training students, `295,753` test students — Kaggle Playground Series S6E7).

**Key Challenge:** Severe class imbalance (**`at-risk` 85.9%**, **`unhealthy` 8.4%**, **`fit` 5.8%**) evaluated on **Balanced Accuracy** (mean recall across all 3 classes), combined with 1%–12% missingness in self-reported survey fields (`stress_level`, `sleep_duration`, `sleep_quality`).

**Final Outcome:** Through systematic leakage audits, metric alignment, Missing-Not-At-Random (MNAR) feature engineering, and tuned CatBoost modeling, **Balanced Accuracy climbed from `0.859` to `0.94984` (+9.1 percentage points)** — achieving **95.0% recall on `fit`**, **93.5% on `at-risk`**, and **96.3% on `unhealthy`** — packaged into a modular `src/` inference pipeline with live **exact TreeSHAP** explanations and a **Streamlit** web app.

---

## Model Progression

Every modeling decision was validated via 5-fold Stratified Cross-Validation on Balanced Accuracy before promoting to the pipeline (full experiment log in [`docs/decisions.md`](./docs/decisions.md)):

| Stage | 5-Fold CV Balanced Acc | Kaggle Public LB | Key Finding |
|---|---:|---:|---|
| 1. Baseline preprocessing (unweighted) | `0.859` | — | Majority class (`at-risk`, 85.9%) crushed minority recall |
| 2. + Balanced class weights (`CatBoost`) | `0.9086` | `0.9059` | Beat RF+LGBM+CatBoost ensemble (`0.9083` CV / `0.9046` LB) |
| 3. + Top-3 MNAR `_is_missing` flags | `0.9461` | — | **+3.75 pts single jump**; minority recall surged `0.70 → 0.95` |
| 4. + All 13 MNAR `_is_missing` flags | `0.9492` | — | Beat all manual interaction, BMI-bucket & composite features |
| 5. + Light tuning (`depth=8, lr=0.03`) | **`0.94930`** | `0.949` | `0.0003` CV–LB gap confirms clean, leakage-free pipeline |
| 6. + Seed averaging (`N = 3`, Final) | — | **`0.94984`** | Reduced variance; cross-family ensemble (`0.94711`) ruled out |

---

## Evaluation & Model Explainability (SHAP)

### 1. Out-of-Fold Confusion Matrix (`CV Balanced Accuracy = 0.94930`)

Balanced class weighting + MNAR flags eliminated the baseline's majority-class collapse, pushing minority recall above 95% on both `fit` (95.0%) and `unhealthy` (96.3%) across all 690,088 OOF predictions:

![Confusion Matrix and Per-Class Metrics](./docs/images/confusion_matrix.png)

### 2. Global SHAP Summary (What Drives Risk Across All 3 Classes?)

Exact TreeSHAP computed over a stratified sample of 5,000 students confirms that **Sleep Duration**, **Stress Level**, **Physical Activity**, **BMI**, and **Smoking/Alcohol** are the top lifestyle drivers — and **two MNAR missing-value flags (`stress_level_is_missing`, `sleep_duration_is_missing`) rank in the Top 7 predictors globally**:

![Global SHAP Summary Plot](./docs/images/shap_summary_global.png)

### 3. Local SHAP Waterfall (Why Was Student `#100147` Predicted `Unhealthy`?)

A local SHAP waterfall makes individual predictions transparent to non-technical stakeholders (e.g., university counselors). For Student **`#100147`** (`P(unhealthy) = 88.5%`), notice how **leaving `stress_level` blank** demonstrates the MNAR mechanism directly: naive mode imputation (`imputed = medium`) pulls risk *down* (`-1.03`), while **`Stress Level [MISSING FLAG] = 1` pushes risk *up* (`+1.24`)**, overriding the imputation distortion alongside short sleep (`5.6 hrs`, `+2.00`):

![Local SHAP Waterfall Plot for Unhealthy Student](./docs/images/shap_waterfall_unhealthy.png)

---

## Top 3 Technical Takeaways

1. **Missingness Is Signal, Not Just Noise (MNAR Discovery → `+3.75 pts`)**
   Before imputing missing values, EDA showed self-reported columns (`stress_level` 12%, `sleep_duration` 11%, `sleep_quality` 8.5%) were **Missing Not At Random (MNAR)**. Extracting binary `*_is_missing` flags *prior* to imputation boosted OOF Balanced Accuracy from `0.9086 → 0.9461` (and `0.9492` across all 13 columns) — outperforming every hand-crafted interaction, BMI bucket, and composite lifestyle index.
2. **Preventing Silent Data Leakage & Metric Mismatch**
   Caught and fixed three silent failure modes early: (a) fitting the imputer on `X_test` via `fit_transform` instead of `transform`, (b) allowing `id` to leak as a feature column, and (c) scoring CV with plain `accuracy` (`0.965`) while Kaggle scored **Balanced Accuracy** (`0.855`). Fixing these aligned CV and leaderboard to within `0.0003` (`0.94930` vs. `0.949`).
3. **Knowing When *Not* to Ensemble**
   Both same-family tree ensembles (`RandomForest + LightGBM + CatBoost`: `0.9083` vs. `0.9086`) and cross-family ensembles (`CatBoost + Logistic Regression + MLP`: `0.94711` vs. `0.94910`) underperformed tuned CatBoost alone. Because the dominant MNAR signal is near-linear, all model families made correlated errors on the same borderline `at-risk` cases — making a single, well-tuned CatBoost model simpler, faster, and higher-scoring.

---

## Quick Start & Live Demo

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Streamlit Demo
```bash
streamlit run app.py
```
- Enter student health & lifestyle metrics — or **leave any field empty / "Not reported"** to trigger its `_is_missing = 1` flag.
- Includes 1-click preset profiles (`Healthy Fit`, `High-Risk + Skipped Survey (MNAR)`, `Moderate At-Risk`, `Mostly Blank`), 3-class probabilities, live **TreeSHAP waterfall**, and plain-English explanations.

### 3. Run Standalone Inference (`src/predict.py`)
```bash
# Single student prediction (omit fields to test MNAR missing flags)
python -m src.predict --json '{"sleep_duration": 4.8, "bmi": 28.5, "smoking_alcohol": "yes"}'

# Batch CSV prediction
python -m src.predict --input-csv data/test.csv --output-csv submission/batch_predictions.csv
```

### 4. Retrain Model & Regenerate Explainability Plots
```bash
python -m src.train     # Reproduces 100% parity with engineered_train.csv & exports models/catboost_model.cbm
python -m src.explain   # Generates Confusion Matrix + Global & Local TreeSHAP plots in docs/images/
```

### 5. Deploy Free on Streamlit Community Cloud
1. Push this repository (including `app.py`, `requirements.txt`, `src/`, `models/`, and `docs/images/`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select repository `ntthach-hub/student-health-risk-prediction`, branch `main`, main file path `app.py`.
3. Click **Deploy** and replace the badge link at the top of this `README.md` with your live `*.streamlit.app` URL.

---

## Folder Structure

```text
.
├── README.md                              # Executive summary, progression, SHAP visuals & quickstart
├── app.py                                 # Streamlit Live Demo (supports blank/MNAR inputs + live SHAP)
├── requirements.txt                       # Deployment dependencies for Streamlit Community Cloud
├── .streamlit/config.toml                 # Clean light theme configuration
├── src/
│   ├── features.py                        # Leakage-free preprocessing + 13 MNAR `_is_missing` flags
│   ├── train.py                           # Trains & exports CatBoost model + parity check vs notebooks
│   ├── predict.py                         # Production inference API + CLI + exact C++ TreeSHAP
│   └── explain.py                         # Generates Confusion Matrix, Global SHAP & Local Waterfall
├── models/
│   ├── catboost_model.cbm                 # Serialized tuned CatBoost model (~12.5 MB)
│   ├── preprocessor_metadata.json         # Training-only medians, modes & feature schema (JSON)
│   └── model_info.json                    # Model card metadata
├── notebooks/
│   ├── 01_EDA.ipynb                       # Data audit & MNAR hypothesis discovery
│   ├── 02_Research_Questions.ipynb        # 7 statistical & visual research questions
│   ├── 03_Preprocessing.ipynb             # Imputation, ordinal/one-hot encoding & feature selection
│   ├── 04_Modeling.ipynb                  # 5-fold CV benchmark (RF, LGBM, CatBoost) & class weighting
│   ├── 05_Feature_Engineering.ipynb       # Ablation study (+3.75 pts from MNAR `_is_missing` flags)
│   └── 06_Final_Submission.ipynb          # Tuning, 3-seed averaging & cross-family ensemble audit
├── docs/
│   ├── decisions.md                       # Full chronological engineering & modeling decision log
│   ├── notebooks.md                       # Strict notebook read/write data flow map
│   └── images/
│       ├── confusion_matrix.png
│       ├── shap_summary_global.png
│       └── shap_waterfall_unhealthy.png
├── data/                                  # Raw & processed Kaggle datasets
└── submission/                            # Checkpoint & final Kaggle submissions
```

## Deep-Dive Documentation

- [**Decision Log (`docs/decisions.md`)**](./docs/decisions.md) — Chronological record of bugs caught, metric mismatch investigation, MNAR breakthrough, and ruled-out experiments.
- [**Notebook Map (`docs/notebooks.md`)**](./docs/notebooks.md) — Exact read/write pipeline across notebooks `01`–`06`.
