"""Feature preprocessing and MNAR missing-value engineering pipeline.

Reproduces the exact feature transformations from 03_Preprocessing.ipynb and
05_Feature_Engineering.ipynb while storing only lightweight JSON metadata
(training medians and modes) so inference has zero train/test leakage and no
fragile pickle dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

CLASS_NAMES = ["fit", "at-risk", "unhealthy"]
TARGET_TO_IDX = {"fit": 0, "at-risk": 1, "unhealthy": 2}
IDX_TO_TARGET = {0: "fit", 1: "at-risk", 2: "unhealthy"}

NUM_COLS = [
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
]

CAT_COLS = [
    "diet_type",
    "stress_level",
    "sleep_quality",
    "physical_activity_level",
    "smoking_alcohol",
    "gender",
]

RAW_FEATURE_COLS = NUM_COLS + CAT_COLS

# Exact ordering of _is_missing flags from 05_Feature_Engineering.ipynb
MISSING_FLAG_COLS = [
    "stress_level",
    "sleep_duration",
    "sleep_quality",
    "calorie_expenditure",
    "water_intake",
    "physical_activity_level",
    "smoking_alcohol",
    "gender",
    "step_count",
    "bmi",
    "heart_rate",
    "exercise_duration",
    "diet_type",
]

ORDINAL_MAPS: dict[str, dict[str, int]] = {
    "stress_level": {"low": 0, "medium": 1, "high": 2},
    "sleep_quality": {"poor": 0, "average": 1, "good": 2},
    "physical_activity_level": {"sedentary": 0, "moderate": 1, "active": 2},
}

# One-hot dummy columns created by pd.get_dummies(..., drop_first=True)
# Reference categories dropped alphabetically: diet_type='balanced',
# smoking_alcohol='no', gender='female'
NOMINAL_DUMMIES: dict[str, list[str]] = {
    "diet_type": ["non-veg", "veg"],
    "smoking_alcohol": ["occasional", "yes"],
    "gender": ["male", "other"],
}

FEATURE_COLUMNS = [
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
    "stress_level",
    "sleep_quality",
    "physical_activity_level",
    "diet_type_non-veg",
    "diet_type_veg",
    "smoking_alcohol_occasional",
    "smoking_alcohol_yes",
    "gender_male",
    "gender_other",
    "stress_level_is_missing",
    "sleep_duration_is_missing",
    "sleep_quality_is_missing",
    "calorie_expenditure_is_missing",
    "water_intake_is_missing",
    "physical_activity_level_is_missing",
    "smoking_alcohol_is_missing",
    "gender_is_missing",
    "step_count_is_missing",
    "bmi_is_missing",
    "heart_rate_is_missing",
    "exercise_duration_is_missing",
    "diet_type_is_missing",
]

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "sleep_duration": "Sleep Duration (hrs)",
    "heart_rate": "Resting Heart Rate (bpm)",
    "bmi": "BMI (kg/m²)",
    "calorie_expenditure": "Calorie Expenditure (kcal)",
    "step_count": "Daily Step Count",
    "exercise_duration": "Exercise Duration (min)",
    "water_intake": "Water Intake (L)",
    "stress_level": "Stress Level (0=Low, 2=High)",
    "sleep_quality": "Sleep Quality (0=Poor, 2=Good)",
    "physical_activity_level": "Physical Activity (0=Sed., 2=Active)",
    "diet_type_non-veg": "Diet: Non-Veg",
    "diet_type_veg": "Diet: Vegetarian",
    "smoking_alcohol_occasional": "Smoking/Alcohol: Occasional",
    "smoking_alcohol_yes": "Smoking/Alcohol: Yes",
    "gender_male": "Gender: Male",
    "gender_other": "Gender: Other",
    "stress_level_is_missing": "Stress Level [MISSING FLAG]",
    "sleep_duration_is_missing": "Sleep Duration [MISSING FLAG]",
    "sleep_quality_is_missing": "Sleep Quality [MISSING FLAG]",
    "calorie_expenditure_is_missing": "Calorie Exp. [MISSING FLAG]",
    "water_intake_is_missing": "Water Intake [MISSING FLAG]",
    "physical_activity_level_is_missing": "Physical Activity [MISSING FLAG]",
    "smoking_alcohol_is_missing": "Smoking/Alcohol [MISSING FLAG]",
    "gender_is_missing": "Gender [MISSING FLAG]",
    "step_count_is_missing": "Step Count [MISSING FLAG]",
    "bmi_is_missing": "BMI [MISSING FLAG]",
    "heart_rate_is_missing": "Heart Rate [MISSING FLAG]",
    "exercise_duration_is_missing": "Exercise Dur. [MISSING FLAG]",
    "diet_type_is_missing": "Diet Type [MISSING FLAG]",
}


def fit_preprocessor_metadata(raw_train_df: pd.DataFrame) -> dict[str, Any]:
    """Fit median (numeric) and mode (categorical) statistics on raw training data only."""
    num_medians = {
        col: float(raw_train_df[col].median()) for col in NUM_COLS
    }
    cat_modes = {
        col: str(raw_train_df[col].mode(dropna=True).iloc[0]) for col in CAT_COLS
    }
    num_ranges = {
        col: {
            "min": float(raw_train_df[col].min()),
            "p01": float(raw_train_df[col].quantile(0.01)),
            "median": float(raw_train_df[col].median()),
            "p99": float(raw_train_df[col].quantile(0.99)),
            "max": float(raw_train_df[col].max()),
        }
        for col in NUM_COLS
    }
    missing_rates = {
        col: round(float(raw_train_df[col].isnull().mean() * 100), 2)
        for col in RAW_FEATURE_COLS
    }
    return {
        "num_medians": num_medians,
        "cat_modes": cat_modes,
        "num_ranges": num_ranges,
        "missing_rates_pct": missing_rates,
        "feature_columns": FEATURE_COLUMNS,
        "class_names": CLASS_NAMES,
    }


def save_metadata(metadata: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def load_metadata(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_single_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Convert empty strings and None to np.nan across all 13 raw columns."""
    clean: dict[str, Any] = {}
    for col in RAW_FEATURE_COLS:
        val = record.get(col, np.nan)
        if val is None or (isinstance(val, str) and val.strip() == ""):
            clean[col] = np.nan
        else:
            clean[col] = val
    return clean


def transform_raw_features(
    raw_input: pd.DataFrame | Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> pd.DataFrame:
    """Transform raw student records into the 29 engineered model features.

    Critical order of operations:
      1. Compute all 13 `*_is_missing` MNAR flags BEFORE imputation.
      2. Impute missing numerics with train medians and categoricals with train modes.
      3. Apply ordinal encoding and one-hot encoding (`drop_first=True`).
      4. Enforce exact 29-column order expected by CatBoost.
    """
    if isinstance(raw_input, Mapping):
        df = pd.DataFrame([_normalize_single_record(raw_input)])
    else:
        df = raw_input.copy()
        for col in RAW_FEATURE_COLS:
            if col not in df.columns:
                df[col] = np.nan
            else:
                # Treat blank strings in categoricals/numerics as missing
                if df[col].dtype == object:
                    df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)

    # 1. Compute MNAR missing-value flags from raw nulls BEFORE imputation
    missing_flags: dict[str, np.ndarray] = {}
    for col in MISSING_FLAG_COLS:
        missing_flags[f"{col}_is_missing"] = df[col].isnull().astype(np.int64).values

    # 2. Impute using training medians / modes (zero leakage)
    num_medians = metadata["num_medians"]
    cat_modes = metadata["cat_modes"]

    out = pd.DataFrame(index=df.index)
    for col in NUM_COLS:
        series = pd.to_numeric(df[col], errors="coerce")
        out[col] = series.fillna(num_medians[col]).astype(np.float64)

    cat_filled: dict[str, pd.Series] = {}
    for col in CAT_COLS:
        cat_filled[col] = (
            df[col].fillna(cat_modes[col]).astype(str).str.strip().str.lower()
        )

    # 3. Ordinal encoding
    for col, mapping in ORDINAL_MAPS.items():
        mapped = cat_filled[col].map(mapping)
        if mapped.isnull().any():
            bad_vals = cat_filled[col][mapped.isnull()].unique().tolist()
            raise ValueError(
                f"Unexpected value(s) {bad_vals} for ordinal column '{col}'. "
                f"Expected one of {list(mapping.keys())}."
            )
        out[col] = mapped.astype(np.int64)

    # 4. Nominal one-hot encoding (drop_first=True, matching 03_Preprocessing)
    for col, categories in NOMINAL_DUMMIES.items():
        for cat_val in categories:
            out[f"{col}_{cat_val}"] = (cat_filled[col] == cat_val).astype(np.int64)

    # 5. Append MNAR missing flags in exact feature order
    for flag_name, flag_vals in missing_flags.items():
        out[flag_name] = flag_vals

    return out[FEATURE_COLUMNS]
