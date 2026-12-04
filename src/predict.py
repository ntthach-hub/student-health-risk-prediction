"""Production inference & exact TreeSHAP explanation module.

Supports single-student dictionaries (with any subset of fields omitted/None
to trigger MNAR `_is_missing` flags) as well as batch DataFrames/CSVs.
Uses CatBoost's native C++ exact TreeSHAP (`type="ShapValues"`) for fast,
exact local explanations without heavy runtime dependencies.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.features import (
    CLASS_NAMES,
    FEATURE_COLUMNS,
    FEATURE_DISPLAY_NAMES,
    RAW_FEATURE_COLS,
    load_metadata,
    transform_raw_features,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "catboost_model.cbm"
DEFAULT_META_PATH = PROJECT_ROOT / "models" / "preprocessor_metadata.json"


@dataclass
class PredictionResult:
    predicted_class: str
    predicted_class_idx: int
    probabilities: dict[str, float]
    missing_features: list[str]
    engineered_features: dict[str, float]
    shap_values: dict[str, dict[str, float]]  # class_name -> {feature: shap_val}
    base_values: dict[str, float]             # class_name -> expected log-odds
    top_drivers: list[dict[str, Any]]         # sorted by |shap| for predicted class

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "predicted_class_idx": self.predicted_class_idx,
            "probabilities": self.probabilities,
            "missing_features": self.missing_features,
            "top_drivers": self.top_drivers,
        }


class HealthRiskPredictor:
    """Loads saved CatBoost model + preprocessing metadata for inference & SHAP."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        metadata_path: str | Path = DEFAULT_META_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. "
                "Run `python -m src.train` first."
            )
        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Preprocessing metadata not found at {self.metadata_path}. "
                "Run `python -m src.train` first."
            )

        self.model = CatBoostClassifier()
        self.model.load_model(str(self.model_path))
        self.metadata = load_metadata(self.metadata_path)

    def preprocess(self, raw_input: pd.DataFrame | Mapping[str, Any]) -> pd.DataFrame:
        return transform_raw_features(raw_input, self.metadata)

    def compute_shap_values(self, X_eng: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact TreeSHAP values via CatBoost's native C++ engine.

        Returns:
            shap_vals: ndarray of shape (n_samples, n_classes, n_features)
            base_vals: ndarray of shape (n_samples, n_classes)
        """
        pool = Pool(X_eng, feature_names=list(X_eng.columns))
        raw_shap = self.model.get_feature_importance(pool, type="ShapValues")
        raw_shap = np.asarray(raw_shap, dtype=np.float64)
        # CatBoost multi-class ShapValues shape: (n_samples, n_classes, n_features + 1)
        shap_vals = raw_shap[:, :, :-1]
        base_vals = raw_shap[:, :, -1]
        return shap_vals, base_vals

    def predict_one(
        self,
        student_profile: Mapping[str, Any],
        top_k: int = 8,
    ) -> PredictionResult:
        """Predict health risk and compute exact local TreeSHAP for one student."""
        X_eng = self.preprocess(student_profile)
        probas = self.model.predict_proba(X_eng)[0]
        pred_idx = int(np.argmax(probas))
        pred_class = CLASS_NAMES[pred_idx]

        shap_vals, base_vals = self.compute_shap_values(X_eng)
        shap_row = shap_vals[0]  # (3, 29)
        base_row = base_vals[0]  # (3,)

        shap_by_class: dict[str, dict[str, float]] = {}
        base_by_class: dict[str, float] = {}
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            shap_by_class[cls_name] = {
                feat: float(shap_row[cls_idx, j])
                for j, feat in enumerate(FEATURE_COLUMNS)
            }
            base_by_class[cls_name] = float(base_row[cls_idx])

        # Identify which raw features were left blank / None
        missing_features = [
            col
            for col in RAW_FEATURE_COLS
            if int(X_eng.iloc[0][f"{col}_is_missing"]) == 1
        ]

        # Build human-readable top drivers for the predicted class
        pred_shap = shap_by_class[pred_class]
        ranked_feats = sorted(
            FEATURE_COLUMNS, key=lambda f: abs(pred_shap[f]), reverse=True
        )[:top_k]

        top_drivers = []
        for feat in ranked_feats:
            val = float(X_eng.iloc[0][feat])
            sv = pred_shap[feat]
            top_drivers.append(
                {
                    "feature": feat,
                    "display_name": FEATURE_DISPLAY_NAMES.get(feat, feat),
                    "value": val,
                    "shap_value": round(sv, 4),
                    "direction": "increases_risk" if sv > 0 else "decreases_risk",
                }
            )

        return PredictionResult(
            predicted_class=pred_class,
            predicted_class_idx=pred_idx,
            probabilities={
                cls: round(float(probas[i]), 4) for i, cls in enumerate(CLASS_NAMES)
            },
            missing_features=missing_features,
            engineered_features={
                col: float(X_eng.iloc[0][col]) for col in FEATURE_COLUMNS
            },
            shap_values=shap_by_class,
            base_values=base_by_class,
            top_drivers=top_drivers,
        )

    def predict_batch(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Predict classes and probabilities for a batch DataFrame of raw records."""
        X_eng = self.preprocess(raw_df)
        probas = self.model.predict_proba(X_eng)
        pred_idx = np.argmax(probas, axis=1)

        out = pd.DataFrame(index=raw_df.index)
        out["predicted_class"] = [CLASS_NAMES[i] for i in pred_idx]
        for i, cls in enumerate(CLASS_NAMES):
            out[f"prob_{cls}"] = probas[:, i]
        return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Student Health Risk prediction from CLI (JSON or CSV)."
    )
    parser.add_argument(
        "--json",
        type=str,
        help='Raw student profile as JSON string (omit fields to test MNAR flags), e.g. \'{"sleep_duration": 4.5, "bmi": 29.2}\'',
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        help="Path to raw CSV file for batch prediction.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help="Output CSV path when using --input-csv.",
    )
    args = parser.parse_args()

    predictor = HealthRiskPredictor()

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        preds = predictor.predict_batch(df)
        if args.output_csv:
            preds.to_csv(args.output_csv, index=False)
            print(f"Saved {len(preds)} predictions -> {args.output_csv}")
        else:
            print(preds.head(10).to_string())
    else:
        if args.json:
            profile = json.loads(args.json)
        else:
            # Default demo profile with missing stress_level & sleep_quality
            profile = {
                "sleep_duration": 4.8,
                "heart_rate": 86.0,
                "bmi": 28.5,
                "calorie_expenditure": 1800.0,
                "step_count": 3200.0,
                "exercise_duration": 10.0,
                "water_intake": 1.2,
                "diet_type": "non-veg",
                "stress_level": None,
                "sleep_quality": None,
                "physical_activity_level": "sedentary",
                "smoking_alcohol": "yes",
                "gender": "male",
            }
        result = predictor.predict_one(profile)
        print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
