"""Training script for the Student Health Risk Prediction CatBoost model.

Trains the tuned CatBoost classifier (depth=8, learning_rate=0.03,
iterations=1500, auto_class_weights='Balanced') on 100% of the engineered
training set, saves the serialized model (`models/catboost_model.cbm`) and
preprocessing metadata (`models/preprocessor_metadata.json`), and validates
that `src.features.transform_raw_features` reproduces `engineered_train.csv`
exactly.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.features import (
    CLASS_NAMES,
    FEATURE_COLUMNS,
    TARGET_TO_IDX,
    fit_preprocessor_metadata,
    save_metadata,
    transform_raw_features,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_TRAIN = PROJECT_ROOT / "data" / "train.csv"
DEFAULT_ENG_TRAIN = PROJECT_ROOT / "data" / "processed" / "engineered_train.csv"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

BEST_PARAMS = {
    "iterations": 1500,
    "learning_rate": 0.03,
    "depth": 8,
    "auto_class_weights": "Balanced",
    "random_state": 42,
}


def verify_pipeline_parity(
    X_from_raw: pd.DataFrame,
    eng_train_path: Path,
) -> None:
    """Assert bit-for-bit numeric parity with 05_Feature_Engineering output."""
    if not eng_train_path.exists():
        print(f"[SKIP] {eng_train_path} not found; skipping parity check.")
        return

    eng_df = pd.read_csv(eng_train_path)
    X_ref = eng_df[FEATURE_COLUMNS].copy()
    for col in X_ref.columns:
        if X_ref[col].dtype == bool:
            X_ref[col] = X_ref[col].astype(np.int64)

    assert list(X_from_raw.columns) == list(X_ref.columns), "Column mismatch!"
    assert X_from_raw.shape == X_ref.shape, (
        f"Shape mismatch: {X_from_raw.shape} vs {X_ref.shape}"
    )

    max_diff = float(np.max(np.abs(X_from_raw.to_numpy(dtype=np.float64) - X_ref.to_numpy(dtype=np.float64))))
    assert max_diff < 1e-9, f"Feature values differ from engineered_train.csv! max_diff={max_diff}"
    print(f"[OK] Verified 100% parity with {eng_train_path.name} ({X_from_raw.shape}, max_diff={max_diff:.2e})")


def train_and_save(
    raw_train_path: Path = DEFAULT_RAW_TRAIN,
    eng_train_path: Path = DEFAULT_ENG_TRAIN,
    models_dir: Path = DEFAULT_MODELS_DIR,
    n_seeds: int = 1,
    iterations: int = BEST_PARAMS["iterations"],
    verbose: int = 200,
) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw training data from {raw_train_path}...")
    raw_train = pd.read_csv(raw_train_path, index_col="id")
    y = raw_train["health_condition"].map(TARGET_TO_IDX).astype(np.int64)
    raw_X = raw_train.drop(columns=["health_condition"])

    print("Fitting preprocessing metadata (medians/modes) on raw train...")
    metadata = fit_preprocessor_metadata(raw_X)
    metadata["model_params"] = {
        **BEST_PARAMS,
        "iterations": iterations,
        "n_seeds": n_seeds,
    }
    metadata["cv_balanced_accuracy"] = 0.94930
    metadata["kaggle_public_lb_single"] = 0.949
    metadata["kaggle_public_lb_seed_avg_3"] = 0.94984
    metadata["train_rows"] = int(len(raw_X))

    meta_path = models_dir / "preprocessor_metadata.json"
    save_metadata(metadata, meta_path)
    print(f"Saved preprocessing metadata -> {meta_path}")

    print("Transforming raw training data via src.features...")
    X = transform_raw_features(raw_X, metadata)
    verify_pipeline_parity(X, eng_train_path)

    seeds = [42] if n_seeds == 1 else list(range(n_seeds))
    for i, seed in enumerate(seeds):
        t0 = time.time()
        print(
            f"\nTraining CatBoost model {i + 1}/{len(seeds)} "
            f"(seed={seed}, depth={BEST_PARAMS['depth']}, "
            f"lr={BEST_PARAMS['learning_rate']}, iterations={iterations})..."
        )
        model = CatBoostClassifier(
            iterations=iterations,
            learning_rate=BEST_PARAMS["learning_rate"],
            depth=BEST_PARAMS["depth"],
            auto_class_weights=BEST_PARAMS["auto_class_weights"],
            random_state=seed,
            thread_count=-1,
            verbose=verbose,
        )
        model.fit(X, y)

        out_path = (
            models_dir / "catboost_model.cbm"
            if n_seeds == 1
            else models_dir / f"catboost_model_seed{seed}.cbm"
        )
        model.save_model(str(out_path))
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"Saved model -> {out_path} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s")

    # Save lightweight model card JSON for quick inspection / Streamlit display
    model_info = {
        "model_type": "CatBoostClassifier",
        "class_names": CLASS_NAMES,
        "n_features": len(FEATURE_COLUMNS),
        "params": metadata["model_params"],
        "cv_balanced_accuracy": 0.94930,
        "kaggle_public_lb": 0.94984,
        "train_rows": int(len(X)),
    }
    with (models_dir / "model_info.json").open("w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=2)
    print("Training complete.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and export the CatBoost Student Health Risk model."
    )
    parser.add_argument("--raw-train", type=Path, default=DEFAULT_RAW_TRAIN)
    parser.add_argument("--eng-train", type=Path, default=DEFAULT_ENG_TRAIN)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=BEST_PARAMS["iterations"])
    parser.add_argument("--verbose", type=int, default=200)
    args = parser.parse_args()

    train_and_save(
        raw_train_path=args.raw_train,
        eng_train_path=args.eng_train,
        models_dir=args.models_dir,
        n_seeds=args.n_seeds,
        iterations=args.iterations,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
