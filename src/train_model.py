"""Train, evaluate, compare, and persist the Linear Regression house price model."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

# Allow running directly as `python src/train_model.py` as well as `python -m src.train_model`.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    NUMERICAL_FEATURES,
    PLOTS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)
from src.data_preprocessing import (
    build_preprocessor,
    clean_data,
    compute_zipcode_stats,
    load_raw_data,
    prepare_model_inputs,
    split_data,
)
from src.visualize import (
    plot_actual_vs_predicted,
    plot_area_vs_price,
    plot_correlation_heatmap,
    plot_model_performance,
    plot_price_distribution,
    plot_residuals,
)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard regression evaluation metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
    }


def train_and_evaluate() -> Dict[str, object]:
    """Run the complete end-to-end training, evaluation, and plotting workflow."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & clean data
    print("1. Loading and cleaning dataset...")
    raw_df = load_raw_data(DATASET_PATH)
    cleaned_df, cleaning_report = clean_data(raw_df)
    print(f"   Raw rows: {cleaning_report['initial_rows']:,} | Clean rows: {cleaning_report['final_rows']:,}")
    print(f"   Duplicates removed: {cleaning_report['duplicates_removed']}")
    print(f"   Extreme bedroom outliers removed: {cleaning_report['extreme_bedroom_outliers_removed']}")
    print(f"   Missing values remaining: {cleaning_report['remaining_missing_values']}")

    # 2. Generate EDA plots on the cleaned dataset
    print("2. Generating exploratory visualizations...")
    plot_price_distribution(cleaned_df, PLOTS_DIR)
    plot_area_vs_price(cleaned_df, PLOTS_DIR)
    plot_correlation_heatmap(cleaned_df, PLOTS_DIR)

    # 3. Prepare features and split BEFORE fitting any preprocessing (no data leakage!)
    print("3. Splitting train/test sets (80/20) to prevent data leakage...")
    X, y = prepare_model_inputs(cleaned_df)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print(f"   Training samples: {len(X_train):,} | Test samples: {len(X_test):,}")

    # 4. Compare progressive Linear Regression feature sets on the exact same split.
    experiments = [
        {
            "name": "Simple LR\n(Area Only)",
            "num": ["sqft_living"],
            "cat": [],
        },
        {
            "name": "Multiple LR\n(Numerical Only)",
            "num": NUMERICAL_FEATURES,
            "cat": [],
        },
        {
            "name": "Full LR\n(Num + ZIP OHE)",
            "num": NUMERICAL_FEATURES,
            "cat": CATEGORICAL_FEATURES,
        },
    ]

    comparisons: List[Dict[str, object]] = []
    final_pipeline: Pipeline | None = None
    final_train_metrics: Dict[str, float] = {}
    final_test_metrics: Dict[str, float] = {}
    final_test_preds: np.ndarray | None = None

    print("4. Training and evaluating Linear Regression models...")
    for exp in experiments:
        cols = exp["num"] + exp["cat"]
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(exp["num"], exp["cat"])),
                ("model", LinearRegression()),
            ]
        )
        pipeline.fit(X_train[cols], y_train)
        train_pred = pipeline.predict(X_train[cols])
        test_pred = pipeline.predict(X_test[cols])

        tr_m = evaluate_predictions(y_train.to_numpy(), train_pred)
        te_m = evaluate_predictions(y_test.to_numpy(), test_pred)

        clean_name = exp["name"].replace("\n", " ")
        print(
            f"   - {clean_name:<28} | Test R²: {te_m['r2']:.4f} | "
            f"MAE: ${te_m['mae']:,.0f} | RMSE: ${te_m['rmse']:,.0f}"
        )

        comparisons.append(
            {
                "name": exp["name"],
                "label": clean_name,
                "train_mae": tr_m["mae"],
                "train_mse": tr_m["mse"],
                "train_rmse": tr_m["rmse"],
                "train_r2": tr_m["r2"],
                "test_mae": te_m["mae"],
                "test_mse": te_m["mse"],
                "test_rmse": te_m["rmse"],
                "test_r2": te_m["r2"],
            }
        )

        if cols == ALL_MODEL_FEATURES:
            final_pipeline = pipeline
            final_train_metrics = tr_m
            final_test_metrics = te_m
            final_test_preds = test_pred

    assert final_pipeline is not None and final_test_preds is not None

    # 5. Generate model evaluation plots
    print("5. Generating model evaluation visualizations...")
    plot_actual_vs_predicted(y_test.to_numpy(), final_test_preds, final_test_metrics["r2"], PLOTS_DIR)
    plot_residuals(y_test.to_numpy(), final_test_preds, PLOTS_DIR)
    plot_model_performance(comparisons, PLOTS_DIR)

    # 6. Build sample actual vs. predicted table (first 15 test houses)
    sample_comparison = []
    sample_df = pd.DataFrame(
        {
            "actual_price": y_test.to_numpy()[:15],
            "predicted_price": final_test_preds[:15],
            "sqft_living": X_test["sqft_living"].to_numpy()[:15],
            "bedrooms": X_test["bedrooms"].to_numpy()[:15],
            "bathrooms": X_test["bathrooms"].to_numpy()[:15],
            "zipcode": X_test["zipcode"].to_numpy()[:15],
        }
    )
    for _, row in sample_df.iterrows():
        actual = float(row["actual_price"])
        pred = float(row["predicted_price"])
        err = pred - actual
        sample_comparison.append(
            {
                "actual_price": round(actual, 2),
                "predicted_price": round(pred, 2),
                "error": round(err, 2),
                "abs_error": round(abs(err), 2),
                "pct_error": round((abs(err) / actual) * 100.0, 2),
                "sqft_living": int(row["sqft_living"]),
                "bedrooms": int(row["bedrooms"]),
                "bathrooms": float(row["bathrooms"]),
                "zipcode": str(row["zipcode"]),
            }
        )

    # 7. Extract standardized numerical coefficients for human interpretability
    fitted_model: LinearRegression = final_pipeline.named_steps["model"]
    preprocessor = final_pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    coef_map = {name: float(coef) for name, coef in zip(feature_names, fitted_model.coef_)}

    numeric_coefficients = {
        feat: round(coef_map[f"num__{feat}"], 2)
        for feat in NUMERICAL_FEATURES
        if f"num__{feat}" in coef_map
    }
    zipcode_coefficients = {
        name.replace("cat__zipcode_", ""): round(val, 2)
        for name, val in coef_map.items()
        if name.startswith("cat__zipcode_")
    }

    # 8. Save the trained pipeline and metadata
    print(f"6. Saving trained model to {MODEL_PATH}...")
    joblib.dump(final_pipeline, MODEL_PATH)

    dataset_summary = {
        "name": "King County House Sales Dataset",
        "price_min": round(float(cleaned_df[TARGET_COL].min()), 2),
        "price_median": round(float(cleaned_df[TARGET_COL].median()), 2),
        "price_mean": round(float(cleaned_df[TARGET_COL].mean()), 2),
        "price_max": round(float(cleaned_df[TARGET_COL].max()), 2),
        "sqft_living_min": int(cleaned_df["sqft_living"].min()),
        "sqft_living_median": int(cleaned_df["sqft_living"].median()),
        "sqft_living_max": int(cleaned_df["sqft_living"].max()),
        "unique_zipcodes": int(cleaned_df["zipcode"].nunique()),
        "yr_built_min": int(cleaned_df["yr_built"].min()),
        "yr_built_max": int(cleaned_df["yr_built"].max()),
    }

    metadata = {
        "model_name": "Multiple Linear Regression (Numerical Scaled + ZIP Code One-Hot Encoded)",
        "algorithm": "sklearn.linear_model.LinearRegression",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "intercept": round(float(fitted_model.intercept_), 2),
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "total_encoded_features": int(len(feature_names)),
        "cleaning_report": cleaning_report,
        "dataset_summary": dataset_summary,
        "train_metrics": final_train_metrics,
        "test_metrics": final_test_metrics,
        "model_comparisons": comparisons,
        "sample_predictions": sample_comparison,
        "numeric_coefficients_standardized": numeric_coefficients,
        "zipcode_coefficients": zipcode_coefficients,
        "zipcode_stats": compute_zipcode_stats(cleaned_df),
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"7. Saved metadata to {METADATA_PATH}")
    print("\nTraining complete! Final Test Metrics:")
    print(f"   MAE : ${final_test_metrics['mae']:,.2f}")
    print(f"   MSE : ${final_test_metrics['mse']:,.2f}")
    print(f"   RMSE: ${final_test_metrics['rmse']:,.2f}")
    print(f"   R²  : {final_test_metrics['r2']:.4f}")
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
