"""Inference helper for predicting a single house price and explaining drivers."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import ALL_MODEL_FEATURES, FEATURE_LABELS, METADATA_PATH, MODEL_PATH, NUMERICAL_FEATURES
from src.data_preprocessing import engineer_features


def load_model_and_metadata() -> Tuple[Pipeline, Dict[str, Any]]:
    """Load the persisted Scikit-learn pipeline and JSON metadata."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Trained model or metadata not found. Run `python -m src.train_model` first."
        )
    pipeline: Pipeline = joblib.load(MODEL_PATH)
    metadata: Dict[str, Any] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return pipeline, metadata


def predict_house_price(
    pipeline: Pipeline,
    features: Dict[str, Any],
) -> Dict[str, Any]:
    """Predict house price and return per-feature linear contributions.

    Because Linear Regression is additive, we can show the EXACT dollar
    contribution of every input feature relative to the average training house!
    """
    input_df = pd.DataFrame([features])
    input_df = engineer_features(input_df)
    X_row = input_df[ALL_MODEL_FEATURES].copy()

    raw_prediction = float(pipeline.predict(X_row)[0])

    # Decompose the linear prediction into baseline (intercept) + exact feature impacts.
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    transformed = preprocessor.transform(X_row)
    feature_names = preprocessor.get_feature_names_out()
    contributions = transformed[0] * model.coef_

    num_impacts: List[Dict[str, Any]] = []
    zip_impact = 0.0

    for name, value in zip(feature_names, contributions):
        val = float(value)
        if name.startswith("num__"):
            raw_col = name.replace("num__", "")
            num_impacts.append(
                {
                    "feature": raw_col,
                    "label": FEATURE_LABELS.get(raw_col, raw_col),
                    "contribution": round(val, 2),
                }
            )
        elif name.startswith("cat__zipcode_"):
            zip_impact += val

    # Add combined ZIP code location adjustment as a single readable row.
    all_impacts = list(num_impacts)
    all_impacts.append(
        {
            "feature": "zipcode",
            "label": f"Location (ZIP {X_row['zipcode'].iloc[0]})",
            "contribution": round(zip_impact, 2),
        }
    )

    # Sort by absolute dollar impact descending.
    all_impacts.sort(key=lambda item: abs(item["contribution"]), reverse=True)

    return {
        "predicted_price": round(raw_prediction, 2),
        "baseline_intercept": round(float(model.intercept_), 2),
        "contributions": all_impacts,
    }


def get_top_standardized_features(metadata: Dict[str, Any], top_n: int = 10) -> pd.DataFrame:
    """Return a DataFrame of the largest standardized numerical feature weights."""
    coefs = metadata.get("numeric_coefficients_standardized", {})
    rows = [
        {
            "Feature": FEATURE_LABELS.get(k, k),
            "Raw Column": k,
            "Impact per +1 SD ($)": float(v),
            "Abs Impact": abs(float(v)),
        }
        for k, v in coefs.items()
        if k in NUMERICAL_FEATURES
    ]
    df = pd.DataFrame(rows).sort_values("Abs Impact", ascending=False).head(top_n)
    return df.drop(columns=["Abs Impact"]).reset_index(drop=True)
