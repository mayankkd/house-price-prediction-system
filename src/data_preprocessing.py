"""Data loading, cleaning, feature engineering, and preprocessing pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)


def load_raw_data(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the raw King County housing CSV into a DataFrame."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Please place kc_house_data.csv in the data/ folder."
        )
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean raw housing data and return the cleaned DataFrame plus a cleaning summary.

    Steps:
    1. Remove exact duplicate records.
    2. Drop rows where the target (price) is missing or non-positive.
    3. Remove clearly invalid data-entry outliers (e.g., 33 bedrooms in a small house).
    4. Convert zipcode to string so it is treated as a category, not a continuous number.
    """
    cleaning_report: Dict[str, int] = {
        "initial_rows": int(len(df)),
        "initial_missing_values": int(df.isna().sum().sum()),
    }

    cleaned = df.copy()

    # 1. Drop exact duplicate rows.
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaning_report["duplicates_removed"] = int(before_dedup - len(cleaned))

    # 2. Drop rows with missing or invalid target price.
    before_price = len(cleaned)
    cleaned = cleaned.dropna(subset=[TARGET_COL])
    cleaned = cleaned[cleaned[TARGET_COL] > 0]
    cleaning_report["invalid_price_rows_removed"] = int(before_price - len(cleaned))

    # 3. Remove well-known impossible bedroom count typo (e.g., 33 bedrooms).
    before_outliers = len(cleaned)
    cleaned = cleaned[cleaned["bedrooms"] <= 15]
    cleaning_report["extreme_bedroom_outliers_removed"] = int(before_outliers - len(cleaned))

    # 4. Ensure zipcode is a clean string (e.g., "98178", not 98178.0).
    cleaned["zipcode"] = cleaned["zipcode"].astype(float).astype(int).astype(str)

    cleaned = cleaned.reset_index(drop=True)
    cleaning_report["final_rows"] = int(len(cleaned))
    cleaning_report["remaining_missing_values"] = int(cleaned.isna().sum().sum())
    return cleaned, cleaning_report


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived, leak-free features from house attributes.

    Used identically during both training and prediction so there is no
    training/serving skew.
    """
    out = df.copy()

    # Ensure zipcode is string if present.
    if "zipcode" in out.columns:
        out["zipcode"] = out["zipcode"].astype(str).str.split(".").str[0]

    # Binary renovation indicator (most houses have yr_renovated == 0, which
    # distorts a linear slope on the raw year column).
    if "was_renovated" not in out.columns:
        if "yr_renovated" in out.columns:
            yr_ren = pd.to_numeric(out["yr_renovated"], errors="coerce").fillna(0)
            out["was_renovated"] = (yr_ren > 0).astype(int)
        else:
            out["was_renovated"] = 0

    return out


def prepare_model_inputs(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Engineer features and return (X, y) for training/evaluation."""
    featured = engineer_features(df)
    X = featured[ALL_MODEL_FEATURES].copy()
    y = featured[TARGET_COL].astype(float).copy()
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into train and test sets BEFORE fitting any transformer.

    Splitting first is essential to prevent data leakage: scalers, imputers,
    and encoders must only learn statistics from the training set.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_preprocessor(
    numerical_features: List[str] = NUMERICAL_FEATURES,
    categorical_features: List[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Build a leakage-safe Scikit-learn ColumnTransformer.

    - Numerical pipeline: median imputation -> StandardScaler.
    - Categorical pipeline: most-frequent imputation -> OneHotEncoder
      (handle_unknown='ignore' safely handles unseen ZIP codes at inference).
    """
    transformers = []

    if numerical_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipeline, numerical_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def compute_zipcode_stats(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute representative coordinates and neighbor stats per ZIP code.

    This helps the Streamlit web app auto-fill realistic latitude, longitude,
    and neighboring home sizes when a user selects a ZIP code.
    """
    grouped = df.groupby("zipcode").agg(
        lat=("lat", "median"),
        long=("long", "median"),
        sqft_living15=("sqft_living15", "median"),
        sqft_lot15=("sqft_lot15", "median"),
        median_price=(TARGET_COL, "median"),
        count=(TARGET_COL, "count"),
    )
    stats: Dict[str, Dict[str, float]] = {}
    for zipcode, row in grouped.iterrows():
        stats[str(zipcode)] = {
            "lat": round(float(row["lat"]), 4),
            "long": round(float(row["long"]), 4),
            "sqft_living15": int(round(float(row["sqft_living15"]))),
            "sqft_lot15": int(round(float(row["sqft_lot15"]))),
            "median_price": round(float(row["median_price"]), 2),
            "count": int(row["count"]),
        }
    return stats
