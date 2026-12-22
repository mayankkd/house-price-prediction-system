"""Central configuration for paths, columns, and model settings."""

from pathlib import Path

# Resolve paths relative to the project root so imports work from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = MODELS_DIR / "plots"

DATASET_PATH = DATA_DIR / "kc_house_data.csv"
MODEL_PATH = MODELS_DIR / "house_price_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

TARGET_COL = "price"

# Numerical features used by the Linear Regression model.
# Note: sqft_above is excluded because sqft_living == sqft_above + sqft_basement
# (exact multicollinearity hurts linear regression coefficient stability).
NUMERICAL_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_basement",
    "yr_built",
    "was_renovated",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
]

# Categorical features encoded with OneHotEncoder.
# Zipcode represents location neighborhood and has NO linear numeric order.
CATEGORICAL_FEATURES = ["zipcode"]

ALL_MODEL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Human-friendly labels for charts and the Streamlit app.
FEATURE_LABELS = {
    "bedrooms": "Bedrooms",
    "bathrooms": "Bathrooms",
    "sqft_living": "Living Area (sq ft)",
    "sqft_lot": "Lot Area (sq ft)",
    "floors": "Floors",
    "waterfront": "Waterfront (0=No, 1=Yes)",
    "view": "View Quality (0–4)",
    "condition": "Condition Rating (1–5)",
    "grade": "Construction Grade (1–13)",
    "sqft_basement": "Basement Area (sq ft)",
    "yr_built": "Year Built",
    "was_renovated": "Renovated (0=No, 1=Yes)",
    "lat": "Latitude",
    "long": "Longitude",
    "sqft_living15": "Avg. Neighbor Living Area (sq ft)",
    "sqft_lot15": "Avg. Neighbor Lot Area (sq ft)",
    "zipcode": "ZIP Code",
}

TEST_SIZE = 0.2
RANDOM_STATE = 42
