# House Price Prediction System

A beginner-friendly, end-to-end **Machine Learning** project that predicts residential house prices using **Linear Regression** and a modern **Streamlit** web interface. It uses a leakage-safe Scikit-learn pipeline (`ColumnTransformer` + `Pipeline`) trained on real **King County House Sales** data, complete with exploratory visualizations, honest evaluation metrics, and exact per-feature dollar explanations for every prediction.

---

## Project Overview

This system helps users:
1. Explore real housing sales data (price distributions, area vs. price, feature correlations, and anomalies).
2. Understand how **data preprocessing** prevents data leakage using train/test splitting before fitting imputers, scalers, and encoders.
3. Compare progressive **Linear Regression** models (`Simple LR` → `Multiple LR` → `Full LR with ZIP Code One-Hot Encoding`).
4. Enter house characteristics in a clean **Streamlit web app** and click **Predict Price** to view:
   - Estimated sale price (USD) and typical error range (`± test MAE`).
   - Comparison against the selected ZIP code's median sale price and price per sq ft.
   - Exact dollar impact of every feature driving the prediction.
   - Model evaluation metrics, diagnostics plots, and a beginner-friendly walkthrough of how Linear Regression works.

---

## Technologies Used

- **Language:** Python 3.12+
- **Data Analysis:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn (`LinearRegression`, `ColumnTransformer`, `Pipeline`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`)
- **Model Persistence:** Joblib
- **Web Application:** Streamlit
- **Notebook:** Jupyter (`nbformat`, `ipykernel`)

---

## Project Structure

```text
House Price Prediction System/
├── data/
│   └── kc_house_data.csv            # Public King County House Sales dataset (16,613 rows × 19 cols)
├── models/
│   ├── house_price_model.joblib     # Saved Scikit-learn Pipeline (preprocessor + LinearRegression)
│   ├── model_metadata.json          # Exact evaluation metrics, feature weights & ZIP stats
│   └── plots/                       # Generated EDA & evaluation charts
│       ├── price_distribution.png
│       ├── area_vs_price.png
│       ├── correlation_heatmap.png
│       ├── actual_vs_predicted.png
│       ├── residuals_distribution.png
│       └── model_performance.png
├── notebooks/
│   └── eda_and_modeling.ipynb       # Step-by-step EDA, preprocessing & modeling notebook
├── src/
│   ├── __init__.py
│   ├── config.py                    # Central paths, feature lists & display labels
│   ├── data_preprocessing.py        # Loading, cleaning, feature engineering & Pipeline builder
│   ├── train_model.py               # Training, evaluation, model comparison & artifact saving
│   ├── visualize.py                 # Matplotlib/Seaborn visualization generators
│   └── predict.py                   # Inference helper + exact linear contribution breakdown
├── app.py                           # Interactive Streamlit web application
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Git ignore rules
└── README.md
```

---

## Dataset Source & Description

- **Dataset:** King County House Sales (Seattle / King County, Washington, USA)
- **Local File:** `data/kc_house_data.csv`
- **Public Mirror:** [`dphi-official/Datasets/kc_house_data`](https://raw.githubusercontent.com/dphi-official/Datasets/master/kc_house_data/kc_house_data.csv) (originally published via the public King County Assessor / Kaggle *House Sales in King County, USA* dataset).
- **Size:** 16,613 rows × 19 columns (16,609 rows after removing 3 exact duplicates and 1 extreme bedroom outlier: a 1,620 sq ft home recorded with `33` bedrooms).
- **Missing Values:** 0 missing values in the raw CSV (median/mode `SimpleImputer` steps are still included inside the pipeline so unseen inputs with missing values are handled safely).
- **Multicollinearity Note:** `sqft_living == sqft_above + sqft_basement` holds for **100%** of rows, so `sqft_above` is excluded from model inputs to keep features linearly independent.

| Column | Type | Description |
| --- | --- | --- |
| `price` | Numerical (Target) | Sale price in USD ($75,000 – $7,700,000; median $447,000) |
| `bedrooms` | Numerical | Number of bedrooms |
| `bathrooms` | Numerical | Number of bathrooms (supports 0.25/0.5 half-baths) |
| `sqft_living` | Numerical | Interior living area in sq ft |
| `sqft_lot` | Numerical | Total land lot area in sq ft |
| `floors` | Numerical | Number of floors (levels) |
| `waterfront` | Binary | Whether the house overlooks a waterfront (`0` = No, `1` = Yes) |
| `view` | Ordinal | Quality rating of property view (`0` – `4`) |
| `condition` | Ordinal | Physical condition rating (`1` – `5`) |
| `grade` | Ordinal | Construction & design quality grade (`1` – `13`) |
| `sqft_above` | Numerical | Living area above ground (dropped to avoid exact collinearity) |
| `sqft_basement` | Numerical | Basement area in sq ft |
| `yr_built` | Numerical | Year originally built (`1900` – `2015`) |
| `yr_renovated` | Numerical | Year renovated (`0` if never renovated; converted to binary `was_renovated`) |
| `zipcode` | Categorical | 70 unique King County ZIP codes (one-hot encoded) |
| `lat`, `long` | Numerical | Geographic latitude & longitude |
| `sqft_living15` | Numerical | Average living area of the 15 nearest neighbors |
| `sqft_lot15` | Numerical | Average lot area of the 15 nearest neighbors |

---

## Installation Instructions

1. **Clone the repository and navigate to the project folder:**
   ```bash
   git clone <your-repo-url>
   cd "House Price Prediction System"
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   # macOS / Linux:
   source .venv/bin/activate
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Application

1. **Train the model and generate visualizations** (pre-generated artifacts are already saved in `models/`, or run this anytime to reproduce them from scratch):
   ```bash
   python -m src.train_model
   ```

2. **Launch the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```
   Open the local URL printed by Streamlit (typically `http://localhost:8501`).

3. **(Optional) Explore the Jupyter notebook:**
   ```bash
   jupyter notebook notebooks/eda_and_modeling.ipynb
   ```

---

## Model Evaluation Results

All metrics below are measured directly on the **held-out 20% test split** (`3,322` unseen houses; `13,287` training houses; `random_state=42`). No metrics are fabricated.

### Progressive Linear Regression Comparison

| Model Variant | Features Used | Test MAE ($) | Test MSE ($²) | Test RMSE ($) | Test R² |
| --- | --- | ---: | ---: | ---: | ---: |
| **Simple LR** | `sqft_living` only | $175,363.38 | 71,319,474,836.53 | $267,057.06 | 0.4901 |
| **Multiple LR** | 16 numerical features | $125,049.43 | 40,001,921,889.97 | $200,004.80 | 0.7140 |
| **Full LR (Saved)** | **16 numerical + ZIP Code OHE (86 encoded features)** | **$98,101.28** | **27,303,176,556.73** | **$165,236.73** | **0.8048** |

### Final Model: Train vs. Test Generalization

| Split | Rows | MAE ($) | MSE ($²) | RMSE ($) | R² Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training (80%) | 13,287 | $95,051.86 | 25,949,118,774.33 | $161,087.30 | 0.8048 |
| Test (20%) | 3,322 | $98,101.28 | 27,303,176,556.73 | $165,236.73 | 0.8048 |

> **Key Takeaway:** Training and test R² are identical (`0.8048`), showing strong generalization without overfitting. Properly one-hot encoding `zipcode` reduces Test MAE from **$125,049** to **$98,101** — a **21.5%** error reduction from location alone.

---

## Screenshots & Visualizations

### Generated EDA & Model Evaluation Charts

| House Price Distribution | Living Area vs. Price |
| :---: | :---: |
| ![Price Distribution](models/plots/price_distribution.png) | ![Area vs Price](models/plots/area_vs_price.png) |

| Correlation Heatmap | Model Performance Comparison |
| :---: | :---: |
| ![Correlation Heatmap](models/plots/correlation_heatmap.png) | ![Model Performance](models/plots/model_performance.png) |

| Actual vs. Predicted Prices | Residual Diagnostics |
| :---: | :---: |
| ![Actual vs Predicted](models/plots/actual_vs_predicted.png) | ![Residuals Distribution](models/plots/residuals_distribution.png) |

### Streamlit Web App Screenshots
> Add your own local UI screenshots here after launching `streamlit run app.py` (e.g., `docs/screenshot_predict.png`, `docs/screenshot_eval.png`).

---

## How Linear Regression Works

Linear Regression predicts house price as a weighted sum of input characteristics:

$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n$$

- **$\beta_0$ (Intercept):** Baseline price when all scaled numerical features equal zero (average training house).
- **$\beta_i$ (Coefficients):** Dollar change for a one-unit change in each transformed feature, learned via **Ordinary Least Squares (OLS)** by minimizing squared prediction errors.
- Because the model is strictly additive, the Streamlit app can show the **exact dollar contribution** of every feature relative to the intercept.

---

## Future Improvements

1. **Target Log Transformation:** Train on `log(price)` to handle right-skewed luxury home prices and prevent occasional negative extrapolations.
2. **Regularization & Cross-Validation:** Add `Ridge`, `Lasso`, and `ElasticNet` with `KFold` cross-validation and `GridSearchCV`.
3. **Tree-Based & Ensemble Models:** Benchmark **Random Forest**, **Gradient Boosting**, and **XGBoost/LightGBM** to capture non-linear feature interactions (e.g., area × ZIP code).
4. **Richer Location Features:** Add distance to downtown Seattle/Bellevue, school ratings, and interactive Folium/Pydeck map visualization in Streamlit.
5. **Prediction Intervals:** Provide calibrated uncertainty bands instead of a single `± MAE` heuristic.
6. **Deployment & Testing:** Add `pytest` unit tests for preprocessing/inference and deploy via Streamlit Community Cloud or Docker.
