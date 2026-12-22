"""Streamlit web application for the House Price Prediction System."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import streamlit as st

from src.config import FEATURE_LABELS, PLOTS_DIR
from src.predict import (
    get_top_standardized_features,
    load_model_and_metadata,
    predict_house_price,
)

st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, theme-friendly styling for a polished layout.
st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.1rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .main-subtitle {
            font-size: 1.02rem;
            opacity: 0.8;
            margin-bottom: 1.2rem;
        }
        .prediction-box {
            padding: 1.4rem 1.6rem;
            border-radius: 12px;
            border: 1px solid rgba(37, 99, 235, 0.35);
            background: rgba(37, 99, 235, 0.08);
            margin-bottom: 1rem;
        }
        .prediction-label {
            font-size: 0.92rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.8;
        }
        .prediction-value {
            font-size: 2.4rem;
            font-weight: 800;
            color: #2563EB;
            margin: 0.2rem 0;
        }
        .prediction-note {
            font-size: 0.9rem;
            opacity: 0.85;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_artifacts():
    """Load and cache the trained pipeline and metadata once per server session."""
    return load_model_and_metadata()


def render_contribution_chart(contributions: list[dict], top_n: int = 10) -> plt.Figure:
    """Create a horizontal bar chart showing how each feature shifts the predicted price."""
    top = contributions[:top_n][::-1]
    labels = [item["label"] for item in top]
    values = [item["contribution"] for item in top]
    colors = ["#0F766E" if v >= 0 else "#DC2626" for v in values]

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.barh(labels, values, color=colors, edgecolor="none", alpha=0.9)
    ax.axvline(0, color="#64748B", linewidth=1.2)
    ax.set_title(f"Top {len(top)} Price Drivers for This House (Dollar Impact vs. Baseline)", fontweight="bold")
    ax.set_xlabel("Contribution to Predicted Price (USD)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x / 1000:+.0f}K"))

    max_abs = max((abs(v) for v in values), default=1.0)
    pad = max_abs * 0.03
    for bar, val in zip(bars, values):
        ha = "left" if val >= 0 else "right"
        offset = pad if val >= 0 else -pad
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"${val:+,.0f}",
            va="center",
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xlim(min(values) - max_abs * 0.25, max(values) + max_abs * 0.25)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def main() -> None:
    try:
        pipeline, metadata = get_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run the training pipeline from your terminal:\n\n```bash\npython -m src.train_model\n```")
        st.stop()

    test_metrics = metadata["test_metrics"]
    train_metrics = metadata["train_metrics"]
    dataset_summary = metadata["dataset_summary"]
    cleaning = metadata["cleaning_report"]
    zip_stats = metadata["zipcode_stats"]
    zip_options = sorted(zip_stats.keys())

    # Sidebar
    with st.sidebar:
        st.header("🏠 Project Snapshot")
        st.markdown(
            "**Model:** Multiple Linear Regression  \n"
            "**Dataset:** King County House Sales (WA, USA)  \n"
            f"**Training Rows:** {metadata['train_rows']:,}  \n"
            f"**Test Rows:** {metadata['test_rows']:,}  \n"
            f"**Encoded Features:** {metadata['total_encoded_features']}"
        )
        st.divider()
        st.subheader("Test Set Performance")
        st.metric("R² Score", f"{test_metrics['r2']:.4f}")
        st.metric("MAE", f"${test_metrics['mae']:,.0f}")
        st.metric("RMSE", f"${test_metrics['rmse']:,.0f}")
        st.divider()
        st.caption(
            "Built with Python, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Joblib & Streamlit. "
            "All metrics are computed on a held-out 20% test split."
        )

    # Header
    st.markdown('<div class="main-title">🏠 House Price Prediction System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="main-subtitle">'
        "Predict residential house prices using a leakage-safe Linear Regression pipeline "
        "trained on real King County sales data — and inspect exactly how each feature shapes the estimate."
        "</div>",
        unsafe_allow_html=True,
    )

    tab_predict, tab_eval, tab_eda, tab_learn = st.tabs(
        [
            "Predict Price",
            "Model Evaluation",
            "Data Insights (EDA)",
            "How It Works",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: PREDICTION INTERFACE
    # ------------------------------------------------------------------
    with tab_predict:
        st.subheader("Enter House Characteristics")
        st.write(
            "Adjust the property features below and click **Predict Price** to estimate its market value "
            "and see which characteristics raised or lowered the prediction."
        )

        # Keep ZIP code outside the form so selecting it updates the displayed neighborhood context immediately.
        default_zip_idx = zip_options.index("98115") if "98115" in zip_options else 0
        col_zip, col_zip_info = st.columns([1, 2])
        with col_zip:
            selected_zip = st.selectbox(
                "Location — ZIP Code",
                options=zip_options,
                index=default_zip_idx,
                help="King County ZIP code. One-hot encoded by the model so location is treated as a category.",
            )
        zinfo = zip_stats[selected_zip]
        with col_zip_info:
            st.info(
                f"**ZIP {selected_zip} Snapshot** — Median Sale Price: **${zinfo['median_price']:,.0f}** "
                f"| Typical Neighbor Living Area: **{zinfo['sqft_living15']:,} sq ft** "
                f"| Sales in Dataset: **{zinfo['count']:,}**"
            )

        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("**📐 Size & Rooms**")
                sqft_living = st.number_input("Living Area (sq ft)", min_value=300, max_value=12000, value=2000, step=50)
                sqft_lot = st.number_input("Lot Size (sq ft)", min_value=500, max_value=1000000, value=6000, step=250)
                sqft_basement = st.number_input("Basement Area (sq ft)", min_value=0, max_value=5000, value=0, step=50)
                bedrooms = st.slider("Bedrooms", min_value=0, max_value=10, value=3, step=1)
                bathrooms = st.slider("Bathrooms", min_value=0.5, max_value=8.0, value=2.0, step=0.25)

            with c2:
                st.markdown("**🏗️ Structure & Quality**")
                floors = st.selectbox("Floors", options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5], index=2)
                grade = st.slider(
                    "Construction Grade (1–13)",
                    min_value=1,
                    max_value=13,
                    value=7,
                    help="King County building quality rating (7 = average, 10+ = high-end custom construction).",
                )
                condition = st.slider(
                    "Condition Rating (1–5)",
                    min_value=1,
                    max_value=5,
                    value=3,
                    help="Overall physical condition (1 = poor, 3 = average, 5 = excellent).",
                )
                yr_built = st.number_input("Year Built", min_value=1900, max_value=2015, value=1985, step=1)
                was_renovated = st.checkbox("Previously Renovated?", value=False)

            with c3:
                st.markdown("**🌊 Views & Neighborhood**")
                waterfront = st.checkbox("Waterfront Property?", value=False)
                view = st.slider(
                    "View Quality (0–4)",
                    min_value=0,
                    max_value=4,
                    value=0,
                    help="0 = no special view, 4 = exceptional panoramic/water view.",
                )
                with st.expander("Advanced Location & Neighbor Inputs", expanded=False):
                    lat = st.number_input(
                        "Latitude",
                        min_value=47.15,
                        max_value=47.80,
                        value=float(zinfo["lat"]),
                        format="%.4f",
                    )
                    lon = st.number_input(
                        "Longitude",
                        min_value=-122.55,
                        max_value=-121.30,
                        value=float(zinfo["long"]),
                        format="%.4f",
                    )
                    sqft_living15 = st.number_input(
                        "Avg. Living Area of 15 Nearest Neighbors (sq ft)",
                        min_value=400,
                        max_value=7000,
                        value=int(zinfo["sqft_living15"]),
                        step=50,
                    )
                    sqft_lot15 = st.number_input(
                        "Avg. Lot Size of 15 Nearest Neighbors (sq ft)",
                        min_value=500,
                        max_value=500000,
                        value=int(zinfo["sqft_lot15"]),
                        step=250,
                    )

            submitted = st.form_submit_button("Predict Price", type="primary", width="stretch")

        if submitted:
            house_input = {
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "sqft_living": sqft_living,
                "sqft_lot": sqft_lot,
                "floors": floors,
                "waterfront": int(waterfront),
                "view": view,
                "condition": condition,
                "grade": grade,
                "sqft_basement": sqft_basement,
                "yr_built": yr_built,
                "was_renovated": int(was_renovated),
                "lat": lat,
                "long": lon,
                "sqft_living15": sqft_living15,
                "sqft_lot15": sqft_lot15,
                "zipcode": selected_zip,
            }

            result = predict_house_price(pipeline, house_input)
            pred_price = result["predicted_price"]
            mae = test_metrics["mae"]
            zip_median = zinfo["median_price"]
            diff_pct = ((pred_price - zip_median) / zip_median) * 100 if zip_median > 0 else 0.0
            price_per_sqft = pred_price / sqft_living if sqft_living > 0 else 0.0

            st.markdown(
                f"""
                <div class="prediction-box">
                    <div class="prediction-label">Estimated House Price</div>
                    <div class="prediction-value">${pred_price:,.0f}</div>
                    <div class="prediction-note">
                        Typical error range (± test MAE of ${mae:,.0f}):
                        <strong>${max(pred_price - mae, 0):,.0f} – ${pred_price + mae:,.0f}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if pred_price < 50_000:
                st.warning(
                    "Note: This extreme combination of inputs caused the linear model to extrapolate "
                    "below typical market prices. Linear Regression assumes straight-line effects and "
                    "can under-predict unusual low-end combinations."
                )

            m1, m2, m3 = st.columns(3)
            m1.metric("Price per Sq Ft", f"${price_per_sqft:,.0f} / sq ft")
            m2.metric(
                f"vs. ZIP {selected_zip} Median",
                f"${zip_median:,.0f}",
                delta=f"{diff_pct:+.1f}%",
            )
            m3.metric("Model Test R²", f"{test_metrics['r2']:.4f}")

            st.divider()
            st.subheader("Understand This Prediction")
            st.write(
                f"Because Linear Regression is **additive**, the prediction equals the model intercept "
                f"(**${result['baseline_intercept']:,.0f}**) plus the exact dollar effect of each feature below. "
                "Teal bars push the price **up**; red bars push it **down**."
            )

            col_chart, col_table = st.columns([1.35, 1])
            with col_chart:
                fig = render_contribution_chart(result["contributions"], top_n=10)
                st.pyplot(fig)
                plt.close(fig)

            with col_table:
                contrib_df = pd.DataFrame(
                    [
                        {
                            "Feature": c["label"],
                            "Dollar Impact": f"${c['contribution']:+,.0f}",
                        }
                        for c in result["contributions"]
                    ]
                )
                st.dataframe(contrib_df, hide_index=True, width="stretch", height=340)

            top_up = next((c for c in result["contributions"] if c["contribution"] > 0), None)
            top_down = next((c for c in result["contributions"] if c["contribution"] < 0), None)
            summary_parts = []
            if top_up:
                summary_parts.append(
                    f"the largest **upward** driver is **{top_up['label']}** ({top_up['contribution']:+,.0f} USD)"
                )
            if top_down:
                summary_parts.append(
                    f"the largest **downward** driver is **{top_down['label']}** ({top_down['contribution']:+,.0f} USD)"
                )
            if summary_parts:
                st.caption("Plain-English takeaway: " + ", and ".join(summary_parts) + ".")

    # ------------------------------------------------------------------
    # TAB 2: MODEL EVALUATION
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader("Test Set Evaluation Metrics")
        st.write(
            "All metrics below come from evaluating the saved **Full Linear Regression pipeline** "
            f"on **{metadata['test_rows']:,} unseen test houses** (20% hold-out split)."
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("MAE (Mean Absolute Error)", f"${test_metrics['mae']:,.0f}", help="Average dollar miss per house.")
        k2.metric("MSE (Mean Squared Error)", f"{test_metrics['mse']:,.0f}", help="Average squared error in USD².")
        k3.metric("RMSE (Root Mean Squared Error)", f"${test_metrics['rmse']:,.0f}", help="Penalizes large misses more than MAE.")
        k4.metric("R² Score", f"{test_metrics['r2']:.4f}", help="Proportion of price variance explained (1.0 = perfect).")

        st.divider()
        col_tt, col_comp = st.columns(2)

        with col_tt:
            st.markdown("#### Train vs. Test Generalization")
            tt_df = pd.DataFrame(
                [
                    {
                        "Split": "Training (80%)",
                        "MAE ($)": f"${train_metrics['mae']:,.2f}",
                        "RMSE ($)": f"${train_metrics['rmse']:,.2f}",
                        "R² Score": f"{train_metrics['r2']:.4f}",
                    },
                    {
                        "Split": "Test (20%)",
                        "MAE ($)": f"${test_metrics['mae']:,.2f}",
                        "RMSE ($)": f"${test_metrics['rmse']:,.2f}",
                        "R² Score": f"{test_metrics['r2']:.4f}",
                    },
                ]
            )
            st.dataframe(tt_df, hide_index=True, width="stretch")
            st.caption(
                "Train and test scores are very close, which confirms the Linear Regression model "
                "is **generalizing well** without significant overfitting."
            )

        with col_comp:
            st.markdown("#### Progressive Feature Comparison")
            comp_rows = [
                {
                    "Model Variant": c["label"],
                    "Test R²": f"{c['test_r2']:.4f}",
                    "Test MAE ($)": f"${c['test_mae']:,.0f}",
                    "Test RMSE ($)": f"${c['test_rmse']:,.0f}",
                }
                for c in metadata["model_comparisons"]
            ]
            st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

        perf_plot = PLOTS_DIR / "model_performance.png"
        if perf_plot.exists():
            st.image(str(perf_plot), caption="Comparison of Linear Regression performance across feature sets.", width="stretch")

        st.divider()
        c_avp, c_res = st.columns(2)
        avp_plot = PLOTS_DIR / "actual_vs_predicted.png"
        res_plot = PLOTS_DIR / "residuals_distribution.png"
        with c_avp:
            if avp_plot.exists():
                st.image(str(avp_plot), caption="Actual vs. predicted prices on the held-out test set.", width="stretch")
        with c_res:
            if res_plot.exists():
                st.image(str(res_plot), caption="Residual diagnostics: spread around zero error.", width="stretch")

        st.divider()
        st.markdown("#### Sample Actual vs. Predicted Prices (Held-Out Test Set)")
        sample_rows = [
            {
                "ZIP": s["zipcode"],
                "Living Area (sq ft)": f"{s['sqft_living']:,}",
                "Beds / Baths": f"{s['bedrooms']} / {s['bathrooms']:g}",
                "Actual Price": f"${s['actual_price']:,.0f}",
                "Predicted Price": f"${s['predicted_price']:,.0f}",
                "Error ($)": f"${s['error']:+,.0f}",
                "Abs % Error": f"{s['pct_error']:.1f}%",
            }
            for s in metadata["sample_predictions"]
        ]
        st.dataframe(pd.DataFrame(sample_rows), hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: EXPLORATORY DATA ANALYSIS
    # ------------------------------------------------------------------
    with tab_eda:
        st.subheader("Dataset Overview & Cleaning Summary")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Initial Rows", f"{cleaning['initial_rows']:,}")
        d2.metric("Duplicates Removed", f"{cleaning['duplicates_removed']:,}")
        d3.metric("Outliers Removed", f"{cleaning['extreme_bedroom_outliers_removed']:,}")
        d4.metric("Clean Rows Used", f"{cleaning['final_rows']:,}")

        st.write(
            f"- **Price Range:** ${dataset_summary['price_min']:,.0f} to ${dataset_summary['price_max']:,.0f} "
            f"(Median: **${dataset_summary['price_median']:,.0f}**, Mean: **${dataset_summary['price_mean']:,.0f}**)\n"
            f"- **Living Area Range:** {dataset_summary['sqft_living_min']:,} to {dataset_summary['sqft_living_max']:,} sq ft "
            f"(Median: **{dataset_summary['sqft_living_median']:,} sq ft**)\n"
            f"- **Locations:** {dataset_summary['unique_zipcodes']} unique ZIP codes | "
            f"**Years Built:** {dataset_summary['yr_built_min']} – {dataset_summary['yr_built_max']}\n"
            f"- **Missing Values Remaining:** {cleaning['remaining_missing_values']} "
            "(median/mode imputation is still built into the pipeline for future inputs)."
        )

        st.divider()
        p_dist = PLOTS_DIR / "price_distribution.png"
        p_area = PLOTS_DIR / "area_vs_price.png"
        p_corr = PLOTS_DIR / "correlation_heatmap.png"

        if p_dist.exists():
            st.markdown("#### House Price Distribution")
            st.image(str(p_dist), width="stretch")
            st.caption("Prices are right-skewed: most homes sit below $1M, while luxury waterfront homes pull the mean above the median.")

        col_a, col_c = st.columns(2)
        with col_a:
            if p_area.exists():
                st.markdown("#### Living Area vs. Price")
                st.image(str(p_area), width="stretch")
                st.caption("Larger living areas and higher construction grades strongly correspond to higher prices.")
        with col_c:
            if p_corr.exists():
                st.markdown("#### Correlation Heatmap")
                st.image(str(p_corr), width="stretch")
                st.caption("Living area (`sqft_living`), `grade`, `sqft_above`, and `sqft_living15` have the strongest positive correlation with price.")

        st.divider()
        st.markdown("#### Strongest Standardized Numerical Feature Weights")
        st.write("Because numerical features are standardized (`StandardScaler`), each weight shows the price shift for a **+1 standard deviation** increase while holding all other features constant.")
        top_feats = get_top_standardized_features(metadata, top_n=12)
        top_feats["Impact per +1 SD ($)"] = top_feats["Impact per +1 SD ($)"].map(lambda v: f"${v:+,.0f}")
        st.dataframe(top_feats, hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # TAB 4: EDUCATIONAL WALKTHROUGH
    # ------------------------------------------------------------------
    with tab_learn:
        st.subheader("How Linear Regression Predicts House Prices")
        st.markdown(
            """
            **Linear Regression** models the relationship between house characteristics and sale price as a weighted sum:
            """
        )
        st.latex(r"\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n")
        st.markdown(
            """
            - **$\\hat{y}$** is the predicted house price.
            - **$\\beta_0$** (intercept) is the baseline value when all scaled features are zero (an average house in the training set).
            - **$\\beta_i$** (weights/coefficients) measure how much each feature increases or decreases the price, holding other features constant.
            - Scikit-learn learns the best weights using **Ordinary Least Squares (OLS)**, which minimizes the sum of squared differences between actual and predicted prices.

            ### Best Practices Applied in This Project
            1. **Preventing Data Leakage:** We split the dataset into 80% training and 20% testing *before* fitting any imputer, scaler, or encoder. All transformers live inside a single Scikit-learn `Pipeline`.
            2. **Categorical Encoding:** `zipcode` is treated as a category and encoded with `OneHotEncoder(handle_unknown="ignore")`, so the model learns a separate price adjustment for each neighborhood instead of assuming ZIP 98199 is "greater than" ZIP 98001.
            3. **Avoiding Multicollinearity:** Because `sqft_living = sqft_above + sqft_basement`, we drop `sqft_above` so the linear regression matrix is not redundant.
            4. **Feature Engineering:** We replace raw `yr_renovated` (mostly 0) with a clean binary indicator `was_renovated`.
            5. **Consistent Preprocessing:** The exact same saved `.joblib` pipeline runs during both evaluation and live web predictions.

            ### Honest Limitations of Linear Regression
            - Assumes straight-line, additive relationships (e.g., an extra 500 sq ft adds the same dollar amount everywhere in the county).
            - Sensitive to extreme luxury outliers (multi-million-dollar waterfront estates).
            - Can occasionally predict unrealistically low values for extreme input combinations.
            - Next steps like **log-transforming `price`**, **Ridge/Lasso regularization**, **Random Forest**, or **XGBoost** can capture non-linear location and size interactions.
            """
        )


if __name__ == "__main__":
    main()
