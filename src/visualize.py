"""Matplotlib & Seaborn visualization generators for EDA and model evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend so scripts run anywhere.
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FEATURE_LABELS, PLOTS_DIR, TARGET_COL

# Clean, modern visual theme used across every figure.
sns.set_theme(style="whitegrid", palette="deep")
PRIMARY_COLOR = "#2563EB"
ACCENT_COLOR = "#0F766E"
WARNING_COLOR = "#DC2626"
MUTED_COLOR = "#64748B"


def _currency_formatter(x: float, _pos: int) -> str:
    sign = "-" if x < 0 else ""
    ax_val = abs(x)
    if ax_val >= 1_000_000:
        return f"{sign}${ax_val / 1_000_000:.1f}M"
    if ax_val >= 1_000:
        return f"{sign}${ax_val / 1_000:.0f}K"
    return f"{sign}${ax_val:.0f}"


def plot_price_distribution(df: pd.DataFrame, save_dir: Path = PLOTS_DIR) -> Path:
    """Plot the distribution of house sale prices (linear & log scale)."""
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / "price_distribution.png"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Raw price histogram (clipped view at 99th percentile for readability).
    p99 = df[TARGET_COL].quantile(0.99)
    clipped = df[TARGET_COL][df[TARGET_COL] <= p99]
    sns.histplot(clipped, bins=45, kde=True, color=PRIMARY_COLOR, ax=axes[0], alpha=0.8)
    median_price = df[TARGET_COL].median()
    mean_price = df[TARGET_COL].mean()
    axes[0].axvline(median_price, color=ACCENT_COLOR, linestyle="--", linewidth=2,
                    label=f"Median: ${median_price:,.0f}")
    axes[0].axvline(mean_price, color=WARNING_COLOR, linestyle=":", linewidth=2,
                    label=f"Mean: ${mean_price:,.0f}")
    axes[0].set_title("House Price Distribution (up to 99th Percentile)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Sale Price (USD)")
    axes[0].set_ylabel("Number of Houses")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    axes[0].legend()

    # Right: Log-transformed price distribution showing near-normality.
    sns.histplot(np.log10(df[TARGET_COL]), bins=45, kde=True, color=ACCENT_COLOR, ax=axes[1], alpha=0.8)
    axes[1].set_title(r"$\log_{10}$(Price) Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel(r"$\log_{10}$(Sale Price in USD)")
    axes[1].set_ylabel("Number of Houses")

    fig.suptitle("Exploratory Analysis: House Price Distribution", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_area_vs_price(df: pd.DataFrame, save_dir: Path = PLOTS_DIR) -> Path:
    """Scatter plot of living area (sq ft) vs. sale price with linear trend line."""
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / "area_vs_price.png"

    fig, ax = plt.subplots(figsize=(10, 6))

    # Color points by construction grade to reveal why area alone doesn't explain price.
    scatter = ax.scatter(
        df["sqft_living"],
        df[TARGET_COL],
        c=df["grade"],
        cmap="viridis",
        alpha=0.45,
        s=18,
        edgecolors="none",
    )
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Construction Grade (1–13)")

    # Overlay simple OLS trend line.
    coeffs = np.polyfit(df["sqft_living"], df[TARGET_COL], deg=1)
    x_line = np.linspace(df["sqft_living"].min(), df["sqft_living"].max(), 200)
    y_line = np.polyval(coeffs, x_line)
    ax.plot(x_line, y_line, color=WARNING_COLOR, linewidth=2.2, linestyle="--",
            label=f"Linear Trend (${coeffs[0]:,.0f} per sq ft)")

    ax.set_title("Living Area (sq ft) vs. House Price (Colored by Grade)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Living Area (sq ft)")
    ax.set_ylabel("Sale Price (USD)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend(loc="upper left")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pd.DataFrame, save_dir: Path = PLOTS_DIR) -> Path:
    """Plot correlation heatmap of numeric features against house price."""
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / "correlation_heatmap.png"

    cols = [
        "price",
        "sqft_living",
        "grade",
        "sqft_above",
        "sqft_living15",
        "bathrooms",
        "view",
        "sqft_basement",
        "bedrooms",
        "lat",
        "waterfront",
        "floors",
        "yr_renovated",
        "sqft_lot",
        "yr_built",
        "condition",
        "long",
    ]
    available_cols = [c for c in cols if c in df.columns]
    corr = df[available_cols].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Housing Features", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    r2: float,
    save_dir: Path = PLOTS_DIR,
) -> Path:
    """Plot actual vs. predicted house prices on the held-out test set."""
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / "actual_vs_predicted.png"

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(y_true, y_pred, alpha=0.35, s=18, color=PRIMARY_COLOR, edgecolors="none", label="Test Houses")

    min_val = min(float(np.min(y_true)), float(np.min(y_pred)))
    max_val = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([min_val, max_val], [min_val, max_val], color=WARNING_COLOR, linestyle="--", linewidth=2,
            label="Perfect Prediction (Actual = Predicted)")

    ax.set_title(f"Actual vs. Predicted House Prices (Test Set, R² = {r2:.4f})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Actual Price (USD)")
    ax.set_ylabel("Predicted Price (USD)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    ax.legend(loc="upper left")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_dir: Path = PLOTS_DIR,
) -> Path:
    """Plot residuals vs. predicted values and the residual error histogram."""
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / "residuals_distribution.png"

    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.3, s=15, color=ACCENT_COLOR, edgecolors="none")
    axes[0].axhline(0, color=WARNING_COLOR, linestyle="--", linewidth=1.8)
    axes[0].set_title("Residuals vs. Predicted Price", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted Price (USD)")
    axes[0].set_ylabel("Residual: Actual − Predicted (USD)")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))

    # Clip tails at 1st/99th percentile strictly for visual clarity of the core distribution.
    lo, hi = np.percentile(residuals, [1, 99])
    sns.histplot(residuals[(residuals >= lo) & (residuals <= hi)], bins=45, kde=True,
                 color=PRIMARY_COLOR, ax=axes[1], alpha=0.8)
    axes[1].axvline(0, color=WARNING_COLOR, linestyle="--", linewidth=1.8)
    axes[1].set_title("Residual Error Distribution (1st–99th Percentile)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Prediction Error (USD)")
    axes[1].set_ylabel("Count")
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))

    fig.suptitle("Residual Diagnostics (Linear Regression Baseline)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_performance(
    model_comparisons: List[Dict[str, object]],
    save_dir: Path = PLOTS_DIR,
) -> Path:
    """Compare progressive Linear Regression feature sets across R², MAE, and RMSE."""
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / "model_performance.png"

    names = [str(m["name"]) for m in model_comparisons]
    r2_scores = [float(m["test_r2"]) for m in model_comparisons]
    mae_scores = [float(m["test_mae"]) for m in model_comparisons]
    rmse_scores = [float(m["test_rmse"]) for m in model_comparisons]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = [MUTED_COLOR, ACCENT_COLOR, PRIMARY_COLOR][: len(names)]

    # R² Score (higher is better)
    bars0 = axes[0].bar(names, r2_scores, color=colors, edgecolor="white")
    axes[0].set_title("Test R² Score (Higher is Better)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("R² Score")
    axes[0].set_ylim(0, 1.0)
    for bar, val in zip(bars0, r2_scores):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}",
                     ha="center", va="bottom", fontweight="bold", fontsize=10)
    axes[0].tick_params(axis="x", rotation=15)

    # MAE (lower is better)
    bars1 = axes[1].bar(names, mae_scores, color=colors, edgecolor="white")
    axes[1].set_title("Test MAE (Lower is Better)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Mean Absolute Error (USD)")
    axes[1].set_ylim(0, max(mae_scores) * 1.15)
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    for bar, val in zip(bars1, mae_scores):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + max(mae_scores) * 0.025,
                     f"${val / 1000:.0f}K", ha="center", va="bottom", fontweight="bold", fontsize=10)
    axes[1].tick_params(axis="x", rotation=15)

    # RMSE (lower is better)
    bars2 = axes[2].bar(names, rmse_scores, color=colors, edgecolor="white")
    axes[2].set_title("Test RMSE (Lower is Better)", fontsize=12, fontweight="bold")
    axes[2].set_ylabel("Root Mean Squared Error (USD)")
    axes[2].set_ylim(0, max(rmse_scores) * 1.15)
    axes[2].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    for bar, val in zip(bars2, rmse_scores):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + max(rmse_scores) * 0.025,
                     f"${val / 1000:.0f}K", ha="center", va="bottom", fontweight="bold", fontsize=10)
    axes[2].tick_params(axis="x", rotation=15)

    fig.suptitle("Linear Regression Model Performance Comparison", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
