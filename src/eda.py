from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

try:
    from .utils import safe_save_plot
except ImportError:
    from utils import safe_save_plot


EDA_COLUMNS = [
    "Recency",
    "TenureDays",
    "Frequency",
    "FrequencyPerActiveDay",
    "Monetary",
    "AvgTransactionValue",
    "AvgAccountBalance",
    "Age",
    "Spend_to_Balance_Ratio",
    "Activity_Score",
]


def perform_eda(data_path: str, plot_dir: str) -> None:
    print("Generating EDA plots...")
    output_dir = Path(plot_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    sample_df = df.sample(n=min(10000, len(df)), random_state=42).copy()

    for col in EDA_COLUMNS:
        plt.figure(figsize=(8, 4))
        sns.histplot(df[col], kde=True, bins=40)
        plt.title(f"Distribution of {col}")
        plt.tight_layout()
        safe_save_plot(output_dir / f"univ_{col}.png", dpi=200)
        plt.close()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=sample_df,
        x="AvgAccountBalance",
        y="Monetary",
        alpha=0.5,
        s=25,
    )
    plt.title("Average Balance vs Monetary Value")
    plt.tight_layout()
    safe_save_plot(output_dir / "bivar_Balance_vs_Spend.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=sample_df,
        x="Age",
        y="Activity_Score",
        alpha=0.5,
        s=25,
    )
    plt.title("Age vs Activity Score")
    plt.tight_layout()
    safe_save_plot(output_dir / "bivar_Age_vs_Activity.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=sample_df,
        x="Age",
        y="Monetary",
        alpha=0.5,
        s=25,
    )
    plt.title("Age vs Monetary Value")
    plt.tight_layout()
    safe_save_plot(output_dir / "bivar_Age_vs_Monetary.png", dpi=200)
    plt.close()

    plt.figure(figsize=(11, 8))
    corr = df[EDA_COLUMNS].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap of Engineered Features")
    plt.tight_layout()
    safe_save_plot(output_dir / "multivar_correlation_heatmap.png", dpi=200)
    plt.close()
