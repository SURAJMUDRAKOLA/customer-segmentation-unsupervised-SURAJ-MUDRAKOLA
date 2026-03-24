from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

if sys.version_info >= (3, 14):
    raise RuntimeError(
        "This project requires Python 3.13.x for the pinned dependencies. "
        f"Detected Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}. "
        "Recreate the virtual environment with Python 3.13 and then run `pip install -r requirements.txt`."
    )

try:
    import pandas as pd
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "Required dependencies are not installed. Activate a Python 3.13 virtual environment "
        "and run `pip install -r requirements.txt` before running `python main.py`."
    ) from exc

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from clustering.dbscan import run_dbscan
from clustering.gmm import run_gmm
from clustering.hierarchical import run_hierarchical
from clustering.kmeans import run_kmeans
from data_check import write_dataset_report
from eda import perform_eda
from evaluation import choose_optimal_k, evaluate_k_range, save_k_selection_outputs
from feature_engineering import get_model_feature_columns, scale_features
from prepare_data import build_processed_dataset
from reporting import (
    attach_business_labels,
    build_business_recommendations,
    build_cluster_profiles,
    build_model_comparison,
)
from utils import (
    apply_pca_and_visualize,
    ensure_directory,
    safe_write_dataframe,
    safe_write_json,
    safe_write_text,
)


RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "bank_transactions.csv"
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "customer_features.csv"
RESULTS_DIR = ROOT_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PCA_DIR = RESULTS_DIR / "pca_outputs"
PLOTS_DIR = RESULTS_DIR / "cluster_plots"
REPORTS_DIR = ROOT_DIR / "reports"


def ensure_project_structure() -> None:
    for directory in [METRICS_DIR, PCA_DIR, PLOTS_DIR, REPORTS_DIR, ROOT_DIR / "data" / "processed"]:
        ensure_directory(directory)


def _format_metric(value: object) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.4f}"


def main() -> None:
    print("--- CUSTOMER SEGMENTATION SYSTEM ---")
    ensure_project_structure()

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_DATA_PATH}")

    write_dataset_report(str(RAW_DATA_PATH), str(REPORTS_DIR / "data_info.txt"))
    processed_path = build_processed_dataset(str(RAW_DATA_PATH), str(PROCESSED_DATA_PATH))
    perform_eda(processed_path, str(PLOTS_DIR))

    processed_df = pd.read_csv(processed_path)
    feature_cols = get_model_feature_columns(processed_df)
    scaled_input, _ = scale_features(processed_df, feature_cols)

    print("\n--- Optimal Cluster Selection ---")
    k_results = evaluate_k_range(scaled_input, min_k=2, max_k=8, sample_size=50000)
    optimal_k = choose_optimal_k(k_results)
    save_k_selection_outputs(
        k_results,
        optimal_k,
        csv_path=METRICS_DIR / "optimal_k_scores.csv",
        plot_path=METRICS_DIR / "elbow_plot.png",
    )
    print(f"Chosen optimal K: {optimal_k}")

    print("\n--- Running Clustering Models ---")
    df_kmeans, _, kmeans_metrics = run_kmeans(processed_path, optimal_k=optimal_k)
    df_gmm, _, gmm_metrics = run_gmm(processed_path, n_components=optimal_k)
    df_hierarchical, _, hierarchical_metrics = run_hierarchical(
        processed_path, sample_size=15000, n_clusters=optimal_k
    )
    df_dbscan, _, dbscan_metrics = run_dbscan(
        processed_path, sample_size=12000, eps=1.4, min_samples=20
    )

    comparison_records = [
        {"Algorithm": "KMeans", **kmeans_metrics},
        {"Algorithm": "Hierarchical", **hierarchical_metrics},
        {"Algorithm": "DBSCAN", **dbscan_metrics},
        {"Algorithm": "GMM", **gmm_metrics},
    ]
    comparison_df = build_model_comparison(comparison_records)
    safe_write_dataframe(comparison_df, METRICS_DIR / "model_comparison.csv")

    best_metric_algorithm = str(comparison_df.iloc[0]["Algorithm"])

    deployment_algorithm = (
        "KMeans"
        if float(kmeans_metrics["Silhouette Score"]) >= float(gmm_metrics["Silhouette Score"])
        else "GMM"
    )

    print("\n--- Model Metrics Summary ---")
    for name, metrics in [
        ("KMeans", kmeans_metrics),
        ("Hierarchical", hierarchical_metrics),
        ("DBSCAN", dbscan_metrics),
        ("GMM", gmm_metrics),
    ]:
        print(
            f"{name}: Silhouette Score = {_format_metric(metrics['Silhouette Score'])} | "
            f"Number of Clusters = {int(metrics['Number of Clusters'])}"
        )

    print(f"Best algorithm based on validation metrics: {best_metric_algorithm}")
    print(f"Selected deployment algorithm for final segmentation: {deployment_algorithm}")

    full_output = df_kmeans.copy()
    full_output["Cluster_GMM"] = df_gmm["Cluster_GMM"]
    safe_write_dataframe(
        full_output,
        METRICS_DIR / "final_clustered_customers.csv",
        float_format="%.4f",
    )

    safe_write_dataframe(
        df_hierarchical,
        METRICS_DIR / "hierarchical_sample_clusters.csv",
        float_format="%.4f",
    )
    safe_write_dataframe(
        df_dbscan,
        METRICS_DIR / "dbscan_sample_clusters.csv",
        float_format="%.4f",
    )

    best_cluster_column = "Cluster_KMeans"
    if deployment_algorithm == "GMM":
        best_cluster_column = "Cluster_GMM"
        best_df = df_gmm.copy()
    else:
        best_df = df_kmeans.copy()

    cluster_profiles = build_cluster_profiles(best_df, best_cluster_column)
    cluster_profiles = attach_business_labels(cluster_profiles)
    safe_write_dataframe(cluster_profiles, METRICS_DIR / "cluster_profiles.csv")

    business_notes = build_business_recommendations(cluster_profiles)
    safe_write_text(business_notes, METRICS_DIR / "business_recommendations.txt")

    print("\n--- PCA Visualizations ---")
    apply_pca_and_visualize(
        df_kmeans,
        feature_cols,
        "Cluster_KMeans",
        PCA_DIR / "kmeans_pca.png",
        title="K-Means Customer Segments",
    )
    apply_pca_and_visualize(
        df_gmm,
        feature_cols,
        "Cluster_GMM",
        PCA_DIR / "gmm_pca.png",
        title="GMM Customer Segments",
    )
    apply_pca_and_visualize(
        df_hierarchical,
        feature_cols,
        "Cluster_Hierarchical",
        PCA_DIR / "hierarchical_pca.png",
        sample_size=15000,
        title="Hierarchical Customer Segments",
    )
    apply_pca_and_visualize(
        df_dbscan[df_dbscan["Cluster_DBSCAN"] != -1].copy()
        if (df_dbscan["Cluster_DBSCAN"] != -1).any()
        else df_dbscan.copy(),
        feature_cols,
        "Cluster_DBSCAN",
        PCA_DIR / "dbscan_pca.png",
        sample_size=12000,
        title="DBSCAN Customer Segments",
    )

    result_summary = {
        "optimal_k": int(optimal_k),
        "best_metric_algorithm": best_metric_algorithm,
        "deployment_algorithm": deployment_algorithm,
        "kmeans_silhouette": round(float(kmeans_metrics["Silhouette Score"]), 4),
        "gmm_silhouette": round(float(gmm_metrics["Silhouette Score"]), 4),
        "hierarchical_silhouette": round(float(hierarchical_metrics["Silhouette Score"]), 4),
        "dbscan_silhouette": round(float(dbscan_metrics["Silhouette Score"]), 4)
        if pd.notna(dbscan_metrics["Silhouette Score"])
        else None,
    }
    safe_write_json(result_summary, METRICS_DIR / "run_summary.json")

    print("\n--- Submission Outputs ---")
    print(f"Processed dataset: {PROCESSED_DATA_PATH}")
    print(f"Optimal K metrics: {METRICS_DIR / 'optimal_k_scores.csv'}")
    print(f"Model comparison: {METRICS_DIR / 'model_comparison.csv'}")
    print(f"Cluster profiles: {METRICS_DIR / 'cluster_profiles.csv'}")
    print(f"Business recommendations: {METRICS_DIR / 'business_recommendations.txt'}")
    print(f"Final clustered customers: {METRICS_DIR / 'final_clustered_customers.csv'}")
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
