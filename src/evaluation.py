from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

try:
    from .utils import safe_save_plot, safe_write_dataframe
except ImportError:
    from utils import safe_save_plot, safe_write_dataframe


def _sample_rows(data: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    if len(data) <= sample_size:
        return data
    return data.sample(n=sample_size, random_state=42)


def evaluate_clusters(
    data: pd.DataFrame,
    labels: np.ndarray | pd.Series,
    sample_size: int = 20000,
) -> dict[str, float]:
    """
    Evaluate clustering quality with Silhouette and Davies-Bouldin metrics.
    """
    label_array = np.asarray(labels)
    n_clusters = len(set(label_array))
    if n_clusters < 2:
        return {"Silhouette Score": float("nan"), "Davies-Bouldin Index": float("nan")}

    if len(data) > sample_size:
        sample_indices = pd.Series(range(len(data))).sample(sample_size, random_state=42)
        data_sample = data.iloc[sample_indices]
        labels_sample = label_array[sample_indices]
    else:
        data_sample = data
        labels_sample = label_array

    silhouette = silhouette_score(data_sample, labels_sample)
    db_index = davies_bouldin_score(data_sample, labels_sample)
    return {"Silhouette Score": float(silhouette), "Davies-Bouldin Index": float(db_index)}


def _elbow_distances(k_values: list[int], inertias: list[float]) -> np.ndarray:
    points = np.column_stack([k_values, inertias])
    start = points[0]
    end = points[-1]
    line = end - start
    line_norm = np.linalg.norm(line)
    if line_norm == 0:
        return np.zeros(len(points))

    distances = []
    for point in points:
        projected = np.abs(np.cross(line, point - start)) / line_norm
        distances.append(projected)

    return np.asarray(distances)


def evaluate_k_range(
    data: pd.DataFrame,
    min_k: int = 2,
    max_k: int = 8,
    sample_size: int = 50000,
) -> pd.DataFrame:
    """
    Evaluate KMeans quality across a candidate K range.
    """
    sampled = _sample_rows(data, sample_size)
    records: list[dict[str, float]] = []

    print("Running optimal K evaluation...")
    for k in range(min_k, max_k + 1):
        model = MiniBatchKMeans(
            n_clusters=k,
            random_state=42,
            batch_size=5000,
            n_init=5,
        )
        labels = model.fit_predict(sampled)
        metrics = evaluate_clusters(sampled, labels, sample_size=min(sample_size, 20000))
        records.append(
            {
                "K": k,
                "Inertia": float(model.inertia_),
                "Silhouette Score": metrics["Silhouette Score"],
                "Davies-Bouldin Index": metrics["Davies-Bouldin Index"],
            }
        )

    results = pd.DataFrame(records)
    results["Elbow Distance"] = _elbow_distances(
        results["K"].tolist(), results["Inertia"].tolist()
    )
    return results


def choose_optimal_k(results: pd.DataFrame) -> int:
    """
    Select K using a blended score from separation and elbow strength.
    """
    scored = results.copy()
    scored["Silhouette Rank"] = scored["Silhouette Score"].rank(ascending=False, method="min")
    scored["DBI Rank"] = scored["Davies-Bouldin Index"].rank(ascending=True, method="min")
    scored["Elbow Rank"] = scored["Elbow Distance"].rank(ascending=False, method="min")
    scored["Composite Rank"] = (
        0.4 * scored["Silhouette Rank"]
        + 0.35 * scored["DBI Rank"]
        + 0.25 * scored["Elbow Rank"]
    )
    best_row = scored.sort_values(
        by=["Composite Rank", "Silhouette Score", "Davies-Bouldin Index"],
        ascending=[True, False, True],
    ).iloc[0]
    return int(best_row["K"])


def save_k_selection_outputs(
    results: pd.DataFrame,
    chosen_k: int,
    csv_path: str | Path,
    plot_path: str | Path,
) -> None:
    safe_write_dataframe(results, csv_path)

    plt.figure(figsize=(8, 5))
    plt.plot(results["K"], results["Inertia"], marker="o", linestyle="--")
    plt.axvline(chosen_k, color="tab:red", linestyle=":", label=f"Chosen K = {chosen_k}")
    plt.title("Elbow Method for Optimal K")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    safe_save_plot(plot_path, dpi=200)
    plt.close()
