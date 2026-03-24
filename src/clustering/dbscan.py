from __future__ import annotations

import pandas as pd
from sklearn.cluster import DBSCAN

try:
    from ..evaluation import evaluate_clusters
    from ..feature_engineering import get_model_feature_columns, scale_features
except ImportError:
    from evaluation import evaluate_clusters
    from feature_engineering import get_model_feature_columns, scale_features


def run_dbscan(
    data_path: str,
    sample_size: int = 12000,
    eps: float = 1.4,
    min_samples: int = 20,
) -> tuple[pd.DataFrame, DBSCAN, dict]:
    """
    Run DBSCAN on a sample. The dataset is too large for a full DBSCAN pass in normal memory.
    """
    print("Loading data for DBSCAN...")
    df = pd.read_csv(data_path)
    sampled = df.sample(n=min(sample_size, len(df)), random_state=42).copy()

    feature_cols = get_model_feature_columns(sampled)
    model_input, _ = scale_features(sampled, feature_cols)

    print(f"Training DBSCAN with eps={eps} and min_samples={min_samples}...")
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(model_input)

    noise_mask = labels == -1
    clustered_mask = ~noise_mask
    cluster_count = len(set(labels)) - (1 if -1 in labels else 0)

    metrics = {
        "Silhouette Score": float("nan"),
        "Davies-Bouldin Index": float("nan"),
        "Number of Clusters": int(cluster_count),
        "Noise Points": int(noise_mask.sum()),
        "Rows Evaluated": int(len(sampled)),
    }

    if cluster_count >= 2 and clustered_mask.sum() > 1:
        evaluated = evaluate_clusters(model_input[clustered_mask], labels[clustered_mask])
        metrics["Silhouette Score"] = evaluated["Silhouette Score"]
        metrics["Davies-Bouldin Index"] = evaluated["Davies-Bouldin Index"]

    print("--- DBSCAN Results ---")
    print(f"Silhouette Score: {metrics['Silhouette Score']:.4f}")
    print(f"Davies-Bouldin Index: {metrics['Davies-Bouldin Index']:.4f}")
    print(f"Number of Clusters: {metrics['Number of Clusters']}")
    print(f"Noise Points: {metrics['Noise Points']}")

    sampled["Cluster_DBSCAN"] = labels
    return sampled, model, metrics
