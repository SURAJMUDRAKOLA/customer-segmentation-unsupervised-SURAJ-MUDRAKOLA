from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans

try:
    from ..evaluation import evaluate_clusters
    from ..feature_engineering import get_model_feature_columns, scale_features
except ImportError:
    from evaluation import evaluate_clusters
    from feature_engineering import get_model_feature_columns, scale_features


def run_kmeans(data_path: str, optimal_k: int = 4) -> tuple[pd.DataFrame, KMeans, dict]:
    """Run K-Means clustering on the full processed dataset."""
    print("Loading data for K-Means...")
    df = pd.read_csv(data_path)

    feature_cols = get_model_feature_columns(df)
    model_input, _ = scale_features(df, feature_cols)

    print(f"Training KMeans with K={optimal_k}...")
    model = KMeans(n_clusters=optimal_k, random_state=42, n_init=15)
    labels = model.fit_predict(model_input)

    metrics = evaluate_clusters(model_input, labels)
    metrics["Number of Clusters"] = int(len(set(labels)))
    metrics["Rows Evaluated"] = int(len(df))

    print(f"--- K-Means Results (K={optimal_k}) ---")
    print(f"Silhouette Score: {metrics['Silhouette Score']:.4f}")
    print(f"Davies-Bouldin Index: {metrics['Davies-Bouldin Index']:.4f}")
    print(f"Number of Clusters: {metrics['Number of Clusters']}")

    labeled = df.copy()
    labeled["Cluster_KMeans"] = labels
    return labeled, model, metrics
