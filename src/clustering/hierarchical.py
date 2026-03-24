from __future__ import annotations

import pandas as pd
from sklearn.cluster import AgglomerativeClustering

try:
    from ..evaluation import evaluate_clusters
    from ..feature_engineering import get_model_feature_columns, scale_features
except ImportError:
    from evaluation import evaluate_clusters
    from feature_engineering import get_model_feature_columns, scale_features


def run_hierarchical(
    data_path: str,
    sample_size: int = 15000,
    n_clusters: int = 4,
) -> tuple[pd.DataFrame, AgglomerativeClustering, dict]:
    """
    Run hierarchical clustering on a sample to avoid O(N^2) memory blow-ups.
    """
    print("Loading data for Hierarchical Clustering...")
    df = pd.read_csv(data_path)
    sampled = df.sample(n=min(sample_size, len(df)), random_state=42).copy()

    feature_cols = get_model_feature_columns(sampled)
    model_input, _ = scale_features(sampled, feature_cols)

    print(f"Training AgglomerativeClustering with K={n_clusters}...")
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels = model.fit_predict(model_input)

    metrics = evaluate_clusters(model_input, labels)
    metrics["Number of Clusters"] = int(len(set(labels)))
    metrics["Rows Evaluated"] = int(len(sampled))

    print(f"--- Hierarchical Results (K={n_clusters}) ---")
    print(f"Silhouette Score: {metrics['Silhouette Score']:.4f}")
    print(f"Davies-Bouldin Index: {metrics['Davies-Bouldin Index']:.4f}")
    print(f"Number of Clusters: {metrics['Number of Clusters']}")

    sampled["Cluster_Hierarchical"] = labels
    return sampled, model, metrics
