from __future__ import annotations

import pandas as pd
from sklearn.mixture import GaussianMixture

try:
    from ..evaluation import evaluate_clusters
    from ..feature_engineering import get_model_feature_columns, scale_features
except ImportError:
    from evaluation import evaluate_clusters
    from feature_engineering import get_model_feature_columns, scale_features


def run_gmm(data_path: str, n_components: int = 4) -> tuple[pd.DataFrame, GaussianMixture, dict]:
    """Run Gaussian Mixture clustering on the full processed dataset."""
    print("Loading data for GMM...")
    df = pd.read_csv(data_path)

    feature_cols = get_model_feature_columns(df)
    model_input, _ = scale_features(df, feature_cols)

    print(f"Training Gaussian Mixture Model with {n_components} components...")
    model = GaussianMixture(n_components=n_components, random_state=42, n_init=3)
    labels = model.fit_predict(model_input)

    metrics = evaluate_clusters(model_input, labels)
    metrics["Number of Clusters"] = int(len(set(labels)))
    metrics["Rows Evaluated"] = int(len(df))

    print(f"--- GMM Results (Components={n_components}) ---")
    print(f"Silhouette Score: {metrics['Silhouette Score']:.4f}")
    print(f"Davies-Bouldin Index: {metrics['Davies-Bouldin Index']:.4f}")
    print(f"Number of Clusters: {metrics['Number of Clusters']}")

    labeled = df.copy()
    labeled["Cluster_GMM"] = labels
    return labeled, model, metrics
