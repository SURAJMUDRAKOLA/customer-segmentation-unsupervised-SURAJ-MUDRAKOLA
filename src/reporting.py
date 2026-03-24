from __future__ import annotations

import pandas as pd

try:
    from .feature_engineering import PROFILE_COLUMNS
except ImportError:
    from feature_engineering import PROFILE_COLUMNS


def build_model_comparison(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return df

    sort_cols = ["Silhouette Score", "Davies-Bouldin Index"]
    return df.sort_values(by=sort_cols, ascending=[False, True]).reset_index(drop=True)


def build_cluster_profiles(df: pd.DataFrame, cluster_col: str) -> pd.DataFrame:
    gender_columns = sorted(col for col in df.columns if col.startswith("Gender_"))
    profile_columns = PROFILE_COLUMNS + gender_columns

    summary = (
        df.groupby(cluster_col)[profile_columns]
        .mean()
        .round(2)
        .reset_index()
        .rename(columns={cluster_col: "Cluster"})
    )

    counts = df[cluster_col].value_counts().sort_index()
    summary["Cluster Size"] = summary["Cluster"].map(counts)
    summary["Cluster Share (%)"] = (
        summary["Cluster"].map(counts) / len(df) * 100
    ).round(2)
    return summary


def assign_business_labels(profile_df: pd.DataFrame) -> dict[int, str]:
    remaining = set(profile_df["Cluster"].tolist())
    labels: dict[int, str] = {}

    premium_cluster = int(profile_df.sort_values(["Monetary", "AvgAccountBalance"], ascending=False).iloc[0]["Cluster"])
    labels[premium_cluster] = "Premium Customers"
    remaining.discard(premium_cluster)

    if remaining:
        dormant_cluster = int(
            profile_df[profile_df["Cluster"].isin(remaining)]
            .sort_values(["Recency", "Monetary"], ascending=[False, True])
            .iloc[0]["Cluster"]
        )
        labels[dormant_cluster] = "Dormant / At-Risk Customers"
        remaining.discard(dormant_cluster)

    if remaining:
        active_cluster = int(
            profile_df[profile_df["Cluster"].isin(remaining)]
            .sort_values(["Recency", "Activity_Score"], ascending=[True, False])
            .iloc[0]["Cluster"]
        )
        labels[active_cluster] = "Recently Active Everyday Customers"
        remaining.discard(active_cluster)

    if remaining:
        occasional_cluster = int(
            profile_df[profile_df["Cluster"].isin(remaining)]
            .sort_values(["Monetary", "AvgTransactionValue"], ascending=True)
            .iloc[0]["Cluster"]
        )
        labels[occasional_cluster] = "Mid-Value Occasional Customers"
        remaining.discard(occasional_cluster)

    generic_names = [
        "Growth Potential Customers",
        "Balanced Everyday Customers",
        "Emerging Value Customers",
    ]
    for cluster, label in zip(sorted(remaining), generic_names):
        labels[int(cluster)] = label

    return labels


def attach_business_labels(profile_df: pd.DataFrame) -> pd.DataFrame:
    label_map = assign_business_labels(profile_df)
    labeled = profile_df.copy()
    labeled["Business Label"] = labeled["Cluster"].map(label_map)
    return labeled


def build_business_recommendations(profile_df: pd.DataFrame) -> str:
    highest_revenue = profile_df.sort_values("Monetary", ascending=False).iloc[0]["Business Label"]
    premium_target = profile_df.sort_values(["AvgAccountBalance", "Monetary"], ascending=False).iloc[0]["Business Label"]
    churn_risk = profile_df.sort_values(["Recency", "Activity_Score"], ascending=[False, True]).iloc[0]["Business Label"]
    retention_need = profile_df.sort_values(["Recency", "Monetary"], ascending=[False, True]).iloc[0]["Business Label"]

    lines = [
        "Business Recommendations",
        "",
        f"Highest revenue segment: {highest_revenue}",
        f"Premium marketing target: {premium_target}",
        f"Likely churn segment: {churn_risk}",
        f"Retention priority segment: {retention_need}",
        "",
    ]

    for _, row in profile_df.iterrows():
        label = row["Business Label"]
        cluster = int(row["Cluster"])
        lines.append(f"Cluster {cluster} - {label}")
        if label == "Premium Customers":
            lines.append("Recommendation: retain with VIP offers, premium service, and relationship-led upsell campaigns.")
        elif label == "Dormant / At-Risk Customers":
            lines.append("Recommendation: run win-back campaigns, limited-time cashback offers, and inactivity alerts.")
        elif label == "Recently Active Everyday Customers":
            lines.append("Recommendation: use loyalty nudges, basket-building offers, and timely reminders to grow average spend.")
        elif label == "Mid-Value Occasional Customers":
            lines.append("Recommendation: use targeted bundles, reminder campaigns, and value-led upsell nudges to raise spend.")
        else:
            lines.append("Recommendation: nurture with targeted offers and monitor for growth into premium behavior.")
        lines.append("")

    return "\n".join(lines).strip()
