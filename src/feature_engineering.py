from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler


CORE_FEATURE_COLUMNS = [
    "Recency",
    "TenureDays",
    "Frequency",
    "FrequencyPerActiveDay",
    "Monetary",
    "AvgTransactionValue",
    "TransactionAmountStd",
    "AvgAccountBalance",
    "Age",
    "Spend_to_Balance_Ratio",
    "Activity_Score",
    "PreferredTransactionHour",
    "WeekendTransactionRatio",
]

PROFILE_COLUMNS = [
    "Recency",
    "TenureDays",
    "Frequency",
    "Monetary",
    "AvgTransactionValue",
    "AvgAccountBalance",
    "Age",
    "Spend_to_Balance_Ratio",
    "Activity_Score",
    "PreferredTransactionHour",
    "WeekendTransactionRatio",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build customer-level segmentation features from transaction-level data.
    """
    print("Engineering features...")
    working = df.copy()

    working["TransactionTime"] = working["TransactionTime"].astype(str).str.zfill(6)
    working["TransactionHour"] = pd.to_numeric(
        working["TransactionTime"].str[:2], errors="coerce"
    ).fillna(0)
    working["IsWeekendTransaction"] = (
        working["TransactionDate"].dt.dayofweek >= 5
    ).astype(int)

    ref_date = working["TransactionDate"].max() + pd.Timedelta(days=1)

    customer_df = (
        working.groupby("CustomerID")
        .agg(
            Recency=("TransactionDate", lambda x: (ref_date - x.max()).days),
            TenureDays=("TransactionDate", lambda x: (ref_date - x.min()).days),
            Frequency=("TransactionID", "count"),
            Monetary=("TransactionAmount (INR)", "sum"),
            AvgTransactionValue=("TransactionAmount (INR)", "mean"),
            TransactionAmountStd=("TransactionAmount (INR)", "std"),
            AvgAccountBalance=("CustAccountBalance", "mean"),
            Age=("Age", "median"),
            PreferredTransactionHour=("TransactionHour", "median"),
            WeekendTransactionRatio=("IsWeekendTransaction", "mean"),
            Gender=("CustGender", lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown"),
        )
        .reset_index()
    )

    customer_df["TransactionAmountStd"] = customer_df["TransactionAmountStd"].fillna(0)
    customer_df["WeekendTransactionRatio"] = customer_df["WeekendTransactionRatio"].fillna(0)
    customer_df["PreferredTransactionHour"] = customer_df["PreferredTransactionHour"].fillna(0)

    customer_df["FrequencyPerActiveDay"] = customer_df["Frequency"] / (
        customer_df["TenureDays"] + 1
    )
    customer_df["Spend_to_Balance_Ratio"] = customer_df["Monetary"] / (
        customer_df["AvgAccountBalance"] + 1
    )
    customer_df["Activity_Score"] = (
        customer_df["FrequencyPerActiveDay"] * customer_df["Monetary"]
    ) / (customer_df["Recency"] + 1)

    customer_df["Spend_to_Balance_Ratio"] = customer_df["Spend_to_Balance_Ratio"].clip(lower=0)
    customer_df["Activity_Score"] = customer_df["Activity_Score"].clip(lower=0)

    print("Encoding categorical features...")
    customer_df = pd.get_dummies(customer_df, columns=["Gender"], prefix="Gender")

    bool_cols = customer_df.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        customer_df[bool_cols] = customer_df[bool_cols].astype(int)

    return customer_df


def get_model_feature_columns(df: pd.DataFrame) -> list[str]:
    gender_columns = sorted(col for col in df.columns if col.startswith("Gender_"))
    return CORE_FEATURE_COLUMNS + gender_columns


def scale_features(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Standardize model features for distance-based clustering.
    """
    scaled = df[feature_cols].astype(float).copy()
    scaler = StandardScaler()
    scaled.loc[:, feature_cols] = scaler.fit_transform(scaled[feature_cols])
    return scaled, scaler
