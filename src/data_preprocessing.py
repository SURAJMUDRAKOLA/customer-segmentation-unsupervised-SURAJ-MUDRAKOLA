from __future__ import annotations

import numpy as np
import pandas as pd


def load_data(filepath: str) -> pd.DataFrame:
    """Load the raw transaction dataset."""
    print(f"Loading data from {filepath}...")
    return pd.read_csv(filepath)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw transaction dataset for downstream segmentation.

    Steps:
    1. Keep the rows required for customer-level feature engineering.
    2. Parse transaction and DOB dates.
    3. Repair 20xx DOB rollover issues in the original dataset.
    4. Compute customer age at transaction time.
    5. Remove invalid monetary/balance/age records.
    """
    print("Cleaning data...")
    cleaned = df.copy()

    cleaned["CustLocation"] = cleaned["CustLocation"].fillna("Unknown")
    cleaned["CustGender"] = (
        cleaned["CustGender"].fillna("Unknown").astype(str).str.strip().str.upper()
    )
    cleaned["CustGender"] = cleaned["CustGender"].replace({"": "Unknown"})
    cleaned["CustAccountBalance"] = pd.to_numeric(
        cleaned["CustAccountBalance"], errors="coerce"
    )
    cleaned["TransactionAmount (INR)"] = pd.to_numeric(
        cleaned["TransactionAmount (INR)"], errors="coerce"
    )

    cleaned = cleaned.dropna(
        subset=[
            "CustomerID",
            "CustomerDOB",
            "CustGender",
            "CustAccountBalance",
            "TransactionDate",
            "TransactionAmount (INR)",
        ]
    ).copy()

    cleaned["TransactionDate"] = pd.to_datetime(
        cleaned["TransactionDate"], format="%d/%m/%y", errors="coerce"
    )
    cleaned["CustomerDOB"] = pd.to_datetime(
        cleaned["CustomerDOB"], format="%d/%m/%y", errors="coerce"
    )
    cleaned = cleaned.dropna(subset=["TransactionDate", "CustomerDOB"]).copy()

    century_fix_mask = (
        cleaned["CustomerDOB"].dt.year > cleaned["TransactionDate"].dt.year
    )
    cleaned.loc[century_fix_mask, "CustomerDOB"] = (
        cleaned.loc[century_fix_mask, "CustomerDOB"] - pd.DateOffset(years=100)
    )

    age_in_years = (
        (cleaned["TransactionDate"] - cleaned["CustomerDOB"]).dt.days / 365.25
    )
    cleaned["Age"] = age_in_years.round().astype(int)

    cleaned["TransactionTime"] = cleaned["TransactionTime"].astype(str).str.zfill(6)

    cleaned = cleaned[
        (cleaned["Age"] >= 15)
        & (cleaned["Age"] <= 100)
        & (cleaned["CustAccountBalance"] >= 0)
        & (cleaned["TransactionAmount (INR)"] > 0)
    ].copy()

    return cleaned.reset_index(drop=True)


def handle_outliers(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Cap outliers using the IQR rule while keeping customers in the dataset.
    """
    print("Handling outliers...")
    adjusted = df.copy()
    for col in cols:
        q1 = adjusted[col].quantile(0.25)
        q3 = adjusted[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        adjusted[col] = np.where(adjusted[col] > upper_bound, upper_bound, adjusted[col])
        adjusted[col] = np.where(adjusted[col] < lower_bound, lower_bound, adjusted[col])

    return adjusted
