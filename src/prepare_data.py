from __future__ import annotations

from pathlib import Path

try:
    from .data_preprocessing import clean_data, handle_outliers, load_data
    from .feature_engineering import CORE_FEATURE_COLUMNS, engineer_features
    from .utils import safe_write_dataframe
except ImportError:
    from data_preprocessing import clean_data, handle_outliers, load_data
    from feature_engineering import CORE_FEATURE_COLUMNS, engineer_features
    from utils import safe_write_dataframe


def build_processed_dataset(raw_path: str, processed_path: str) -> str:
    raw_df = load_data(raw_path)
    cleaned_df = clean_data(raw_df)
    customer_df = engineer_features(cleaned_df)
    processed_df = handle_outliers(customer_df, CORE_FEATURE_COLUMNS)

    target = Path(processed_path)
    safe_write_dataframe(processed_df, target, float_format="%.4f")

    print(f"Processed dataset saved to {target}")
    print(f"Final shape: {processed_df.shape}")
    return str(target)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_path = root / "data" / "raw" / "bank_transactions.csv"
    processed_path = root / "data" / "processed" / "customer_features.csv"
    build_processed_dataset(str(raw_path), str(processed_path))


if __name__ == "__main__":
    main()
