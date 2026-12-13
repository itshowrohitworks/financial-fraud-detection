
# Clean transaction data for downstream analysis and modelling."""

from pathlib import Path

import pandas as pd

from fraud_detection.data.ingestion import load_transactions
from fraud_detection.processing.validation import validate_transactions

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    cleaned_df = df.drop_duplicates().copy()

    return cleaned_df


def main() -> None:
    transactions = load_transactions()

    print("VALIDATING RAW DATA")
    validation_report = validate_transactions(transactions)
    print(validation_report)

    cleaned_transactions = clean_transactions(transactions)

    print("\nCLEANING REPORT")
    print(f"Original rows: {len(transactions):,}")
    print(f"Cleaned rows: {len(cleaned_transactions):,}")
    print(f"Removed rows: {len(transactions) - len(cleaned_transactions):,}")

    print("\nCLEANED CLASS DISTRIBUTION")
    print(cleaned_transactions["Class"].value_counts().sort_index())

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_transactions.to_csv(PROCESSED_DATA_PATH, index=False)

    print(f"\nCleaned dataset saved to: {PROCESSED_DATA_PATH}")


if __name__ == "__main__":
    main()