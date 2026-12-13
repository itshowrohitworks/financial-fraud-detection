# Prepare the cleaned dataset for machine learning:

from pathlib import Path
import pandas as pd

from fraud_detection.data.ingestion import load_transactions
from fraud_detection.features.build_features import build_features
from fraud_detection.processing.splitting import split_dataset
from fraud_detection.processing.preprocessing import split_features_target


def main():
    print("FRAUD DETECTION - DATA PREPARATION:\n")

    PROJECT_ROOT = Path(__file__).resolve().parents[3]

    cleaned_path = (
        PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"
    )

    df = pd.read_csv(cleaned_path)

    # Feature engineering
    df = build_features(df)

    # Separate predictors and target
    X, y = split_features_target(df)

    # Split data
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print("\nDATASET SHAPES")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    print("\nTRAINING CLASS DISTRIBUTION")
    print(y_train.value_counts().sort_index())

    print("\nTESTING CLASS DISTRIBUTION")
    print(y_test.value_counts().sort_index())

    print("\nFRAUD PERCENTAGES")
    print(f"Training: {y_train.mean() * 100:.4f}%")
    print(f"Testing:  {y_test.mean() * 100:.4f}%")


if __name__ == "__main__":
    main()