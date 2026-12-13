# Initial fraud detection data pipeline:

from fraud_detection.data.ingestion import load_transactions
from fraud_detection.processing.validation import (
    validate_transactions,
)


def main():
    print("FINANCIAL FRAUD DETECTION\n")
    print("\nDATA INGESTION AND VALIDATION\n")

    transactions = load_transactions()

    print("\nDataset loaded.")

    report = validate_transactions(transactions)

    print("\nDATA QUALITY REPORT")

    for metric, value in report.items():
        print(f"{metric}: {value}")

    print("\nDataset information:")
    transactions.info()


if __name__ == "__main__":
    main()