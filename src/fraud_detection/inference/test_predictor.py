# Test the fraud prediction pipeline:

from fraud_detection.inference.predictor import (
    predict_fraud_probability,
)


def main():
    # A legitimate example transaction from the cleaned dataset
    # is preferable to invented feature values.
    import pandas as pd
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[3]

    data_path = (
        project_root
        / "data"
        / "processed"
        / "transactions_cleaned.csv"
    )

    dataframe = pd.read_csv(data_path)

    legitimate = dataframe.loc[dataframe["Class"] == 0].iloc[0]
    fraud = dataframe.loc[dataframe["Class"] == 1].iloc[0]

    feature_columns = [
        "Time",
        *[f"V{i}" for i in range(1, 29)],
        "Amount",
    ]

    examples = [
        legitimate[feature_columns].to_dict(),
        fraud[feature_columns].to_dict(),
    ]

    probabilities = predict_fraud_probability(examples)

    print("\nFRAUD PREDICTION TEST")
    print("-" * 45)

    for index, probability in enumerate(probabilities):
        print(f"Transaction {index + 1}")
        print(f"Fraud probability: {probability:.6f}")
        print(f"Fraud probability (%): {probability * 100:.2f}%")
        print()


if __name__ == "__main__":
    main()