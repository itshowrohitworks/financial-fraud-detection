# Analyze Logistic Regression classification thresholds:

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection.features.build_features import build_features
from fraud_detection.processing.preprocessing import split_features_target
from fraud_detection.processing.splitting import split_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"
)
CHART_PATH = PROJECT_ROOT / "outputs" / "charts" / "threshold_analysis.png"

def main():
    df = pd.read_csv(DATA_PATH)
    df = build_features(df)

    X, y = split_features_target(df)

    # Reproduce the original train/test split.
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    # Split training data into model-training and validation sets.
    X_model_train, X_val, y_model_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=42,
        stratify=y_train,
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        ),
    ])

    print("Training Logistic Regression...")
    model.fit(X_model_train, y_model_train)

    # Validation probabilities.
    probabilities = model.predict_proba(X_val)[:, 1]

    print(
        "\nValidation PR-AUC:",
        round(average_precision_score(y_val, probabilities), 4),
    )

    thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

    results = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        results.append({
            "threshold": threshold,
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "f1_score": f1_score(
                y_val, predictions, zero_division=0
            ),
        })

    results_df = pd.DataFrame(results)

    print("\nVALIDATION THRESHOLD COMPARISON")
    print(results_df.round(4).to_string(index=False))

    # Visualize the trade-off.
    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["threshold"],
        results_df["precision"],
        marker="o",
        label="Precision",
    )

    plt.plot(
        results_df["threshold"],
        results_df["recall"],
        marker="o",
        label="Recall",
    )

    plt.plot(
        results_df["threshold"],
        results_df["f1_score"],
        marker="o",
        label="F1-score",
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Score")
    plt.title("Logistic Regression - Threshold Analysis")
    plt.xticks(thresholds)
    plt.legend()
    plt.grid(True)
    plt.savefig(CHART_PATH, dpi=150)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()