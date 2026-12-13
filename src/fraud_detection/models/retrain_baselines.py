
"""Retrain baseline models using the common 70/15/15 split."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from fraud_detection.features.build_features import build_features


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"

RANDOM_STATE = 2026


def load_and_split():
    df = pd.read_csv(DATA_PATH)
    df = build_features(df)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    return X_train, X_val, y_train, y_val


def evaluate_model(name, model, X_val, y_val):
    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    print(f"\n{'-' * 60}")
    print(name)
    print("-" * 60)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_val,
        predictions,
        digits=4,
        zero_division=0,
    ))

    print("\nValidation Metrics:")
    print(f"Precision: {precision_score(y_val, predictions, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_val, predictions, zero_division=0):.4f}")
    print(f"F1 Score: {f1_score(y_val, predictions, zero_division=0):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_val, probabilities):.4f}")
    print(f"PR-AUC: {average_precision_score(y_val, probabilities):.4f}")


def main():
    print("-" * 60)
    print("COMMON BASELINE MODEL RETRAINING")
    print("-" * 60)

    X_train, X_val, y_train, y_val = load_and_split()

    print("\nDATA SPLIT")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            )),
        ]),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=8,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
        ),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        evaluate_model(name, model, X_val, y_val)

        filename = (
            "logistic_regression.joblib"
            if name == "Logistic Regression"
            else "decision_tree.joblib"
        )

        model_path = MODEL_DIR / filename
        joblib.dump(model, model_path)

        print("\nSaved:", model_path)

    print("\nBaseline retraining completed.")
    print("Final test set has not been evaluated.")


if __name__ == "__main__":
    main()