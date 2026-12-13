# Train and evaluate a Logistic Regression ML Model:

from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection.features.build_features import build_features
from fraud_detection.processing.preprocessing import split_features_target
from fraud_detection.processing.splitting import split_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "outputs" / "models" / "logistic_regression.joblib"
)


def main():
    print("LOGISTIC REGRESSION - FRAUD DETECTION:")

    # Load cleaned data
    df = pd.read_csv(DATA_PATH)

    # Feature engineering
    df = build_features(df)

    # Separate features and target
    X, y = split_features_target(df)

    # Reproduce the same stratified split
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    # Build pipeline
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

    # Train
    print("\nTraining Logistic Regression...")
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    # Evaluate
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    print("\nModel Metrics:")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_probability):.4f}")
    print(f"PR-AUC: {average_precision_score(y_test, y_probability):.4f}")

    # Save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()