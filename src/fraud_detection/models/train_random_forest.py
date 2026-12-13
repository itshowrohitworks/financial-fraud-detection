# Train a Random Forest fraud detection model:

from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

from fraud_detection.features.build_features import build_features
from fraud_detection.processing.preprocessing import split_features_target


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "outputs" / "models" / "random_forest.joblib"
)


def main():
    print("RANDOM FOREST - FRAUD DETECTION")

    df = pd.read_csv(DATA_PATH)
    df = build_features(df)

    X, y = split_features_target(df)

    # First: 70% training, 30% temporary.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=2026,
        stratify=y,
    )

    # Second: divide temporary data equally into validation and test.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=2026,
        stratify=y_temp,
    )

    print("\nDATA SPLIT")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Final test:", X_test.shape)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    # Evaluate on validation data only.
    y_pred = model.predict(X_val)
    y_probability = model.predict_proba(X_val)[:, 1]

    print("\nVALIDATION CONFUSION MATRIX")
    print(confusion_matrix(y_val, y_pred))

    print("\nVALIDATION CLASSIFICATION REPORT")
    print(classification_report(y_val, y_pred, digits=4))

    print("\nVALIDATION METRICS")
    print(f"Precision: {precision_score(y_val, y_pred):.4f}")
    print(f"Recall: {recall_score(y_val, y_pred):.4f}")
    print(f"F1 Score: {f1_score(y_val, y_pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_val, y_probability):.4f}")
    print(
        f"PR-AUC: {average_precision_score(y_val, y_probability):.4f}"
    )

    # Save model. Do not evaluate on X_test here.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")
    print("Final test set has not been evaluated.")


if __name__ == "__main__":
    main()