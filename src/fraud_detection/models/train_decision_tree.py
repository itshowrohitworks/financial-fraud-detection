# Train and evaluate a Decision Tree fraud classifier:

from pathlib import Path

import joblib
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraud_detection.features.build_features import build_features
from fraud_detection.processing.preprocessing import split_features_target
from fraud_detection.processing.splitting import split_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "outputs" / "models" / "decision_tree.joblib"
)


def main():
    print("DECISION TREE - FRAUD DETECTION:")
    
    # Load cleaned dataset
    df = pd.read_csv(DATA_PATH)

    # Feature engineering
    df = build_features(df)

    # Separate features and target
    X, y = split_features_target(df)

    # Reproduce the same stratified split
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    # Initialize model
    model = DecisionTreeClassifier(
        class_weight="balanced",
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
    )

    # Train
    print("\nTraining Decision Tree...")
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1] # type:ignore

    # Evaluate
    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, y_pred))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, y_pred, digits=4))

    print("\nMODEL METRICS")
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