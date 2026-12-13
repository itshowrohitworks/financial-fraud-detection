# Train and evaluate an XGBoost fraud detection model:

from pathlib import Path

import joblib
import pandas as pd

from xgboost import XGBClassifier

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
    PROJECT_ROOT / "outputs" / "models" / "xgboost.joblib"
)


def main():
    print("XGBOOST - FRAUD DETECTION")
    
    df = pd.read_csv(DATA_PATH)
    df = build_features(df)

    X, y = split_features_target(df)

    # Same 70/15/15 split as Random Forest.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=2026,
        stratify=y,
    )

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

    # Account for the class imbalance in training data.
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    scale_pos_weight = negative_count / positive_count

    print(f"\nScale positive weight: {scale_pos_weight:.2f}")

    model = XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining XGBoost...")
    model.fit(X_train, y_train)

    # Validation evaluation only.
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

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")
    print("Final test set has not been evaluated.")


if __name__ == "__main__":
    main()