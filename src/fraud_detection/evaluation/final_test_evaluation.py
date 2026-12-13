# Final untouched test-set evaluation for selected fraud models:

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
)

from fraud_detection.features.build_features import build_features
from fraud_detection.models.fraud_mlp import FraudMLP


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"

RANDOM_STATE = 2026
BATCH_SIZE = 2048

# Frozen thresholds selected using validation data.
THRESHOLDS = {
    "XGBoost - Default": 0.5,
    "XGBoost - 90% Recall Target": 0.00183093,
    "Weighted ANN - 90% Recall Target": 0.73614573,
    "Focal Loss ANN - 90% Recall Target": 0.11855503,
}


def load_test_data():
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

    print("\nDATA SPLIT")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Final test:", X_test.shape)

    return X_train, X_test, y_test.to_numpy()


def predict_ann(model_file, scaler_file, X_train, X_test, device):
    scaler = joblib.load(MODEL_DIR / scaler_file)
    X_test_scaled = scaler.transform(X_test)

    model = FraudMLP(
        input_features=X_train.shape[1]
    ).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_DIR / model_file,
            map_location=device,
        )
    )

    model.eval()

    tensor = torch.tensor(
        X_test_scaled,
        dtype=torch.float32,
    )

    probabilities = []

    with torch.no_grad():
        for start in range(0, len(tensor), BATCH_SIZE):
            batch = tensor[start:start + BATCH_SIZE].to(device)

            logits = model(batch)
            scores = torch.sigmoid(logits)

            probabilities.extend(
                scores.cpu().numpy().ravel()
            )

    return np.asarray(probabilities)


def evaluate_configuration(name, y_true, probabilities, threshold):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    metrics = {
        "configuration": name,
        "threshold": threshold,
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }

    print(f"\n{'-' * 65}")
    print(name)
    print("-" * 65)

    print(f"Frozen threshold: {threshold:.8f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            predictions,
            digits=4,
            zero_division=0,
        )
    )

    print("\nMetrics:")
    for key, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.6f}")

    return metrics, matrix


def main():
    print("-" * 65)
    print("FINAL FRAUD DETECTION TEST EVALUATION")
    print("-" * 65)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    X_train, X_test, y_test = load_test_data()

    print("\nTEST CLASS DISTRIBUTION")
    print(pd.Series(y_test).value_counts().sort_index())

    results = []
    matrices = {}

    # XGBoost probabilities.
    print("\nLoading XGBoost...")
    xgb_model = joblib.load(
        MODEL_DIR / "xgboost.joblib"
    )

    xgb_probabilities = xgb_model.predict_proba(
        X_test
    )[:, 1]

    # XGBoost at default threshold.
    metrics, matrix = evaluate_configuration(
        "XGBoost - Default",
        y_test,
        xgb_probabilities,
        THRESHOLDS["XGBoost - Default"],
    )

    results.append(metrics)
    matrices["XGBoost - Default"] = matrix

    # XGBoost at validation-optimized threshold.
    metrics, matrix = evaluate_configuration(
        "XGBoost - 90% Recall Target",
        y_test,
        xgb_probabilities,
        THRESHOLDS["XGBoost - 90% Recall Target"],
    )

    results.append(metrics)
    matrices["XGBoost - 90% Recall Target"] = matrix

    # Weighted ANN.
    print("\nLoading Weighted ANN...")

    weighted_probabilities = predict_ann(
        "fraud_mlp_weighted.pth",
        "fraud_mlp_weighted_scaler.joblib",
        X_train,
        X_test,
        device,
    )

    metrics, matrix = evaluate_configuration(
        "Weighted ANN - 90% Recall Target",
        y_test,
        weighted_probabilities,
        THRESHOLDS["Weighted ANN - 90% Recall Target"],
    )

    results.append(metrics)
    matrices["Weighted ANN - 90% Recall Target"] = matrix

    # Focal Loss ANN.
    print("\nLoading Focal Loss ANN...")

    focal_probabilities = predict_ann(
        "fraud_mlp_focal.pth",
        "fraud_mlp_focal_scaler.joblib",
        X_train,
        X_test,
        device,
    )

    metrics, matrix = evaluate_configuration(
        "Focal Loss ANN - 90% Recall Target",
        y_test,
        focal_probabilities,
        THRESHOLDS["Focal Loss ANN - 90% Recall Target"],
    )

    results.append(metrics)
    matrices["Focal Loss ANN - 90% Recall Target"] = matrix

    # Save final comparison report.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        REPORT_DIR / "final_test_comparison.csv",
        index=False,
    )

    print("\n" + "-" * 65)
    print("FINAL TEST COMPARISON")
    print("-" * 65)

    print(
        comparison[
            [
                "configuration",
                "threshold",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
                "false_positives",
                "false_negatives",
            ]
        ].to_string(index=False)
    )

    # Save confusion matrix plots.
    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10),
    )

    for ax, (name, matrix) in zip(
        axes.flatten(),
        matrices.items(),
    ):
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Legitimate", "Fraud"],
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
        )

        ax.set_title(name)

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "final_test_confusion_matrices.png",
        dpi=150,
    )

    plt.show()

    print("\nFINAL TEST ARTIFACTS")
    print("Report:", REPORT_DIR / "final_test_comparison.csv")
    print("Chart:", CHART_DIR / "final_test_confusion_matrices.png")

    print("\nFinal test evaluation completed.")

if __name__ == "__main__":
    main()