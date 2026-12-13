# Unified validation comparison for all fraud detection models:

from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
)

from fraud_detection.features.build_features import build_features
from fraud_detection.models.fraud_mlp import FraudMLP
from fraud_detection.models.fraud_autoencoder import FraudAutoencoder

from sklearn.metrics import precision_recall_curve


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data/processed/transactions_cleaned.csv"
MODEL_DIR = PROJECT_ROOT / "outputs/models"
CHART_DIR = PROJECT_ROOT / "outputs/charts"
REPORT_DIR = PROJECT_ROOT / "outputs/reports"

RANDOM_STATE = 2026
BATCH_SIZE = 2048


def load_validation_data():
    df = pd.read_csv(DATA_PATH)
    df = build_features(df)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30,
        random_state=RANDOM_STATE, stratify=y
    )

    X_val, _, y_val, _ = train_test_split(
        X_temp, y_temp, test_size=0.50,
        random_state=RANDOM_STATE, stratify=y_temp
    )

    return X_train, X_val, y_val.to_numpy()


def load_ann(model_name, scaler_name, X_train, X_val, device):
    scaler = joblib.load(MODEL_DIR / scaler_name)

    X_val_scaled = scaler.transform(X_val)

    model = FraudMLP(
        input_features=X_train.shape[1]
    ).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_DIR / model_name,
            map_location=device,
        )
    )

    model.eval()

    tensor = torch.tensor(
        X_val_scaled,
        dtype=torch.float32,
    )

    probabilities = []

    with torch.no_grad():
        for start in range(0, len(tensor), BATCH_SIZE):
            batch = tensor[start:start + BATCH_SIZE].to(device)
            logits = model(batch)
            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.cpu().numpy().ravel()
            )

    return np.asarray(probabilities)


def load_autoencoder_scores(X_train, X_val, device):
    scaler = joblib.load(
        MODEL_DIR / "fraud_autoencoder_scaler.joblib"
    )

    X_val_scaled = scaler.transform(X_val)

    model = FraudAutoencoder(
        input_features=X_train.shape[1]
    ).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_DIR / "fraud_autoencoder.pth",
            map_location=device,
        )
    )

    model.eval()

    tensor = torch.tensor(
        X_val_scaled,
        dtype=torch.float32,
    )

    scores = []

    with torch.no_grad():
        for start in range(0, len(tensor), BATCH_SIZE):
            batch = tensor[start:start + BATCH_SIZE].to(device)
            reconstructed = model(batch)

            errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=1,
            )

            scores.extend(errors.cpu().numpy())

    return np.asarray(scores)


def evaluate_scores(y_true, scores, threshold=0.5):
    predictions = (scores >= threshold).astype(int)

    return {
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "confusion_matrix": confusion_matrix(
            y_true, predictions
        ),
    }


def find_threshold_at_target_recall(
    y_true,
    scores,
    target_recall=0.90,
):
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        scores,
    )

    # The last precision/recall entry has no corresponding threshold.
    valid_indices = np.where(
        recall[:-1] >= target_recall
    )[0]

    if len(valid_indices) == 0:
        return None

    best_index = valid_indices[
        np.argmax(precision[valid_indices])
    ]

    return {
        "threshold": float(thresholds[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "f1": float(
            2 * precision[best_index] * recall[best_index]
            / (precision[best_index] + recall[best_index] + 1e-12)
        ),
    }

def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("-" * 65)
    print("UNIFIED FRAUD DETECTION MODEL COMPARISON")
    print("-" * 65)

    X_train, X_val, y_val = load_validation_data()

    results = {}
    score_arrays = {}
    

    # Traditional ML models.
    for name, filename in [
        ("Logistic Regression", "logistic_regression.joblib"),
        ("Decision Tree", "decision_tree.joblib"),
        ("Random Forest", "random_forest.joblib"),
        ("XGBoost", "xgboost.joblib"),
    ]:
        model = joblib.load(MODEL_DIR / filename)

        start = time.perf_counter()
        scores = model.predict_proba(X_val)[:, 1]
        elapsed = time.perf_counter() - start

        score_arrays[name] = scores

        results[name] = {
            "scores": scores,
            "threshold": 0.5,
            "inference_ms": elapsed * 1000,
            "model_size_mb": (
                MODEL_DIR / filename
            ).stat().st_size / (1024 ** 2),
        }

    # Neural networks.
    neural_models = [
        (
            "Ordinary ANN",
            "fraud_mlp.pth",
            "fraud_mlp_scaler.joblib",
        ),
        (
            "Weighted ANN",
            "fraud_mlp_weighted.pth",
            "fraud_mlp_weighted_scaler.joblib",
        ),
        (
            "Focal Loss ANN",
            "fraud_mlp_focal.pth",
            "fraud_mlp_focal_scaler.joblib",
        ),
    ]
    

    for name, model_file, scaler_file in neural_models:
        start = time.perf_counter()

        scores = load_ann(
            model_file,
            scaler_file,
            X_train,
            X_val,
            device,
        )

        elapsed = time.perf_counter() - start

        score_arrays[name] = scores

        results[name] = {
            "scores": scores,
            "threshold": 0.5,
            "inference_ms": elapsed * 1000,
            "model_size_mb": (
                MODEL_DIR / model_file
            ).stat().st_size / (1024 ** 2),
        }

    # Autoencoder anomaly scores.
    start = time.perf_counter()

    scores = load_autoencoder_scores(
        X_train,
        X_val,
        device,
    )

    elapsed = time.perf_counter() - start

    score_arrays["Autoencoder"] = scores

    

    # Reproduce validation threshold selection.
    candidate_thresholds = np.quantile(
        scores,
        np.linspace(0.50, 0.999, 200),
    )

    best_threshold = 0.0
    best_f1 = -1.0

    for threshold in candidate_thresholds:
        predictions = (scores >= threshold).astype(int)

        score = f1_score(
            y_val, predictions, zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    results["Autoencoder"] = {
        "scores": scores,
        "threshold": best_threshold,
        "inference_ms": elapsed * 1000,
        "model_size_mb": (
            MODEL_DIR / "fraud_autoencoder.pth"
        ).stat().st_size / (1024 ** 2),
    }

    # Evaluate every model.
    comparison_rows = []

    for name, result in results.items():
        metrics = evaluate_scores(
            y_val,
            result["scores"],
            result["threshold"],
        )

        print(f"\n{name}")
        print("Threshold:", result["threshold"])
        print("Confusion Matrix:")
        print(metrics["confusion_matrix"])

        comparison_rows.append({
            "model": name,
            "threshold": result["threshold"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "inference_ms": result["inference_ms"],
            "model_size_mb": result["model_size_mb"],
        })

    comparison = pd.DataFrame(comparison_rows)
    comparison = comparison.sort_values(
        "pr_auc", ascending=False
    )

    print("\n" + "-" * 65)
    print("THRESHOLD OPTIMIZATION - TARGET RECALL >= 90%")
    print("-" * 65)

    threshold_rows = []

    for name, scores in score_arrays.items():

        result = find_threshold_at_target_recall(
            y_val,
            scores,
            target_recall=0.90,
        )

        if result is None:
            print(f"\n{name}: Target recall could not be achieved.")
            continue

        print(f"\n{name}")
        print(f"Threshold: {result['threshold']:.8f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall: {result['recall']:.4f}")
        print(f"F1 Score: {result['f1']:.4f}")

        threshold_rows.append({
            "model": name,
            **result,
        })

    threshold_report = pd.DataFrame(threshold_rows)

    threshold_report.to_csv(
        REPORT_DIR / "threshold_optimization.csv",
        index=False,
    )

    print("\nTHRESHOLD REPORT")
    print(threshold_report.to_string(index=False))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False,
    )

    print("\nFINAL VALIDATION COMPARISON")
    print(comparison.to_string(index=False))


    # Metric comparison chart.
    metrics = ["precision", "recall", "f1", "pr_auc"]

    comparison.set_index("model")[metrics].plot(
        kind="bar",
        figsize=(13, 7),
    )

    plt.title("Fraud Detection Model Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "model_comparison.png",
        dpi=150,
    )
    plt.show()

    # Precision-recall curves.
    plt.figure(figsize=(10, 7))

    for name, scores in score_arrays.items():
        precision, recall, _ = precision_recall_curve(
            y_val, scores
        )

        plt.plot(recall, precision, label=name)

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "precision_recall_curves.png",
        dpi=150,
    )
    plt.show()
    

    # ROC curves.
    plt.figure(figsize=(10, 7))

    for name, scores in score_arrays.items():
        fpr, tpr, _ = roc_curve(y_val, scores)

        plt.plot(fpr, tpr, label=name)

    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "roc_curves.png",
        dpi=150,
    )
    plt.show()

    print("\nReports and charts saved.")
    print("Final test set has not been evaluated.")
    

if __name__ == "__main__":
    main()