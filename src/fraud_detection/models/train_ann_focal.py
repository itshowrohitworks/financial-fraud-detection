# Train a PyTorch ANN using Binary Focal Loss:

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from fraud_detection.models.fraud_mlp import FraudMLP
from fraud_detection.models.focal_loss import BinaryFocalLoss
from fraud_detection.models.train_ann import (
    prepare_data,
    create_loader,
    train_one_epoch,
    validate,
    get_probabilities,
    set_seed,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"

MODEL_PATH = MODEL_DIR / "fraud_mlp_focal.pth"
SCALER_PATH = MODEL_DIR / "fraud_mlp_focal_scaler.joblib"
CHART_PATH = CHART_DIR / "ann_focal_training_history.png"

BATCH_SIZE = 2048
EPOCHS = 20
LEARNING_RATE = 0.001
PATIENCE = 4


def main():
    set_seed()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("FOCAL LOSS - PYTORCH ANN:")

    print("Device:", device)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        scaler,
    ) = prepare_data()

    train_loader = create_loader(
        X_train, y_train, BATCH_SIZE, shuffle=True
    )

    val_loader = create_loader(
        X_val, y_val, BATCH_SIZE, shuffle=False
    )

    model = FraudMLP(
        input_features=X_train.shape[1]
    ).to(device)

    criterion = BinaryFocalLoss(
        alpha=0.75,
        gamma=2.0,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    print("\nSTARTING FOCAL LOSS TRAINING")

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        val_loss = validate(
            model,
            val_loader,
            criterion,
            device,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} | "
            f"Validation Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                MODEL_PATH,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    joblib.dump(scaler, SCALER_PATH)

    # Restore the best checkpoint.
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device)
    )

    # Validation evaluation only.
    y_probability = get_probabilities(
        model, X_val, device
    )

    y_pred = (y_probability >= 0.5).astype(int)

    print("\nVALIDATION CONFUSION MATRIX")
    print(confusion_matrix(y_val, y_pred))

    print("\nVALIDATION CLASSIFICATION REPORT")
    print(classification_report(
        y_val,
        y_pred,
        digits=4,
        zero_division=0,
    ))

    print("\nVALIDATION METRICS")
    print(f"Precision: {precision_score(y_val, y_pred, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_val, y_pred, zero_division=0):.4f}")
    print(f"F1 Score: {f1_score(y_val, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_val, y_probability):.4f}")
    print(f"PR-AUC: {average_precision_score(y_val, y_probability):.4f}")

    plt.figure(figsize=(10, 6))
    plt.plot(history["train_loss"], label="Training Loss")
    plt.plot(history["val_loss"], label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Focal Loss")
    plt.title("Focal Loss ANN Training History")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(CHART_PATH, dpi=150)
    plt.show()

    print("\nSaved model:", MODEL_PATH)
    print("Saved scaler:", SCALER_PATH)
    print("Final test set has not been evaluated.")


if __name__ == "__main__":
    main()