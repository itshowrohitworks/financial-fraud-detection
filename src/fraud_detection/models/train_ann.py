# Train a PyTorch MLP for financial fraud detection:

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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
)

from fraud_detection.features.build_features import build_features
from fraud_detection.processing.preprocessing import split_features_target
from fraud_detection.models.fraud_mlp import FraudMLP


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"
)

MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"

MODEL_PATH = MODEL_DIR / "fraud_mlp.pth"
SCALER_PATH = MODEL_DIR / "fraud_mlp_scaler.joblib"
LOSS_CHART_PATH = CHART_DIR / "ann_training_history.png"

RANDOM_STATE = 2026
BATCH_SIZE = 2048
EPOCHS = 20
LEARNING_RATE = 0.001


def set_seed(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_data():
    df = pd.read_csv(DATA_PATH)
    df = build_features(df)

    X, y = split_features_target(df)

    # 70% training, 30% temporary.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Split temporary data equally into validation and final test.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    # Fit scaler ONLY on training features.
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train_scaled,
        X_val_scaled,
        X_test_scaled,
        y_train.to_numpy(),
        y_val.to_numpy(),
        y_test.to_numpy(),
        scaler,
    )


def create_loader(X, y, batch_size, shuffle):
    features = torch.tensor(X, dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

    dataset = TensorDataset(features, targets)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
    )


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for features, targets in loader:
        features = features.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()

        logits = model(features)
        loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * features.size(0)

    return total_loss / len(loader.dataset)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(features)
            loss = criterion(logits, targets)

            total_loss += loss.item() * features.size(0)

    return total_loss / len(loader.dataset)


def get_probabilities(model, X, device):
    model.eval()

    features = torch.tensor(X, dtype=torch.float32)
    loader = DataLoader(
        TensorDataset(features),
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )

    probabilities = []

    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device, non_blocking=True)
            logits = model(batch)
            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.cpu().numpy().ravel()
            )

    return np.array(probabilities)


def main():
    set_seed()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("PYTORCH ANN - FINANCIAL FRAUD DETECTION:")

    print("\nDevice:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        scaler,
    ) = prepare_data()

    print("\nDATASET SPLIT")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Final test:", X_test.shape)

    train_loader = create_loader(
        X_train, y_train, BATCH_SIZE, shuffle=True
    )

    val_loader = create_loader(
        X_val, y_val, BATCH_SIZE, shuffle=False
    )

    model = FraudMLP(
        input_features=X_train.shape[1]
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    best_val_loss = float("inf")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    print("\nMODEL ARCHITECTURE")
    print(model)

    print("\nSTARTING TRAINING")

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

        # Save the best checkpoint using validation loss.
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                MODEL_PATH,
            )

    # Save the scaler used during training.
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

    # Plot training history.
    plt.figure(figsize=(10, 6))

    plt.plot(
        history["train_loss"],
        label="Training Loss",
    )

    plt.plot(
        history["val_loss"],
        label="Validation Loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.title("ANN Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(LOSS_CHART_PATH, dpi=150)
    plt.show()

    print("\nMODEL ARTIFACTS")
    print("Model:", MODEL_PATH)
    print("Scaler:", SCALER_PATH)
    print("Training chart:", LOSS_CHART_PATH)

    print("\nFinal test set has not been evaluated.")


if __name__ == "__main__":
    main()