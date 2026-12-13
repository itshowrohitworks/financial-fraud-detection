# Train an autoencoder for fraud anomaly detection:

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
from fraud_detection.models.fraud_autoencoder import FraudAutoencoder


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_cleaned.csv"
)

MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"

MODEL_PATH = MODEL_DIR / "fraud_autoencoder.pth"
SCALER_PATH = MODEL_DIR / "fraud_autoencoder_scaler.joblib"
CHART_PATH = CHART_DIR / "autoencoder_training_history.png"

RANDOM_STATE = 2026
BATCH_SIZE = 2048
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 5


def set_seed():
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_STATE)


def prepare_data():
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

    # Keep legitimate transactions only for fitting the scaler.
    X_train_normal = X_train.loc[y_train == 0]
    X_val_normal = X_val.loc[y_val == 0]

    scaler = StandardScaler()

    X_train_normal_scaled = scaler.fit_transform(X_train_normal)
    X_val_normal_scaled = scaler.transform(X_val_normal)
    X_val_scaled = scaler.transform(X_val)

    return (
        X_train_normal_scaled,
        X_val_normal_scaled,
        X_val_scaled,
        y_val.to_numpy(),
        X_test,
        y_test,
        scaler,
    )


def create_loader(X, shuffle):
    tensor = torch.tensor(X, dtype=torch.float32)

    dataset = TensorDataset(tensor)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
    )


def calculate_reconstruction_errors(model, X, device):
    model.eval()

    loader = create_loader(X, shuffle=False)
    errors = []

    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device, non_blocking=True)

            reconstructed = model(batch)

            # Mean squared error per transaction.
            batch_errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=1,
            )

            errors.extend(batch_errors.cpu().numpy())

    return np.asarray(errors)


def main():
    set_seed()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("AUTOENCODER - FRAUD ANOMALY DETECTION:")

    print("Device:", device)

    (
        X_train_normal,
        X_val_normal,
        X_val,
        y_val,
        X_test,
        y_test,
        scaler,
    ) = prepare_data()

    print("\nDATA SHAPES")
    print("Normal training:", X_train_normal.shape)
    print("Normal validation:", X_val_normal.shape)
    print("Complete validation:", X_val.shape)
    print("Final test:", X_test.shape)

    train_loader = create_loader(
        X_train_normal,
        shuffle=True,
    )

    val_loader = create_loader(
        X_val_normal,
        shuffle=False,
    )

    model = FraudAutoencoder(
        input_features=X_train_normal.shape[1]
    ).to(device)

    criterion = nn.MSELoss()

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

    print("\nSTARTING AUTOENCODER TRAINING")

    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0.0

        for (batch,) in train_loader:
            batch = batch.to(device, non_blocking=True)

            optimizer.zero_grad()

            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * batch.size(0)

        train_loss = total_train_loss / len(train_loader.dataset) # type:ignore

        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device, non_blocking=True)

                reconstructed = model(batch)
                loss = criterion(reconstructed, batch)

                total_val_loss += loss.item() * batch.size(0)

        val_loss = total_val_loss / len(val_loader.dataset) # type:ignore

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

            torch.save(model.state_dict(), MODEL_PATH)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    # Restore best model.
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device)
    )

    joblib.dump(scaler, SCALER_PATH)

    # Calculate validation anomaly scores.
    validation_errors = calculate_reconstruction_errors(
        model, X_val, device
    )

    # Select a threshold using validation labels.
    candidate_thresholds = np.quantile(
        validation_errors,
        np.linspace(0.50, 0.999, 200),
    )

    best_threshold = 0.0
    best_f1 = -1.0

    for threshold in candidate_thresholds:
        predictions = (
            validation_errors >= threshold
        ).astype(int)

        score = f1_score(
            y_val,
            predictions,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    y_pred = (
        validation_errors >= best_threshold
    ).astype(int)

    print("\nVALIDATION ANOMALY DETECTION")
    print(f"Selected threshold: {best_threshold:.8f}")

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_val, y_pred))

    print("\nCLASSIFICATION REPORT")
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
    print(f"ROC-AUC: {roc_auc_score(y_val, validation_errors):.4f}")
    print(f"PR-AUC: {average_precision_score(y_val, validation_errors):.4f}")

    # Plot training history.
    plt.figure(figsize=(10, 6))
    plt.plot(history["train_loss"], label="Training Loss")
    plt.plot(history["val_loss"], label="Normal Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Reconstruction MSE")
    plt.title("Autoencoder Training History")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(CHART_PATH, dpi=150)
    plt.show()

    print("\nMODEL ARTIFACTS")
    print("Model:", MODEL_PATH)
    print("Scaler:", SCALER_PATH)
    print("Chart:", CHART_PATH)

    print("\nFinal test set has not been evaluated.")


if __name__ == "__main__":
    main()