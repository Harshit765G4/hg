"""
End-to-End PyTorch Lifecycle : Breast Cancer Classification
=====================================================================
Steps covered:
1. Load a familiar dataset (Breast Cancer Wisconsin) & inject a few realistic
   missing values / duplicates to practice basic data cleaning.
2. Split into Train, Validation, and Test sets BEFORE scaling (prevents leakage).
3. Clean missing values and standardize features using ONLY training statistics.
4. Build a shallow PyTorch neural network (nn.Module) and train with mini-batches.
5. Evaluate on the held-out Test set and run predictions on sample patients.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible results."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_data(seed: int = 42):
    """Load, clean, split, and standardize the dataset cleanly."""
    # 1. Load dataset into a DataFrame using a few easy-to-follow features
    raw = load_breast_cancer()
    selected_cols = [
        "mean radius",
        "mean texture",
        "mean perimeter",
        "mean area",
        "mean smoothness",
    ]
    df = pd.DataFrame(raw.data, columns=raw.feature_names)[selected_cols].copy()
    df["target"] = raw.target  # 0 = malignant, 1 = benign

    # Inject a few realistic missing values (NaNs) to demonstrate cleaning
    rng = np.random.default_rng(seed)
    na_rows = rng.choice(df.index, size=8, replace=False)
    df.loc[na_rows[:4], "mean radius"] = np.nan
    df.loc[na_rows[4:], "mean texture"] = np.nan

    print(f"Initial shape: {df.shape} | Missing values before cleaning:\n{df.isna().sum()[df.isna().sum() > 0]}")

    # Drop exact duplicate rows if any exist
    df = df.drop_duplicates().reset_index(drop=True)

    X = df.drop(columns=["target"]).values.astype(np.float32)
    y = df["target"].values.astype(np.float32).reshape(-1, 1)

    # 2. Split FIRST (60% Train, 20% Val, 20% Test) so test data never leaks
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=seed, stratify=y_temp
    )

    # 3. Impute missing values using ONLY training medians (avoids leakage)
    train_medians = np.nanmedian(X_train, axis=0)
    for col_idx in range(X_train.shape[1]):
        med = train_medians[col_idx]
        X_train[np.isnan(X_train[:, col_idx]), col_idx] = med
        X_val[np.isnan(X_val[:, col_idx]), col_idx] = med
        X_test[np.isnan(X_test[:, col_idx]), col_idx] = med

    # 4. Standardize features (fit scaler ONLY on X_train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    print(
        f"Split shapes -> Train: {X_train_scaled.shape}, "
        f"Val: {X_val_scaled.shape}, Test: {X_test_scaled.shape}"
    )
    return X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test, scaler, selected_cols


class ShallowNet(nn.Module):
    """A simple 1-hidden-layer neural network for binary classification."""

    def __init__(self, input_dim: int, hidden_dim: int = 16):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),  # outputs raw logit (no Sigmoid here)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 0.01,
) -> nn.Module:
    """Train the PyTorch model using mini-batches and track validation loss."""
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    val_x = torch.from_numpy(X_val).to(device)
    val_y = torch.from_numpy(y_val).to(device)

    # BCEWithLogitsLoss combines Sigmoid + Binary Cross-Entropy stably
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()          # 1. Clear old gradients
            logits = model(batch_x)        # 2. Forward pass
            loss = criterion(logits, batch_y)  # 3. Compute loss
            loss.backward()                # 4. Backpropagation (compute grads)
            optimizer.step()               # 5. Update weights

            running_loss += loss.item() * len(batch_x)

        train_loss = running_loss / len(train_loader.dataset)

        # Evaluate on validation set every 15 epochs
        if epoch % 15 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                val_logits = model(val_x)
                val_loss = criterion(val_logits, val_y).item()
                val_probs = torch.sigmoid(val_logits)
                val_preds = (val_probs >= 0.5).float()
                val_acc = (val_preds == val_y).float().mean().item()
            print(
                f"Epoch {epoch:2d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.2%}"
            )

    return model


def evaluate_and_predict(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: StandardScaler,
    feature_names: list[str],
    device: torch.device,
) -> None:
    """Evaluate on unseen test data and predict on sample new records."""
    model.eval()
    test_x = torch.from_numpy(X_test).to(device)

    with torch.no_grad():
        test_logits = model(test_x)
        test_probs = torch.sigmoid(test_logits).cpu().numpy()

    test_preds = (test_probs >= 0.5).astype(np.float32)
    test_acc = float(np.mean(test_preds == y_test))
    print(f"\nHeld-out Test Accuracy: {test_acc:.2%}")

    # Predict on 3 new sample records (raw unscaled feature values)
    new_samples_raw = np.array(
        [
            [12.5, 18.0, 80.0, 480.0, 0.095],
            [19.8, 23.5, 130.0, 1200.0, 0.115],
            [14.0, 16.5, 90.0, 600.0, 0.098],
        ],
        dtype=np.float32,
    )
    new_samples_scaled = scaler.transform(new_samples_raw).astype(np.float32)

    with torch.no_grad():
        sample_probs = torch.sigmoid(
            model(torch.from_numpy(new_samples_scaled).to(device))
        ).cpu().numpy().ravel()

    print("\n--- Predictions on New Sample Records ---")
    for i, (raw_row, prob) in enumerate(zip(new_samples_raw, sample_probs), start=1):
        label_name = "Benign (1)" if prob >= 0.5 else "Malignant (0)"
        details = ", ".join(f"{k}={v}" for k, v in zip(feature_names, raw_row))
        print(f"Sample {i}: p(Benign)={prob:.4f} -> {label_name} | [{details}]")


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_names = prepare_data(seed=42)
    model = ShallowNet(input_dim=X_train.shape[1], hidden_dim=16).to(device)

    print("\n--- Training PyTorch Model ---")
    train_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        device=device,
        epochs=60,
        batch_size=32,
        lr=0.01,
    )

    evaluate_and_predict(
        model=model,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
        feature_names=feature_names,
        device=device,
    )


if __name__ == "__main__":
    main()