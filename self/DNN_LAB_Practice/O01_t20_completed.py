""" 
Intermediate Deep Learning Capstone (Sessions 1-9)
T20 Match Outcome Predictor

This script completes all TODOs from the supplied capstone notebook.

Required input file:
    t20_match_outcomes.csv

Expected feature columns (in this exact order):
    powerplay_runs, powerplay_wickets, death_over_economy,
    dot_ball_pct, boundary_rate, dew_factor

Target column:
    match_won (1 = Win, 0 = Loss)

Run:
    python O01_t20_completed.py

To provide a different CSV path:
    python O01_t20_completed.py --data "path/to/t20_match_outcomes.csv"

Dependencies:
    numpy, pandas, matplotlib, seaborn, torch, scikit-learn
"""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# -----------------------------------------------------------------------------
# 0. Configuration and reproducibility
# -----------------------------------------------------------------------------
SEED = 42
FEATURE_COLUMNS = [
    "powerplay_runs",
    "powerplay_wickets",
    "death_over_economy",
    "dot_ball_pct",
    "boundary_rate",
    "dew_factor",
]
TARGET_COLUMN = "match_won"

# Keep the default CSV beside this Python file. This avoids machine-specific
# absolute paths such as C:\\Users\\... that will fail on another computer.
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = SCRIPT_DIR / "t20_match_outcomes.csv"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "t20_capstone_outputs"


def set_seed(seed: int = SEED) -> None:
    """Set Python, NumPy, and PyTorch seeds for repeatable results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # These settings improve reproducibility on CUDA where supported.
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# -----------------------------------------------------------------------------
# 1. Load and validate the dataset
# -----------------------------------------------------------------------------
def load_dataset(csv_path: Path) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load the CSV, validate required columns and return X and y arrays."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Place t20_match_outcomes.csv beside this script, or pass its path "
            "using --data."
        )

    df = pd.read_csv(csv_path)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {missing_columns}")

    if df.empty:
        raise ValueError("The CSV contains no records.")

    # Explicit column selection guarantees that the feature order is consistent
    # during training and when scoring the unseen match later.
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.float32)

    if not np.isfinite(X).all():
        raise ValueError("Feature columns contain NaN or infinite values.")
    if not np.isfinite(y).all():
        raise ValueError("Target column contains NaN or infinite values.")
    if not set(np.unique(y)).issubset({0.0, 1.0}):
        raise ValueError("The target column must contain only 0 (Loss) and 1 (Win).")
    if len(np.unique(y)) != 2:
        raise ValueError("Both target classes (0 and 1) must be present for stratification.")

    return df, X, y


# -----------------------------------------------------------------------------
# 2. Train-only Gaussian jitter augmentation (TODO 3)
# -----------------------------------------------------------------------------
def augment_tabular_data(
    X_data: np.ndarray,
    y_data: np.ndarray,
    copies: int = 4,
    noise_std: float = 0.12,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate noisy copies of standardized training rows.

    For every original feature vector x, a synthetic vector is generated as:
        x_augmented = x + epsilon
        epsilon ~ Normal(0, noise_std^2)

    The labels are copied unchanged. The original observations are retained,
    so copies=4 produces 5 total versions of each training row.

    IMPORTANT: Call this function only on the training split. Validation rows
    must remain untouched to keep the evaluation free from augmentation leakage.
    """
    if copies < 0:
        raise ValueError("copies must be >= 0")
    if noise_std < 0:
        raise ValueError("noise_std must be >= 0")
    if len(X_data) != len(y_data):
        raise ValueError("X_data and y_data must contain the same number of rows.")

    rng = np.random.default_rng(seed)
    X_versions = [X_data.astype(np.float32, copy=True)]
    y_versions = [y_data.astype(np.float32, copy=True)]

    for _ in range(copies):
        # Independent Gaussian noise is sampled for every row and feature.
        noise = rng.normal(
            loc=0.0,
            scale=noise_std,
            size=X_data.shape,
        ).astype(np.float32)
        X_versions.append((X_data + noise).astype(np.float32))
        y_versions.append(y_data.astype(np.float32, copy=True))

    X_augmented = np.vstack(X_versions).astype(np.float32)
    y_augmented = np.concatenate(y_versions).astype(np.float32)
    return X_augmented, y_augmented


# -----------------------------------------------------------------------------
# 3. Neural network architecture (TODO 4)
# -----------------------------------------------------------------------------
class T20OutcomeNet(nn.Module):
    """Multi-layer binary classifier: 6 -> 32 -> 16 -> 1 raw logit."""

    def __init__(self, input_dim: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(p=0.30),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Dropout(p=0.20),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Return raw logits. Do NOT put Sigmoid here because
        # BCEWithLogitsLoss applies the numerically stable sigmoid+BCE operation.
        return self.net(x)


# -----------------------------------------------------------------------------
# 4. Training utilities: Frobenius norm and validation loss
# -----------------------------------------------------------------------------
def total_weight_frobenius_norm(model: nn.Module) -> float:
    """Sum the Frobenius norms of all trainable weight matrices."""
    total_norm = 0.0
    for name, parameter in model.named_parameters():
        # Linear layer weights are named *.weight; biases are intentionally skipped.
        if "weight" in name:
            total_norm += torch.norm(parameter.detach(), p="fro").item()
    return total_norm


def calculate_validation_loss(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Calculate mean validation BCE loss without updating model parameters."""
    model.eval()  # Disables Dropout during validation.
    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for batch_X, batch_y in data_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_X)
            batch_loss = criterion(logits, batch_y)
            total_loss += batch_loss.item() * batch_X.size(0)
            total_examples += batch_X.size(0)

    return total_loss / total_examples


# -----------------------------------------------------------------------------
# 5. Main capstone workflow
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the T20 match outcome deep learning capstone."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to t20_match_outcomes.csv (default: CSV beside this script).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory in which diagnostic plots are saved.",
    )
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    # TODO 1: Load and inspect the dataset.
    df, X, y = load_dataset(args.data)
    print(f"\nDataset path: {args.data.resolve()}")
    print(f"Dataset shape: {df.shape}")
    print("\nFirst five records:")
    print(df.head().to_string(index=False))
    print("\nClass distribution (0 = Loss, 1 = Win):")
    print(pd.Series(y.astype(int)).value_counts().sort_index().to_string())

    # TODO 1: Stratified 75/25 split. random_state=42 is required by the brief.
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=SEED,
    )
    print(
        f"\nOriginal split sizes | train: {len(X_train_raw)} | "
        f"validation: {len(X_val_raw)}"
    )

    # TODO 2: Fit StandardScaler using TRAINING features only.
    # The validation split is transformed with the already-fitted scaler.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)

    # TODO 3: Augment only the standardized training features (4 copies, std=0.12).
    X_train_aug, y_train_aug = augment_tabular_data(
        X_train,
        y_train,
        copies=4,
        noise_std=0.12,
        seed=SEED,
    )
    print(
        f"Augmented train size: {len(X_train_aug)} "
        f"({len(X_train)} originals x 5 total versions)"
    )
    print(f"Validation size remains unchanged: {len(X_val)}")

    # Convert NumPy arrays to PyTorch tensors. BCEWithLogitsLoss expects
    # predictions and targets with matching shapes, here (batch_size, 1).
    train_dataset = TensorDataset(
        torch.from_numpy(X_train_aug),
        torch.from_numpy(y_train_aug).unsqueeze(1),
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val).unsqueeze(1),
    )

    # Use a seeded generator so DataLoader shuffling is repeatable.
    loader_generator = torch.Generator()
    loader_generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=len(val_dataset),
        shuffle=False,
    )

    # TODO 4: Create the 6 -> 32 -> 16 -> 1 model.
    model = T20OutcomeNet(input_dim=len(FEATURE_COLUMNS)).to(device)
    print("\nModel architecture:")
    print(model)

    # TODO 5: BCEWithLogitsLoss + Adam with L2 regularization (weight_decay).
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.005,
        weight_decay=1e-2,
    )

    EPOCHS = 300
    PATIENCE = 25
    MIN_DELTA = 1e-4

    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = None
    epochs_no_improve = 0

    history: Dict[str, list] = {
        "train_loss": [],
        "val_loss": [],
        "frobenius_norm": [],
    }

    # TODO 6 and TODO 7: Train, validate, track Frobenius norm, and early-stop.
    for epoch in range(1, EPOCHS + 1):
        model.train()  # Enables Dropout during training.
        running_train_loss = 0.0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            # Forward pass: produce raw logits.
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            # Backpropagation and Adam parameter update.
            loss.backward()
            optimizer.step()

            # Multiply by batch size so the epoch average is sample-weighted.
            running_train_loss += loss.item() * batch_X.size(0)

        avg_train_loss = running_train_loss / len(train_loader.dataset)

        # Validation runs in eval mode and without gradient calculation.
        avg_val_loss = calculate_validation_loss(
            model,
            val_loader,
            criterion,
            device,
        )

        # Track total Frobenius norm of the model's weight matrices this epoch.
        frob_norm = total_weight_frobenius_norm(model)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["frobenius_norm"].append(frob_norm)

        # Save a deep copy of the best state_dict; later optimizer updates must
        # not modify this checkpoint. MIN_DELTA prevents tiny fluctuations from
        # repeatedly resetting the patience counter.
        if avg_val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"train loss: {avg_train_loss:.6f} | "
                f"validation loss: {avg_val_loss:.6f} | "
                f"weight Frobenius norm: {frob_norm:.4f}"
            )

        if epochs_no_improve >= PATIENCE:
            print(f"\nEarly stopping triggered at epoch {epoch}.")
            break

    # Restore the weights that achieved the lowest validation loss.
    if best_weights is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")
    model.load_state_dict(best_weights)
    print(
        f"\nTraining complete | epochs run: {len(history['train_loss'])} | "
        f"best epoch: {best_epoch} | best validation loss: {best_val_loss:.6f}"
    )

    # -------------------------------------------------------------------------
    # 6. Plot training diagnostics
    # -------------------------------------------------------------------------
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    epochs_ran = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs_ran, history["train_loss"], label="Train Loss (Augmented)")
    axes[0].plot(epochs_ran, history["val_loss"], label="Validation Loss")
    axes[0].set_title("Binary Cross-Entropy Loss vs. Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs_ran, history["frobenius_norm"], label="Weight Frobenius Norm")
    axes[1].set_title("Total Weight Frobenius Norm")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sum of Frobenius norms")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    diagnostics_path = args.output_dir / "training_diagnostics.png"
    fig.savefig(diagnostics_path, dpi=150, bbox_inches="tight")
    print(f"Training diagnostics saved to: {diagnostics_path}")
    plt.show()

    # -------------------------------------------------------------------------
    # 7. Validation evaluation (TODO 8 and TODO 9)
    # -------------------------------------------------------------------------
    model.eval()
    val_tensor = torch.from_numpy(X_val).to(device)

    # TODO 8: Convert raw model logits into probabilities with Sigmoid.
    # IMPORTANT FIX: never threshold raw logits as though they were probabilities.
    with torch.no_grad():
        val_logits = model(val_tensor)
        val_probs = torch.sigmoid(val_logits).cpu().numpy().ravel()

    print("\nValidation results (using the restored best checkpoint):")
    if len(np.unique(y_val)) == 2:
        print(f"ROC-AUC: {roc_auc_score(y_val, val_probs):.4f}")
    else:
        print("ROC-AUC: not defined because the validation set contains only one class.")

    # TODO 9: Report accuracy at the required thresholds 0.3, 0.5, and 0.7.
    threshold_predictions: Dict[float, np.ndarray] = {}
    print("\nValidation accuracy at different probability thresholds:")
    for threshold in (0.3, 0.5, 0.7):
        predictions = (val_probs >= threshold).astype(int)
        threshold_predictions[threshold] = predictions
        accuracy = accuracy_score(y_val, predictions)
        print(f"Threshold = {threshold:.1f} | Accuracy = {accuracy:.2%}")

    # Use threshold 0.5 for the requested confusion matrix.
    predictions_05 = threshold_predictions[0.5]
    cm = confusion_matrix(y_val.astype(int), predictions_05, labels=[0, 1])

    print("\nClassification report (threshold = 0.5):")
    print(
        classification_report(
            y_val.astype(int),
            predictions_05,
            labels=[0, 1],
            target_names=["Loss (0)", "Win (1)"],
            zero_division=0,
        )
    )
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(cm)

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Loss (0)", "Win (1)"],
        yticklabels=["Loss (0)", "Win (1)"],
    )
    plt.title("Confusion Matrix (Threshold = 0.5)")
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.tight_layout()

    confusion_path = args.output_dir / "confusion_matrix.png"
    plt.savefig(confusion_path, dpi=150, bbox_inches="tight")
    print(f"Confusion matrix saved to: {confusion_path}")
    plt.show()

    # -------------------------------------------------------------------------
    # 8. One unseen match scenario: scale using the TRAIN-FITTED scaler
    # -------------------------------------------------------------------------
    # Feature order must match FEATURE_COLUMNS exactly:
    # powerplay_runs, powerplay_wickets, death_over_economy,
    # dot_ball_pct, boundary_rate, dew_factor.
    unseen_match = np.array(
        [[57.0, 1.0, 8.4, 43.5, 2.3, 0.35]],
        dtype=np.float32,
    )

    # Reuse the scaler fitted on X_train_raw. Do not fit a new scaler here.
    unseen_scaled = scaler.transform(unseen_match).astype(np.float32)
    unseen_tensor = torch.from_numpy(unseen_scaled).to(device)

    model.eval()
    with torch.no_grad():
        unseen_logit = model(unseen_tensor)
        unseen_win_probability = torch.sigmoid(unseen_logit).item()

    unseen_prediction = "WIN" if unseen_win_probability >= 0.5 else "LOSS"
    print("\nUnseen match scenario:")
    print(
        "  powerplay_runs=57, powerplay_wickets=1, "
        "death_over_economy=8.4, dot_ball_pct=43.5, "
        "boundary_rate=2.3, dew_factor=0.35"
    )
    print(f"  Predicted win probability: {unseen_win_probability:.2%}")
    print(f"  Prediction at threshold 0.5: {unseen_prediction}")

    print(
        "\nNote: this is a small 60-record dataset. Validation results are specific "
        "to this one stratified split and should not be treated as proof of "
        "real-world T20 match prediction performance."
    )


if __name__ == "__main__":
    main()
