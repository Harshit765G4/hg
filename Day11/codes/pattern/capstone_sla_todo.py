import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

SEED = 42
FEATURE_COLS = [
    "cpu_util_pct",
    "p99_latency_ms",
    "error_rate_pct",
    "queue_depth",
    "gc_pause_ms",
    "deploy_churn_idx",
]


def set_seed(seed: int = SEED) -> torch.device:
    """Set NumPy/PyTorch seeds and return execution device."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    return device


def load_and_split_data(
    csv_path: str = "cloud_sla_breaches.csv",
    test_size: float = 0.24,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Load telemetry CSV, perform stratified 76/24 split, and fit StandardScaler
    strictly on X_train_raw before transforming both splits to float32.
    """
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["sla_breached"].to_numpy(dtype=np.float32)

    # TODO 1: Stratified 76/24 split (test_size=test_size, stratify=y, random_state=seed)
    X_train_raw, X_val_raw, y_train, y_val = None, None, None, None

    # TODO 2: Fit StandardScaler on X_train_raw only; transform both splits to float32
    scaler = StandardScaler()
    X_train, X_val = None, None

    raise NotImplementedError("Complete TODO 1 and TODO 2 in load_and_split_data.")


def augment_train_data(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    copies: int = 3,
    noise_std: float = 0.10,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_aug, y_aug) with original rows plus `copies` Gaussian-jittered copies."""
    # TODO 3: Generate Gaussian noise copies with local RNG(seed), vstack X_arr, tile y_arr
    raise NotImplementedError("Complete TODO 3 in augment_train_data.")


def build_dataloaders(
    X_train_aug: np.ndarray,
    y_train_aug: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 16,
) -> tuple[DataLoader, DataLoader]:
    """Wrap augmented training split and untouched validation split in DataLoaders."""
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train_aug.astype(np.float32)),
            torch.from_numpy(y_train_aug.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_val.astype(np.float32)),
            torch.from_numpy(y_val.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=len(X_val),
        shuffle=False,
    )
    return train_loader, val_loader


class SlaBreachNet(nn.Module):
    """Binary classifier (6 -> 24 -> 12 -> 1) returning raw logits."""

    def __init__(self, in_features: int = 6):
        super().__init__()
        # TODO 4: Linear(in_features,24) -> ReLU -> Dropout(0.25) -> Linear(24,12) -> Tanh -> Dropout(0.15) -> Linear(12,1)
        self.net = nn.Sequential()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_weight_frobenius_norm(model: nn.Module) -> float:
    """Sum Frobenius norms of all weight tensors in model.named_parameters()."""
    # TODO 7: Compute total Frobenius norm across weight parameters
    return 0.0


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 300,
    patience: int = 25,
    lr: float = 0.004,
    weight_decay: float = 1e-2,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    """Train with BCEWithLogitsLoss, Adam (weight_decay), Frobenius logging, and early stopping."""
    criterion = nn.BCEWithLogitsLoss()
    # TODO 5: Adam optimizer with lr=lr and L2 weight_decay=weight_decay
    optimizer = None

    best_loss = float("inf")
    best_state = None
    stale = 0
    history = {"train_loss": [], "val_loss": [], "frob_norm": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            # TODO 6: zero_grad, forward, BCE loss, backward, step; accumulate weighted loss
            pass

        train_loss = train_loss_sum / len(train_loader.dataset)
        model.eval()
        with torch.no_grad():
            vx, vy = next(iter(val_loader))
            val_loss = criterion(model(vx.to(device)), vy.to(device)).item()

        frob = compute_weight_frobenius_norm(model)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["frob_norm"].append(frob)

        # TODO 8: Early stopping — copy best weights on improvement (> 1e-4), else increment `stale` and break at `patience`
        pass

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best val loss: {best_loss:.4f}")
    return model, history, best_loss


def evaluate_and_infer(
    model: nn.Module,
    scaler: StandardScaler,
    X_val: np.ndarray,
    y_val: np.ndarray,
    history: dict[str, list[float]],
    device: torch.device,
    unseen_window: list[float],
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> None:
    """Plot curves, compute validation ROC-AUC and threshold accuracies, plot CM, score unseen window."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"], label="Val")
    ax1.set_title("BCE Loss vs Epoch")
    ax1.legend()
    ax2.plot(history["frob_norm"], label="Frobenius Norm")
    ax2.set_title("Weight Frobenius Norm")
    ax2.legend()
    plt.tight_layout()
    plt.show()

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()

    print(f"ROC-AUC: {roc_auc_score(y_val, val_probs):.4f}")

    # TODO 9: Print accuracy for thresholds [0.3, 0.5, 0.7] and plot confusion matrix at 0.5
    # TODO 10: Scale unseen_window using scaler, run sigmoid inference, and print breach probability
    raise NotImplementedError("Complete TODO 9 and TODO 10 in evaluate_and_infer.")


def main() -> None:
    device = set_seed(SEED)
    X_train, X_val, y_train, y_val, scaler = load_and_split_data("cloud_sla_breaches.csv")
    X_train_aug, y_train_aug = augment_train_data(X_train, y_train, copies=3, noise_std=0.10, seed=SEED)
    train_loader, val_loader = build_dataloaders(X_train_aug, y_train_aug, X_val, y_val, batch_size=16)

    model = SlaBreachNet(in_features=len(FEATURE_COLS)).to(device)
    model, history, _ = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=300,
        patience=25,
        lr=0.004,
        weight_decay=1e-2,
    )

    unseen_window = [78.0, 460.0, 2.8, 64.0, 130.0, 0.6]
    evaluate_and_infer(
        model=model,
        scaler=scaler,
        X_val=X_val,
        y_val=y_val,
        history=history,
        device=device,
        unseen_window=unseen_window,
        thresholds=(0.3, 0.5, 0.7),
    )


if __name__ == "__main__":
    main()