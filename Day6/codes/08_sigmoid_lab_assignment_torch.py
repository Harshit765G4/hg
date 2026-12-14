"""
PyTorch Sigmoid Lab Solution (.py)
Uses built-in PyTorch layers, activations, loss, optimizer, and metrics.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    # Fix random seeds so data generation, splits, and weight init are repeatable
    np.random.seed(seed)
    torch.manual_seed(seed)


def plot_sigmoid_1d_and_2d() -> None:
    # Create 1D z values and compute probabilities with built-in torch.sigmoid
    z_1d = torch.linspace(-8.0, 8.0, steps=200)
    p_1d = torch.sigmoid(z_1d).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Plot 1D sigmoid activation curve and reference lines at z=0 and p=0.5
    axes[0].plot(z_1d.numpy(), p_1d, linewidth=2)
    axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=0.9)
    axes[0].axvline(0.0, color="gray", linestyle=":", linewidth=0.9)
    axes[0].set_title("1D Sigmoid Activation (torch.sigmoid)")
    axes[0].set_xlabel("z")
    axes[0].set_ylabel("sigma(z)")
    axes[0].grid(True, alpha=0.3)

    # Build a 2D (x1, x2) grid and evaluate a linear logit z = 1.5*x1 - 1.2*x2 + 0.3
    x1_vals = torch.linspace(-3.0, 3.0, steps=120)
    x2_vals = torch.linspace(-3.0, 3.0, steps=120)
    x1_grid, x2_grid = torch.meshgrid(x1_vals, x2_vals, indexing="xy")
    z_2d = 1.5 * x1_grid - 1.2 * x2_grid + 0.3
    p_2d = torch.sigmoid(z_2d).numpy()

    # Plot 2D probability contours and the 0.5 decision boundary line
    cf = axes[1].contourf(x1_grid.numpy(), x2_grid.numpy(), p_2d, levels=20, cmap="RdBu_r", alpha=0.85)
    axes[1].contour(x1_grid.numpy(), x2_grid.numpy(), p_2d, levels=[0.5], colors="black", linewidths=1.5)
    fig.colorbar(cf, ax=axes[1], label="P(y=1 | x1, x2)")
    axes[1].set_title("2D Sigmoid Probability Contours (0.5 line in black)")
    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("x2")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.show()


def prepare_scaled_splits(seed: int = 42):
    # Generate 2D binary classification data and distort feature scales
    x_raw, y_raw = make_classification(
        n_samples=600,
        n_features=2,
        n_redundant=0,
        n_informative=2,
        n_clusters_per_class=1,
        class_sep=1.2,
        random_state=seed,
    )
    x_skewed = np.column_stack([x_raw[:, 0] * 100.0 + 500.0, x_raw[:, 1] * 0.05])

    # Split into train and test sets first so test data never leaks into scaling
    x_train, x_test, y_train, y_test = train_test_split(
        x_skewed, y_raw, test_size=0.25, random_state=seed, stratify=y_raw
    )

    # Fit StandardScaler strictly on X_train, then transform both train and test sets
    scaler = StandardScaler()
    x_train_std = scaler.fit_transform(x_train).astype(np.float32)
    x_test_std = scaler.transform(x_test).astype(np.float32)

    print("Train shape:", x_train_std.shape, "| Test shape:", x_test_std.shape)
    print("Train mean (scaled):", np.round(x_train_std.mean(axis=0), 6))
    print("Train std  (scaled):", np.round(x_train_std.std(axis=0), 6))

    # Convert NumPy arrays into PyTorch tensors with column targets (m, 1)
    return (
        torch.from_numpy(x_train.astype(np.float32)),
        torch.from_numpy(x_train_std),
        torch.from_numpy(y_train.astype(np.float32)).unsqueeze(1),
        torch.from_numpy(x_test_std),
        torch.from_numpy(y_test.astype(np.float32)).unsqueeze(1),
    )


class PyTorchSigmoidClassifier(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        # Single linear layer outputting raw logits; sigmoid is applied via built-in functions
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        # Switch to eval mode and disable gradient tracking during inference
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        # Threshold probabilities into integer 0/1 class predictions
        return (self.predict_proba(x) >= threshold).to(torch.int64)


def train_classifier(x_train: torch.Tensor, y_train: torch.Tensor, lr: float = 0.2, epochs: int = 400):
    model = PyTorchSigmoidClassifier(n_features=x_train.shape[1])
    # BCEWithLogitsLoss applies sigmoid + binary cross-entropy stably in one built-in loss
    criterion = nn.BCEWithLogitsLoss()
    # Use PyTorch's built-in SGD optimizer to update model parameters
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_history = []

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()          # Clear gradients from the previous step
        logits = model(x_train)        # Compute forward logits
        loss = criterion(logits, y_train)  # Compute BCE loss against targets
        loss.backward()                # Backpropagate gradients through the graph
        optimizer.step()               # Update weights and bias using lr
        loss_history.append(float(loss.item()))

    return model, loss_history


def plot_loss_curves(std_history: list[float], raw_history: list[float]) -> None:
    # Compare training loss trajectories on standardized vs. unscaled inputs
    plt.figure(figsize=(7, 4.2))
    plt.plot(std_history, label="Standardized X_train (lr=0.2)", linewidth=2)
    plt.plot(raw_history, label="Unscaled X_train (lr=0.2)", linestyle="--")
    plt.title("Loss vs. Epochs During Gradient Descent (PyTorch)")
    plt.xlabel("Epoch")
    plt.ylabel("BCEWithLogitsLoss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def evaluate_thresholds(model: PyTorchSigmoidClassifier, x_test: torch.Tensor, y_test: torch.Tensor) -> None:
    criterion = nn.BCEWithLogitsLoss()

    # Compute held-out test loss using raw test logits
    model.eval()
    with torch.no_grad():
        test_logits = model(x_test)
        test_loss = float(criterion(test_logits, y_test).item())
    print(f"\nHeld-out Test BCEWithLogitsLoss: {test_loss:.4f}\n")

    y_true_np = y_test.squeeze(1).numpy().astype(int)

    # Evaluate confusion matrix counts and accuracy across decision thresholds
    for thresh in [0.3, 0.5, 0.7]:
        preds_np = model.predict(x_test, threshold=thresh).squeeze(1).numpy()
        cm = confusion_matrix(y_true_np, preds_np, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        acc = accuracy_score(y_true_np, preds_np)
        print(f"=== Threshold = {thresh:.1f} ===")
        print(f"Accuracy: {acc:.2%} | TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        print(cm)
        print()


def main() -> None:
    set_seed(42)
    plot_sigmoid_1d_and_2d()

    x_train_raw, x_train_std, y_train, x_test_std, y_test = prepare_scaled_splits(seed=42)

    # Train one model on standardized features and one on unscaled features for comparison
    model_std, hist_std = train_classifier(x_train_std, y_train, lr=0.2, epochs=400)
    model_raw, hist_raw = train_classifier(x_train_raw, y_train, lr=0.2, epochs=400)

    print(f"Standardized -> Start loss: {hist_std[0]:.4f}, Final loss: {hist_std[-1]:.4f}")
    print(f"Unscaled     -> Start loss: {hist_raw[0]:.4f}, Final loss: {hist_raw[-1]:.4f}")

    plot_loss_curves(hist_std, hist_raw)
    evaluate_thresholds(model_std, x_test_std, y_test)
    evaluate_thresholds(model_raw, x_test_std, y_test)


if __name__ == "__main__":
    main()