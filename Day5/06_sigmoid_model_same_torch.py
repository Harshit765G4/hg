"""
Minimal PyTorch Flow: Built-in Sigmoid, BCE Loss, Autograd & Threshold Evaluation (.py)
Uses built-in torch.sigmoid and nn.BCELoss so the learning loop stays clean and readable.
"""

import numpy as np
import torch
import torch.nn as nn


def compute_sigmoid(z):
    """Apply PyTorch's built-in sigmoid function."""
    return torch.sigmoid(torch.as_tensor(z, dtype=torch.float32))


def compute_bce_cost(y_true, y_pred):
    """Compute mean binary cross-entropy loss using nn.BCELoss."""
    y_t = torch.as_tensor(y_true, dtype=torch.float32).reshape(-1)
    y_p = torch.as_tensor(y_pred, dtype=torch.float32).reshape(-1)
    loss_fn = nn.BCELoss()
    return float(loss_fn(y_p, y_t).item())


def apply_threshold(probs, threshold=0.5):
    """Convert predicted probabilities into 0/1 labels using threshold."""
    p = torch.as_tensor(probs, dtype=torch.float32)
    return (p >= threshold).to(torch.int64)


def evaluate_predictions(y_true, y_prob, threshold=0.5):
    """Compute TP, TN, FP, FN, and accuracy at a given threshold."""
    y_t = torch.as_tensor(y_true, dtype=torch.int64).reshape(-1)
    y_hat = apply_threshold(y_prob, threshold=threshold).reshape(-1)

    tp = int(((y_t == 1) & (y_hat == 1)).sum().item())
    tn = int(((y_t == 0) & (y_hat == 0)).sum().item())
    fp = int(((y_t == 0) & (y_hat == 1)).sum().item())
    fn = int(((y_t == 1) & (y_hat == 0)).sum().item())
    acc = (tp + tn) / len(y_t)
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "accuracy": acc}


def fit_logistic_regression(X, y, lr=0.1, epochs=300):
    """Train weights w and bias b with built-in sigmoid, BCELoss, and autograd."""
    X_t = torch.as_tensor(X, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.float32).reshape(-1)

    w = torch.zeros(X_t.shape[1], dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    loss_fn = nn.BCELoss()
    cost_history = []

    for _ in range(epochs):
        probs = torch.sigmoid(X_t @ w + b)
        loss = loss_fn(probs, y_t)
        cost_history.append(float(loss.item()))

        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
            w.grad.zero_()
            b.grad.zero_()

    return w.detach(), float(b.item()), cost_history


def run_demos():
    """Run short, clear demos of each step in the flow."""
    # 1. Sigmoid demo
    z = torch.tensor([-4.0, -1.0, 0.0, 1.0, 4.0])
    print("z:", z.numpy())
    print("sigmoid(z):", np.round(compute_sigmoid(z).numpy(), 4))

    # 2. BCE loss demo
    y_demo = torch.tensor([1.0, 0.0, 1.0])
    p_good = torch.tensor([0.90, 0.10, 0.85])
    p_bad = torch.tensor([0.10, 0.90, 0.15])
    print(f"BCE (good preds): {compute_bce_cost(y_demo, p_good):.4f}")
    print(f"BCE (bad preds):  {compute_bce_cost(y_demo, p_bad):.4f}")

    # 3. Thresholding demo
    probs_demo = torch.tensor([0.25, 0.45, 0.65, 0.85])
    for tau in [0.3, 0.5, 0.7]:
        print(f"Threshold {tau:.1f} -> {apply_threshold(probs_demo, tau).numpy()}")

    # 4. Evaluation demo
    y_true = torch.tensor([1, 0, 1, 1, 0, 0])
    y_prob = torch.tensor([0.80, 0.20, 0.40, 0.70, 0.30, 0.60])
    print("Metrics @ 0.5:", evaluate_predictions(y_true, y_prob, threshold=0.5))

    # 5. Training loop demo
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(100, 2))
    y_train = ((X_train[:, 0] + X_train[:, 1]) > 0).astype(np.float32)

    w_fit, b_fit, history = fit_logistic_regression(X_train, y_train, lr=0.2, epochs=300)
    print(f"Loss: {history[0]:.4f} -> {history[-1]:.4f} | w={np.round(w_fit.numpy(), 3)}, b={b_fit:.3f}")


if __name__ == "__main__":
    run_demos()