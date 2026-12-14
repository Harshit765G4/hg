"""
Step-by-Step L2 Regularization Example: House Price Prediction (in INR Lakhs)

Demonstrates:
1. Unregularized linear regression (lambda = 0.0) overfitting noisy bedroom counts.
2. L2 penalty behavior across large vs. small weights.
3. Single manual gradient descent step with L2 weight decay.
4. Full L2-regularized training (lambda = 0.5) and underfitting trap (lambda = 1000.0).
"""

import numpy as np


def get_dataset():
    """Return standardized training and test sets for house price prediction."""
    # Training data: [size_sqft, bedrooms] -> price_lakhs
    X_train_raw = np.array([
        [800.0,  2.0],
        [1000.0, 2.0],
        [1200.0, 3.0],
        [1400.0, 3.0],
        [1600.0, 4.0],
        [1800.0, 4.0],
    ], dtype=np.float64)
    y_train = np.array([41.0, 49.0, 63.0, 69.0, 84.0, 89.0], dtype=np.float64)

    # Unseen test houses where bedroom count is unusual for the floor area
    X_test_raw = np.array([
        [1000.0, 4.0],  # Small house with 4 bedrooms -> true price ~50 lakhs
        [1800.0, 2.0],  # Large house with 2 bedrooms -> true price ~90 lakhs
    ], dtype=np.float64)
    y_test = np.array([50.0, 90.0], dtype=np.float64)

    # Fit standardization strictly on training data
    mean = X_train_raw.mean(axis=0)
    std = X_train_raw.std(axis=0)
    X_train = (X_train_raw - mean) / std
    X_test = (X_test_raw - mean) / std

    return X_train, y_train, X_test, y_test


def train_linear_l2(X, y, lr=0.05, lambd=0.0, epochs=400):
    """Train linear regression with optional L2 regularization using gradient descent."""
    m, n = X.shape
    w = np.zeros(n, dtype=np.float64)
    b = 0.0
    for _ in range(epochs):
        y_pred = X @ w + b
        err = y_pred - y
        dw = (2.0 / m) * (X.T @ err) + 2.0 * lambd * w
        db = (2.0 / m) * np.sum(err)
        w -= lr * dw
        b -= lr * db
    return w, b


def run_without_l2(X_train, y_train, X_test, y_test):
    """Step 1: Train without L2 regularization (lambda = 0.0) and evaluate."""
    print("=== Step 1: Without L2 Regularization (lambda = 0.0) ===")
    w_no_reg, b_no_reg = train_linear_l2(X_train, y_train, lr=0.05, lambd=0.0, epochs=400)
    pred_test_no_reg = X_test @ w_no_reg + b_no_reg

    print(f"Weights: w1={w_no_reg[0]:.3f}, w2={w_no_reg[1]:.3f}, b={b_no_reg:.3f}")
    print(f"Test Predictions: {np.round(pred_test_no_reg, 2)} vs Actual: {y_test}\n")
    return w_no_reg, b_no_reg


def inspect_l2_penalties(lambd=0.5):
    """Step 2: Compare L2 penalty magnitudes for large vs. small weights."""
    print(f"=== Step 2: L2 Penalty Comparison (lambda = {lambd}) ===")
    for w_val in [18.0, 5.0, 1.0]:
        penalty = lambd * (w_val ** 2)
        print(f"Weight w = {w_val:4.1f} -> w^2 = {w_val**2:6.1f} -> L2 penalty = {penalty:6.2f}")
    print()


def manual_gradient_step_demo():
    """Step 3a: Walk through one hand-calculated L2 gradient descent update."""
    print("=== Step 3a: Single Manual Gradient Descent Step ===")
    alpha = 0.01       # learning rate
    lambd = 0.5        # regularization strength
    w2 = 18.0          # initial large weight
    data_grad_w2 = 4.0 # gradient from MSE data loss

    reg_grad_w2 = 2.0 * lambd * w2
    total_grad_w2 = data_grad_w2 + reg_grad_w2
    w2_new = w2 - alpha * total_grad_w2

    print(f"data_grad = {data_grad_w2}, reg_grad = {reg_grad_w2}, total_grad = {total_grad_w2}")
    print(f"w2 updated: {w2:.2f} -> {w2_new:.2f}\n")


def run_with_l2(X_train, y_train, X_test, y_test, lambd=0.5):
    """Step 3b: Train with moderate L2 regularization (lambda = 0.5) and evaluate."""
    print(f"=== Step 3b: With L2 Regularization (lambda = {lambd}) ===")
    w_l2, b_l2 = train_linear_l2(X_train, y_train, lr=0.05, lambd=lambd, epochs=400)
    pred_test_l2 = X_test @ w_l2 + b_l2

    print(f"Weights: w1={w_l2[0]:.3f}, w2={w_l2[1]:.3f}, b={b_l2:.3f}")
    print(f"Test Predictions: {np.round(pred_test_l2, 2)} vs Actual: {y_test}\n")
    return w_l2, b_l2


def compare_lambda_regimes(X_train, y_train, X_test, y_test):
    """Step 4: Compare unregularized, balanced L2, and excessive L2 (underfitting)."""
    print("=== Step 4: Comparing Underfitting vs. Balanced Regularization ===")
    for lam in [0.0, 0.5, 1000.0]:
        step_lr = 0.0002 if lam >= 100.0 else 0.05
        steps = 1000 if lam >= 100.0 else 400
        w_cur, b_cur = train_linear_l2(X_train, y_train, lr=step_lr, lambd=lam, epochs=steps)
        train_mse = float(np.mean((X_train @ w_cur + b_cur - y_train) ** 2))
        test_pred = X_test @ w_cur + b_cur
        test_mse = float(np.mean((test_pred - y_test) ** 2))
        print(
            f"lambda={lam:6.1f} | w=[{w_cur[0]:6.2f}, {w_cur[1]:6.2f}] | "
            f"train_MSE={train_mse:6.2f} | test_MSE={test_mse:6.2f} | test_pred={np.round(test_pred, 1)}"
        )
    print()


def main():
    X_train, y_train, X_test, y_test = get_dataset()
    run_without_l2(X_train, y_train, X_test, y_test)
    inspect_l2_penalties(lambd=0.5)
    manual_gradient_step_demo()
    run_with_l2(X_train, y_train, X_test, y_test, lambd=0.5)
    compare_lambda_regimes(X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()
