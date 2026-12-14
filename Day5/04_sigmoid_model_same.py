"""
Sigmoid Model, Binary Cross-Entropy Loss, Gradient Descent & Evaluation (.py)
modular Python functions.
"""

import numpy as np


def compute_sigmoid(z):
    """Numerically stable sigmoid over scalars or NumPy arrays."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos_mask = z_arr >= 0
    neg_mask = ~pos_mask
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z_arr[pos_mask]))
    exp_z = np.exp(z_arr[neg_mask])
    out[neg_mask] = exp_z / (1.0 + exp_z)
    return float(out) if np.ndim(z) == 0 else out


def compute_sigmoid_derivative(prob):
    """Derivative sigma'(z) expressed in terms of activation prob = sigma(z)."""
    p = np.asarray(prob, dtype=np.float64)
    return p * (1.0 - p)


def compute_bce_cost(y_true, y_pred, eps=1e-15):
    """Mean binary cross-entropy cost with safe probability clipping."""
    y_t = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_p = np.clip(np.asarray(y_pred, dtype=np.float64).reshape(-1), eps, 1.0 - eps)
    per_sample = -(y_t * np.log(y_p) + (1.0 - y_t) * np.log(1.0 - y_p))
    return float(np.mean(per_sample))


def compute_gradients(X, y_true, y_pred):
    """Compute vectorized gradients dJ/dw and dJ/db for sigmoid + binary cross-entropy."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_t = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    m = X_arr.shape[0]
    dz = y_p - y_t
    dw = (X_arr.T @ dz) / m
    db = float(np.mean(dz))
    return dw, db


def apply_threshold(probs, threshold=0.5):
    """Convert probabilities into binary class predictions (0 or 1) using threshold."""
    p = np.asarray(probs, dtype=np.float64)
    return (p >= threshold).astype(int)


def evaluate_predictions(y_true, y_prob, threshold=0.5):
    """Compute TP, TN, FP, FN, and accuracy at a given probability threshold."""
    y_t = np.asarray(y_true, dtype=int).reshape(-1)
    y_hat = apply_threshold(y_prob, threshold=threshold).reshape(-1)
    tp = int(np.sum((y_t == 1) & (y_hat == 1)))
    tn = int(np.sum((y_t == 0) & (y_hat == 0)))
    fp = int(np.sum((y_t == 0) & (y_hat == 1)))
    fn = int(np.sum((y_t == 1) & (y_hat == 0)))
    acc = (tp + tn) / max(1, len(y_t))
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "accuracy": acc}


def fit_logistic_regression(X, y, lr=0.1, epochs=500):
    """Train weights w and bias b via batch gradient descent and return history."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_t = np.asarray(y, dtype=np.float64).reshape(-1)
    _, n_features = X_arr.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    cost_history = []

    for _ in range(epochs):
        y_pred = compute_sigmoid(X_arr @ w + b)
        cost_history.append(compute_bce_cost(y_t, y_pred))
        dw, db = compute_gradients(X_arr, y_t, y_pred)
        w -= lr * dw
        b -= lr * db

    return w, b, cost_history


def run_demos():
    """Run all demonstrations from the notebook cells."""
    # 1. Sigmoid & derivative demo
    sample_z = np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0])
    probs = compute_sigmoid(sample_z)
    print("z values:", sample_z)
    print("sigmoid(z):", probs)
    print("derivative a*(1-a):", compute_sigmoid_derivative(probs))

    # 2. Binary cross-entropy cost demo
    y_demo = np.array([1.0, 0.0, 1.0])
    p_confident_right = np.array([0.95, 0.05, 0.90])
    p_confident_wrong = np.array([0.05, 0.95, 0.10])
    p_extreme_edge = np.array([1.0, 0.0, 0.0])
    print(f"Cost (confident right): {compute_bce_cost(y_demo, p_confident_right):.4f}")
    print(f"Cost (confident wrong): {compute_bce_cost(y_demo, p_confident_wrong):.4f}")
    print(f"Cost (clipped extreme edge): {compute_bce_cost(y_demo, p_extreme_edge):.4f}")

    # 3. Numerical gradient check via central finite differences
    rng = np.random.default_rng(42)
    X_chk = rng.normal(size=(50, 3))
    y_chk = rng.integers(0, 2, size=50).astype(np.float64)
    w_chk = np.array([0.4, -0.7, 0.2])
    b_chk = -0.15

    dw_ana, db_ana = compute_gradients(X_chk, y_chk, compute_sigmoid(X_chk @ w_chk + b_chk))
    eps = 1e-6
    dw_num = np.zeros_like(w_chk)
    for j in range(len(w_chk)):
        wp = w_chk.copy()
        wp[j] += eps
        wm = w_chk.copy()
        wm[j] -= eps
        cp = compute_bce_cost(y_chk, compute_sigmoid(X_chk @ wp + b_chk))
        cm = compute_bce_cost(y_chk, compute_sigmoid(X_chk @ wm + b_chk))
        dw_num[j] = (cp - cm) / (2 * eps)

    cb_p = compute_bce_cost(y_chk, compute_sigmoid(X_chk @ w_chk + (b_chk + eps)))
    cb_m = compute_bce_cost(y_chk, compute_sigmoid(X_chk @ w_chk + (b_chk - eps)))
    db_num = (cb_p - cb_m) / (2 * eps)

    print(f"Max |dw_ana - dw_num|: {np.max(np.abs(dw_ana - dw_num)):.2e}")
    print(f"|db_ana - db_num|: {abs(db_ana - db_num):.2e}")

    # 4. Thresholding demo
    probs_demo = np.array([0.12, 0.34, 0.52, 0.68, 0.89])
    for tau in [0.3, 0.5, 0.7]:
        preds_tau = apply_threshold(probs_demo, threshold=tau)
        print(f"Threshold tau={tau:.1f} -> probabilities={probs_demo} -> labels={preds_tau}")

    # 5. Confusion counts & accuracy demo
    y_eval_true = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    y_eval_prob = np.array([0.82, 0.25, 0.41, 0.76, 0.33, 0.61, 0.55, 0.10])
    print("Metrics at threshold 0.5:", evaluate_predictions(y_eval_true, y_eval_prob, threshold=0.5))

    # 6. End-to-end gradient descent training helper demo
    w_fit, b_fit, history = fit_logistic_regression(X_chk, y_chk, lr=0.2, epochs=200)
    print(f"Fitted cost: {history[0]:.4f} -> {history[-1]:.4f} | w={np.round(w_fit, 3)}, b={b_fit:.3f}")


if __name__ == "__main__":
    run_demos()