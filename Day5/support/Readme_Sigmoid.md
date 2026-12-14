# Session 5 — Sigmoid Model, Learning Rule & Evaluation

- **Course Context:** Part of the *Next-Gen AI: Deep Neural Networks* curriculum.
- **Core Focus:** Deep dive into the sigmoid binary classifier, binary cross-entropy loss, gradient derivation, learning rate dynamics, and threshold-driven classification evaluation.
- **Session Bridge:** Connects analytical calculus and probability interpretation directly to hands-on 2D boundary visualization, feature scaling, gradient descent convergence checks, and confusion-matrix evaluation.

---

## Key Terms & Definitions

- **Sigmoid Function ($\sigma(z)$):** A smooth S-shaped function $\sigma(z) = \frac{1}{1 + e^{-z}}$ mapping any real logit $z$ to $(0, 1)$, with $\sigma(0) = 0.5$.
- **Logit ($z$):** The linear pre-activation score $z = w^T x + b$ (or $Xw + b$ in row-major batch form) computed before applying sigmoid.
- **Binary Cross-Entropy (Log Loss):** A probability-based loss function measuring how far a predicted probability $\hat{y}$ is from the true binary label $y \in \{0, 1\}$.
- **Cost Function ($J(w, b)$):** The average loss across all $m$ training samples, serving as the scalar objective minimized by gradient descent.
- **Decision Threshold ($\tau$):** The probability cutoff (such as `0.3`, `0.5`, or `0.7`) used to convert continuous probabilities $\hat{y}$ into discrete binary predictions (`0` or `1`).
- **Confusion Matrix (`TP`, `FP`, `TN`, `FN`):** A four-cell summary of true positives, false positives, true negatives, and false negatives comparing predicted classes against actual labels.
- **Precision vs. Recall Trade-Off:** Precision measures how many predicted positives are actually positive (`TP / (TP + FP)`); **recall** measures how many actual positives the model catches (`TP / (TP + FN)`).
- **F1 Score:** $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$ — harmonic mean balancing precision and recall.

- **Accuracy:** $\frac{TP+TN}{TP+TN+FP+FN}$ — overall share of correct predictions (can be misleading on imbalanced datasets).

---

## Sigmoid Model & Probability Interpretation

- **From Logit to Probability:** A linear score $z = w^T x + b$ passes through $\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$ to produce a smooth probability estimate.
- **Probabilistic Meaning:** $\hat{y}$ represents the estimated probability of the positive class $\hat{P}(y = 1 \mid x)$, while the complementary probability is $\hat{P}(y = 0 \mid x) = 1 - \hat{y}$.
- **Center Point & Boundary:** At $z = 0$ (where $w^T x + b = 0$), $\sigma(0) = 0.5$, marking the exact transition point between class `0` and class `1`.
- **Key Edge Case — Overconfident Predictions & Extreme $|z|$:** Large positive or negative logits push $\hat{y}$ right up against `1.0` or `0.0`, where the sigmoid slope approaches zero (gradient saturation) and naive `np.exp` calls can overflow.

---

## Sigmoid Loss Function (Binary Cross-Entropy)

- **Per-Sample Loss Formula:** For a single example, $\mathcal{L}(\hat{y}, y) = -\left[y \log(\hat{y}) + (1 - y)\log(1 - \hat{y})\right]$.
- **Dataset Cost Aggregation:** Averaging across $m$ samples gives $J(w, b) = \frac{1}{m}\sum_{i=1}^m \mathcal{L}(\hat{y}^{(i)}, y^{(i)})$.
- **Why Log Loss Fits Classification:** Confident mistakes incur steep penalties, and pairing logistic outputs with binary cross-entropy yields a convex cost surface in $(w, b)$ with a single global minimum.
- **Key Edge Case — `log(0)` Numerical Instability:** Passing exact `0.0` or `1.0` probabilities into `np.log` causes `-inf` or `NaN`; clipping probabilities into $[\epsilon, 1 - \epsilon]$ (for example, $\epsilon = 10^{-15}$) prevents invalid log evaluations.

---

## Learning Algorithm & Deriving the Gradient Descent Rule

- **Iterative Optimization Loop:** Initialize weights $w$ and bias $b$, compute forward predictions and cost $J$, compute gradients, and update parameters via $w \leftarrow w - \alpha \frac{\partial J}{\partial w}$ and $b \leftarrow b - \alpha \frac{\partial J}{\partial b}$.
- **Derivative Identity & Clean Cancellation:** Because $\frac{d\sigma(z)}{dz} = \sigma(z)(1 - \sigma(z))$, combining sigmoid with binary cross-entropy cancels terms algebraically so the pre-activation gradient simplifies to $dz = \hat{y} - y$ (or $A - Y$).
- **Vectorized Parameter Gradients:** With row-wise inputs $X \in \mathbb{R}^{m \times n}$ and $dz \in \mathbb{R}^{m \times 1}$, gradients compute cleanly as $\frac{\partial J}{\partial w} = \frac{1}{m} X^T dz$ and $\frac{\partial J}{\partial b} = \frac{1}{m} \sum dz$.
- **Key Edge Case — Unscaled Features & Learning Rate ($\alpha$) Pitfalls:** Unscaled features create narrow, steep cost valleys that slow or zigzag updates; a too-large $\alpha$ overshoots and diverges, while a too-small $\alpha$ converges slowly.

---

## Sigmoid Evaluation Metrics & Thresholding

- **Thresholding Probabilities into Labels:** Map predicted probabilities $\hat{y}$ to binary labels using a threshold $\tau$ (default `0.5`, or adjusted values like `0.3` and `0.7` depending on domain costs).
- **Confusion Matrix & Accuracy:** Tabulate `TP`, `FP`, `TN`, and `FN` to inspect error types; overall accuracy is $(TP + TN) / (TP + TN + FP + FN)$.
- **Shifting Thresholds Changes Error Balance:** Lowering $\tau$ (such as `0.3`) flags more positives—raising recall/sensitivity while increasing false positives (`FP`); raising $\tau$ (such as `0.7`) makes positive calls stricter—raising precision while increasing false negatives (`FN`).
- **Key Edge Case — Accuracy Paradox on Imbalanced Data:** When one class is rare (for example, 95% class `0` and 5% class `1`), always predicting `0` achieves `95%` accuracy while catching `0%` of positive cases.

---

## Lab Workflow — 2D Plotting, Train/Test Split & Standardization

- **2D Visual Intuition & Data Inspection:** Plot 2D feature points and sigmoid decision boundaries/contours while checking array shapes, feature distributions, and class balance.
- **Leak-Free Split & Scaling Order:** Split data into train and test sets *first*, fit `StandardScaler` strictly on `X_train`, and transform `X_test` using those training mean and standard deviation parameters.
- **Why Standardization Helps:** Centering features around `0` with unit variance prevents dominant scale columns from overwhelming gradient updates.
- **Key Edge Case — Data Leakage & Constant/Zero-Variance Columns:** Fitting `StandardScaler` before splitting leaks test distribution info into training, and zero-variance columns (`std == 0`) require care so division by zero does not produce `NaN`.

---

## Lab Workflow — Classifier, Loss Curve & Threshold Evaluation

- **Build, Train & Monitor Cost $J$:** Run the sigmoid gradient descent loop and plot cost $J$ against epochs to confirm steady decrease and convergence.
- **Multi-Threshold Evaluation:** Evaluate test predictions across thresholds such as `0.3`, `0.5`, and `0.7`, comparing confusion matrices and accuracy side by side.
- **Practical Threshold Selection:** Choose $\tau$ based on downstream impact (for instance, catching misses in screening vs. avoiding false alarms in alerts) rather than relying blindly on `0.5`.
- **Key Edge Case — Rising/Flat Cost & Shape/Metric Mismatches:** If cost climbs or plateaus unexpectedly, verify learning rate $\alpha$, gradient signs, feature scaling, `(m, n)` vs. `(m, 1)` shapes, and compare train vs. test metrics to catch overfitting.