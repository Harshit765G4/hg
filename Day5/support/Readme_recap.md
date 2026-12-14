# Sessions 2 & 3 — Shallow Neural Networks & Logistic Regression

- **Course Context:** Part of the *Next-Gen AI: Deep Neural Networks (4T + 4L + 2SL)* curriculum.
- **Core Bridge:** Connects traditional machine learning intuition with vectorized neural network training mechanics.
- **Session Scope:** Walks through forward and backward propagation, loss formulation, activation choices, gradient descent optimization, and an end-to-end practical lab workflow.

---
- **Logistic Regression:** A simple binary classification model that acts like a single neuron—it computes a weighted sum of inputs plus a bias, then applies the sigmoid function to output a probability between 0 and 1 along a linear decision boundary.
- **Neuron (Perceptron / Unit):** A basic computing block that takes inputs, multiplies each by a weight, adds a bias, and passes the result through an activation function to produce an output.
- **Shallow Neural Network:** A neural network with only one or a few hidden layers between the input layer and output layer, capable of learning non-linear patterns that a single line cannot separate.
- **Activation Function:** A mathematical function applied to a neuron's weighted sum—such as Sigmoid, Tanh, or ReLU—that introduces non-linearity so the network can model complex relationships.
- **Loss Function:** A measure of error on a single training example comparing the model's predicted output against the actual target value.
- **Cost Function:** The overall error across a batch or entire dataset—typically the average loss across all training examples—that training aims to push as low as possible.
- **Forward Pass:** Moving input data from the input layer through the network's weights and activations to produce a prediction and compute the loss or cost.
- **Backpropagation:** An algorithm that uses the calculus chain rule to send error signals backward from the cost to each weight and bias, showing how much each parameter contributes to the error.
- **Gradient Descent:** An optimization method that updates weights and biases step by step in the direction that reduces the cost function, scaled by a learning rate.
---

- **Binary Cross-Entropy (Log Loss):** A loss function for binary yes/no or 0/1 predictions that strongly penalizes confident wrong probabilities and rewards predictions close to the true label.
- **Mean Squared Error (MSE):** A loss function for continuous numeric predictions that averages the squared differences between predicted and actual values, penalizing large mistakes extra heavily.
---

## Introduction to Deep Learning & Neural Networks

- **Hierarchical Feature Learning:** Deep learning automatically discovers multi-stage representations directly from raw or low-level inputs rather than relying solely on manual feature engineering.
- **Vectorized Batch Processing:** Computes linear transformations across all $m$ training examples simultaneously using matrix operations ($Z = XW + b$ for row-oriented data or $Z = WX + b$ for column-oriented data).
- **Computational Efficiency:** Vectorization replaces slow, element-by-element Python loops with hardware-accelerated BLAS routines and GPU matrix multiplication.
- **Key Edge Case — Shape Mismatches:** Mixing row-wise `(m, n)` and column-wise `(n, m)` matrix conventions can trigger silent NumPy broadcasting errors, producing wrong dimensions or incorrect sums without raising an immediate exception.

---

## Practical Applications of Neural Networks

- **High-Impact Use Cases:** Excels across computer vision (image and video recognition), speech and audio processing, natural language processing (text classification and generation), and anomaly or fraud detection.
- **When Neural Networks Outperform Classical ML:** Ideal when working with large datasets, complex non-linear feature interactions, and unstructured data modalities (images, audio, raw text).
- **When Simpler Models Win:** Classical algorithms (such as linear models or gradient-boosted trees) remain preferable for small datasets, strict interpretability requirements, and structured tabular data with strong domain-engineered features.
- **Key Edge Case — Data Leakage & Distribution Shift:** Leaking test-set information into training or deploying a model onto data whose distribution has shifted from training will artificially inflate validation scores and degrade real-world performance.

---

## "Hello World" of Neural Networks — Logistic Regression

- **Single-Neuron Perspective:** Binary logistic regression functions as a minimal one-layer, single-neuron neural network equipped with a sigmoid output activation.
- **Two-Step Computation:** First computes a weighted linear score (logit) $z = w^T x + b$, then passes it through the sigmoid function to estimate class probability $\hat{y} = a = \sigma(z) = P(y = 1 \mid x)$.
- **Linear Decision Boundary:** Even though $\hat{y}$ curves non-linearly with respect to $z$, the separation boundary where $\hat{y} = 0.5$ corresponds to $w^T x + b = 0$, which remains a straight line or hyperplane in feature space.
- **Key Edge Case — Class Imbalance & Threshold Selection:** Raw classification accuracy becomes misleading when one class dominates; moreover, keeping the default `0.5` probability cutoff may not align with real-world false-positive versus false-negative costs.

---

## Cost Function for Logistic Regression

- **Binary Cross-Entropy (Log Loss):** Measures prediction error per sample via $\mathcal{L}(\hat{y}, y) = -\left[y \log(\hat{y}) + (1 - y)\log(1 - \hat{y})\right]$ and averages it across all $m$ training examples.
- **Why Mean Squared Error (MSE) Falls Short Here:** Combining MSE with a sigmoid activation yields a non-convex loss surface filled with flat plateaus, causing gradient descent to crawl or stall.
- **Advantage of Convexity:** Binary cross-entropy paired with a linear-sigmoid model forms a convex optimization landscape, ensuring a single global minimum and reliable convergence.
- **Key Edge Case — $\log(0)$ Numerical Instability:** When predicted probabilities round to exact `0.0` or `1.0`, evaluating $\log(0)$ produces `-inf` or `NaN`; clipping predictions to $[\epsilon, 1 - \epsilon]$ (such as $\epsilon = 10^{-15}$) keeps loss calculations finite.

---

## Activation Functions in Shallow Networks

- **Output Layer Role (Binary Classification):** Sigmoid compresses real-valued logits into $(0, 1)$, making the output directly interpretable as a probability.
- **Hidden Layer Options:** Introducing Sigmoid, Tanh, or ReLU in hidden layers injects essential non-linearity so the network can learn curved, complex decision boundaries.
- **Practical Trade-Offs:** Tanh centers outputs around zero (often aiding optimization compared to Sigmoid), ReLU prevents gradient saturation for positive inputs ($z > 0$), and Sigmoid flattens out when $|z|$ grows large.
- **Key Edge Case — Dead or Saturated Units:** Oversized initial weights or extreme inputs can trap neurons in flat activation regions (either tail of Sigmoid/Tanh, or $z \le 0$ for ReLU), shrinking derivatives near zero and halting parameter updates.

---

## Gradient Descent for Logistic Regression

- **Optimization Goal:** Iteratively adjust weights $w$ and bias $b$ to minimize the overall cost function $J(w, b) = \frac{1}{m}\sum_{i=1}^m \mathcal{L}(\hat{y}^{(i)}, y^{(i)})$.
- **Vectorized Gradient Equations:** Pairing sigmoid activation with binary cross-entropy simplifies the backward derivatives cleanly:
  - Output error signal: $dz = A - Y$ (where $A = \hat{y}$)
  - Weight gradient: $dw = \frac{1}{m} X^T dz$ (or $\frac{1}{m} dz X^T$ under column-wise layout)
  - Bias gradient: $db = \frac{1}{m} \sum dz$
- **Parameter Update Rule:** Step opposite the gradient scaled by learning rate $\alpha$: $w \leftarrow w - \alpha \, dw$ and $b \leftarrow b - \alpha \, db$.
- **Key Edge Case — Unscaled Features & Poor Learning Rate Selection:** Features spanning vastly different numeric ranges elongate the cost contours and cause zig-zagging updates; meanwhile, an overly large $\alpha$ overshoots and diverges (`NaN`), while an overly small $\alpha$ makes training painfully slow.

---

## Overview of Backpropagation in Shallow Networks

- **Forward Pass Mechanics:** Evaluates linear combinations ($z$) and non-linear activations ($a$) sequentially from input layer to output cost, caching intermediate values needed later for derivative calculations.
- **Backward Pass Mechanics:** Applies the calculus chain rule in reverse from the scalar cost $J$ back through each activation derivative and linear layer to compute exact gradients with respect to every weight and bias.
- **Scaling to Multi-Layer Shallow Networks:** Hidden-layer error signals are computed by propagating downstream errors backward through subsequent weight matrices and multiplying element-wise by the hidden layer's activation derivative $g'(z)$.
- **Key Edge Case — Implementation Gradient Bugs:** Common errors include transposing weight or input matrices inconsistently, forgetting to divide batch gradients by sample count $m$, or omitting the hidden activation derivative during backward propagation.

---

## Lab Workflow — Dataset Understanding & Setup

- **Environment Verification:** Confirm that Jupyter Notebook and core Python scientific libraries (`NumPy`, `Pandas`, `Matplotlib`/`Seaborn`, and `Scikit-Learn`) are properly installed and ready.
- **Exploratory Data Inspection:** Examine dataset dimensions, target class distribution, missing values, feature scales/ranges, and create a proper train/test split before modeling.
- **Preprocessing Hygiene:** Fit data transformations (such as feature scalers and missing-value imputers) strictly on the training split, then apply those learned parameters to validation and test splits to prevent leakage.
- **Key Edge Case — Unsplit or Unscaled Data:** Evaluating accuracy on the training set masks overfitting, while feeding raw, unscaled features into gradient descent destabilizes step sizes and slows convergence.

---

## Lab Workflow — Forward/Backward Pass, Training & Evaluation

- **Step 1 — Build Numerically Safe Primitives:** Implement the sigmoid activation and binary cross-entropy cost functions using overflow guards (branching on $z \ge 0$ vs. $z < 0$) and probability clipping (`np.clip`).
- **Step 2 — Assemble the Training Loop:** Combine the forward pass, cost evaluation, backward gradient computation, and parameter updates inside an iterative gradient descent loop.
- **Step 3 — Train, Tune, and Diagnose:** Experiment with learning rate $\alpha$ and iteration counts while plotting the cost curve across epochs to verify smooth convergence.
- **Step 4 — Generate Predictions & Evaluate:** Convert predicted probabilities into binary class labels via a decision threshold and measure generalization performance on the held-out test set.
- **Key Edge Case — Rising or Flatlining Cost Curves:** If training loss climbs, explodes to `NaN`, or stalls early, inspect the learning rate $\alpha$, verify feature standardization, double-check gradient signs and shapes, and compare train versus test metrics for overfitting.