# Session 11 — Optimization Algorithms, Adam & Mini-Batch GD

**Instructor:** ? | **Track:** Next-Gen AI: Deep Neural Networks

Accelerating deep learning convergence with mini-batching and adaptive moment estimation across NumPy and TensorFlow workflows.

---

## 1. Mini-Batch Gradient Descent vs. Batch GD & SGD

- **Batch Gradient Descent:** Computes gradients over the entire dataset per step—producing smooth trajectories, high memory use, and slow updates on large datasets.
- **Stochastic Gradient Descent (SGD):** Updates parameters per single sample—producing noisy oscillations, fast updates, and poor vectorization efficiency.
- **Mini-Batch Gradient Descent:** Splits shuffled data into mini-batches of size $B$ (e.g., $32, 64, 128$), balancing hardware parallelism, memory footprint, and gradient noise.
- **Edge Cases:**
  - **Uneven final mini-batch or unshuffled epochs:** Shuffle training indices every epoch and handle remainder batches cleanly without dropping or duplicating samples.

---

## 2. Momentum & the Adam Optimizer

- **Momentum:** Accumulates an exponentially weighted moving average of gradients to damp oscillations along ravines and accelerate steady directions.
- **Adam (Adaptive Moment Estimation):** Combines first moment $m_t$ (mean of gradients) and second moment $v_t$ (uncentered variance of squared gradients) with bias correction at timestep $t$:
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
  $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
- **Typical Defaults:** $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, with per-parameter adaptive step scaling.
- **Edge Cases:**
  - **Step counter $t$ starting at $0$ instead of $1$:** Raising $\beta_1^0 = 1$ or $\beta_2^0 = 1$ causes division by zero in bias correction; always increment $t$ starting from $1$.

---

## 3. Comparing Optimization Regimes in Practice

- **Adaptive Scaling Behavior:** Parameters with consistently large squared gradients receive smaller effective step sizes, while sparse or small-gradient directions receive larger relative steps.
- **Learning Rate & Regularization Interaction:** Adam often converges rapidly early in training, but learning rate tuning and weight decay/regularization remain important for strong generalization.
- **Edge Cases:**
  - **Too-small $\epsilon$ with near-zero $v_t$:** Can amplify noise on flat or near-zero gradients.

---

## 4. Lab Workflow — Implementing Adam in Python & TensorFlow

1. **Implement Mini-Batching & Adam in NumPy:** Build a mini-batch training loop and **Adam** from scratch in NumPy (including $m_t$, $v_t$, bias correction $\hat{m}_t$, $\hat{v}_t$, and parameter updates).
2. **Build Equivalent Keras Workflow:** Train an equivalent Keras model using `tf.keras.optimizers.Adam` on mini-batched data.
3. **Compare Optimization Runs:** Compare loss curves, convergence speed, and validation/test accuracy across batch sizes, learning rates, and optimizers.
4. **Edge Cases:**
   - **Reusing a single optimizer instance across unrelated training runs:** Instantiate a fresh `Adam` optimizer per run so moment states (`m_t`, `v_t`, step count) do not leak across experiments.