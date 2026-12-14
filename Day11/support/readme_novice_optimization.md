# Session 11 — Optimization Algorithms, Adam & Mini-Batch GD (Novice Guide)

**Instructor:** ? | **Track:** Next-Gen AI: Deep Neural Networks

How to update neural network weights faster, smoother, and smarter using mini-batches and the Adam optimizer.

---

## 1. Mini-Batch Gradient Descent vs. Batch GD & SGD (Choosing Your Step Size per Group)

- **Everyday Analogy:** Imagine grading a class of 100 students. Waiting until all 100 papers are graded before changing your teaching notes is **Batch GD**; adjusting after every single student is **SGD**; adjusting in small groups of 16 or 32 is **Mini-Batch GD**.
- **Batch Gradient Descent:** Looks at the entire dataset before taking one weight step—smooth path, but slow and memory-heavy on large datasets.
- **Stochastic Gradient Descent (SGD):** Takes a weight step after every single row—fast updates, but noisy and zig-zaggy.
- **Mini-Batch Gradient Descent:** Splits shuffled data into small chunks (batch size $B$, such as $32$ or $64$)—gives a practical balance of speed, smooth progress, and good computer memory/vectorization use.
- **Watch Out For:** Forgetting to shuffle data each epoch, or mishandling the leftover smaller batch at the end of an epoch.

---

## 2. Momentum & the Adam Optimizer (Rolling Smoothly & Adapting Steps)

- **Everyday Analogy:** **Momentum** is like rolling a heavy ball down a hill—it keeps moving in a steady direction and doesn't get rattled by small bumps. **Adam** adds a smart speedometer per parameter: it takes cautious steps when gradients are huge/noisy and bigger relative steps when gradients are small and steady.
- **Momentum:** Keeps a running average of past gradients so updates stay steady instead of bouncing back and forth.
- **Adam (Adaptive Moment Estimation):** Tracks two running averages per parameter:
  - $m_t$ (first moment): smoothed gradient direction (like momentum).
  - $v_t$ (second moment): smoothed squared gradient size (tracks how big/noisy recent gradients have been).
  - Bias correction ($\hat{m}_t$, $\hat{v}_t$) adjusts early steps when $m_t$ and $v_t$ start near zero:
    $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
    $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
- **Common Defaults:** $\beta_1 = 0.9$, $\beta_2 = 0.999$, and $\epsilon = 10^{-8}$.
- **Watch Out For:** Starting step count $t$ at `0` instead of `1` makes $\beta_1^0 = 1$ or $\beta_2^0 = 1$, causing division by zero in `1 - beta^t`—always start $t$ at `1`.

---

## 3. Practical Habits with Adam

- **Different Speeds for Different Weights:** Parameters with big, steady squared gradients get smaller relative steps, while parameters with smaller gradients get larger relative steps.
- **Still Tune Learning Rate & Regularization:** Fast early drops in training loss don't guarantee great test results—learning rate and regularization still matter.
- **Watch Out For:** Setting $\epsilon$ too tiny when $v_t$ is almost zero can make tiny noise look huge.

---

## 4. Quick Lab Steps (NumPy & TensorFlow)

1. **Build Mini-Batch + Adam in NumPy:** Shuffle data, slice mini-batches, update $m_t$ and $v_t$, apply bias correction, and update weights.
2. **Run in Keras:** Train a matching model using `tf.keras.optimizers.Adam` on mini-batched data.
3. **Compare Runs:** Check loss curves, training speed, and validation/test accuracy across batch sizes, learning rates, and optimizers.
4. **Watch Out For:** Reusing the same optimizer object across separate experiments carries over old $m_t$, $v_t$, and step counts—create a fresh optimizer for each run.