## Challenging Scenario-Based MCQs: Matrix Shapes, Backpropagation Bugs & Framework Pitfalls

### Questions

**Q1.** You run a batch of $m = 64$ samples with $n = 10$ features through a dense layer with $h = 32$ hidden units using row-major convention $X \in \mathbb{R}^{64 \times 10}$, $W \in \mathbb{R}^{10 \times 32}$, and bias $b \in \mathbb{R}^{32}$. Later, a teammate passes a single sample reshaped to $x_{\text{single}} \in \mathbb{R}^{10}$ into $z = x_{\text{single}} W + b$ and computes $dz \in \mathbb{R}^{10 \times 32}$ instead of $\mathbb{R}^{32}$. If you compute $dw = X^T dz$ using a batch of $dz \in \mathbb{R}^{64 \times 32}$, what happens to the shape of $dw$?

* A) $dw$ has shape $(10, 32)$, matching $W$ cleanly
* B) $dw$ has shape $(32, 10)$, requiring a transpose before updating $W$
* C) $dw$ has shape $(64, 64)$ due to outer-product contraction
* D) It raises a `ValueError` because $X^T$ has shape $(10, 64)$ and $dz$ has shape $(64, 32)$

**Q2.** You implement a 2-layer neural network in NumPy with row-wise samples $X \in \mathbb{R}^{m \times d}$, $W_1 \in \mathbb{R}^{d \times h}$, $b_1 \in \mathbb{R}^{1 \times h}$, $W_2 \in \mathbb{R}^{h \times 1}$, and $b_2 \in \mathbb{R}^{1 \times 1}$. In the backward pass, you write `dW1 = X @ dZ1` instead of `X.T @ dZ1`. When does this bug avoid a `ValueError` and silently corrupt training?

* A) Whenever $m = d$ (number of training examples equals input feature count)
* B) Whenever $h = 1$ (single hidden neuron)
* C) Whenever $m$ is a multiple of $h$
* D) Never; NumPy always blocks `X @ dZ1` when $d \ne h$

**Q3.** During a training step for a binary classifier with sigmoid output $A \in \mathbb{R}^{m \times 1}$ and Binary Cross-Entropy loss, a developer accidentally computes the gradient with respect to the pre-activation $Z$ as `dZ = (A - Y) * (A * (1 - A))`—multiplying by the sigmoid derivative a second time. What is the consequence?

* A) Gradients become exact for hinge loss instead of cross-entropy
* B) When $A$ is near `0` or `1`, `dZ` gets multiplied by a tiny number a second time, shrinking gradients even closer to zero and slowing saturation recovery
* C) It doubles the learning rate $\alpha$ automatically
* D) It turns `dZ` into an array of ones

**Q4.** You write a custom shallow network in NumPy where hidden layer 1 uses `tanh` activation ($A_1 = \tanh(Z_1)$) and you forget to multiply the incoming hidden gradient by $1 - A_1^2$ during backpropagation. Which symptom is most likely during training?

* A) The loss drops to exact `0.0` on iteration 1 regardless of learning rate
* B) The hidden layer ignores the local slope of `tanh`, distorting gradient magnitudes and directions so weights can oscillate or fail to converge properly
* C) `np.tanh` returns `NaN` for all inputs outside $[-1, 1]$
* D) Bias gradients `db1` become identically zero

**Q5.** A trainer implements mini-batch gradient descent with batch size $B = 32$ and averages per-sample gradients inside each batch (`dW = (X_b.T @ dZ_b) / B`), then updates `W -= lr * dW`. They switch to full-batch gradient descent ($m = 1024$) and accidentally write `dW = X.T @ dZ` (forgetting `/ m`) while keeping `lr = 0.1`. What happens?

* A) Effective step size scales up by $1024\times$ relative to the per-example average, making divergence or `NaN` much more likely
* B) Effective step size shrinks by $1024\times$, causing training to stall
* C) Nothing changes because `X.T @ dZ` already averages over $m$
* D) `W` updates only once every $1024$ epochs

**Q6.** In PyTorch, you train a model across 50 epochs using `for x_batch, y_batch in loader:` and write:

```python
optimizer.zero_grad()
preds = model(x_batch)
loss = criterion(preds, y_batch)
loss.backward()
optimizer.step()

```

Now suppose you instead move `optimizer.zero_grad()` to right **after** `optimizer.step()`, and on the final batch of an epoch `loss.backward()` is skipped due to an `if` guard. What is the risk?

* A) Gradients from the previous epoch's last batch remain in `.grad` and get added into the very first update of the next epoch
* B) `optimizer.step()` throws an error if `.grad` is non-zero
* C) PyTorch automatically detaches all model parameters
* D) `model(x_batch)` runs in evaluation mode

**Q7.** In TensorFlow, you wrap a training step inside `@tf.function` and pass a Python list `features_list` instead of a `tf.Tensor` on every call, while also creating a new `tf.Variable` inside the decorated function on each step. What happens?

* A) TensorFlow compiles once and runs faster on every call without warnings
* B) Creating a `tf.Variable` inside `@tf.function` raises a `ValueError` (variables must be created outside/once), and passing varying Python structures can trigger retracing
* C) `tf.GradientTape` automatically converts Python lists into `float64` constants with zero overhead
* D) It switches the model to eager mode permanently for the entire notebook

**Q8.** You build a binary classifier in PyTorch ending with `nn.Linear(16, 1)` (no `Sigmoid` layer) and train with `nn.BCEWithLogitsLoss()`. Later, during inference, you pass raw model outputs `out = model(x_test)` directly into `(out >= 0.5).int()` without applying `torch.sigmoid(out)`. What goes wrong?

* A) Any raw logit $\ge 0.5$ is treated as class `1`, even though probability `0.5` corresponds to logit `0.0` ($\sigma(0) = 0.5$), misclassifying samples with logits in $[0.0, 0.5)$
* B) `out >= 0.5` raises a `RuntimeError` because logits cannot be compared to floats
* C) `BCEWithLogitsLoss` retroactively applies `sigmoid` during evaluation
* D) All predictions become `0` for negative weights

**Q9.** You evaluate a trained PyTorch classifier containing `nn.Dropout(p=0.5)` and `nn.BatchNorm1d(32)` on the validation set. You wrap the loop in `with torch.no_grad():` and print validation accuracy, which looks surprisingly noisy across repeated runs on the exact same validation loader. Which line did you miss?

* A) `model.eval()` — without it, `Dropout` still randomly zeroes half the activations and `BatchNorm1d` still uses batch statistics instead of running estimates
* B) `optimizer.zero_grad()` — required before calling `model(x_val)`
* C) `torch.inference_mode()` — `torch.no_grad()` leaves dropout enabled by design
* D) `.double()` — `float32` causes random noise in `BatchNorm1d`

**Q10.** During a training run, a colleague notices `loss` is `NaN` starting at epoch 3. They add `with np.errstate(all="ignore"):` (or suppress warnings in Python) and see the `NaN` values disappear from console logs, yet `model` weights still contain `NaN`. Why?

* A) Suppressing warnings hides messages only; it does not stop `inf` or `NaN` arithmetic from propagating through weights and gradients
* B) `np.errstate` resets `NaN` values to `0.0` inside NumPy arrays
* C) Warnings are only emitted after weights are repaired
* D) `NaN` values only occur when `shuffle=False` in a data loader

---

### Answer Key & Explanations

1. **A** — $X^T$ has shape $(10, 64)$ and $dz$ has shape $(64, 32)$, so `X.T @ dz` (or `np.dot(X.T, dz)`) produces shape $(10, 32)$, matching $W \in \mathbb{R}^{10 \times 32}$.
2. **A** — `X` has shape $(m, d)$ and `dZ1` has shape $(m, h)$. The inner dimensions of `X @ dZ1` are $d$ and $m$; if $m = d$, `X @ dZ1` has shape $(m, h)$ instead of $(d, h)$ and runs without a shape error while computing the wrong product.
3. **B** — With sigmoid + BCE, $\frac{\partial \mathcal{L}}{\partial z} = a - y$ already incorporates the sigmoid derivative cancellation. Multiplying by $a(1 - a)$ again over-attenuates gradients, especially near `0` or `1`.
4. **B** — Backpropagation requires multiplying upstream error signals by the local derivative $\frac{d}{dz}\tanh(z) = 1 - \tanh^2(z) = 1 - a^2$. Dropping it distorts both gradient scale and direction.
5. **A** — Omitting `/ m` makes the gradient roughly $m$ times larger than the mean gradient, so the same learning rate `lr` takes an $m\times$ larger step and easily overshoots into `NaN`.
6. **A** — If `optimizer.zero_grad()` is placed after `optimizer.step()` and a batch skips `loss.backward()`, leftover `.grad` values can persist into subsequent steps/epochs. Clearing gradients right before `loss.backward()` (or right after `optimizer.step()` unconditionally on every step) prevents stale gradients.
7. **B** — TensorFlow forbids creating new `tf.Variable` instances inside `@tf.function` on repeated executions, and passing changing Python structures/lists can cause retracing.
8. **A** — `BCEWithLogitsLoss` applies sigmoid internally during training, so the model outputs logits $z$, not probabilities. Since $\sigma(0) = 0.5$, the probability threshold `0.5` equals logit `0.0`, not `0.5`.
9. **A** — `with torch.no_grad()` disables gradient tracking (saving memory), while `model.eval()` switches layers like `Dropout` and `BatchNorm1d` from training mode to inference mode.
10. **A** — Warning suppression only silences diagnostic messages; IEEE 754 `NaN` values still propagate through floating-point operations and parameter updates until addressed at the root cause (such as learning rate, scaling, or numerical stability).