# Session 10 — Batch Normalization & Data Normalization Methods (Novice Guide)

**Instructor:** Ali | **Track:** Next-Gen AI: Deep Neural Networks

A beginner-friendly guide to keeping numbers and hidden signals well-scaled so deep neural networks train smoothly instead of getting wild or stuck.

---

## 1. Input Scaling vs. Hidden Layer Normalization

- **Everyday Analogy:** Imagine grading two homework columns where `study_hours` is `1` to `8` and `exam_score` is `0` to `1000`. Putting both on a similar scale makes comparisons fair. Inside a deep network, hidden layer numbers can also drift or blow up as earlier weights change—so normalizing inside the network keeps middle layers steady too.
- **Input / Feature Normalization:** Rescales raw input columns before training (for example, centering around mean `0` with unit spread/variance, or min-max scaling) so features sit on comparable scales.
- **Activation Normalization:** Rescales hidden values *inside* the network during training so layer inputs stay balanced as earlier layers learn.
- **Why Input Scaling Alone Isn't Enough:** Even when inputs start clean, deeper layers can still experience shifting distributions as weights update step by step.
- **Watch Out For:** Always fit your input scaler (`mean`, `std`, `min`, `max`) on the **training set only**, then apply those same numbers to validation and test sets—never fit on validation or test data.

---

## 2. Batch Normalization (Training vs. Inference)

- **Everyday Analogy:** On each mini-batch of examples, BatchNorm measures the group's average and spread, centers and rescales them, and then lets the layer learn its own preferred scale ($\gamma$) and shift ($\beta$)—like adjusting brightness and contrast after leveling the exposure.
- **During Training (Mini-Batch $B$ of size $m$):** Compute batch mean $\mu_B$ and batch variance $\sigma_B^2$, normalize, and apply learnable $\gamma$ (scale) and $\beta$ (shift):
  $$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma \hat{x}_i + \beta$$
- **Running Averages for Inference:** While training, keep a running moving average of population mean ($\mu_{\text{pop}}$) and variance ($\sigma_{\text{pop}}^2$) so evaluation/inference uses steady stored stats instead of a tiny or single-item batch.
- **Why People Like It:** Adds a mild stabilizing/regularizing effect, reduces sensitivity to initial weights, and often lets you train comfortably with larger learning rates.
- **Watch Out For:** A mini-batch of size `1` (or very small batches) makes batch variance noisy or zero, so $\epsilon$ and running statistics matter.

---

## 3. Other Normalization Styles (LayerNorm, GroupNorm, InstanceNorm)

- **Everyday Analogy:** Instead of averaging across a group of students in a batch, you can normalize across all subjects for *one student at a time* (**LayerNorm**), split subjects into study groups for *one student* (**GroupNorm**), or normalize *one channel of one image* (**InstanceNorm**).
- **Layer Normalization (LayerNorm):** Normalizes across features *within each single sample*, independent of batch size—very common in Transformers and sequence models.
- **Group Normalization (GroupNorm):** Splits channels into groups and normalizes within each group per sample, helpful in vision tasks when batch sizes are small.
- **Instance Normalization (InstanceNorm):** Normalizes per channel for each individual sample, often seen in style transfer and image generation.
- **Watch Out For:** BatchNorm depends on multiple samples in a batch, whereas LayerNorm and GroupNorm still work cleanly even with `batch_size = 1`.

---

## 4. Quick Lab Steps (Normalization in Action)

1. **Code the Normalizers:** Build **Batch Normalization** (mini-batch mean/variance, running mean/variance updates, $\gamma$ and $\beta$, plus inference mode using running stats) alongside **Input Standardization** and **Layer Normalization**.
2. **Compare Models:** Compare training stability, speed, and validation/test loss across unnormalized, input-standardized, BatchNorm, and LayerNorm runs.
3. **Inspect Activations & Batch Sizes:** Check activation means and variances before vs. after normalization, and compare small vs. full batch sizes.
4. **Watch Out For:** Forgetting `training=False` at evaluation time makes the model use mini-batch stats instead of running population stats, leading to inconsistent test/validation results.