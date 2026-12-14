# Simple Examples — Normalization & Batch Dynamics

**Track:** Next-Gen AI: Deep Neural Networks | **Focus:** Beginner-Friendly Intuition & Quick Practice

---

## 1. Input Scaling vs. Activation Normalization (Cooking Recipe Analogy)

Suppose a recipe starts with two explicit quantities:
- **Flour:** `200` grams
- **Salt:** `2` grams

Scaling both ingredients to a balanced range (for example, `0` to `1` or centered around `0`) before starting is **Input Normalization**—putting raw inputs on a comparable scale right at the entry point.

However, halfway through cooking, adding extra water and heat as you go changes the mixture even if your starting ingredients were neat. In a deep neural network, **Activation Normalization** keeps intermediate layer values steady as earlier layer weights update during training.

---

## 2. BatchNorm Training vs. Inference (Cricket Over Analogy)

Consider three bowlers—**Bowler A**, **Bowler B**, and **Bowler C**—in a mini-batch with runs conceded in an over given as `[4, 10, 16]`:

- **During Training (BatchNorm):** Computes the mini-batch group average (`10`) and spread, normalizes the values, and applies learnable scale ($\gamma$) and shift ($\beta$) parameters so the layer is not forced into a fixed output range.
- **Running Scoreboard:** Tracks a running moving average of population statistics across training steps.
- **During Inference / Evaluation:** Uses the saved running population estimates rather than relying on a single example or tiny evaluation batch, keeping predictions steady.

---

## 3. Small Batch Size Edge Case (Tiny Group Analogy)

Suppose a mini-batch contains only **one** explicit value, such as `[50]`:

- The spread (variance) across a single value is zero before adding a small $\epsilon$ cushion.
- Dividing by a near-zero spread can amplify minor noise or quirks.
- Careful $\epsilon$ handling, running population statistics at evaluation time, or batch-independent normalizers like **LayerNorm** help avoid instability when batch sizes are small.

---

## Quick Practice Questions

### Q1. Recipe Scaling
Scaling `200` grams of flour and `2` grams of salt before mixing is most like:
- **A)** Input / feature normalization
- **B)** Pruning layers during inference
- **C)** Removing all biases from the network

### Q2. Running Averages at Inference
Why keep a running population average while training with mini-batches like `[4, 10, 16]`?
- **A)** So evaluation and inference can use steady learned statistics instead of noisy or missing mini-batch stats
- **B)** So training stops after the first mini-batch
- **C)** So test labels are used to update weights

### Q3. Single-Item Batch (`[50]`)
What happens when a batch has only one item like `[50]` and variance is tiny or zero?
- **A)** Variance is noisy or zero, making $\epsilon$ and running statistics (or batch-independent normalization) important
- **B)** The network automatically doubles the learning rate
- **C)** All weights become negative integers

---

## Answers & Explanations

1. **Answer: A** — Input normalization adjusts raw feature scales before the network processes them.
2. **Answer: A** — Running population statistics give inference consistent, deterministic reference values when batch sizes are small or absent.
3. **Answer: A** — A single-item batch has zero spread on its own, so $\epsilon$, running stats, or batch-independent normalization prevents unstable division.