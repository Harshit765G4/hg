# Session 9 — Vanishing/Exploding Gradients & Gradient Checking (Novice)

- Why deep networks sometimes struggle to learn, and how to check that your math is right before blaming the model.

## 1. Vanishing Gradients (Whispering Down a Long Line)

- **Everyday Analogy:** Imagine a 10-person whisper game where each person repeats the message at **0.2×** volume. By the first person, the whisper is practically gone.
- **What Happens in a Deep Network:** During backpropagation, error signals get multiplied layer by layer. If weights are small or activations like `sigmoid` / `tanh` saturate (flatten out), their derivatives are tiny ($< 1$), so early layers get almost zero update signal.
- **Simple Example:** Suppose a signal starts at `1.0` and gets multiplied by `0.2` across `6` layers: $0.2^6 = 0.000064$. Early layers barely move while later layers learn faster.
- **Watch Out For:** Very large inputs pushing `sigmoid` or `tanh` into flat ends where the slope is near `0`.

---

## 2. Exploding Gradients (A Snowball Rolling Downhill)
- **Everyday Analogy:** Imagine a snowball multiplying in size by **3×** every second—within moments it becomes too huge to control.
- **What Happens in a Deep Network:** If weights or gradients are multiplied by values greater than `1` across many layers, gradient numbers shoot up rapidly.
- **Simple Example:** Starting with `1.0` and multiplying by `3` across `10` layers gives $3^{10} = 59,049$—causing wild jumps, zig-zagging loss, or `NaN` ("Not a Number").
- **Watch Out For:** A single `NaN` appearing in one step can silently spread into all weights if not caught early.

---
## 3. Numerical Gradient Checking (Double-Checking Your Homework)
- **Everyday Analogy:** Suppose you solve `f(x) = x^2` at `x = 3` and get derivative `6`. To double-check, you nudge `x` slightly left (`2.999`) and right (`3.001`), measure the slope between them, and confirm it's right around `6`.
- **What Happens in Code:** Analytical backprop gives your formula's gradient, while **numerical gradient checking** nudges a parameter slightly by $+\varepsilon$ and $-\varepsilon$ and checks the slope:
  $$\frac{J(\theta_i + \varepsilon) - J(\theta_i - \varepsilon)}{2\varepsilon}$$
- **Relative Error Check:** Compare analytical vs. numerical values using relative error—aiming for roughly `1e-7` or smaller when $\varepsilon$ is around `1e-6` to `1e-7`.
- **Watch Out For:** Making $\varepsilon$ way too tiny loses precision in floating-point math; making it too big makes the estimate rough.

---

## 4. Quick Lab Steps

1. **Test Small vs. Large Weights:** Train a multi-layer network with small vs. large initial weights and print gradient sizes (`||dW||`) across layers.
2. **Spot the Pattern:** Look for tiny early-layer gradients (**vanishing**) or huge/ `NaN` gradients (**exploding**).
3. **Run a Tiny Gradient Check:** Test finite differences on a small slice of parameters first so it runs fast and clearly.
4. **Watch Out For:** Running gradient checks on huge batches or massive networks slows things down unnecessarily.

---
### Session 9 — Vanishing/Exploding Gradients & Gradient Checking (Expert)


Understanding deep gradient flow instabilities and verifying backpropagation numerically across multi-layer neural networks.

---

## 1. Vanishing Gradients in Deep Networks

- **Chain-Rule Accumulation Across Depth:** During backpropagation across $L$ layers, gradients multiply chain-rule factors involving weight matrices $W^{[l]}$ and activation derivatives $g'^{[l]}(z^{[l]})$.
- **Exponential Decay:** When singular values / weight scales are small or saturated activations have $g'(z) \ll 1$ (such as `sigmoid` with a maximum derivative of $0.25$, or saturated `tanh`), early-layer gradients decay exponentially with depth.
- **Training Impact:** Early layers update very slowly or stall while deeper layers adapt faster, hindering effective representation learning in deep stacks.
- **Edge Cases:**
  - **Deep sigmoid/tanh saturation:** Large pre-activations push `sigmoid` or `tanh` into flat saturation tails where derivatives approach zero.

---

## 2. Exploding Gradients in Deep Networks

- **Exponential Growth:** When weight scales or Jacobian products across layers exceed $1$ repeatedly, backpropagated gradients grow exponentially with depth.
- **Optimization Instability:** Causes unstable parameter steps, oscillating loss, or `NaN` / `inf` values in weights and activations.
- **Common Triggers:** Often appears in deep networks with large initial weights, high learning rates, or unclipped gradients.
- **Edge Cases:**
  - **Silent `NaN` propagation:** A single `NaN` in `dW` or `db` can poison parameters across all subsequent iterations if not caught early.

---

## 3. Numerical Gradient Checking

- **Central Finite Differences:** Compares analytical backpropagation gradients $\frac{\partial J}{\partial \theta_i}$ against central finite differences:
  $$\frac{\partial J}{\partial \theta_i} \approx \frac{J(\theta_i + \varepsilon) - J(\theta_i - \varepsilon)}{2\varepsilon}$$
- **Relative Error Metric:**
  $$\text{rel\_err} = \frac{\|\theta_{\text{grad}} - \theta_{\text{approx}}\|_2}{\max\!\left(10^{-12},\; \|\theta_{\text{grad}}\|_2 + \|\theta_{\text{approx}}\|_2\right)}$$
- **Target Tolerance & Step Size:** Typical target is $\text{rel\_err} \approx 10^{-7}$ or smaller for smooth objectives with $\varepsilon \approx 10^{-6}$ to $10^{-7}$.
- **Edge Cases:**
  - **Choosing $\varepsilon$ too small or too large:** Too-small $\varepsilon$ suffers floating-point cancellation; too-large $\varepsilon$ increases truncation error.

---

## 4. Lab Workflow — Implementing & Diagnosing Gradient Problems

1. **Inspect Gradient Norms Across Depth:** Build a multi-layer network (`L` layers) and inspect gradient norms across layers (`\|dW^{[l]}\|_F`) under small vs. large weight initialization scales.
2. **Observe Vanishing vs. Exploding Behavior:** Observe vanishing gradient norms in early layers when weights or activations shrink, and exploding gradient norms or `NaN`s when weights grow large.
3. **Validate Backpropagation Numerically:** Run a finite-difference gradient check on a small parameter vector or layer slice to verify analytical gradients before diagnosing deeper runs.
4. **Edge Cases:**
   - **Running gradient check on huge batches or full deep networks:** Keep gradient-checking dimensions small so finite differences remain fast and clear.