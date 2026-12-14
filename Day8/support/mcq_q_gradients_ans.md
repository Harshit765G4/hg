# Session 9 — Multiple Choice Questions (MCQs)

**Track:** Next-Gen AI: Deep Neural Networks | **Topics:** Vanishing & Exploding Gradients, Numerical Gradient Checking & Lab Diagnosis

---

## Questions

### Q1. Vanishing Gradients & Chain-Rule Decay
In a multi-layer network, why do gradients often shrink exponentially as they backpropagate toward earlier layers when using small weight scales or saturated `sigmoid` / `tanh` activations?

- **A)** Because each layer multiplies gradient terms by factors consistently smaller than $1$
- **B)** Because the loss function automatically divides early-layer gradients by the batch size twice
- **C)** Because `sigmoid` has a derivative greater than $1$ across all inputs
- **D)** Because earlier layers only update once every $L$ epochs

### Q2. Effect of Vanishing Gradients on Learning
When vanishing gradients occur in a deep network, what typically happens during training?

- **A)** Early layers update very slowly or stall while deeper layers adapt more readily
- **B)** All weights immediately become `NaN` on epoch 1
- **C)** Training loss drops to zero on the first forward pass
- **D)** The network stops using activation functions in hidden layers

### Q3. Exploding Gradients & Instabilities
Which symptom is most characteristic of **exploding gradients** in a deep network?

- **A)** Early-layer gradients shrink to near zero while later layers overfit
- **B)** Gradient norms grow exponentially with depth, causing wild parameter updates, oscillating loss, or `NaN` / `inf` values
- **C)** Validation loss becomes strictly deterministic across random seeds
- **D)** Every activation output is clamped to exact integers

### Q4. Silent `NaN` Propagation
Why is a single `NaN` appearing in `dW` or `db` during training dangerous even if you do not crash immediately?

- **A)** It can silently poison parameter updates across subsequent iterations
- **B)** It forces the learning rate to increase tenfold automatically
- **C)** It converts matrix multiplications `@` into element-wise products `*`
- **D)** It deletes the validation dataset from memory

### Q5. Central Finite-Difference Formula
Which formula represents a **central finite-difference** approximation for parameter $\theta_i$ with step size $\varepsilon$?

- **A)** $\frac{J(\theta_i + \varepsilon) - J(\theta_i - \varepsilon)}{2\varepsilon}$
- **B)** $\frac{J(\theta_i + \varepsilon) + J(\theta_i - \varepsilon)}{\varepsilon^2}$
- **C)** $\frac{J(\theta_i) - J(0)}{\varepsilon}$
- **D)** $2\varepsilon \cdot \left(J(\theta_i + \varepsilon) - J(\theta_i - \varepsilon)\right)$

### Q6. Choosing Step Size $\varepsilon$ in Gradient Checking
When running numerical gradient checking, what happens if $\varepsilon$ is chosen **too small** vs. **too large**?

- **A)** Too-small $\varepsilon$ suffers floating-point cancellation error; too-large $\varepsilon$ increases truncation error
- **B)** Too-small $\varepsilon$ causes exploding weights; too-large $\varepsilon$ turns `tanh` into a step function
- **C)** Too-small $\varepsilon$ skips bias terms; too-large $\varepsilon$ disables backpropagation
- **D)** Step size $\varepsilon$ has no effect on numerical accuracy

### Q7. Relative Error Target
For a smooth objective and a well-chosen $\varepsilon$ (such as $10^{-6}$ to $10^{-7}$), roughly what relative error (`rel_err`) indicates a healthy match between analytical and numerical gradients?

- **A)** Around $10^{-7}$ or smaller
- **B)** Around $0.5$ to $1.0$
- **C)** Around $10$ to $100$
- **D)** Exactly equal to the number of layers $L$

### Q8. Practical Lab Workflow for Gradient Checking
During the Session 9 lab, why is it recommended to run gradient checking on a **small** parameter slice/network rather than a huge batch or massive deep model?

- **A)** Finite differences perturb parameters one by one, so keeping dimensions small keeps checks fast, clear, and easy to debug
- **B)** Gradient checking only works when batch size is equal to `1` and hidden size is `1`
- **C)** Large networks cannot compute `rel_err` in floating-point arithmetic
- **D)** Small networks automatically eliminate vanishing gradients without changing initialization

---


## Answer Key & Explanations

1. **Answer: A**
   - **Explanation:** Backpropagation multiplies chain-rule terms across layers. When those factors (from small weights or saturated activation derivatives like `sigmoid` with max derivative $0.25$) are less than $1$, multiplying many of them together shrinks the gradient exponentially toward zero.

2. **Answer: A**
   - **Explanation:** As the error signal decays while moving backward toward the input, early layers receive tiny updates and learn slowly or stall, whereas layers closer to the output still get stronger signals.

3. **Answer: B**
   - **Explanation:** When layer-to-layer gradient multipliers exceed $1$ repeatedly across depth, gradient magnitudes grow rapidly—leading to unstable jumps, oscillating loss, or `NaN` / `inf` overflow.

4. **Answer: A**
   - **Explanation:** Subtracting `lr * dW` when `dW` contains `NaN` produces `NaN` weights, which then infect forward activations, losses, and gradients on later steps if not caught early.

5. **Answer: A**
   - **Explanation:** Central finite differences evaluate the objective slightly above ($\theta_i + \varepsilon$) and slightly below ($\theta_i - \varepsilon$) $\theta_i$, dividing the difference by $2\varepsilon$ for higher accuracy than a one-sided difference.

6. **Answer: A**
   - **Explanation:** A tiny $\varepsilon$ loses precision when subtracting nearly equal floating-point numbers (cancellation/round-off error), while a large $\varepsilon$ averages over too wide an interval (truncation error).

7. **Answer: A**
   - **Explanation:** A relative error around $10^{-7}$ or smaller (in `float64`) confirms that analytical backpropagation matches the numerical derivative closely; larger discrepancies usually point to a bug in backprop or loss/gradient math.

8. **Answer: A**
   - **Explanation:** Numerical gradient checking perturbs entries individually, which adds overhead on large models or big batches. Verifying on a small slice or compact network makes it fast and practical before running larger experiments.