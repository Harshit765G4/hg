# Session 11 — Multiple Choice Questions (MCQs)

**Track:** Next-Gen AI: Deep Neural Networks | **Topics:** Mini-Batch Gradient Descent, Momentum, Adam Optimizer & Lab Practices

---

## Questions

### Q1. Mini-Batch GD vs. Batch GD & SGD
How does **mini-batch gradient descent** with batch size $B$ compare to full-batch gradient descent and single-sample SGD?

- **A)** It computes gradients over small shuffled subsets of size $B$, balancing hardware efficiency, memory usage, and gradient noise
- **B)** It computes gradients over the entire dataset on every step while updating only one weight per epoch
- **C)** It avoids shuffling data and only updates biases, keeping weight matrices fixed
- **D)** It requires batch size $B$ to equal the total number of training samples

### Q2. Shuffling & Uneven Final Mini-Batch
When a dataset size is not evenly divisible by mini-batch size $B$ (for example, $100$ rows with batch size $32$), what is the cleanest practice in a mini-batch training loop?

- **A)** Shuffle indices every epoch and process the smaller remainder batch cleanly so all training examples are used without dropping or duplicating rows
- **B)** Stop training before the last batch whenever `len(batch) < B`
- **C)** Never shuffle the training set so batches stay identical across epochs
- **D)** Duplicate the first batch repeatedly until every batch has exact size $B$

### Q3. Role of Momentum
What problem does **momentum** primarily help address during gradient-based optimization?

- **A)** It damps oscillations along steep/noisy directions and speeds up progress along consistent directions by accumulating a moving average of gradients
- **B)** It replaces backpropagation with finite-difference numerical gradients
- **C)** It forces validation loss to equal zero after a single epoch
- **D)** It eliminates the need to choose a learning rate or regularization

### Q4. Adam First and Second Moments
In the **Adam** optimizer, what do $m_t$ and $v_t$ represent at timestep $t$?

- **A)** $m_t$ is an exponentially weighted moving average of gradients (first moment) and $v_t$ is an exponentially weighted moving average of squared gradients (second moment)
- **B)** $m_t$ is the validation accuracy and $v_t$ is the test loss
- **C)** $m_t$ is the batch size and $v_t$ is the number of layers $L$
- **D)** $m_t$ is the learning rate decay and $v_t$ is the dropout probability $p$

### Q5. Bias Correction & Step Counter $t$
In Adam's bias-corrected estimates $\hat{m}_t = \frac{m_t}{1 - \beta_1^t}$ and $\hat{v}_t = \frac{v_t}{1 - \beta_2^t}$, why must the step counter $t$ start at $1$ rather than $0$?

- **A)** Because at $t = 0$, $\beta_1^0 = 1$ and $\beta_2^0 = 1$, causing division by zero in $1 - \beta^t$
- **B)** Because starting at $t = 1$ sets $\beta_1 = 0$ automatically
- **C)** Because $t = 0$ disables parameter updates for the entire run
- **D)** Because bias correction only applies when $t$ is an even number

### Q6. Per-Parameter Adaptive Scaling in Adam
How does Adam adjust effective update magnitudes across parameters with different gradient histories?

- **A)** Parameters with consistently larger squared gradients receive smaller relative step sizes, while parameters with smaller squared gradients receive larger relative step sizes
- **B)** Every parameter receives a step size strictly proportional to its layer index $l$
- **C)** Adam sets $\alpha = 0$ for all hidden layers after the first epoch
- **D)** Adam multiplies every gradient by $10^6$ regardless of magnitude

### Q7. Small $\epsilon$ Edge Case
Why is setting $\epsilon$ too small in Adam's update $\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$ potentially risky when $\hat{v}_t$ is near zero?

- **A)** A tiny $\epsilon$ when $\hat{v}_t \approx 0$ can amplify numerical noise on flat or near-zero gradients
- **B)** A tiny $\epsilon$ causes `np.tanh` to return integers
- **C)** A tiny $\epsilon$ forces `tf.keras.optimizers.Adam` to freeze biases
- **D)** $\epsilon$ only affects validation loss and never enters the denominator

### Q8. Optimizer State Across Experiments
During a lab comparing different learning rates or datasets, what mistake can happen if you reuse the **same** optimizer object across separate runs without resetting or recreating it?

- **A)** Prior moment estimates ($m_t$, $v_t$) and step counts can leak from one run into the next, confounding comparisons
- **B)** The optimizer automatically switches from mini-batch GD to batch GD
- **C)** All weights are automatically initialized to `NaN`
- **D)** Validation data is merged into the training set

---

