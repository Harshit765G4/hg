# Session 8 — Multiple Choice Questions (MCQs)

**Track:** Next-Gen AI: Deep Neural Networks | **Topics:** Inverted Dropout, Early Stopping, Data Augmentation & Ablation Workflows

---

## Questions

### Q1. Purpose of Inverted Dropout Scaling
In inverted dropout with drop probability $p$ (keep probability $1 - p$), why are surviving hidden activations divided by $(1 - p)$ during training?

- **A)** To force gradients to decay exponentially across deep layers
- **B)** To keep expected activation magnitudes consistent between training and deterministic test-time inference without rescaling weights at test time
- **C)** To prevent validation loss from fluctuating across mini-batches
- **D)** To convert binary masks into continuous L2 weight penalties

### Q2. Backward Pass Mask Alignment
During backpropagation through a hidden layer using inverted dropout with cached mask $D^{[l]}$ and drop rate $p$, which expression correctly propagates the upstream gradient $dA^{[l]}$?

- **A)** $d\tilde{A}^{[l]} = dA^{[l]} \odot (1 - D^{[l]})$
- **B)** $d\tilde{A}^{[l]} = \frac{dA^{[l]} \odot D^{[l]}}{1 - p}$
- **C)** $d\tilde{A}^{[l]} = dA^{[l]} \cdot (1 - p)$ using a freshly sampled random mask
- **D)** $d\tilde{A}^{[l]} = dA^{[l]} \odot D^{[l]}$ without dividing by $(1 - p)$

### Q3. Evaluation Mode & Determinism
A colleague evaluates a neural network on the validation set while dropout is still active ($p = 0.3$). What is the primary issue with this evaluation?

- **A)** Validation predictions become stochastic and non-deterministic across repeated passes over the same data
- **B)** Training weights are automatically overwritten with validation gradients
- **C)** The forward pass skips activation functions completely
- **D)** The loss function switches from cross-entropy to mean squared error

### Q4. Early Stopping & Checkpoint Restoration
Why is it standard practice in early stopping to save a snapshot of the model parameters whenever validation loss improves and restore that best snapshot after stopping?

- **A)** Because the final epoch after `patience` non-improving checks typically has higher validation loss than the earlier best epoch
- **B)** Because training loss is guaranteed to reach zero at the exact stopping epoch
- **C)** Because saving checkpoints eliminates the need for a separate validation set
- **D)** Because restoring weights automatically removes dead ReLU units

### Q5. Early Stopping & Data Leakage
Which early-stopping setup introduces data leakage into model selection?

- **A)** Monitoring validation loss with `patience = 10` and restoring the lowest-validation-loss weights
- **B)** Using a small `min_delta` to ignore tiny validation noise
- **C)** Monitoring test loss to choose the stopping epoch and best checkpoint
- **D)** Logging both training loss and validation loss per epoch while selecting checkpoints strictly by validation loss

### Q6. Strict Split Isolation for Data Augmentation
When applying Gaussian jitter or geometric transformations as data augmentation, which workflow is valid?

- **A)** Augment the entire dataset first, then split into train, validation, and test sets
- **B)** Apply label-preserving augmentation strictly to the training split after splitting, keeping validation and test sets unmodified
- **C)** Apply augmentation to training and validation sets, and evaluate only on augmented test samples
- **D)** Add high-variance random noise to ground-truth labels `y_train` alongside `X_train`

### Q7. Label-Preserving vs. Label-Destroying Augmentation
Which of the following is an example of a **label-destroying** augmentation?

- **A)** Adding mild Gaussian noise to standardized continuous sensor readings when class labels are unaffected
- **B)** Applying small random crops to natural scene images while preserving the main subject
- **C)** Horizontally flipping or vertically inverting handwritten digits where orientation distinguishes classes (such as `6` vs. `9`)
- **D)** Using slight brightness shifts on outdoor daytime vehicle photos

### Q8. Over-Regularization in Controlled Ablations
During an ablation study on a small dataset with a compact network, you combine high dropout ($p = 0.6$), heavy feature jitter, and a very short early-stopping `patience = 2`, and observe poor performance on **both** training and validation sets. What is the most likely diagnosis?

- **A)** Severe underfitting caused by overly aggressive regularization restricting effective capacity and training progress
- **B)** Data leakage from the test set into the training loop
- **C)** Incorrect use of `@` instead of element-wise multiplication
- **D)** Exploding gradients caused by setting `keep_prob = 1.0`

---

## Answer Key & Explanations

1. **Answer: B**
   - **Explanation:** Dividing surviving activations (`mask == 1`) by $(1 - p)$ ensures $\mathbb{E}[\tilde{A}^{[l]}] = A^{[l]}$ during training. Because expected magnitudes already match inference time, dropout can simply be turned off during evaluation without modifying learned weights.

2. **Answer: B**
   - **Explanation:** Backpropagation must use the **same** binary mask $D^{[l]}$ and scaling factor $\frac{1}{1 - p}$ from the forward pass so gradients flow only through active units and preserve consistent gradient scaling. Using a new mask or omitting $\frac{1}{1 - p}$ breaks gradient consistency.

3. **Answer: A**
   - **Explanation:** Leaving dropout active during validation or testing randomly zeroes activations on every pass, making predictions and metrics noisy and non-deterministic instead of measuring the trained model cleanly.

4. **Answer: A**
   - **Explanation:** Early stopping typically waits for `patience` epochs without validation improvement before halting, meaning the network often continues past its best generalization point. Restoring the saved best checkpoint recovers the parameters that achieved the lowest validation loss.

5. **Answer: C**
   - **Explanation:** Using test loss to decide when to stop or which checkpoint to keep leaks information from the held-out test set into model selection, invalidating test metrics as an unbiased estimate of generalization. Model selection and early stopping must rely on validation metrics.

6. **Answer: B**
   - **Explanation:** Splitting first and augmenting **only** the training split prevents near-duplicate samples from leaking across train and validation/test splits and ensures validation and test sets evaluate clean, real-world inputs.

7. **Answer: C**
   - **Explanation:** Flipping or rotating orientation-sensitive symbols like `6` and `9` can change the true class label. Data augmentation must always preserve semantic labels.

8. **Answer: A**
   - **Explanation:** High dropout, heavy noise, and tight early stopping can collectively suppress capacity and halt optimization too early, leading to high training error as well as high validation error (underfitting).