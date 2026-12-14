# Session 10 — Multiple Choice Questions (MCQs)

**Track:** Next-Gen AI: Deep Neural Networks | **Topics:** Input/Feature Normalization, Batch Normalization, LayerNorm/GroupNorm/InstanceNorm & Lab Practices

---

## Questions

### Q1. Input Normalization vs. Activation Normalization
Why does normalizing raw input features before training alone not completely prevent shifting distributions inside a deep neural network?

- **A)** Because as earlier layer weights update during training, intermediate pre-activations and activations inside deeper layers can still shift in scale and distribution
- **B)** Because input standardization sets all hidden layer biases to zero permanently
- **C)** Because activation normalization disables backpropagation across hidden layers
- **D)** Because raw inputs cannot be standardized when using gradient descent

### Q2. Fitting Input Scalers Safely
When preparing train, validation, and test splits with a feature scaler (such as standardization to zero mean and unit variance), which practice prevents data leakage?

- **A)** Fit the scaler strictly on the training set and apply the learned scaling parameters to the validation and test sets
- **B)** Fit the scaler on the combined train, validation, and test data together before splitting
- **C)** Fit a separate scaler on the test set during final evaluation
- **D)** Skip scaling the training set and scale only the validation set

### Q3. Batch Normalization Affine Transform
In Batch Normalization over a mini-batch $B = \{x_1, \dots, x_m\}$, after normalizing $\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$, what do the learnable parameters $\gamma$ and $\beta$ do in $y_i = \gamma \hat{x}_i + \beta$?

- **A)** They allow the network to learn an appropriate scale and shift so normalized activations are not forced into a rigid unit-variance, zero-mean representation if another scale is helpful
- **B)** They replace the loss function with L1 regularization
- **C)** They convert mini-batch gradients into exact second-order Hessians
- **D)** They drop random neurons with probability $p$ during inference

### Q4. Running Population Statistics at Inference Time
Why does Batch Normalization track running population estimates $\mu_{\text{pop}}$ and $\sigma_{\text{pop}}^2$ (via momentum/moving averages) during training?

- **A)** So evaluation and inference can use fixed population statistics deterministically when mini-batches are absent or small
- **B)** So training loss is computed exclusively on the test split
- **C)** So $\epsilon$ can be removed from the variance denominator during training
- **D)** So learning rate is automatically set to zero after epoch 1

### Q5. Small Mini-Batch Size Edge Case in BatchNorm
What issue can arise when applying Batch Normalization with a mini-batch size of $1$ or very small batches?

- **A)** Batch variance $\sigma_B^2$ can become noisy or zero-variance, making careful $\epsilon$ handling and running statistics important
- **B)** The network automatically switches to Layer Normalization without warning
- **C)** Learnable parameters $\gamma$ and $\beta$ are deleted from the layer
- **D)** Forward propagation skips matrix multiplication completely

### Q6. LayerNorm vs. BatchNorm
How does **Layer Normalization (LayerNorm)** differ from **Batch Normalization**?

- **A)** LayerNorm normalizes across features within each individual sample independently of batch size, whereas BatchNorm computes statistics across samples in a mini-batch
- **B)** LayerNorm requires `batch_size = 128` or larger to work
- **C)** BatchNorm normalizes within a single feature across time only, ignoring sample batches
- **D)** LayerNorm is only used when input features have negative values

### Q7. GroupNorm and InstanceNorm Use Cases
Which pairing accurately describes **Group Normalization (GroupNorm)** and **Instance Normalization (InstanceNorm)**?

- **A)** GroupNorm divides channels into groups and normalizes within each group per sample, while InstanceNorm normalizes per channel per single sample (common in style transfer and image generation)
- **B)** GroupNorm normalizes across the entire training set at once, while InstanceNorm normalizes across all layers simultaneously
- **C)** GroupNorm is only for text embeddings, while InstanceNorm is only for decision trees
- **D)** Neither GroupNorm nor InstanceNorm works per sample

### Q8. Evaluation Mode Mistake in Normalization Labs
During a normalization lab, you evaluate a BatchNorm model on validation/test data while leaving training/mini-batch statistics active instead of using inference mode (`training=False` / running population stats). What is the likely consequence?

- **A)** Predictions can become inconsistent or dependent on the evaluation batch rather than using steady learned population statistics
- **B)** The test set labels are automatically updated to match predictions
- **C)** `gamma` and `beta` are reset to `1.0` and `0.0`
- **D)** Gradient descent runs an extra epoch on the test set

---

## Answer Key & Explanations

1. **Answer: A**
   - **Explanation:** Scaling inputs at the entry layer helps raw features, but as weights in earlier layers update during training, the distributions of hidden pre-activations and activations can still shift—motivating activation normalization inside the network.

2. **Answer: A**
   - **Explanation:** Fitting scalers strictly on the training split and applying those parameters to validation and test splits prevents information from validation/test sets from leaking into preprocessing.

3. **Answer: A**
   - **Explanation:** Normalizing centers and scales values per batch, while learnable $\gamma$ (scale) and $\beta$ (shift) give the layer flexibility to restore or adapt scale and offset as needed for the task.

4. **Answer: A**
   - **Explanation:** Running population mean and variance estimates accumulate statistics across training so inference/evaluation remains stable and deterministic even when evaluating single examples or small batches.

5. **Answer: A**
   - **Explanation:** With a batch size of $1$ or tiny batches, sample variance estimates are noisy or zero, which is why $\epsilon$ and population/running statistics (or batch-independent norms like LayerNorm/GroupNorm) matter.

6. **Answer: A**
   - **Explanation:** BatchNorm relies on statistics across samples in a mini-batch, whereas LayerNorm normalizes across features within each sample independently of batch size—making LayerNorm popular in Transformers and sequence models.

7. **Answer: A**
   - **Explanation:** GroupNorm groups channels and normalizes per group within each sample (helpful for vision with small batch sizes), while InstanceNorm normalizes per channel within each sample (commonly used in style transfer and generative image models).

8. **Answer: A**
   - **Explanation:** Running evaluation with `training=False` ensures BatchNorm uses stored running population mean and variance rather than per-batch statistics, keeping evaluation consistent and free of batch-dependent noise.