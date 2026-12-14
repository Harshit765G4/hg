# Session 7 — Multiple-Choice Questions (Parameters vs. Hyperparameters & Regularization)

## 1. Parameters vs. Hyperparameters & Data Split Hygiene

**Q1.** Which items are classified as **parameters** rather than **hyperparameters** in a neural network?

A) Learning rate ($\alpha$), number of epochs, and regularization strength ($\lambda$)

B) Weights ($W^{[l]}$) and biases ($b^{[l]}$) learned from training data via forward and backward propagation

C) Hidden layer width ($n^{[l]}$), layer count ($L$), and optimizer choice

D) Batch size and activation function selection

**Q2.** Which dataset split is used to compare hyperparameter configurations ($\alpha$, $\lambda$, network depth/width) and guide early stopping before final evaluation?

A) Training set only

B) Validation (dev) set

C) Test set

D) Unscaled raw input array

**Q3.** What is a key risk of repeatedly tuning hyperparameters directly on the **test set**?

A) It prevents gradient descent from updating biases

B) It leaks test signal into model selection and produces overly optimistic generalization estimates

C) It forces all weights to become exact zeros

D) It eliminates the need for a cost function

**Q4.** How should standardization statistics (training feature means $\mu$ and standard deviations $\sigma$) be handled across splits?

A) Recomputed separately on validation and test sets before prediction

B) Fitted strictly on the training split and reused unchanged on validation and test sets

C) Treated as hyperparameters tuned via grid search on test data

D) Set to zero before every forward pass

---

## 2. Generalization, Overfitting & Underfitting

**Q5.** What typically characterizes a high-capacity neural network that is **overfitting** (high variance)?

A) High training loss and high validation loss

B) Very low training loss paired with noticeably higher validation/test error

C) Zero parameters in all hidden layers

D) Identical predictions across every input sample

**Q6.** What happens if regularization strength $\lambda$ is set **too high**?

A) Weights are shrunk excessively, flattening capacity and risking **underfitting** (high bias) on both train and validation data

B) Training loss automatically drops to zero in one epoch

C) Validation data becomes part of the gradient update step

D) Backpropagation skips the chain rule

**Q7.** Why are bias terms ($b^{[l]}$) typically left **unregularized** in neural networks?

A) Biases cannot be differentiated with respect to cost

B) Biases act as baseline shifts/offsets rather than feature slopes, so penalizing them rarely reduces variance and can cause unnecessary underfitting

C) Biases are always larger than weights in every layer

D) Regularizing biases makes the Frobenius norm undefined

---

## 3. L1, L2 Regularization, Elastic Net & Frobenius Norm

**Q8.** For a layer weight matrix $W^{[l]}$, what is the **L2 regularization** gradient term added to $dW_{\text{data}}^{[l]}$ in the regularized cost $J_{\text{L2}} = J_{\text{data}} + \frac{\lambda}{2m}\sum_{l=1}^{L}\Vert{}W^{[l]}\Vert{}_F^2$?

A) $\frac{\lambda}{m} \operatorname{sign}(W^{[l]})$

B) $\frac{\lambda}{m} W^{[l]}$

C) $\frac{\lambda}{2m} \Vert{}W^{[l]}\Vert{}_1$

D) $\alpha \cdot dW_{\text{data}}^{[l]}$

**Q9.** How does **L1 regularization** differ in its effect on weights compared to **L2 regularization**?

A) L1 smoothly shrinks all weights proportionally without exact zeros, whereas L1 pushes weak weights toward **exact zero** (sparsity)

B) L1 pushes weak or redundant weights toward **exact zero** (inducing sparsity), whereas L2 shrinks weights smoothly proportionally without forcing exact zeros

C) L1 increases weight magnitudes exponentially

D) L2 is only defined for non-differentiable step functions

**Q10.** What does **Elastic Net** combine?

A) Batch normalization and dropout

B) Both L1 ($\lambda_1 \Vert{}W\Vert{}_1$) and L2 ($\frac{\lambda_2}{2}\Vert{}W\Vert{}_F^2$) penalties

C) Momentum and early stopping without a loss function

D) Forward pass only and zero backward passes

**Q11.** For a matrix $W \in \mathbb{R}^{a \times b}$, which expression equals the **squared Frobenius norm** $\Vert{}W\Vert{}_F^2$?

A) $\sqrt{\sum_{i=1}^{a}\sum_{j=1}^{b} W_{ij}^2}$

B) $\sum_{i=1}^{a}\sum_{j=1}^{b} W_{ij}^2 = \operatorname{tr}(W^\top W)$

C) $\sum_{i=1}^{a}\sum_{j=1}^{b} \vert{}W_{ij}\vert{}$

D) $\max_{i,j} \vert{}W_{ij}\vert{}$

**Q12.** Why is the squared Frobenius norm $\Vert{}W^{[l]}\Vert{}_F^2$ (often with $\frac{1}{2m}$) convenient in L2 regularization?

A) Squaring removes the square root so the penalty is smooth and differentiable, and $\frac{1}{2}$ cancels the exponent $2$ on differentiation to yield $\frac{\lambda}{m}W^{[l]}$

B) It makes weight matrices non-square automatically

C) It replaces the need for a learning rate $\alpha$

D) It prevents any weight updates during training

---

## 4. Training Dynamics, Edge Cases & Lab Workflow

**Q13.** In the L2 weight update $W^{[l]} \leftarrow \left(1 - \frac{\alpha \lambda}{m}\right)W^{[l]} - \alpha\, dW_{\text{data}}^{[l]}$, what edge case occurs if $\frac{\alpha \lambda}{m} > 1$?

A) The weight-decay multiplier becomes negative, causing oscillation or divergence

B) Validation accuracy is guaranteed to equal $100\%$

C) Batch size $m$ automatically doubles

D) Gradients become identical across all epochs

**Q14.** Why should you log **both** unregularized data loss ($J_{\text{data}}$) and total regularized cost ($J_{\text{total}}$) during experiments across different $\lambda$ values?

A) Because $J_{\text{total}}$ includes the penalty term and increases with $\lambda$, making raw $J_{\text{total}}$ misleading when comparing classification/data fit across different $\lambda$ settings

B) Because $J_{\text{data}}$ is only computed on the test set

C) Because L1 penalty is always negative

D) Because gradient checking cannot run when $\lambda = 0$

**Q15.** What happens if input features have widely different numeric scales (e.g., one feature in thousands and another near $0$–$1$) when applying weight regularization?

A) Regularization applies equally to all weight entries regardless of feature scale, penalizing weights on smaller-scale features disproportionately unless features are scaled first

B) Unscaled features make backpropagation unnecessary

C) L2 regularization automatically rescales input columns to unit variance

D) Gradient descent stops after one epoch

---

## Answer Key

1. **B** — Parameters ($W^{[l]}, b^{[l]}$) are learned from training data via gradient descent, whereas $\alpha$, $\lambda$, layer/unit counts, epochs, batch size, and optimizers are hyperparameters.
2. **B** — The validation (dev) set is used to compare hyperparameter settings and guide early stopping while keeping the test set untouched for final evaluation.
3. **B** — Repeated hyperparameter tuning on the test set leaks test information into model selection and inflates expected generalization performance.
4. **B** — Normalization statistics ($\mu, \sigma$) must be computed on the training split and applied unchanged to validation and test data to avoid data leakage.
5. **B** — Overfitting (high variance) appears when a model fits training examples/noise closely (low train loss) but generalizes poorly to unseen validation/test data.
6. **A** — Excessively large $\lambda$ shrinks weights strongly, restricting model flexibility and causing underfitting (high bias).
7. **B** — Biases shift decision thresholds/intercepts rather than scaling feature interactions, so penalizing biases is generally unnecessary and can harm fit.
8. **B** — Differentiating $\frac{\lambda}{2m}\Vert{}W^{[l]}\Vert{}_F^2$ with respect to $W^{[l]}$ gives $\frac{\lambda}{m}W^{[l]}$.
9. **B** — L1 adds a constant-magnitude subgradient step $\frac{\lambda}{m}\operatorname{sign}(W^{[l]})$ that drives weak/redundant weights to exact zero (sparsity), while L2 shrinks weights smoothly proportionally to $W^{[l]}$.
10. **B** — Elastic Net combines L1 ($\lambda_1 \Vert{}W\Vert{}_1$) and L2 ($\frac{\lambda_2}{2}\Vert{}W\Vert{}_F^2$) regularization terms.
11. **B** — $\Vert{}W\Vert{}_F^2 = \sum_{i,j} W_{ij}^2 = \operatorname{tr}(W^\top W)$ (whereas $\Vert{}W\Vert{}_F$ has the square root).
12. **A** — Squaring removes the square root for smooth differentiation, and the $\frac{1}{2}$ factor cancels the power of $2$ to give a clean linear derivative $\frac{\lambda}{m}W^{[l]}$.
13. **A** — When $\frac{\alpha \lambda}{m} > 1$, the decay factor $\left(1 - \frac{\alpha \lambda}{m}\right)$ becomes negative, leading to unstable oscillations or divergence.
14. **A** — Larger $\lambda$ increases the regularization penalty inside $J_{\text{total}}$, so tracking $J_{\text{data}}$ alongside $J_{\text{total}}$ is essential for fair comparisons across $\lambda$ values.
15. **A** — Because weight penalties act on weight magnitudes rather than input feature units, unscaled features can cause uneven impact across features unless inputs are standardized first.