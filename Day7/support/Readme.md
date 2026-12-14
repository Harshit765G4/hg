# Session 7 — Parameters vs. Hyperparameters & Regularization

---

## 1. Parameters vs. Hyperparameters

* **Parameters ($W^{[l]}, b^{[l]}$):** Internal model weights and biases learned automatically from training data via forward and backward propagation during gradient descent to minimize the objective function.

* **Hyperparameters ($\alpha$, $\lambda$, hidden units $n^{[l]}$, layer count $L$, activation functions, epochs, batch size, optimizer choice):** Configuration settings chosen before training begins that govern learning dynamics, optimization trajectory, and model capacity.

* **Data Split Hygiene (Train / Validation / Test):**
    * **Training set:** Used exclusively to compute gradients and update parameters ($W^{[l]}, b^{[l]}$).
    * **Validation (dev) set:** Used to compare hyperparameter configurations ($\alpha$, $\lambda$, architecture width/depth) and guide early stopping.
    * **Test set:** Held out until final model selection to obtain an unbiased estimate of real-world generalization.

* **Coffee** | hours  |  Status
- Batch 1 — Training Set (6 rows): Used to teach the model
    - [1 cup, 4 hrs] -> 0.0 (Tired)

    - [1 cup, 5 hrs] -> 0.0 (Tired)

    - [2 cups, 4 hrs] -> 0.0 (Tired)

    - [2 cups, 8 hrs] -> 1.0 (Alert)

    - [3 cups, 7 hrs] -> 1.0 (Alert)

    - [3 cups, 8 hrs] -> 1.0 (Alert)

- Batch 2 — Validation Set (3 rows): Used to check progress while tuning settings
    - [1 cup, 6 hrs] -> 0.0 (Tired)

    - [2 cups, 7 hrs] -> 1.0 (Alert)

    - [3 cups, 8 hrs] -> 1.0 (Alert)

- Batch 3 — Test Set (3 rows): Kept aside until the very end for a final check
    - [1 cup, 4 hrs] -> 0.0 (Tired)

    - [2 cups, 5 hrs] -> 0.0 (Tired)

    - [3 cups, 7 hrs] -> 1.0 (Alert)

    # Features: [coffee_cups, sleep_hours]
# Labels:   1.0 = Alert, 0.0 = Tired

- X_train = [[1, 4], [1, 5], [2, 4], [2, 8], [3, 7], [3, 8]]
- y_train = [[0], [0], [0], [1], [1], [1]]

- X_val = [[1, 6], [2, 7], [3, 8]]
- y_val = [[0], [1], [1]]

- X_test = [[1, 4], [2, 5], [3, 7]]
- y_test = [[0], [0], [1]]

#### Splitting Your Data Properly (Train / Validation / Test)
- **Training set**: The practice textbook. The model learns its weights and biases here.
- **Validation (dev) set**: The practice quizzes. You try different settings (like learning rate $\alpha$ or penalty $\lambda$) and see which setup scores best.
- **Test set**: The final exam. Keep it locked away until you pick your winning setup so you know how the model performs on brand-new data.

## 2. Why Regularization? (Overfitting & Generalization)
- A big neural network with lots of knobs (weights) can become like a student who memorizes the answer key instead of understanding the concept.

    - **The Generalization Problem:** High-capacity neural networks have enough degrees of freedom to memorize noise and outliers in finite training data, resulting in near-zero training loss but high validation/test error (**high variance / overfitting**).

    - **Overfitting (High Variance)**: The model memorizes random noise and quirks in the training examples. It gets near-zero error on training data but stumbles on new data.

    - **Underfitting (High Bias)**: The model is too simple or too restricted to catch the real pattern, so it performs poorly on both training and new data.

    - **How Regularization Helps:** Adding an explicit penalty on parameter magnitude discourages overly complex, jagged decision boundaries and encourages smoother functions that generalize across unseen inputs.

    - It adds a penalty for overly large weights. 
    - Smaller, tamer weights keep the model's decision boundary smooth instead of wiggly and erratic, helping it generalize better to unseen inputs. 
    - Regularization works best alongside clean train/validation/test splits, scaled inputs, sensible layer sizes, and **early stopping** (stopping training before the model starts memorizing noise).

- **Early Stopping**
    - **Early stopping** is a regularization technique that halts neural network training as soon as performance on a separate validation set stops improving (or begins to get worse), rather than running for a fixed number of epochs.

- **Complementary Controls:** Regularization works alongside clean train/val/test splitting, proper input feature scaling (`StandardScaler`), appropriate network width/depth, and early stopping.

## 3. L1 and L2 Regularization
* To stop weights from blowing up, we add a penalty term to the normal data loss $J_{\text{data}}(W, b)$ using a knob $\lambda \ge 0$ (where larger $\lambda$ means a stronger penalty):

    - L2 Regularization (Weight Decay):
        $$J_{\text{L2}} = J_{\text{data}}(W, b) + \frac{\lambda}{2m} \sum_{l=1}^{L} \Vert{}W^{[l]}\Vert{}_F^2$$
        - Gently shrinks all weights toward zero in proportion to their size, keeping weights smooth and balanced across correlated inputs. 
        - In each update step, the weight gets slightly shrunk by a factor of $\left(1 - \frac{\alpha \lambda}{m}\right)$ before taking the gradient step.

* **L2 Regularization (Ridge / Weight Decay):**
  * **Regularized Cost:**
    $$J_{\text{L2}} = J_{\text{data}}(W, b) + \frac{\lambda}{2m} \sum_{l=1}^{L} \|W^{[l]}\|_F^2$$
  * **Gradient & Weight Update:** Differentiating with respect to $W^{[l]}$ adds $\frac{\lambda}{m} W^{[l]}$ to $dW^{[l]}$, producing a multiplicative decay factor before the data gradient step:
    $$dW^{[l]} = dW_{\text{data}}^{[l]} + \frac{\lambda}{m} W^{[l]} \implies W^{[l]} \leftarrow \left(1 - \frac{\alpha \lambda}{m}\right) W^{[l]} - \alpha\, dW_{\text{data}}^{[l]}$$
  * **Effect:** Smoothly shrinks all weights proportionally toward zero without forcing exact zeros, distributing influence evenly across correlated features.

* **L1 Regularization (Lasso):**
  * **Regularized Cost:**
    $$J_{\text{L1}} = J_{\text{data}}(W, b) + \frac{\lambda}{m} \sum_{l=1}^{L} \|W^{[l]}\|_1 = J_{\text{data}}(W, b) + \frac{\lambda}{m} \sum_{l=1}^{L} \sum_{i,j} |w_{ij}^{[l]}|$$
  * **Gradient & Weight Update:** Adds a constant-magnitude step $\frac{\lambda}{m} \operatorname{sign}(W^{[l]})$ to $dW^{[l]}$:
    $$dW^{[l]} = dW_{\text{data}}^{[l]} + \frac{\lambda}{m} \operatorname{sign}(W^{[l]})$$
  * **Effect:** Pushes weak or noisy weights all the way to **exact zero**, creating sparse weight matrices and implicit feature selection.

  - Pulls weights toward zero with a steady nudge ($\frac{\lambda}{m} \operatorname{sign}(W^{[l]})$). 
  - Weak or unhelpful weights get pushed all the way to exact zero, effectively turning off useless features.

* **Elastic Net (Combined L1 + L2):**
    - Elastic Net combines L1 and L2 regularization so you get a middle ground: it can turn unneeded weights into exact 0 (like L1) while still shrinking groups of related weights smoothly (like L2).
    - Combines both penalties ($\lambda_1 \|W\|_1 + \frac{\lambda_2}{2} \|W\|_F^2$) to achieve sparsity alongside stable shrinkage when features are correlated.

* **Why Biases ($b^{[l]}$) Are Left Unregularized:**
    -  Bias terms control baseline offsets/intercepts rather than feature interaction slopes; regularizing biases rarely reduces variance and can introduce unnecessary underfitting.

---

- 4. The Frobenius Norm
        - A **norm** is just a way to measure the overall "size" of a list or grid of numbers.

        - For a weight matrix $W$ (a grid of numbers), the Frobenius norm $\Vert{}W\Vert{}_F$ is like finding the straight-line length of all entries in the grid squared and summed, then taking the square root:$$\Vert{}W\Vert{}_F = \sqrt{\sum_{i,j} w_{ij}^2}$$

        - Why Square It ($\Vert{}W\Vert{}_F^2$)? Squaring gets rid of the square root, making the math smooth and easy to differentiate. Putting $\frac{1}{2}$ in front of $\frac{\lambda}{2m}\Vert{}W\Vert{}_F^2$ cancels the exponent $2$ when taking derivatives, leaving a clean $\frac{\lambda}{m}W^{[l]}$.

        