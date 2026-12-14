# Session 6 — Shallow Neural Networks & Hidden Layers

---

## Key Terms & Definitions

- **Shallow Neural Network:** A neural network with a single hidden layer ($l=1$) between the input layer ($l=0$) and output layer ($l=2$).
- **Layer Superscript ($[l]$):** Notation identifying a specific layer's weights, biases, pre-activations, or activations (such as $W^{[1]}$, $b^{[1]}$, $z^{[1]}$, $a^{[1]}$).
- **Sample Superscript ($(i)$):** Notation identifying the $i$-th training example out of $m$ total samples (such as $x^{(i)}$ and $y^{(i)}$).
- **Hidden Unit:** An individual neuron inside a hidden layer that computes a weighted linear combination of its inputs followed by a nonlinear activation function.
- **Hyperbolic Tangent ($\tanh$):** A zero-centered activation function $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} \in (-1, 1)$ with derivative $1 - \tanh^2(z)$.
- **Rectified Linear Unit ($\text{ReLU}$):** A piecewise-linear activation function $\text{ReLU}(z) = \max(0, z)$ whose derivative is $1$ for $z > 0$ and $0$ for $z < 0$.
- **Forward & Backward Propagation:** Forward propagation passes inputs layer by layer to compute predictions and loss; backward propagation applies the chain rule in reverse from the loss back to every parameter to compute gradients.

## Deep Learning Notations & Neural Network Representations

- **Superscript Conventions:** Layer superscripts $[l]$ separate parameters and activations by layer, while sample superscripts $(i)$ index individual examples and $n_x$ denotes the input feature dimension.
- **Two-Layer Network Variables:** For a shallow network with one hidden layer ($l=1$) and one output layer ($l=2$), the input starts as $a^{[0]} = x$, passes through hidden variables $(W^{[1]}, b^{[1]}, z^{[1]}, a^{[1]})$, and finishes at output variables $(W^{[2]}, b^{[2]}, z^{[2]}, \hat{y} = a^{[2]})$.
- **Batch Matrix Layout:** Across $m$ training samples, organize feature matrices and transposes consistently—whether feature-first $(n_x, m)$ or sample-first $(m, n_x)$—and verify every matrix multiplication shape before coding.
- **Edge Case — Dimension & Transpose Mismatches:** Mixing up $(n^{[l]}, n^{[l-1]})$ vs. $(n^{[l-1]}, n^{[l]})$ or blending feature-first and sample-first layouts causes shape and broadcasting errors during forward or backward passes.

- **Superscript Conventions: Which Layer? Which Row?**

### Neural Network Notation Basics

- **Square brackets `[l]` = Layer number:** Tells you which layer of the network a piece belongs to.
  - **Layer `0`:** Input data.
  - **Layer `1`:** First hidden layer.
  - **Layer `2`:** Output layer.
- **Parentheses `(i)` = Sample number:** Tells you which single row/example out of $m$ total rows you are looking at (for example, the 3rd student or 3rd patient).
- **`n_x` = Number of input features:** How many input columns each single example has (for example, `2` features like `x1` and `x2`, so $n_x = 2$).

---

## Shallow Neural Networks, Hidden Units & Hidden Layers

- **Beyond Linear Boundaries:** A single linear + sigmoid unit draws only a straight hyperplane decision boundary; adding a hidden layer lets the network learn nonlinear feature combinations.
- **Role of Hidden Units ($n^{[1]}$):** Increasing the number of hidden units expands model capacity so the boundary can bend around curved, clustered, or interacting regions (such as XOR or moons datasets).
- **Capacity Trade-Off:** Too few hidden units leaves complex patterns unmodeled (underfitting), whereas too many units without regularization or sufficient data can fit noise closely (overfitting).
- **Edge Case — Linear Activation Collapse:** Stacking multiple `Linear` layers with identity/linear activations collapses into a single linear transformation—nonlinear activations like $\tanh$ or $\text{ReLU}$ are essential between layers.

---

## Activation Functions — Tanh and ReLU

- **$\tanh$ Activation & Derivative:** Defined as $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} \in (-1, 1)$, zero-centered around `0`, with derivative $\tanh'(z) = 1 - \tanh^2(z)$.
- **$\text{ReLU}$ Activation & Derivative:** Defined as $\text{ReLU}(z) = \max(0, z)$, fast to compute, with derivative $1$ for $z > 0$ and $0$ for $z < 0$.
- **Choosing Between $\tanh$ and $\text{ReLU}$:** $\tanh$ produces zero-centered hidden outputs in shallow networks, while $\text{ReLU}$ avoids shrinking gradients across large positive activations.
- **Edge Case — Dying ReLU & Saturation:** A $\text{ReLU}$ unit whose input stays at $z \le 0$ outputs `0` with zero gradient ("dying ReLU"), while large $|z|$ values push $\tanh$ into flat saturation regions where gradients approach `0`.

---

---

## Forward & Backward Propagation with a Hidden Layer

- **Forward Pass Equations:** Compute hidden pre-activation $z^{[1]} = W^{[1]} a^{[0]} + b^{[1]}$, hidden activation $a^{[1]} = g^{[1]}(z^{[1]})$, output pre-activation $z^{[2]} = W^{[2]} a^{[1]} + b^{[2]}$, and output probability $\hat{y} = a^{[2]} = \sigma(z^{[2]})$.
- **Binary Cross-Entropy Cost:** Across $m$ samples, minimize $J = -\frac{1}{m} \sum_{i=1}^{m} \big[y^{(i)} \log \hat{y}^{(i)} + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)})\big]$.
- **Backward Pass Chain Rule:** Propagate error signals backward from output to input—computing $dz^{[2]}$, $dW^{[2]}$, and $db^{[2]}$ first, then flowing through $da^{[1]}$ and $dz^{[1]}$ to get $dW^{[1]}$ and $db^{[1]}$ (or letting PyTorch `autograd` compute them automatically from the forward graph).
- **Edge Case — All-Zero Weight Symmetry:** Initializing all weights to exact `0` makes every hidden unit produce identical activations and identical gradients, keeping units locked in symmetry so they fail to learn distinct features.

---
- **Step 1**: Hidden Linear Score ($z^{[1]} = W^{[1]} a^{[0]} + b^{[1]}$)
    - You start with your input data, written as $a^{[0]}$ (the raw features, like x1 and x2).
    - Each unit in hidden layer 1 multiplies the inputs by its own weights ($W^{[1]}$) and adds a bias ($b^{[1]}$).
    - The result, $z^{[1]}$, is a raw score (pre-activation)—it has not been bent by a nonlinear curve yet.

- **Step 2**: Hidden Activation ($a^{[1]} = g^{[1]}(z^{[1]})$)
    - Now each hidden unit passes its raw score $z^{[1]}$ through a nonlinear activation function $g^{[1]}$, such as $\tanh$ or $\text{ReLU}$.
    - The output, $a^{[1]}$, is the activated hidden signal.
    - This step adds the bend/nonlinearity that lets the network capture curved patterns instead of only straight lines.

- **Step 3**: Output Linear Score ($z^{[2]} = W^{[2]} a^{[1]} + b^{[2]}$)
    - The hidden activations $a^{[1]}$ become the inputs to the output layer.
    - The output layer weights those hidden signals with $W^{[2]}$ and adds bias $b^{[2]}$.
    - The result, $z^{[2]}$, is the output logit (the raw score right before the final probability conversion).

- **Step 4**: Final Probability ($\hat{y} = a^{[2]} = \sigma(z^{[2]})$)
    - For binary classification (0 or 1), $z^{[2]}$ passes through the sigmoid function $\sigma$.
    - The result, $a^{[2]}$ (also written $\hat{y}$), is a number between 0 and 1 representing the model's estimated probability that the sample belongs to class 1.

- Where Each Variable Sits
  - $z^{[1]}$ (Hidden pre-activation): Raw linear score inside hidden layer 1 before its hidden activation ($\tanh$ or $\text{ReLU}$).
  - $a^{[1]}$ (Hidden activation): Output of hidden layer 1 after applying $g^{[1]}(z^{[1]})$.
  - $z^{[2]}$ (Output logit): Raw linear score produced by the output layer before the sigmoid activation $\sigma$.
  - $a^{[2]} = \hat{y}$ (Probability): Final output after $\sigma(z^{[2]})$, squeezed into $(0, 1)$.


  
## Lab Workflow — Two-Class Neural Network & Cross-Entropy Loss

- **Data Preparation & Split Hygiene:** Load or generate a nonlinear two-class dataset, split into train and test sets first, and fit standardization strictly on the training split.
- **Parameter Initialization & Forward Pass:** Initialize weights with small nonzero random values (and biases to zero), run forward propagation through the hidden and output layers, and compute binary cross-entropy loss.
- **Backward Pass & Parameter Updates:** Compute gradients for $\tanh$ or $\text{ReLU}$ in the hidden layer and sigmoid at the output, then step parameters using the learning rate.
- **Edge Case — Loss Not Decreasing or `NaN` Values:** When loss stalls, rises, or becomes `NaN`, check the learning rate, gradient signs, `log(0)` / logit stability, feature scaling, and tensor shapes.

---

## Lab Workflow — Training Diagnostics & Decision Boundary Check

- **Loss Curves & Architecture Comparisons:** Plot cross-entropy loss across epochs to verify smooth convergence, and compare different hidden unit counts or $\tanh$ vs. $\text{ReLU}$ activations.
- **Test Evaluation & Boundary Visualization:** Compute thresholded predictions and accuracy on the held-out test set while inspecting 2D decision boundaries to see how the hidden layer shapes classification regions.
- **Gradient & Setup Verification:** Validate gradient math (via finite differences or PyTorch `autograd` checks) before tuning hyperparameters like learning rate, hidden width, or epochs.
- **Edge Case — Overfitting or Evaluation Leakage:** Keep test data strictly separated from training and threshold tuning, and compare train vs. test metrics so high training accuracy does not disguise poor generalization.
