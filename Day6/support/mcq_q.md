**Q1.** In neural network notation, what does the superscript $[l]$ indicate, and what does the superscript $(i)$ indicate?

* A) $[l]$ indicates the $l$-th training example; $(i)$ indicates the $i$-th layer
* B) $[l]$ indicates layer $l$ (weights, biases, pre-activations, activations); $(i)$ indicates the $i$-th training example out of $m$ samples
* C) $[l]$ indicates the learning rate schedule; $(i)$ indicates the activation derivative
* D) $[l]$ indicates the batch size; $(i)$ indicates the number of hidden units

**Q2.** In a two-layer shallow neural network (input layer $[0]$, hidden layer $[1]$, output layer $[2]$) using the column-feature layout ($X \in \mathbb{R}^{n_x \times m}$ and $Y \in \mathbb{R}^{n_y \times m}$ with $n^{[1]} = n_h$ hidden units and $n^{[2]} = n_y$ output units), what are the shapes of $W^{[1]}$, $b^{[1]}$, $W^{[2]}$, and $b^{[2]}$?

* A) $W^{[1]}: (n_x, n_h)$, $b^{[1]}: (1, n_h)$, $W^{[2]}: (n_h, n_y)$, $b^{[2]}: (1, n_y)$
* B) $W^{[1]}: (n_h, n_x)$, $b^{[1]}: (n_h, 1)$, $W^{[2]}: (n_y, n_h)$, $b^{[2]}: (n_y, 1)$
* C) $W^{[1]}: (n_h, m)$, $b^{[1]}: (n_h, m)$, $W^{[2]}: (n_y, m)$, $b^{[2]}: (n_y, m)$
* D) $W^{[1]}: (n_x, m)$, $b^{[1]}: (n_x, 1)$, $W^{[2]}: (n_h, m)$, $b^{[2]}: (n_h, 1)$

**Q3.** Why is keeping bias vectors as 2D column vectors of shape $(n^{[l]}, 1)$ rather than 1D arrays of shape $(n^{[l]},)$ helpful in vectorized NumPy implementations?

* A) It eliminates the need for matrix multiplication in the forward pass
* B) It aligns cleanly with $(n^{[l]}, m)$ activation matrices and pairs naturally with `np.sum(..., axis=1, keepdims=True)` without accidental 1D broadcasting bugs
* C) It prevents the learning rate $\alpha$ from scaling weight updates
* D) It automatically converts binary labels into multi-class one-hot vectors

**Q4.** What happens if you mix up column-feature matrices ($X \in \mathbb{R}^{n_x \times m}$) with row-feature matrices ($X_{\text{row}} \in \mathbb{R}^{m \times n_x}$) without adjusting transposes and summation axes?

* A) Gradients automatically transpose themselves during backpropagation
* B) Matrix multiplication dimensions or reduction axes fail/misalign, producing shape errors or wrong gradient directions
* C) The hidden layer automatically adds extra units to match dimensions
* D) Binary cross-entropy loss becomes strictly zero

**Q5.** Why does stacking multiple linear layers with identity/linear activations fail to learn nonlinear decision boundaries even with many hidden units?

* A) Linear transformations cannot be differentiated with respect to weights
* B) Composing linear/affine operations collapses into a single affine transformation, giving no more expressive power than a linear model
* C) Bias terms are forced to equal zero in every layer after the first
* D) Gradient descent cannot update parameters across more than one layer

**Q6.** How does adding a hidden layer with nonlinear activations change decision boundaries compared to a single linear + sigmoid unit?

* A) A single sigmoid unit only draws a linear boundary ($w^\top x + b = 0$), whereas a hidden layer combines nonlinear activations to form curved or localized decision regions on datasets like XOR or moons
* B) A hidden layer forces every decision boundary to be a straight line through the origin
* C) A single sigmoid unit can already separate arbitrary non-linearly separable clusters without hidden layers
* D) Hidden layers replace the loss function during training

**Q7.** What is the capacity trade-off when choosing the number of hidden units $n^{[1]}$?

* A) Too few hidden units can underfit complex patterns, while too many units without proper controls or data can overfit noise
* B) More hidden units always guarantee lower test error regardless of dataset size or noise
* C) Fewer hidden units always increase overfitting on small datasets
* D) Hidden unit count only affects inference speed, never model capacity

**Q8.** Why does initializing all weights $W^{[1]}, W^{[2]}$ to exact `0` cause a training problem in a hidden-layer network?

* A) Division by zero occurs during forward propagation
* B) Symmetric hidden units receive identical activations and identical gradients, staying locked in symmetry so they fail to learn distinct features
* C) The sigmoid activation function cannot output values below `0.5`
* D) Binary cross-entropy loss becomes negative for all inputs

**Q9.** Which statement accurately describes $\tanh(z)$ and its derivative?

* A) $\tanh(z) \in (0, 1)$ with derivative $\tanh^2(z)$
* B) $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} \in (-1, 1)$, zero-centered around `0`, with derivative $1 - \tanh^2(z)$
* C) $\tanh(z) = \max(0, z)$ with derivative `1` for all $z$
* D) $\tanh(z)$ never saturates for large positive or negative values of $z$

**Q10.** Which statement accurately describes $\text{ReLU}(z)$ and its main edge case?

* A) $\text{ReLU}(z) = \max(0, z)$ has derivative `1` for $z > 0$ and `0` for $z < 0$, and can suffer from "dying ReLU" if a unit stays at $z \le 0$ with zero gradient
* B) $\text{ReLU}(z)$ outputs values strictly in $(-1, 1)$ and is zero-centered
* C) $\text{ReLU}(z)$ has derivative `2z` for all positive inputs
* D) $\text{ReLU}(z)$ cannot be used in hidden layers of shallow networks

**Q11.** In the forward pass of a two-layer network with hidden activation $g^{[1]}$ and sigmoid output $\sigma$, which sequence of equations is correct?

* A) $Z^{[1]} = W^{[1]} X + b^{[1]}$, $A^{[1]} = g^{[1]}(Z^{[1]})$, $Z^{[2]} = W^{[2]} A^{[1]} + b^{[2]}$, $\hat{Y} = A^{[2]} = \sigma(Z^{[2]})$
* B) $Z^{[1]} = \sigma(W^{[1]} X + b^{[1]})$, $A^{[1]} = Z^{[1]}$, $Z^{[2]} = g^{[1]}(W^{[2]} A^{[1]} + b^{[2]})$, $\hat{Y} = A^{[2]}$
* C) $A^{[1]} = W^{[1]} X + b^{[1]}$, $Z^{[1]} = \sigma(A^{[1]})$, $\hat{Y} = W^{[2]} Z^{[1]} + b^{[2]}$
* D) $Z^{[2]} = W^{[1]} X + b^{[1]}$, $A^{[2]} = g^{[1]}(Z^{[2]})$, $Z^{[1]} = W^{[2]} A^{[2]} + b^{[2]}$

**Q12.** In backpropagation for a two-layer network with sigmoid output and binary cross-entropy loss across $m$ samples, how is $dZ^{[1]}$ computed after obtaining $dZ^{[2]} = A^{[2]} - Y$ and $dA^{[1]} = (W^{[2]})^\top dZ^{[2]}$?

* A) $dZ^{[1]} = dA^{[1]} + g^{[1]\prime}(Z^{[1]})$
* B) $dZ^{[1]} = dA^{[1]} \odot g^{[1]\prime}(Z^{[1]})$
* C) $dZ^{[1]} = (W^{[1]})^\top dA^{[1]}$
* D) $dZ^{[1]} = \frac{1}{m} \sum dA^{[1]}$

**Q13.** During the two-class neural network lab workflow, how should dataset splitting and feature standardization be handled?

* A) Standardize the entire dataset first, then split into train and test sets
* B) Split into train and test sets first, fit standardization strictly on the training split, and apply those training parameters to the test split
* C) Fit standardization on the test set so test accuracy is maximized
* D) Skip standardization whenever a hidden layer is present

**Q14.** When cross-entropy loss fails to decrease, rises, or becomes `NaN` during training, which checks should you run first?

* A) Learning rate magnitude, gradient signs / `1/m` scaling, `log(0)` or logit numerical stability, feature scaling, and tensor/matrix shapes
* B) Deleting the test set and increasing hidden units to `10,000`
* C) Turning off gradient descent and keeping weights fixed at initialization
* D) Replacing binary labels with random floating-point noise

**Q15.** Why is it important to check both training and test metrics (and keep test data out of threshold tuning) during decision boundary evaluation?

* A) High training accuracy alone can hide overfitting/poor generalization, and tuning thresholds on test data leaks test information into evaluation
* B) Test set accuracy is always lower than training accuracy even on constant predictors
* C) Decision boundaries cannot be plotted without training on test labels
* D) Thresholding at `0.5` is invalid for any binary classifier

---
