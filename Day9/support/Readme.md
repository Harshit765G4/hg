### Session 10 — Batch Normalization & Data Normalization Methods

- Stabilizing activations, 
- Internal feature scales, and 
- Deep optimization dynamics across input preprocessing, 
- Batch Normalization, and 
- Alternative normalization schemes.

---
## 1. Input & Feature Normalization vs. Activation Normalization

- **Input / Feature Normalization:** Scales raw input features before feeding the network (such as standardization to zero mean and unit variance, or min-max scaling) so feature dimensions share comparable magnitudes.
- **Activation Normalization:** Normalizes hidden pre-activations or activations *inside* the network across training steps to curb internal covariate shift and stabilize layer inputs.
- **Why Input Scaling Alone Is Not Enough:** Scaling inputs at the entry layer does not stop intermediate activation distributions from shifting as earlier layer weights update during training.
- **Edge Cases:**
  - **Fitting scalers on validation/test sets:** Always fit input scalers strictly on the training split and apply the learned parameters to validation and test splits.

---

## 2. Batch Normalization — Training & Inference Mechanics

- **Training Pass Over Mini-Batch:** Given a mini-batch $B = \{x_1, \dots, x_m\}$, compute batch mean $\mu_B$ and variance $\sigma_B^2$, normalize each activation, and apply learnable scale $\gamma$ and shift $\beta$:
  $$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma \hat{x}_i + \beta$$

- **Everyday Analogy:** On each mini-batch of examples, BatchNorm measures the group's average and spread, centers and rescales them, and then lets the layer learn its own preferred scale ($\gamma$) and shift ($\beta$)—like adjusting brightness and contrast after leveling the exposure.

- **During Training (Mini-Batch $B$ of size $m$):** Compute batch mean $\mu_B$ and batch variance $\sigma_B^2$, normalize, and apply learnable $\gamma$ (scale) and $\beta$ (shift):
  $$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma \hat{x}_i + \beta$$

- **Running Population Statistics for Inference:** Track running estimates $\mu_{\text{pop}}$ and $\sigma_{\text{pop}}^2$ via exponential moving averages (momentum) during training so inference can use fixed population statistics deterministically when mini-batches are small or absent.
- **Optimization & Regularization Benefits:** Mini-batch statistics add a mild regularizing effect and allow higher learning rates with reduced sensitivity to weight initialization.
- **Edge Cases:**
  - **Mini-batch size of $1$ or tiny batches:** Batch variance $\sigma_B^2$ becomes noisy or zero-variance when $m = 1$, requiring careful handling of $\epsilon$ and running statistics.

---
## 3. Alternative Normalization Methods (LayerNorm, GroupNorm, InstanceNorm)

- **Layer Normalization (LayerNorm):** Normalizes across all features *within each individual sample*, independent of batch size—widely used in Transformers and sequence models.
- **Group Normalization (GroupNorm):** Divides channels into groups and normalizes within each group per sample, working well on vision tasks with small batch sizes.
- **Instance Normalization (InstanceNorm):** Normalizes per channel per single sample, commonly applied in style transfer and generative image models.
- **Edge Cases:**
  - **Choosing normalization by batch regime:** BatchNorm depends on statistics across samples in a batch, whereas LayerNorm and GroupNorm stay consistent even at `batch_size = 1`.

---

 - What is normalization?
    - Normalization is the process of scaling input features to a standard range, typically between 0 and 1 or -1 and 1, to improve the training stability and performance of deep learning models.

    - Batch Normalization :
        - Batch normalization is a technique that normalizes the inputs of each mini-batch to have zero mean and unit variance, which helps in stabilizing and accelerating the training of deep neural networks.

    - Layer Normalization :
        - Layer normalization is a technique used to normalize the inputs across the features for each training example independently. 

    - Group Normalization :
        - Group normalization is a technique that divides the channels of the input into groups and normalizes the features within each group. 

    - Instance Normalization :
        - Instance normalization is a technique that normalizes the features of each individual instance independently, often used in style transfer and image generation tasks.

    - Channels : 
        - Channels refer to the different feature maps or dimensions in the input data, commonly used in convolutional neural networks (CNNs) to represent different aspects of the input, such as color channels (RGB) or learned feature maps.


---

## Sample Report Card Dataset

Consider a mini-batch where **Rows = Students (Batch)** and **Columns = Subjects (Features)**:

| Student | Maths | Science | English |
| :--- | :---: | :---: | :---: |
| **Mike** | 90 | 85 | 70 |
| **Joe** | 60 | 65 | 80 |
| **Jeffrey** | 75 | 80 | 90 |

---

## 1. Batch Normalization (BatchNorm)

- **How It Slices:** Column by column — looks at **one subject at a time** across all students in the batch.
- **Step-by-Step Example:**
  - Take **Maths** (`[90, 60, 75]`) $\rightarrow$ compute the class mean (`75`) and variance, then normalize Mike, Joe, and Jeffrey's Maths scores against each other.
  - Repeat independently for **Science** (`[85, 65, 80]`) and **English** (`[70, 80, 90]`).
- **Batch Dependency:** Requires multiple students in the batch; if Joe and Jeffrey are absent (`batch_size = 1`), batch mean/variance across students cannot be computed cleanly.

---

## 2. Layer Normalization (LayerNorm)

- **How It Slices:** Row by row — looks at **one student at a time** across all of their subjects.
- **Step-by-Step Example:**
  - Take **Mike** (`[90, 85, 70]`) $\rightarrow$ compute Mike's personal mean (`81.7`) and variance across all three subjects, then normalize Mike's scores using only his own values.
  - Repeat independently for **Joe** (`[60, 65, 80]`) and **Jeffrey** (`[75, 80, 90]`).
- **Batch Dependency:** Completely independent of other students—works identically even when `batch_size = 1`.

---

## 3. Group Normalization (GroupNorm)

- **How It Slices:** Still looks at **one student at a time**, but partitions that student's subjects into smaller related groups.
- **Step-by-Step Example:**
  - Group **STEM subjects** (`[Maths, Science]`) separately from **Languages** (`[English]`):
  - For **Mike**, normalize `[90, 85]` together as Group 1, and `[70]` as Group 2.
  - Repeat independently for **Joe** and **Jeffrey**.
- **Batch Dependency:** Independent of batch size while keeping related feature groups together.

---

## 4. Instance Normalization (InstanceNorm)

- **How It Slices:** Per single subject channel per single student (where each subject is a 2D spatial grid, such as a $10 \times 10$ sheet of sub-scores / image channel).
- **Step-by-Step Example:**
  - Take **Mike's Maths grid alone** $\rightarrow$ normalize all sub-scores inside that grid using only Mike's Maths mean and variance.
  - Repeat separately for **Mike's Science grid** and **Mike's English grid**, never mixing subjects or students.
- **Batch Dependency:** Independent of both other subjects and other students in the batch.

---

## Quick Comparison Summary

| Method | What Gets Averaged Together? | Depends on Other Students (Batch Size)? |
| :--- | :--- | :---: |
| **BatchNorm** | All students (`Mike, Joe, Jeffrey`) for **1 subject** | **Yes** |
| **LayerNorm** | All subjects (`Maths, Science, English`) for **1 student** | **No** |
| **GroupNorm** | A subset of subjects (e.g., `Maths + Science`) for **1 student** | **No** |
| **InstanceNorm** | All spatial entries inside **1 subject grid** for **1 student** | **No** |
