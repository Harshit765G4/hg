# Session 4 — Introduction to TensorFlow and PyTorch

- **Course Context:** Part of the *PGCP-AI | Next-Gen AI: Deep Neural Networks* curriculum.
- **Core Transition:** Bridges hand-coded NumPy forward and backward passes to production-ready modern deep learning frameworks.
- **Session Scope:** Explores core tensor abstractions, eager versus compiled execution modes, automatic differentiation engines, and end-to-end model building and training workflows in both TensorFlow/Keras and PyTorch.

---

## Key Terms & Definitions

- **Tensor:** A multi-dimensional array generalizing scalars (0D), vectors (1D), and matrices (2D) to higher dimensions (3D/4D+), tracked alongside its `shape`, `dtype`, and `device`.
- **Device Placement:** Where a tensor's memory lives and where its operations execute—typically `cpu` or a hardware accelerator such as `cuda` (GPU).
- **Eager Execution:** Immediate line-by-line evaluation of tensor operations as Python code runs, making debugging and value inspection straightforward.
- **Graph / Compiled Execution:** Converting or tracing tensor operations into a compiled computation graph (`@tf.function` or `torch.compile`) for optimization and faster execution.
- **Automatic Differentiation (`autograd` / `GradientTape`):** A technique that records operations during the forward pass and applies the chain rule automatically in reverse to compute exact gradients.
- **Logits:** Raw, unnormalized output scores produced by a final linear layer before applying an activation function like Sigmoid or Softmax.
- **DataLoader / Dataset Pipeline:** A structured batching utility (`tf.data.Dataset` or PyTorch `DataLoader`) that groups samples into mini-batches, handles shuffling, and prefetches data efficiently.
- **Inference Mode (`eval()` & `no_grad`):** Evaluation-time settings that switch layers like Dropout or BatchNorm to inference behavior and disable gradient graph tracking to save memory.

---

## Why Deep Learning Frameworks?

- **Scaling Beyond Manual NumPy:** Hand-writing forward equations, caching intermediates, and deriving backward gradients in NumPy becomes tedious and error-prone as networks grow deeper or introduce branching architectures.
- **Built-In Core Capabilities:** Modern frameworks automate derivative calculations (`autograd` and `GradientTape`), accelerate tensor math across CPUs and GPUs/TPUs, and supply modular, reusable building blocks (layers, optimizers, and loss functions).
- **Complementary Ecosystem Strengths:** TensorFlow and Keras excel at structured high-level pipelines, standardized training loops, and production deployment tooling; PyTorch offers Pythonic flexibility, intuitive imperative control flow, and seamless research-to-production workflows.
- **Key Edge Case — Framework Version & Backend Drift:** Mismatched library versions, incompatible CUDA/cuDNN drivers, or silent fallbacks from GPU to CPU can drastically alter execution speed, numerical precision, and reproducibility across machines.

---

## Tensors, Shapes & Device Placement

- **Multi-Dimensional Array Generalization:** Tensors extend familiar numeric structures across arbitrary dimensions—from scalars (0D) and vectors (1D) to matrices (2D) and higher-order batches of images, sequences, or volumes (3D/4D+).
- **Essential Tensor Metadata:** Every tensor tracks its `shape` (dimension sizes), `dtype` (such as `float32`, which deep learning layers use by default for speed and memory efficiency, versus `float64` or NumPy's common `float64` default), and `device` placement (`cpu` memory vs. `cuda`/accelerator memory).
- **NumPy-Compatible Operations with Stricter Rules:** Indexing, slicing, reshaping, and broadcasting follow NumPy conventions, but deep learning frameworks enforce stricter rules on matching data types and device locations.
- **Key Edge Case — Device & Dtype Mismatches:** Attempting operations between a CPU tensor and a GPU tensor—or mixing `float32` weights with `float64` inputs—triggers immediate runtime errors or causes unnecessary memory overhead.

---

## Computation Graphs — Eager vs. Compiled Execution

- **Eager Execution (Imperative Mode):** Evaluates tensor operations immediately line by line as Python executes them, making it effortless to print values, inspect shapes, and use standard Python debuggers.
- **Graph / Compiled Execution:** Tools such as `@tf.function` in TensorFlow and `torch.compile` in PyTorch trace or compile Python functions into optimized computation graphs, enabling kernel fusion and dead-code elimination.
- **Development vs. Production Trade-Offs:** Eager mode accelerates interactive prototyping and debugging, whereas graph/compiled execution boosts runtime throughput and lowers Python overhead once input shapes stabilize.
- **Key Edge Case — Retracing & Dynamic Shapes:** Passing tensors with changing shapes or varying Python arguments into compiled functions can trigger expensive repeated graph retracing or compilation failures.

---

## Automatic Differentiation (Autograd & GradientTape)

- **Reverse-Mode Automatic Differentiation:** Records mathematical operations onto a dynamic tape or graph during the forward pass, then traverses backward using the chain rule to compute exact parameter gradients.
- **PyTorch Autograd Workflow:** Enable tracking via `requires_grad=True`, trigger backpropagation with `loss.backward()`, inspect gradients in `.grad`, and clear old gradients with `optimizer.zero_grad()` before each update step.
- **TensorFlow GradientTape Workflow:** Wrap forward computations inside `with tf.GradientTape() as tape:`, track trainable variables or watched tensors, and extract derivatives via `tape.gradient(loss, params)`.
- **Key Edge Case — Gradient Accumulation & Detached Tensors:** Forgetting `optimizer.zero_grad()` in PyTorch adds new gradients onto stale ones from previous batches; conversely, detaching tensors or converting to `.numpy()` mid-computation breaks the computation graph and drops gradient tracking.

---

## Building & Training Models — Keras & PyTorch Workflows

- **TensorFlow / Keras Workflow:** Define models declaratively using `Sequential` or the Functional API, configure training with `.compile(optimizer, loss, metrics)`, and run the training loop via `.fit(...)`.
- **PyTorch Workflow:** Subclass `nn.Module` (defining layers in `__init__` and computation in `forward`), write an explicit training loop (`forward` -> `loss` -> `backward` -> `optimizer.step` -> `optimizer.zero_grad`), and switch to `model.eval()` for evaluation.
- **Aligning Output Activations with Loss Functions:** Ensure the final layer's output format (raw **logits** from a linear layer vs. `sigmoid`/`softmax` probabilities) matches what the loss function expects (such as `from_logits=True` in Keras or `BCEWithLogitsLoss` in PyTorch).
- **Key Edge Case — Double Sigmoid / Logit Mismatch:** Applying a sigmoid activation inside the model while also passing outputs into a logits-based loss function applies sigmoid twice, distorting probabilities and stalling gradient updates.

---

## Data Pipelines, Batching & Reproducibility

- **Mini-Batch Data Feeding:** Use `tf.data.Dataset` or PyTorch `DataLoader` to stream data in mini-batches, shuffling training data every epoch while keeping validation and test splits deterministic.
- **Cross-Library Seeding for Reproducibility:** Set fixed random seeds across Python's `random`, `NumPy`, and TensorFlow/PyTorch backends so weight initialization and batch ordering remain repeatable across runs.
- **Tracking Generalization Curves:** Log both training and validation loss and metrics at every epoch to spot divergence and overfitting early.
- **Key Edge Case — Shuffling Test Sets or Unseeded Runs:** Shuffling evaluation datasets inconsistently or omitting random seeds makes it difficult to align predictions with ground-truth labels or compare model changes fairly.

---

## Lab & Debugging Checklist for Session 4

- **Step 1 — Verify Environment & Hardware:** Confirm library imports, framework versions, and available compute devices (`CPU` vs. `GPU`) inside Jupyter Notebook.
- **Step 2 — Inspect Tensors & Test Autograd:** Create sample tensors, verify shapes, dtypes, and device placement, and run a small automatic differentiation check against known analytical derivatives.
- **Step 3 — Build & Train Dual Framework Models:** Implement and train an equivalent neural classifier in both Keras and PyTorch on the same dataset to compare APIs side by side.
- **Step 4 — Compare Curves, Predictions & Errors:** Plot training and validation curves, verify prediction outputs, and diagnose common shape, device, or gradient errors.
- **Key Edge Case — Active Training Behavior During Inference:** Forgetting `model.eval()` (which adjusts layer behavior like Dropout and BatchNorm) and `with torch.no_grad()` or `tf.stop_gradient` (which skips saving gradient history to save memory and speed up evaluation)—or leaving `training=True` active in Keras—alters layer behavior and inflates inference memory.