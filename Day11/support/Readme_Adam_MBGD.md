### Optimization Algorithms

- MBGD - Mini-Batch Gradient Descent
    - The sweet spot:
        - Splits the training set into chunks (typically 32, 64, 128, or 256 samples) instead of using the full dataset (Batch GD) or 1 row at a time (Stochastic GD).
    - Why engineers pick it:
        - Preserves vectorized matrix throughput on GPUs while giving frequent parameter updates per epoch.
    - Noise as a feature:
        - Mini-batch gradient noise helps knock parameters out of shallow local minima and flat saddle points; full-batch GD settles too rigidly.
    - Memory & throughput trade-off:
        - Smaller batches use less VRAM and generalize slightly better; larger batches stabilize gradients but risk sharp minima unless paired with learning-rate warmup or scaling.
    - Key hyperparameters to watch:
        - Batch size, shuffle-per-epoch (drop_last behavior on tail batches), and data-loader prefetching so GPUs do not starve.

- Optimization Algorithms & Adam
    - Core problem: A single global learning rate fails when parameters have wildly different curvatures—steep directions oscillate while flat directions crawl.
    - Momentum intuition:
        - Accumulates an exponentially decaying moving average of past gradients to damp oscillations and build velocity along ravines.
    - Adaptive scaling (RMSProp lineage):
        - Divides each parameter's update by the root-mean-square of recent squared gradients, giving rare or flat features larger effective steps.
    - Adam's two moments:
        - Combines first-moment momentum ($m_t$) and second-moment variance ($v_t$) estimates, with bias correction ($\hat{m}_t, \hat{v}_t$) so early steps do not start near zero.
    - Typical defaults: 
        - $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon \approx 10^{-8}$ (often $10^{-6}$ in mixed precision to avoid underflow).
    - Adam vs. AdamW (crucial distinction):
        - Standard L2 regularization inside Adam couples weight decay with adaptive scaling; AdamW decouples weight decay so regularization behaves as intended—default to AdamW in modern Transformers and DNNs.
    - Trade-offs & failure modes:
        - Fast early convergence, but can overfit or generalize slightly worse than SGD + momentum on certain vision benchmarks; watch for exploding variance early (mitigate with warmup and gradient clipping).