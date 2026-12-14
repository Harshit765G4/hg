"""
Assignment: Train a Shallow Neural Network for Customer Churn Prediction (TensorFlow)

Problem Statement:
You are given 24 customer records containing two features:
  1. monthly_spend_inr (average monthly spend in INR)
  2. support_tickets (number of support tickets opened last quarter)
The target label `y` is binary:
  - 1.0 -> Churned
  - 0.0 -> Retained

Your Task:
1. Standardize the input features `X` using mean and standard deviation along axis=0.
2. Build a shallow neural network in TensorFlow / Keras (1 hidden layer + 1 output
   dense layer):
     - Hidden layer: Dense(hidden_dim, activation="relu") (or "tanh")
     - Output layer: Dense(1, activation=None) returning raw logits (from_logits=True)
3. Compile and train the model for `epochs` using binary cross-entropy with `from_logits=True`
   and an optimizer (such as Adam or SGD).
4. Print training loss and training accuracy periodically, then evaluate on two new
   unseen customer records using `tf.nn.sigmoid(logits)` and threshold `0.5`.

Rules:
- Do NOT replace the dataset with random or linspace data.
- Do NOT apply sigmoid inside the output layer when using `from_logits=True`.
- Scale `new_customers` using the training `mean` and `std` before prediction.
"""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.keras.utils.set_random_seed(42)

# 24 explicit records: [monthly_spend_inr, support_tickets]
rows = [
    [4500.0, 0.0], [5200.0, 0.0], [4800.0, 1.0], [6000.0, 0.0], [5500.0, 1.0], [6200.0, 1.0],
    [4100.0, 1.0], [5800.0, 0.0], [4300.0, 2.0], [5100.0, 1.0], [3900.0, 2.0], [4700.0, 2.0],
    [2200.0, 4.0], [1800.0, 5.0], [2600.0, 3.0], [1500.0, 6.0], [2400.0, 4.0], [1900.0, 5.0],
    [2800.0, 3.0], [1400.0, 6.0], [2100.0, 5.0], [1700.0, 5.0], [2500.0, 4.0], [1200.0, 7.0],
]

# Target labels: 1.0 = Churned, 0.0 = Retained
labels = [
    [0.0], [0.0], [0.0], [0.0], [0.0], [0.0],
    [0.0], [0.0], [0.0], [0.0], [0.0], [0.0],
    [1.0], [1.0], [1.0], [1.0], [1.0], [1.0],
    [1.0], [1.0], [1.0], [1.0], [1.0], [1.0],
]

X = tf.constant(rows, dtype=tf.float32)
Y = tf.constant(labels, dtype=tf.float32)

# TODO 1: Standardize X using mean and std along axis=0 (keepdims=True)
# mean = keras.ops.mean(X, axis=0, keepdims=True)
# std = keras.ops.std(X)
mean = tf.reduce_mean(X, axis=0, keepdims=True)
std = tf.math.reduce_std(X, axis=0, keepdims=True) + 1e-8
X_scaled = (X - mean) / std

# TODO 2: Define a shallow neural network (input shape (2,), 8 hidden units, 1 output logit)
model = keras.Sequential([
    layers.Input(shape=(2,)),
    layers.Dense(8, activation="relu", name="hidden_relu"),
    layers.Dense(1, activation=None,name="output_logits")  # raw logits
])

# TODO 3: Compile with BinaryCrossentropy(from_logits=True), an optimizer, and binary accuracy
# Hint: use tf.keras.metrics.BinaryAccuracy(threshold=0.0) when model outputs raw logits
loss_fn = keras.losses.BinaryCrossentropy(from_logits=True)
optimizer = keras.optimizers.Adam(learning_rate=0.05)
acc_metrics = keras.metrics.BinaryAccuracy(threshold=0.0)

# model.compile : compile the model with the specified optimizer, loss function, and metrics
# this is required for model.fit(...) to work correctly with the specified loss and metrics
model.compile(optimizer=optimizer, loss=loss_fn, metrics=[acc_metrics])

epochs = 400
# TODO 4: Train the model on X_scaled and Y (e.g., model.fit(...) or a custom tf.GradientTape loop)
# and print loss/accuracy every 100 epochs (plus epoch 1).
for epoch in range(1, epochs + 1):
    with tf.GradientTape() as tape:
        logits = model(X_scaled, training=True)
        loss = loss_fn(Y, logits)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    if epoch == 1 or epoch % 100 == 0:
        acc_metrics.reset_state()
        acc_metrics.update_state(Y, logits)
        acc_val = float(acc_metrics.result().numpy())
        print(f"Epoch {epoch}: Loss = {loss.numpy():.4f}, Accuracy = {acc_val:.4f}") 


# Unseen test records: [monthly_spend_inr, support_tickets]
new_customers = tf.constant(
    [
        [5000.0, 1.0],
        [1850.0, 5.0],
    ],
    dtype=tf.float32,
)

# TODO 5: Scale `new_customers` using training `mean` and `std`, compute raw logits,
# convert to probabilities via `tf.nn.sigmoid(logits)`, threshold at 0.5, and print results.
new_customers_scaled = (new_customers - mean) / std
test_logits = model(new_customers_scaled, training=False)
test_probs = tf.nn.sigmoid(test_logits)
test_preds = tf.cast(test_probs >= 0.5, tf.int32)

print("New customer predictions:")
for raw, prob, pred in zip(new_customers.numpy(), test_probs.numpy(), test_preds.numpy()):
    status = "Churned" if int(pred[0]) == 1 else "Retained"
    print(f"Customer {raw} -> Probability: {prob[0]:.4f}, Prediction: {status}")
