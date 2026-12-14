'''
Explicit 24-row dataset: 

Raw logits + BCEWithLogitsLoss: The network outputs z2 directly without a manual sigmoid, and nn.BCEWithLogitsLoss() handles sigmoid and binary cross-entropy cleanly inside one loss function.

Standard PyTorch training loop: Clears old gradients (optimizer.zero_grad()), runs forward pass (model(x)), computes loss, backpropagates (loss.backward()), and updates weights (optimizer.step())
'''

import torch
import torch.nn as nn

# Reproducible weight initialization for the model
torch.manual_seed(42)

# 24 explicit records: [study_hours, sleep_hours]
# Label: 1 = Pass, 0 = Fail
rows = [
    [1.0, 4.0], [1.5, 4.5], [2.0, 5.0], [2.0, 6.5], [2.5, 5.0], [2.5, 7.0],
    [3.0, 5.5], [3.0, 7.5], [3.5, 6.0], [3.5, 8.0], [4.0, 6.0], [4.0, 7.5],
    [4.5, 6.5], [4.5, 8.0], [5.0, 6.5], [5.0, 7.5], [5.5, 7.0], [6.0, 7.0],
    [6.0, 8.0], [6.5, 7.5], [7.0, 7.5], [7.5, 8.0], [8.0, 7.5], [8.5, 8.0],
]

labels = [
    [0.0], [0.0], [0.0], [0.0], [0.0], [0.0],
    [0.0], [0.0], [0.0], [1.0], [0.0], [1.0],
    [1.0], [1.0], [1.0], [1.0], [1.0], [1.0],
    [1.0], [1.0], [1.0], [1.0], [1.0], [1.0],
]

# Shape: (24, 2) for features, (24, 1) for targets
X = torch.tensor(rows, dtype=torch.float32)
Y = torch.tensor(labels, dtype=torch.float32)

# Simple feature scaling so both columns sit on a comparable scale
mean = X.mean(dim=0, keepdim=True)
std = X.std(dim=0, keepdim=True) + 1e-8
X_scaled = (X - mean) / std


class ShallowNet(nn.Module):
    """Shallow neural network: 2 inputs -> 8 hidden units (ReLU) -> 1 output logit."""

    def __init__(self, input_dim=2, hidden_dim=8):
        super().__init__()
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h = self.activation(self.hidden(x))
        logits = self.output(h)  # Raw score before sigmoid
        return logits


model = ShallowNet(input_dim=2, hidden_dim=8)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

epochs = 400
for epoch in range(1, epochs + 1):
    # 1. Reset gradients from previous step
    optimizer.zero_grad()

    # 2. Forward pass to get raw logits of shape (24, 1)
    logits = model(X_scaled)

    # 3. Compute loss
    loss = criterion(logits, Y)

    # 4. Backward pass (compute gradients for all weights and biases)
    loss.backward()

    # 5. Update weights and biases
    optimizer.step()

    if epoch % 100 == 0 or epoch == 1:
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            acc = (preds == Y).float().mean().item()
        print(f"Epoch {epoch:3d} | Loss: {loss.item():.4f} | Train Acc: {acc * 100:.1f}%")

# Test inference on two new explicit students
new_students = torch.tensor(
    [
        [2.0, 5.0],  # Low study, low sleep
        [6.5, 7.5],  # Solid study, solid sleep
    ],
    dtype=torch.float32,
)
new_students_scaled = (new_students - mean) / std

model.eval()
with torch.no_grad():
    test_logits = model(new_students_scaled)
    test_probs = torch.sigmoid(test_logits)
    test_preds = (test_probs >= 0.5).int()

print("\nNew student predictions:")
for raw, prob, pred in zip(new_students, test_probs, test_preds):
    print(
        f"Study={raw[0].item():.1f}h, Sleep={raw[1].item():.1f}h -> "
        f"Prob={prob.item():.3f}, Pred={'Pass' if pred.item() == 1 else 'Fail'}"
    )