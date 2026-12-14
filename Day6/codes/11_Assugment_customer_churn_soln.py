"""
Reference Solution: Shallow Neural Network for Customer Churn Prediction

Predicts binary churn (1.0 = Churned, 0.0 = Retained) from 24 explicit records
of monthly spend (INR) and quarterly support tickets using a 1-hidden-layer
PyTorch neural network.
"""

import torch
import torch.nn as nn

torch.manual_seed(42)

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

X = torch.tensor(rows, dtype=torch.float32)
Y = torch.tensor(labels, dtype=torch.float32)

# 1. Standardize X along dim=0 so both features have mean ~0 and std ~1
mean = X.mean(dim=0, keepdim=True)
std = X.std(dim=0, keepdim=True) + 1e-8
X_scaled = (X - mean) / std


class ShallowNet(nn.Module):
    """Shallow neural network: input_dim -> hidden_dim (ReLU) -> 1 output logit."""

    def __init__(self, input_dim=2, hidden_dim=8):
        super().__init__()
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h = self.activation(self.hidden(x))
        logits = self.output(h)  # Raw logit before sigmoid; shape: (batch_size, 1)
        return logits


model = ShallowNet(input_dim=2, hidden_dim=8)

# 2. Loss combines sigmoid + binary cross-entropy stably; Adam updates parameters
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

# 3. Training loop
epochs = 400
model.train()
for epoch in range(1, epochs + 1):
    optimizer.zero_grad()
    logits = model(X_scaled)
    loss = criterion(logits, Y)
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0 or epoch == 1:
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            acc = (preds == Y).float().mean().item()
        print(f"Epoch {epoch:3d} | Loss: {loss.item():.4f} | Train Acc: {acc * 100:.1f}%")

# 4. Inference on unseen customer records: [monthly_spend_inr, support_tickets]
new_customers = torch.tensor(
    [
        [5000.0, 1.0],
        [1850.0, 5.0],
    ],
    dtype=torch.float32,
)

new_customers_scaled = (new_customers - mean) / std

model.eval()
with torch.no_grad():
    test_logits = model(new_customers_scaled)
    test_probs = torch.sigmoid(test_logits)
    test_preds = (test_probs >= 0.5).int()

print("\nNew customer predictions:")
for raw, prob, pred in zip(new_customers, test_probs, test_preds):
    status = "Churned" if pred.item() == 1 else "Retained"
    print(
        f"Spend=INR {raw[0].item():.0f}, Tickets={raw[1].item():.0f} -> "
        f"Churn Prob={prob.item():.3f}, Pred={status}"
    )