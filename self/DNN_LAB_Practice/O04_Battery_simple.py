import copy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on Device: {device}")

# Read dataset from the same folder as this Python file
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "battery_pack_events.csv")
print(f"Dataset Shape: {df.shape}")

X = df.drop(columns=["thermal_alert"]).to_numpy(dtype=np.float32)
y = df["thermal_alert"].to_numpy(dtype=np.float32)

# Split data into training and validation sets
X_tr_raw, X_va_raw, y_train, y_val = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=SEED
)

# Fit scaler only on training data to avoid data leakage
scaler = StandardScaler()
X_train = scaler.fit_transform(X_tr_raw).astype(np.float32)
X_val = scaler.transform(X_va_raw).astype(np.float32)

# Add Gaussian noise to training data only
# Original rows are kept, followed by 4 jittered copies

def augment_pack_fold(X_arr, y_arr, replicas=4, sigma=0.11, seed=SEED):
    rng = np.random.default_rng(seed)
    xs, ys = [X_arr], [y_arr]
    for _ in range(replicas):
        noise = rng.normal(0.0, sigma, size=X_arr.shape).astype(np.float32)
        xs.append(X_arr + noise)
        ys.append(y_arr)
    return np.vstack(xs), np.concatenate(ys)

X_tr, y_tr = augment_pack_fold(X_train, y_train)
print(f"Original Train: {len(X_train)} | Augmented Train: {len(X_tr)} | Validation: {len(X_val)}")

tr_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).unsqueeze(1)),
    batch_size=14,
    shuffle=True
)
va_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).unsqueeze(1)),
    batch_size=len(X_val),
    shuffle=False
)

# Neural network for battery thermal alert prediction
class BatteryRiskNet(nn.Module):
    def __init__(self, d_in=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 32),
            nn.Tanh(),
            nn.Dropout(0.30),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x)

model = BatteryRiskNet(X.shape[1]).to(device)
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=2.5e-3, weight_decay=1.5e-2)

# Training with early stopping
max_epochs, patience, min_delta = 350, 28, 1e-4
best_val, best_sd, wait = float("inf"), None, 0
hist = {"tr": [], "va": [], "frob": []}

for ep in range(1, max_epochs + 1):
    model.train()
    tr_sum = 0.0

    for xb, yb in tr_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        opt.step()
        tr_sum += loss.item() * xb.size(0)

    tr_loss = tr_sum / len(tr_loader.dataset)

    # Check validation loss after each epoch
    model.eval()
    with torch.no_grad():
        vx, vy = next(iter(va_loader))
        va_loss = loss_fn(model(vx.to(device)), vy.to(device)).item()

    # Sum of Frobenius norms for all weight matrices
    frob = sum(
        torch.norm(param, p="fro").item()
        for name, param in model.named_parameters()
        if "weight" in name
    )

    hist["tr"].append(tr_loss)
    hist["va"].append(va_loss)
    hist["frob"].append(frob)

    # Save the model weights whenever validation loss improves
    if va_loss < best_val - min_delta:
        best_val = va_loss
        best_sd = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print(f"Early stopping at epoch {ep}")
            break

# Restore the best model weights
if best_sd is not None:
    model.load_state_dict(best_sd)

print(f"Training finished | Best Validation Loss: {best_val:.4f}")

# Create folders for saving the model and plots
model_dir = BASE_DIR / "battery_capstone_outputs" / "model"
plot_dir = BASE_DIR / "battery_capstone_outputs" / "plots"
model_dir.mkdir(parents=True, exist_ok=True)
plot_dir.mkdir(parents=True, exist_ok=True)

# Save trained model weights and scaler
# The scaler is needed to transform new data in the same way as training data.
torch.save(model.state_dict(), model_dir / "battery_risk_model.pth")
with open(model_dir / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print(f"Model and scaler saved in: {model_dir}")

# Plot and save training/validation loss
plt.figure(figsize=(7, 4))
plt.plot(hist["tr"], label="Train Loss")
plt.plot(hist["va"], label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("BCE Loss")
plt.legend()
plt.tight_layout()
plt.savefig(plot_dir / "training_validation_loss.png", dpi=300)
plt.close()

# Plot and save Frobenius norm
plt.figure(figsize=(7, 4))
plt.plot(hist["frob"], label="Frobenius Norm")
plt.title("Weight Frobenius Norm")
plt.xlabel("Epoch")
plt.ylabel("Frobenius Norm")
plt.legend()
plt.tight_layout()
plt.savefig(plot_dir / "frobenius_norm.png", dpi=300)
plt.close()

# Evaluate the best model on validation data
model.eval()
with torch.no_grad():
    probs = torch.sigmoid(
        model(torch.from_numpy(X_val).to(device))
    ).cpu().numpy().ravel()

print(f"\nValidation ROC-AUC: {roc_auc_score(y_val, probs):.4f}")
for t in [0.3, 0.5, 0.7]:
    preds = (probs >= t).astype(int)
    print(f"Threshold = {t:.1f} | Accuracy = {accuracy_score(y_val, preds):.2%}")

# Confusion matrix at threshold 0.5
final_preds = (probs >= 0.5).astype(int)
cm = confusion_matrix(y_val, final_preds)
plt.figure(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Nominal (0)", "Alert (1)"],
    yticklabels=["Nominal (0)", "Alert (1)"]
)
plt.title("Confusion Matrix (Threshold = 0.5)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(plot_dir / "confusion_matrix.png", dpi=300)
plt.close()

# Predict the provided unseen battery-pack probe
probe = np.array([[4.24, 14.5, 38.0, 1.4, 88.0, 2.1]], dtype=np.float32)
probe_scaled = scaler.transform(probe).astype(np.float32)
with torch.no_grad():
    p_alert = torch.sigmoid(
        model(torch.from_numpy(probe_scaled).to(device))
    ).item()

print(f"\nProbe Thermal Alert Probability: {p_alert:.2%}")
print(f"Probe Prediction: {'ALERT' if p_alert >= 0.5 else 'NOMINAL'}")
print(f"\nAll plots saved in: {plot_dir}")
