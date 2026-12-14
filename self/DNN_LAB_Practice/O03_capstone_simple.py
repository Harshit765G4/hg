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

# --------------------------------------------------
# 1. Set seed and device
# --------------------------------------------------
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on Device: {device}")

# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------
# This reads the CSV from the same folder as this Python file.
base_dir = Path(__file__).resolve().parent
csv_path = base_dir / "grid_sag_events.csv"

if not csv_path.exists():
    raise FileNotFoundError(f"Dataset not found: {csv_path}")

df = pd.read_csv(csv_path)
print(f"Dataset Shape: {df.shape}")
print(df.head())

X = df.drop(columns=["sag_event"]).to_numpy(dtype=np.float32)
y = df["sag_event"].to_numpy(dtype=np.float32)

# --------------------------------------------------
# 3. Train-validation split and scaling
# --------------------------------------------------
X_tr_raw, X_va_raw, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=SEED
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_tr_raw).astype(np.float32)
X_val = scaler.transform(X_va_raw).astype(np.float32)

print(f"Training Size: {len(X_train)} | Validation Size: {len(X_val)}")

# --------------------------------------------------
# 4. Gaussian jitter augmentation (training data only)
# --------------------------------------------------
def jitter_fold(X_arr, y_arr, replicas=4, sigma=0.09, seed=SEED):
    rng = np.random.default_rng(seed)
    xs, ys = [X_arr], [y_arr]

    for _ in range(replicas):
        noise = rng.normal(0.0, sigma, size=X_arr.shape).astype(np.float32)
        xs.append(X_arr + noise)
        ys.append(y_arr)

    return np.vstack(xs), np.concatenate(ys)


X_tr, y_tr = jitter_fold(X_train, y_train, replicas=4, sigma=0.09)
print(f"Original Train: {len(X_train)} | Augmented Train: {len(X_tr)}")

tr_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(X_tr),
        torch.from_numpy(y_tr).unsqueeze(1)
    ),
    batch_size=12,
    shuffle=True
)

va_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val).unsqueeze(1)
    ),
    batch_size=len(X_val),
    shuffle=False
)

# --------------------------------------------------
# 5. Build neural network
# --------------------------------------------------
class GridSagNet(nn.Module):
    def __init__(self, d_in=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 36),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(36, 18),
            nn.Tanh(),
            nn.Dropout(0.20),
            nn.Linear(18, 1)
        )

    def forward(self, x):
        return self.net(x)  # Raw logits; sigmoid is applied during evaluation.


model = GridSagNet(X.shape[1]).to(device)
print(model)

loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=2e-2)

# --------------------------------------------------
# 6. Train model with early stopping
# --------------------------------------------------
max_epochs, patience, min_delta = 350, 30, 1e-4
best_val, best_sd, wait = float("inf"), None, 0
best_epoch = 0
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

    model.eval()
    with torch.no_grad():
        for vx, vy in va_loader:
            vx, vy = vx.to(device), vy.to(device)
            va_loss = loss_fn(model(vx), vy).item()

    # Sum of Frobenius norms for all weight matrices.
    frob = sum(
        torch.norm(param, p="fro").item()
        for name, param in model.named_parameters()
        if "weight" in name
    )

    hist["tr"].append(tr_loss)
    hist["va"].append(va_loss)
    hist["frob"].append(frob)

    if va_loss < best_val - min_delta:
        best_val = va_loss
        best_sd = copy.deepcopy(model.state_dict())
        best_epoch = ep
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print(f"Early stopping at epoch {ep}")
            break

# Restore the model weights from the epoch with the lowest validation loss.
if best_sd is not None:
    model.load_state_dict(best_sd)

print(f"Best Epoch: {best_epoch} | Best Validation Loss: {best_val:.4f}")

# --------------------------------------------------
# 7. Create folders and save model and scaler
# --------------------------------------------------
output_dir = base_dir / "grid_sag_outputs"
model_dir = output_dir / "model"
plots_dir = output_dir / "plots"

model_dir.mkdir(parents=True, exist_ok=True)
plots_dir.mkdir(parents=True, exist_ok=True)

torch.save(model.state_dict(), model_dir / "grid_sag_model.pth")

with open(model_dir / "scaler.pkl", "wb") as file:
    pickle.dump(scaler, file)

print(f"Model saved in: {model_dir}")

# --------------------------------------------------
# 8. Plot and save training/validation loss
# --------------------------------------------------
plt.figure(figsize=(8, 4))
plt.plot(hist["tr"], label="Train Loss")
plt.plot(hist["va"], label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("BCE Loss")
plt.legend()
plt.tight_layout()
plt.savefig(plots_dir / "training_validation_loss.png", dpi=300)
plt.show()
plt.close()

# --------------------------------------------------
# 9. Plot and save Frobenius norm
# --------------------------------------------------
plt.figure(figsize=(8, 4))
plt.plot(hist["frob"], color="teal", label="Frobenius Norm")
plt.title("Weight Frobenius Norm")
plt.xlabel("Epoch")
plt.ylabel("Frobenius Norm")
plt.legend()
plt.tight_layout()
plt.savefig(plots_dir / "frobenius_norm.png", dpi=300)
plt.show()
plt.close()

# --------------------------------------------------
# 10. Evaluate model
# --------------------------------------------------
model.eval()
with torch.no_grad():
    val_tensor = torch.from_numpy(X_val).to(device)
    probs = torch.sigmoid(model(val_tensor)).cpu().numpy().ravel()

print(f"\nValidation ROC-AUC: {roc_auc_score(y_val, probs):.4f}")

for t in [0.25, 0.5, 0.75]:
    preds = (probs >= t).astype(int)
    print(f"Threshold = {t:.2f} | Accuracy = {accuracy_score(y_val, preds):.2%}")

# Confusion matrix at threshold 0.5.
final_preds = (probs >= 0.5).astype(int)
cm = confusion_matrix(y_val, final_preds)

plt.figure(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal (0)", "Sag (1)"],
    yticklabels=["Normal (0)", "Sag (1)"]
)
plt.title("Confusion Matrix (Threshold = 0.5)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(plots_dir / "confusion_matrix.png", dpi=300)
plt.show()
plt.close()

# --------------------------------------------------
# 11. Predict the unseen probe from the assignment
# --------------------------------------------------
probe = np.array([[0.91, 6.2, 3.8, 142.0, 0.86, 79.0]], dtype=np.float32)
probe_scaled = scaler.transform(probe).astype(np.float32)

with torch.no_grad():
    p_sag = torch.sigmoid(
        model(torch.from_numpy(probe_scaled).to(device))
    ).item()

print(f"\nProbe Probability of Sag: {p_sag:.2%}")
print(f"Probe Prediction: {'SAG EVENT (1)' if p_sag >= 0.5 else 'NORMAL (0)'}")

print(f"\nAll plots saved in: {plots_dir}")
