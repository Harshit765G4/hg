import copy
from turtle import forward
from altair import param
from glm import float32
from lightgbm import train
from networkx import to_edgelist
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import optimize
import seaborn as sns 
import torch
import torch.nn as nn
import torch.signal
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on Device: {device}")

df = pd.read_csv(r"C:\Users\Hey_Nerd\Desktop\MLCDAC\O10_cdac_DL_23_nov_2026\self\DNN_LAB_Practice\cloud_sla_breaches.csv")
X = df.drop(columns=["sla_breached"]).to_numpy(dtype=np.float32)
y = df["sla_breached"].to_numpy(dtype=np.float32)

X_train_raw, X_val_raw, y_train, y_val = train_test_split(
    X, y, random_state=SEED, test_size=0.24, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
X_val = scaler.transform(X_val_raw).astype(np.float32)

def augment_train_data(X_arr, y_arr, copies=3, noise_std=0.10, seed=SEED):
    rng = np.random.default_rng(seed)
    X_list = [X_arr]
    y_list = [y_arr]
    for _ in range(copies):
        noise = rng.normal(loc=0.0, scale=noise_std, size=X_arr.shape).astype(np.float32)
        X_list.append(X_arr + noise)
        y_list.append(y_arr)
    return np.vstack(X_list), np.concatenate(y_list)

X_train_aug, y_train_aug = augment_train_data(X_train, y_train)
print(f"Original Train: {len(X_train)} | Augmented Train: {len(X_train_aug)} | Val: {len(X_val)}")

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_train_aug), torch.from_numpy(y_train_aug).unsqueeze(1)),
    batch_size=16,
    shuffle=True,
)

val_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).unsqueeze(1)),
    batch_size=len(X_val),
    shuffle=False,
)


class SlaBreachNet(nn.Module):
    def __init__(self, in_features=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 24),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(24, 12),
            nn.Tanh(),
            nn.Dropout(0.15),
            nn.Linear(12, 1)
        )
        
    def forward(self, x):
        return self.net(x)
    
model = SlaBreachNet(in_features=X.shape[1]).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.004, weight_decay=1e-2)

epochs, patience = 300, 25
best_loss = float("inf")
best_state = None
stale = 0
history = {"train_loss": [], "val_loss": [], "frob_norm": []}

for epoch in range(1, epochs + 1):
    model.train()
    train_loss_sum = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        train_loss_sum += loss.item() * xb.size(0)
        
    train_loss = train_loss_sum / len(train_loader.dataset)
    model.eval()
    with torch.no_grad():
        vx, vy = next(iter(val_loader))
        val_loss = criterion(model(vx.to(device)), vy.to(device)).item()
        
    frob = sum(torch.norm(param, p="fro").item() for name, param in model.named_parameters() if "weight" in name)
    
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["frob_norm"].append(frob)
    
    if val_loss < best_loss - 1e-4:
        best_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        stale = 0
    else:
        stale += 1 
        if stale >= patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break
        
if best_state is not None:
    model.load_state_dict(best_state)
print(f"Best val Loss: {best_loss:.4f}")
 
 
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history["train_loss"], label="Train")
ax1.plot(history["val_loss"], label="Val")
ax1.set_title("BCE Loss vs Epoch")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()

ax2.plot(history["frob_norm"], color="purple", label="Frobenius Norm")
ax2.set_title("Weight Frobenius Norm")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Frobenius Norm")
ax2.legend()
plt.tight_layout()
plt.show()

model.eval()
with torch.no_grad():
    val_probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()
    
print(f"ROC-AUC: {roc_auc_score(y_val, val_probs):.4f}")
for thresh in [0.3, 0.5, 0.7]:
    preds = (val_probs >= thresh).astype(int)
    print(f"Threshold {thresh:.1f} -> Accuracy: {accuracy_score(y_val, preds):.2%}")
    
cm = confusion_matrix(y_val, (val_probs >= 0.5).astype(int))
plt.figure(figsize=(4.5, 3.8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy (0)", "Breach (1)"],
    yticklabels=["Healthy (0)", "Breach (1)"]
)
plt.title("Confusion matrix (Threshold = 0.5)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

unseen_window = np.array([[78.0, 460.0, 2.8, 64.0, 130.0, 0.6]], dtype=np.float32)
unseen_scaled = scaler.transform(unseen_window).astype(np.float32)
with torch.no_grad():
    breach_prob = torch.sigmoid(model(torch.from_numpy(unseen_scaled).to(device))).item()
print(f"Unseen Window Breach Probability: {breach_prob:.2%} -> {'BREACH' if breach_prob >= 0.5 else 'HEALTHY'}")