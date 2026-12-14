import copy
from turtle import forward
from narwhals import col
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, max_error, roc_auc_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = pd.read_csv(r"self\DNN_LAB_Practice\grid_sag_events.csv")
X = df.drop(columns=["sag_event"]).to_numpy(dtype=np.float32)
y = df["sag_event"].to_numpy(dtype=np.float32)

X_tr_raw, X_va_raw, y_train, y_val = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=SEED
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_tr_raw).astype(np.float32)
X_val = scaler.transform(X_va_raw).astype(np.float32)

def jitter_fold(X_arr, y_arr, replicas=4, sigma = 0.09, seed=SEED):
    rng = np.random.default_rng(seed)
    xs, ys = [X_arr], [y_arr]
    for _ in range(replicas):
        xs.append(X_arr + rng.normal(0.0, sigma, size=X_arr.shape).astype(np.float32))
        ys.append(y_arr)
    return np.vstack(xs), np.concatenate(ys)

X_tr, y_tr = jitter_fold(X_train, y_train)
tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).unsqueeze(1)), batch_size=12, shuffle=True)

va_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).unsqueeze(1)), batch_size=len(X_val), shuffle=False)

class GridSagNet(nn.Module):
    def __init__(self, d_in = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 36),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(36,18),
            nn.Tanh(),
            nn.Dropout(0.20),
            nn.Linear(18,1),
        )
    
    def forward(self, x):
        return self.net(x)
    
model = GridSagNet(X.shape[1]).to(device)
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=2e-2)

max_epochs, patience, min_delta = 350, 30, 1e-4
best_val, best_sd, wait = float("inf"), None, 0
hist = {"tr": [], "va": [], "frob": []}

for ep in range(1, max_epochs + 1):
    model.train()
    tr_sum = 0.0
    for xb, yb in tr_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        tr_sum += loss.item() * xb.size(0)
    tr_loss = tr_sum / len(tr_loader.dataset)
    
    model.eval()
    with torch.no_grad():
        vx, vy = next(iter(va_loader))
        va_loss = loss_fn(model(vx.to(device)), vy.to(device)).item()
        
    frob = sum(torch.norm(p, p="fro").item() for n, p in model.named_parameters() if "weight" in n)
    hist["tr"].append(tr_loss)
    hist["va"].append(va_loss)
    hist["frob"].append(frob)
    
    if va_loss < best_val - min_delta:
        best_val = va_loss
        best_sd = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print(f"Stopped at epoch {ep}")
            break

if best_sd is not None:
    model.load_state_dict(best_sd)
print(f"Best_val={best_val:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(hist["tr"], label="train")
ax1.plot(hist["va"], label="val")
ax1.set_title("BCE Loss")
ax1.legend()
ax2.plot(hist["frob"], color="teal", label="frob")
ax2.set_title("Weight Frobenius Norm")
ax2.legend()
plt.tight_layout()
plt.show()

model.eval()
with torch.no_grad():
    probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()
    
print(f"ROC-AUC: {roc_auc_score(y_val, probs):.4f}")
for t in [0.25, 0.5, 0.75]:
    print(f"thr={t:.2f} acc={accuracy_score(y_val, (probs >= t).astype(int)):.2%}")
    
cm = confusion_matrix(y_val, (probs >= 0.5).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["0", "1"], yticklabels=["0", "1"])
plt.title("Confusion Matrix (thr=0.5)")
plt.xlabel("Pred")
plt.ylabel("True")
plt.tight_layout()
plt.show()

probe = scaler.transform(np.array([[0.91, 6.2, 3.8, 142.0, 0.86, 79.0]], dtype=np.float32)).astype(np.float32)
with torch.no_grad():
    p_sag = torch.sigmoid(model(torch.from_numpy(probe).to(device))).item()
print(f"Probe p(sag)= {p_sag:.2%} -> {int(p_sag >= 0.5)}")