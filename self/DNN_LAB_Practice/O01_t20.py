from cProfile import label
from calendar import EPOCH
import copy
from copyreg import dispatch_table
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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on Device: {device}")

df = pd.read_csv(r"C:\Users\Hey_Nerd\Desktop\MLCDAC\O10_cdac_DL_23_nov_2026\self\DNN_LAB_Practice\t20_match_outcomes.csv")
print(f"Dataset Shape: {df.shape}")
print(df.head())

X = df.drop(columns=["match_won"]).values.astype(np.float32)
y = df['match_won'].values.astype(np.float32)

X_train_raw, X_val_raw, y_train, y_val = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=SEED
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
X_val = scaler.transform(X_val_raw).astype(np.float32)

def augment_tabular_data(X_data, y_data, copies=4, noise_std=0.12):
    rng = np.random.default_rng(SEED)
    X_list = [X_data]
    y_list = [y_data]
    for _ in range(copies):
        noise = rng.normal(loc=0.0, scale=noise_std, size=X_data.shape).astype(np.float32)
        X_list.append(X_data + noise)
        y_list.append(y_data)
        
    return np.vstack(X_list), np.concatenate(y_list)

X_train_aug, y_train_aug = augment_tabular_data(X_train, y_train, copies=4, noise_std=0.12)
print(f"Original Train size: {len(X_train)} | Augmented Train Size: {len(X_train_aug)}")

train_dataset = TensorDataset(torch.tensor(X_train_aug), torch.tensor(y_train_aug).unsqueeze(1))
val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val).unsqueeze(1))

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False)

class T20OutcomeNet(nn.Module):
    def __init__(self, input_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(16,1)
        )
        
    def forward(self, x):
        return self.net(x)
    
model = T20OutcomeNet(input_dim=6).to(device)
print(model)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-2)

EPOCHS = 300
PATIENCE = 25

best_val_loss = float('inf')
best_weights = None
epochs_no_improve = 0

history = {"train_loss": [], "val_loss": [], "frobenius_norm": []}

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_train_loss = 0.0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        logits = model(batch_X)
        loss = criterion(logits, batch_y)
        
        loss.backward()
        optimizer.step()
        running_train_loss += loss.item() * batch_X.size(0)
        
    avg_train_loss = running_train_loss / len(train_loader.dataset)
    
    
    model.eval()
    with torch.no_grad():
        for val_X, val_y in val_loader:
            val_X, val_y = val_X.to(device), val_y.to(device)
            val_logits = model(val_X)
            avg_val_loss = criterion(val_logits, val_y).item()
    
    frob_norm = sum(torch.norm(p, p='fro').item() for name, p in model.named_parameters() if "weight" in name)
    
    history["train_loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)
    history["frobenius_norm"].append(frob_norm)
    
    if avg_val_loss < best_val_loss - 1e-4:
        best_val_loss = avg_val_loss
        best_weights = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1 
        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

if best_weights is not None:
    model.load_state_dict(best_weights)
print(f"Training finished at epoch {epoch} | Best Validation Loss: {best_val_loss:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(history["train_loss"], label="Train Loss (Augmented)")
axes[0].plot(history["val_loss"], label="Validation Loss")
axes[0].set_title("Binary Cross-Entropy Loss vs. Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(history["frobenius_norm"], color="purple")
axes[1].set_title("Total Weight Frobenius Norm (L2 Regularization)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Frobenius Norm")
plt.tight_layout()
plt.show()

model.eval()
with torch.no_grad():
    val_tensor = torch.tensor(X_val).to(device)
    val_probs = torch.tensor(model(val_tensor)).cpu().numpy().ravel()
    
print(f"Validation ROC-AUC Score: {roc_auc_score(y_val, val_probs):.4f}\n")

for thresh in [0.3, 0.5, 0.7]:
    preds = (val_probs >= thresh).astype(int)
    acc = accuracy_score(y_val, preds)
    print(f"Threshold = {thresh:.1f} | Validation Accuracy = {acc:.2%}")
    
    
final_preds = (val_probs >= 0.5).astype(int)
cm = confusion_matrix(y_val, final_preds)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Loss (0)", "Win (1)"], yticklabels=["Loss (0)", "Win (1)"])
plt.title("Confusion Matrix (Threshold = 0.5)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

unseen_match = np.array([[57.0, 1.0, 8.4, 43.5, 2.3, 0.35]], dtype=np.float32)
unseen_scaled = scaler.transform(unseen_match)

with torch.no_grad():
    win_prob = torch.sigmoid(model(torch.tensor(unseen_scaled).to(device))).item()
    
print(f"Unseen Match Win Probability: {win_prob:.2%} -> Prediction: {'WIN' if win_prob >= 0.5 else 'LOSS'}")