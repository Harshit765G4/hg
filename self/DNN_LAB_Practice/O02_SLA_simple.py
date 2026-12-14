import os
import copy
import pickle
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

# Set random seed
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on Device: {device}")

# Create folders to save the model and plots
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "sla_capstone_outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "model")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# Read the dataset (keep the CSV in the same folder as this Python file)
df = pd.read_csv(os.path.join(BASE_DIR, "cloud_sla_breaches.csv"))
print(f"Dataset Shape: {df.shape}")
print(df.head())

X = df.drop(columns=["sla_breached"]).to_numpy(dtype=np.float32)
y = df["sla_breached"].to_numpy(dtype=np.float32)

# Split the data into training and validation sets
X_train_raw, X_val_raw, y_train, y_val = train_test_split(
    X, y, test_size=0.24, stratify=y, random_state=SEED
)

# Fit the scaler only on training data to avoid data leakage
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
X_val = scaler.transform(X_val_raw).astype(np.float32)

# Apply Gaussian noise to the training data only
def augment_train_data(X_data, y_data, copies=3, noise_std=0.10):
    rng = np.random.default_rng(SEED)
    X_list = [X_data]
    y_list = [y_data]

    for _ in range(copies):
        noise = rng.normal(loc=0.0, scale=noise_std, size=X_data.shape).astype(np.float32)
        X_list.append(X_data + noise)
        y_list.append(y_data)

    return np.vstack(X_list), np.concatenate(y_list)

X_train_aug, y_train_aug = augment_train_data(X_train, y_train)
print(f"Original Train: {len(X_train)} | Augmented Train: {len(X_train_aug)} | Validation: {len(X_val)}")

# Convert the data into PyTorch DataLoaders
train_dataset = TensorDataset(
    torch.from_numpy(X_train_aug),
    torch.from_numpy(y_train_aug).unsqueeze(1)
)
val_dataset = TensorDataset(
    torch.from_numpy(X_val),
    torch.from_numpy(y_val).unsqueeze(1)
)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False)

# Build the neural network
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
print(model)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.004, weight_decay=1e-2)

# Train the model with early stopping
epochs = 300
patience = 25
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
        for vx, vy in val_loader:
            vx, vy = vx.to(device), vy.to(device)
            val_logits = model(vx)
            val_loss = criterion(val_logits, vy).item()

    # Calculate the total Frobenius norm of the weight tensors
    frob = sum(
        torch.norm(param, p="fro").item()
        for name, param in model.named_parameters()
        if "weight" in name
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["frob_norm"].append(frob)

    # Keep the model weights that give the lowest validation loss
    if val_loss < best_loss - 1e-4:
        best_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        stale = 0
    else:
        stale += 1
        if stale >= patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break

# Restore the best model weights
if best_state is not None:
    model.load_state_dict(best_state)

print(f"Training finished | Best Validation Loss: {best_loss:.4f}")

# Save the trained model and scaler
model_path = os.path.join(MODEL_DIR, "sla_breach_model.pth")
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
torch.save(model.state_dict(), model_path)
with open(scaler_path, "wb") as file:
    pickle.dump(scaler, file)

print(f"Model saved to: {model_path}")
print(f"Scaler saved to: {scaler_path}")

# Plot training and validation loss
plt.figure(figsize=(7, 4))
plt.plot(history["train_loss"], label="Train Loss")
plt.plot(history["val_loss"], label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "training_validation_loss.png"), dpi=300)
plt.show()
plt.close()

# Plot Frobenius norm
plt.figure(figsize=(7, 4))
plt.plot(history["frob_norm"], color="purple", label="Frobenius Norm")
plt.title("Weight Frobenius Norm")
plt.xlabel("Epoch")
plt.ylabel("Frobenius Norm")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "frobenius_norm.png"), dpi=300)
plt.show()
plt.close()

# Evaluate the model on validation data
model.eval()
with torch.no_grad():
    val_tensor = torch.from_numpy(X_val).to(device)
    val_probs = torch.sigmoid(model(val_tensor)).cpu().numpy().ravel()

print(f"ROC-AUC: {roc_auc_score(y_val, val_probs):.4f}")

# Check accuracy using different thresholds
for thresh in [0.3, 0.5, 0.7]:
    preds = (val_probs >= thresh).astype(int)
    acc = accuracy_score(y_val, preds)
    print(f"Threshold {thresh:.1f} -> Validation Accuracy: {acc:.2%}")

# Plot confusion matrix at threshold 0.5
final_preds = (val_probs >= 0.5).astype(int)
cm = confusion_matrix(y_val, final_preds, labels=[0, 1])

plt.figure(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy (0)", "Breach (1)"],
    yticklabels=["Healthy (0)", "Breach (1)"]
)
plt.title("Confusion Matrix (Threshold = 0.5)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "confusion_matrix.png"), dpi=300)
plt.show()
plt.close()

# Predict SLA breach for the unseen service window
unseen_window = np.array([[78.0, 460.0, 2.8, 64.0, 130.0, 0.6]], dtype=np.float32)
unseen_scaled = scaler.transform(unseen_window).astype(np.float32)

with torch.no_grad():
    breach_prob = torch.sigmoid(
        model(torch.from_numpy(unseen_scaled).to(device))
    ).item()

print(
    f"Unseen Window Breach Probability: {breach_prob:.2%} -> "
    f"{'BREACH' if breach_prob >= 0.5 else 'HEALTHY'}"
)

print(f"All plots saved in: {PLOT_DIR}")
