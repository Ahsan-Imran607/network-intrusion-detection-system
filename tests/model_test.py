
# ============================================================
# NETGUARD AI
# PHASE 3: REAL DATA FORWARD PASS TEST
# ============================================================

import   sys
import numpy as np
import torch

from pathlib import Path


# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SRC_FOLDER = PROJECT_ROOT / "src"

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "network_data.npz"
)

# Allow Python to find model.py inside src/
sys.path.insert(0, str(SRC_FOLDER))

from model import NetGuardMLP


# ------------------------------------------------------------
# 2. CHECK DATASET
# ------------------------------------------------------------

if not DATA_FILE.exists():

    raise FileNotFoundError(
        "Processed dataset not found! "
        "Complete Phase 2 first."
    )


# ------------------------------------------------------------
# 3. LOAD PROCESSED DATA
# ------------------------------------------------------------

data = np.load(DATA_FILE)

X_train = data["X_train"]
y_train = data["y_train"]

print("Dataset loaded successfully!")

print("Training features shape:", X_train.shape)

print("Training labels shape:", y_train.shape)


# ------------------------------------------------------------
# 4. CONVERT DATA INTO PYTORCH TENSORS
# ------------------------------------------------------------

sample_features = X_train[:8]

sample_labels = y_train[:8]

X_tensor = torch.tensor(
    sample_features,
    dtype=torch.float32
)

y_tensor = torch.tensor(
    sample_labels,
    dtype=torch.float32
).view(-1, 1)

print("\nPyTorch tensor conversion successful!")

print("Input tensor shape:", X_tensor.shape)

print("Label tensor shape:", y_tensor.shape)


# ------------------------------------------------------------
# 5. CREATE NEURAL NETWORK
# ------------------------------------------------------------

input_features = X_train.shape[1]

model = NetGuardMLP(
    input_features=input_features
)

print("\nModel created successfully!")

print(model)


# ------------------------------------------------------------
# 6. FORWARD PROPAGATION
# ------------------------------------------------------------

model.eval()

with torch.no_grad():

    logits = model(X_tensor)

    probabilities = torch.sigmoid(logits)


# ------------------------------------------------------------
# 7. DISPLAY PREDICTIONS
# ------------------------------------------------------------

predictions = (
    probabilities >= 0.5
).int()

print("\nFORWARD PASS RESULTS")

print("=" * 45)

print("Output logits:")
print(logits)

print("\nPredicted probabilities:")
print(probabilities)

print("\nPredicted classes:")
print(predictions)

print("\nActual classes:")
print(y_tensor.int())


# ------------------------------------------------------------
# 8. VERIFY OUTPUT
# ------------------------------------------------------------

assert logits.shape == (8, 1)

assert torch.all(probabilities >= 0)

assert torch.all(probabilities <= 1)

print("\nForward pass successful!")

print("The neural network accepts our real data.")

print("Output shape is correct.")

print("Predicted probabilities are valid.")

print("\nPhase 3 model testing completed!")
