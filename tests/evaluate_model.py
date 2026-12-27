
# ============================================================
# NETGUARD AI
# PHASE 4: MODEL EVALUATION
# ============================================================

import   sys
import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model import NetGuardMLP


DATA_FILE = PROJECT_ROOT / "data" / "processed" / "network_data.npz"

MODEL_FILE = PROJECT_ROOT / "models" / "netguard_model.pth"

REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. CHECK FILES
# ------------------------------------------------------------

if not DATA_FILE.exists():
    raise FileNotFoundError("Processed dataset not found!")

if not MODEL_FILE.exists():
    raise FileNotFoundError("Trained model not found! Run src/train.py first.")


# ------------------------------------------------------------
# 3. LOAD TEST DATA
# ------------------------------------------------------------

data = np.load(DATA_FILE)

X_test = data["X_test"]
y_test = data["y_test"]

print("=" * 55)
print("NETGUARD AI - MODEL EVALUATION")
print("=" * 55)

print("\nTest data loaded successfully!")

print("Test features:", X_test.shape)
print("Test labels:", y_test.shape)


# ------------------------------------------------------------
# 4. LOAD TRAINED MODEL
# ------------------------------------------------------------

checkpoint = torch.load(
    MODEL_FILE,
    map_location="cpu",
    weights_only=True
)

input_features = checkpoint["input_features"]

model = NetGuardMLP(
    input_features=input_features
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("\nTrained model loaded successfully!")

print("Best training epoch:", checkpoint["epoch"])


# ------------------------------------------------------------
# 5. CONVERT TEST DATA INTO TENSORS
# ------------------------------------------------------------

X_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)


# ------------------------------------------------------------
# 6. MAKE PREDICTIONS
# ------------------------------------------------------------

with torch.no_grad():

    logits = model(X_tensor)

    probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities >= 0.5
    ).int()


y_pred = predictions.numpy().flatten()

y_true = np.asarray(y_test).flatten()


# ------------------------------------------------------------
# 7. CALCULATE EVALUATION METRICS
# ------------------------------------------------------------

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)


print("\nEVALUATION METRICS")

print("=" * 45)

print(f"Accuracy : {accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall   : {recall:.4f}")

print(f"F1-score : {f1:.4f}")


# ------------------------------------------------------------
# 8. CONFUSION MATRIX
# ------------------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print("\nCONFUSION MATRIX")

print("=" * 45)

print(cm)


display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["BENIGN", "ATTACK"]
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("NetGuard AI - Confusion Matrix")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "confusion_matrix.png"
)

plt.close()


# ------------------------------------------------------------
# 9. ANALYZE FALSE POSITIVES AND FALSE NEGATIVES
# ------------------------------------------------------------

tn, fp, fn, tp = cm.ravel()

print("\nERROR ANALYSIS")

print("=" * 45)

print("True Negatives :", tn)

print("False Positives:", fp)

print("False Negatives:", fn)

print("True Positives :", tp)


# ------------------------------------------------------------
# 10. CLASSIFICATION REPORT
# ------------------------------------------------------------

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["BENIGN", "ATTACK"],
    zero_division=0
)

print("\nCLASSIFICATION REPORT")

print(report)


# ------------------------------------------------------------
# 11. SAVE PERFORMANCE REPORT
# ------------------------------------------------------------

report_file = REPORT_DIR / "evaluation_report.txt"

with open(report_file, "w") as file:

    file.write("NETGUARD AI - EVALUATION REPORT\n")

    file.write("=" * 45 + "\n\n")

    file.write(f"Accuracy : {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall   : {recall:.4f}\n")
    file.write(f"F1-score : {f1:.4f}\n\n")

    file.write("CONFUSION MATRIX\n")

    file.write(str(cm))

    file.write("\n\nERROR ANALYSIS\n")

    file.write(f"True Negatives : {tn}\n")
    file.write(f"False Positives: {fp}\n")
    file.write(f"False Negatives: {fn}\n")
    file.write(f"True Positives : {tp}\n\n")

    file.write("CLASSIFICATION REPORT\n")

    file.write(report)


print("\nEvaluation completed!")

print("Confusion matrix saved.")

print("Performance report saved.")

print("\nCheck the reports folder.")
