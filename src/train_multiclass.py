 
import sys
import json
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import mlflow
import mlflow.pytorch

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "multiclass_data.npz"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "netguard_multiclass_model.pth"
HISTORY_PATH = REPORT_DIR / "multiclass_training_history.csv"
REPORT_PATH = REPORT_DIR / "multiclass_evaluation_report.txt"
MATRIX_PATH = REPORT_DIR / "multiclass_confusion_matrix.png"
CONFIG_PATH = REPORT_DIR / "multiclass_training_config.json"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Training settings
EPOCHS = 20
BATCH_SIZE = 1024
LEARNING_RATE = 0.001
PATIENCE = 5

DEVICE = torch.device("cpu")

NUM_CLASSES = 8

# MLflow configuration
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"

mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
mlflow.set_experiment("NetGuard AI - Multiclass Classification")


# ============================================================
# 2. IMPORT MODEL
# ============================================================

sys.path.append(str(PROJECT_ROOT))

from src.model_multiclass import NetGuardMulticlass


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("=" * 65)
print("NETGUARD AI - MULTICLASS MODEL TRAINING")
print("=" * 65)

print("\nLoading multiclass dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Multiclass dataset not found: {DATA_PATH}"
    )

data = np.load(DATA_PATH, allow_pickle=False)

X_train = data["X_train"].astype(np.float32)
X_val = data["X_val"].astype(np.float32)
X_test = data["X_test"].astype(np.float32)

y_train = data["y_train"].astype(np.int64)
y_val = data["y_val"].astype(np.int64)
y_test = data["y_test"].astype(np.int64)

class_names = data["class_names"].tolist()

if len(class_names) != NUM_CLASSES:
    raise ValueError(
        f"Expected {NUM_CLASSES} classes, found {len(class_names)}"
    )

print("\nDataset loaded successfully!")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\nClasses:")
for index, name in enumerate(class_names):
    print(f"{index}: {name}")


# ============================================================
# 4. CALCULATE CLASS WEIGHTS
# ============================================================

print("\nCalculating class weights...")

class_counts = np.bincount(y_train, minlength=NUM_CLASSES)

if np.any(class_counts == 0):
    raise ValueError("At least one class has no training samples.")

# Square-root inverse-frequency weighting
class_weights = np.sqrt(
    len(y_train) / (NUM_CLASSES * class_counts)
)

# Normalize weights so their average is 1
class_weights = class_weights / class_weights.mean()

class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32
)

print("\nTraining class distribution and weights:")

for index, name in enumerate(class_names):
    print(
        f"{name:15} "
        f"Samples: {class_counts[index]:6} "
        f"Weight: {class_weights[index]:.4f}"
    )


# ============================================================
# 5. PREPARE PYTORCH DATA
# ============================================================

print("\nPreparing PyTorch datasets...")

train_dataset = TensorDataset(
    torch.from_numpy(X_train),
    torch.from_numpy(y_train)
)

val_dataset = TensorDataset(
    torch.from_numpy(X_val),
    torch.from_numpy(y_val)
)

test_dataset = TensorDataset(
    torch.from_numpy(X_test),
    torch.from_numpy(y_test)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# 6. INITIALIZE MODEL
# ============================================================

print("\nInitializing neural network...")

model = NetGuardMulticlass(
    input_features=X_train.shape[1],
    num_classes=NUM_CLASSES
).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights_tensor.to(DEVICE)
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print(model)


# ============================================================
# 7. TRAINING
# ============================================================

print("\nStarting training...")

history = []

best_val_loss = float("inf")
best_model_state = None
epochs_without_improvement = 0

with mlflow.start_run(run_name="multiclass_baseline"):

    # Log parameters
    mlflow.log_params({
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "architecture": "70-128-64-8",
        "num_classes": NUM_CLASSES,
        "early_stopping_patience": PATIENCE,
        "class_weighting": "square_root_inverse_frequency",
        "device": str(DEVICE)
    })

    for epoch in range(EPOCHS):

        # ----------------------------------------------------
        # TRAINING MODE
        # ----------------------------------------------------

        model.train()

        train_loss = 0.0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(batch_X)

            loss = criterion(outputs, batch_y)

            loss.backward()

            optimizer.step()

            train_loss += loss.item() * batch_X.size(0)

        train_loss /= len(train_dataset)

        # ----------------------------------------------------
        # VALIDATION MODE
        # ----------------------------------------------------

        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for batch_X, batch_y in val_loader:

                batch_X = batch_X.to(DEVICE)
                batch_y = batch_y.to(DEVICE)

                outputs = model(batch_X)

                loss = criterion(outputs, batch_y)

                val_loss += loss.item() * batch_X.size(0)

        val_loss /= len(val_dataset)

        # Save epoch history
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        # Log losses in MLflow
        mlflow.log_metric(
            "train_loss",
            train_loss,
            step=epoch + 1
        )

        mlflow.log_metric(
            "val_loss",
            val_loss,
            step=epoch + 1
        )

        print(
            f"Epoch [{epoch + 1:02}/{EPOCHS}] "
            f"Train Loss: {train_loss:.5f} "
            f"Validation Loss: {val_loss:.5f}"
        )

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_model_state = copy.deepcopy(model.state_dict())

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered!")

            break

    # Restore the best model
    if best_model_state is None:
        raise RuntimeError("Training did not produce a valid model.")

    model.load_state_dict(best_model_state)

    print("\nBest validation loss:", best_val_loss)

    # Save training history
    history_df = pd.DataFrame(history)

    history_df.to_csv(HISTORY_PATH, index=False)

    # Save model checkpoint
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_features": X_train.shape[1],
        "num_classes": NUM_CLASSES,
        "class_names": class_names
    }, MODEL_PATH)

    # ========================================================
    # 8. TEST EVALUATION
    # ========================================================

    print("\nEvaluating model on test dataset...")

    model.eval()

    all_predictions = []
    all_actuals = []

    with torch.no_grad():

        for batch_X, batch_y in test_loader:

            batch_X = batch_X.to(DEVICE)

            outputs = model(batch_X)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_actuals.extend(
                batch_y.numpy()
            )

    all_predictions = np.array(all_predictions)
    all_actuals = np.array(all_actuals)

    accuracy = accuracy_score(
        all_actuals,
        all_predictions
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_actuals,
        all_predictions,
        labels=np.arange(NUM_CLASSES),
        average="macro",
        zero_division=0
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            all_actuals,
            all_predictions,
            labels=np.arange(NUM_CLASSES),
            average="weighted",
            zero_division=0
        )
    )

    # Classification report
    report = classification_report(
        all_actuals,
        all_predictions,
        labels=np.arange(NUM_CLASSES),
        target_names=class_names,
        zero_division=0,
        digits=4
    )

    matrix = confusion_matrix(
        all_actuals,
        all_predictions,
        labels=np.arange(NUM_CLASSES)
    )

    # Print results
    print("\n" + "=" * 65)
    print("MULTICLASS TEST RESULTS")
    print("=" * 65)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro Precision:   {precision:.4f}")
    print(f"Macro Recall:      {recall:.4f}")
    print(f"Macro F1:          {f1:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")

    print("\nClassification Report:")
    print(report)

    # Save report
    with open(REPORT_PATH, "w", encoding="utf-8") as file:

        file.write("NETGUARD AI - MULTICLASS EVALUATION\n\n")

        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(f"Macro Precision: {precision:.4f}\n")
        file.write(f"Macro Recall: {recall:.4f}\n")
        file.write(f"Macro F1: {f1:.4f}\n")
        file.write(f"Weighted F1: {weighted_f1:.4f}\n\n")

        file.write("Classification Report:\n")
        file.write(report)

        file.write("\nConfusion Matrix:\n")
        file.write(np.array2string(matrix))

    # Save confusion matrix image
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d"
    )

    plt.title("NetGuard AI - Multiclass Confusion Matrix")
    plt.tight_layout()
    plt.savefig(MATRIX_PATH, dpi=200)
    plt.close(fig)

    # Log test metrics
    mlflow.log_metrics({
        "test_accuracy": accuracy,
        "test_macro_precision": precision,
        "test_macro_recall": recall,
        "test_macro_f1": f1,
        "test_weighted_f1": weighted_f1
    })

    # Log per-class F1
    class_report = classification_report(
        all_actuals,
        all_predictions,
        labels=np.arange(NUM_CLASSES),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    for class_name in class_names:

        mlflow.log_metric(
            f"f1_{class_name.lower().replace(' ', '_')}",
            class_report[class_name]["f1-score"]
        )

    # Save and log configuration
    config = {
        "epochs_requested": EPOCHS,
        "epochs_completed": len(history),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "class_weighting": "square_root_inverse_frequency",
        "class_names": class_names,
        "class_weights": class_weights.tolist(),
        "best_validation_loss": best_val_loss
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    # Log artifacts
    mlflow.log_artifact(str(HISTORY_PATH))
    mlflow.log_artifact(str(REPORT_PATH))
    mlflow.log_artifact(str(MATRIX_PATH))
    mlflow.log_artifact(str(CONFIG_PATH))
    mlflow.log_artifact(str(MODEL_PATH))

    # Log PyTorch model
    input_example = X_train[:5].astype(np.float32)

    mlflow.pytorch.log_model(
        pytorch_model=model,
        name="netguard_multiclass_model",
        input_example=input_example
    )


# ============================================================
# 9. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("MULTICLASS TRAINING COMPLETED!")
print("=" * 65)

print("\nSaved files:")
print("Model:", MODEL_PATH)
print("History:", HISTORY_PATH)
print("Report:", REPORT_PATH)
print("Confusion Matrix:", MATRIX_PATH)
print("Configuration:", CONFIG_PATH)

print("\nMLflow experiment:")
print("NetGuard AI - Multiclass Classification")

print("\nAll done!")
