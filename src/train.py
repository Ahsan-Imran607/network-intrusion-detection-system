
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from model import NetGuardMLP


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "network_data.npz"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "netguard_model.pth"

HISTORY_PATH = REPORT_DIR / "training_history.csv"
LOSS_GRAPH_PATH = REPORT_DIR / "training_loss.png"
CONFUSION_MATRIX_PATH = REPORT_DIR / "confusion_matrix.png"
REPORT_PATH = REPORT_DIR / "evaluation_report.txt"

MLFLOW_DB = PROJECT_ROOT / "mlflow.db"

EXPERIMENT_NAME = "NetGuard AI - Intrusion Detection"
RUN_NAME = "baseline_lr_0.001"

EPOCHS = 20
BATCH_SIZE = 1024
LEARNING_RATE = 0.001
PATIENCE = 5

RANDOM_SEED = 42

DEVICE = torch.device("cpu")


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("=" * 60)
print("NETGUARD AI - MLFLOW MODEL TRAINING")
print("=" * 60)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

dataset = np.load(DATA_PATH)

X_train = dataset["X_train"].astype(np.float32)
y_train = dataset["y_train"].astype(np.float32)

X_val = dataset["X_val"].astype(np.float32)
y_val = dataset["y_val"].astype(np.float32)

X_test = dataset["X_test"].astype(np.float32)
y_test = dataset["y_test"].astype(np.float32)

print("\nDataset loaded successfully!")

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)


# ============================================================
# 4. CONVERT DATA INTO PYTORCH TENSORS
# ============================================================

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)


# ============================================================
# 5. CREATE DATALOADERS
# ============================================================

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

val_dataset = TensorDataset(
    X_val_tensor,
    y_val_tensor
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


# ============================================================
# 6. INITIALIZE MODEL
# ============================================================

input_features = X_train.shape[1]

model = NetGuardMLP(input_features).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nModel initialized successfully!")
print("Input features:", input_features)
print("Device:", DEVICE)


# ============================================================
# 7. MLFLOW CONFIGURATION
# ============================================================

mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)

mlflow.set_experiment(EXPERIMENT_NAME)


# ============================================================
# 8. TRAINING AND EXPERIMENT TRACKING
# ============================================================

best_val_loss = float("inf")
epochs_without_improvement = 0

history = []

print("\nMLflow experiment:", EXPERIMENT_NAME)
print("Starting training...\n")

with mlflow.start_run(run_name=RUN_NAME):

    print("MLflow run started!")

    # Log training parameters
    mlflow.log_params({
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss_function": "BCEWithLogitsLoss",
        "hidden_layers": "128, 64",
        "input_features": input_features,
        "patience": PATIENCE,
        "random_seed": RANDOM_SEED,
        "device": str(DEVICE)
    })

    # Training loop
    for epoch in range(EPOCHS):

        # ----------------------------
        # TRAINING
        # ----------------------------

        model.train()

        training_loss = 0.0

        for inputs, labels in train_loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            training_loss += loss.item() * inputs.size(0)

        training_loss /= len(train_dataset)


        # ----------------------------
        # VALIDATION
        # ----------------------------

        model.eval()

        validation_loss = 0.0

        with torch.no_grad():

            for inputs, labels in val_loader:

                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(inputs)

                loss = criterion(outputs, labels)

                validation_loss += loss.item() * inputs.size(0)

        validation_loss /= len(val_dataset)


        # ----------------------------
        # SAVE TRAINING HISTORY
        # ----------------------------

        history.append({
            "epoch": epoch + 1,
            "training_loss": training_loss,
            "validation_loss": validation_loss
        })


        # ----------------------------
        # LOG METRICS TO MLFLOW
        # ----------------------------

        mlflow.log_metrics({
            "training_loss": training_loss,
            "validation_loss": validation_loss
        }, step=epoch + 1)


        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] | "
            f"Training Loss: {training_loss:.6f} | "
            f"Validation Loss: {validation_loss:.6f}"
        )


        # ----------------------------
        # EARLY STOPPING
        # ----------------------------

        if validation_loss < best_val_loss:

            best_val_loss = validation_loss
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print("  Best model saved!")

        else:

            epochs_without_improvement += 1

            if epochs_without_improvement >= PATIENCE:

                print("\nEarly stopping triggered!")
                break


    # ========================================================
    # 9. LOAD BEST MODEL
    # ========================================================

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    print("\nBest model loaded successfully!")


    # ========================================================
    # 10. TEST MODEL
    # ========================================================

    with torch.no_grad():

        test_outputs = model(X_test_tensor.to(DEVICE))

        probabilities = torch.sigmoid(test_outputs)

        predictions = (
            probabilities >= 0.5
        ).int().cpu().numpy().flatten()

    actual = y_test.astype(int)


    # ========================================================
    # 11. CALCULATE PERFORMANCE METRICS
    # ========================================================

    accuracy = accuracy_score(actual, predictions)

    precision = precision_score(
        actual,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predictions,
        zero_division=0
    )

    print("\n" + "=" * 40)
    print("TEST PERFORMANCE")
    print("=" * 40)

    print(f"Accuracy : {accuracy:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall   : {recall:.6f}")
    print(f"F1-score : {f1:.6f}")


    # Log final test metrics
    mlflow.log_metrics({
        "test_accuracy": accuracy,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1_score": f1
    })


    # ========================================================
    # 12. CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(actual, predictions)

    print("\nConfusion Matrix:")
    print(cm)

    plt.figure(figsize=(7, 5))

    plt.imshow(cm, interpolation="nearest")

    plt.title("NetGuard AI - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.xticks([0, 1], ["Benign", "Attack"])
    plt.yticks([0, 1], ["Benign", "Attack"])

    for i in range(2):
        for j in range(2):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(CONFUSION_MATRIX_PATH)

    plt.close()


    # ========================================================
    # 13. SAVE TRAINING HISTORY
    # ========================================================

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        HISTORY_PATH,
        index=False
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        history_df["epoch"],
        history_df["training_loss"],
        label="Training Loss"
    )

    plt.plot(
        history_df["epoch"],
        history_df["validation_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title("Training and Validation Loss")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(LOSS_GRAPH_PATH)

    plt.close()


    # ========================================================
    # 14. SAVE EVALUATION REPORT
    # ========================================================

    report = classification_report(
        actual,
        predictions,
        target_names=["Benign", "Attack"],
        zero_division=0
    )

    report_text = f"""
NETGUARD AI - MODEL EVALUATION REPORT

Model: NetGuardMLP
Dataset: CIC-IDS2017
Task: Binary Classification

Accuracy : {accuracy:.6f}
Precision: {precision:.6f}
Recall   : {recall:.6f}
F1-score : {f1:.6f}

Confusion Matrix:

{cm}

Classification Report:

{report}
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write(report_text)

    print("\nEvaluation report saved!")


    # ========================================================
    # 15. LOG ARTIFACTS TO MLFLOW
    # ========================================================

    print("\nLogging artifacts to MLflow...")

    mlflow.log_artifact(str(HISTORY_PATH))
    mlflow.log_artifact(str(LOSS_GRAPH_PATH))
    mlflow.log_artifact(str(CONFUSION_MATRIX_PATH))
    mlflow.log_artifact(str(REPORT_PATH))
    mlflow.log_artifact(str(MODEL_PATH))

    print("Artifacts logged successfully!")


    # ========================================================
    # 16. LOG PYTORCH MODEL TO MLFLOW
    # ========================================================

    print("\nLogging PyTorch model to MLflow...")

    model.eval()

    # MLflow needs an example input to trace the model.
    # Use five real samples from the training dataset.
    input_example = X_train[:5].astype(np.float32)

    mlflow.pytorch.log_model(
        pytorch_model=model,
        name="netguard_model",
        input_example=input_example
    )

    print("PyTorch model logged successfully!")


    # ========================================================
    # 17. FINISH
    # ========================================================

    print("\n" + "=" * 60)
    print("TRAINING AND MLFLOW LOGGING COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print("\nSaved model:", MODEL_PATH)
    print("Training history:", HISTORY_PATH)
    print("Evaluation report:", REPORT_PATH)

    print("\nMLflow experiment:", EXPERIMENT_NAME)

