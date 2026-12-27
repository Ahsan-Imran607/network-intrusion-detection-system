
import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np 
import pandas as pd
import torch
import torch.nn as nn 

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "network_data.npz"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "optimized_netguard_model.pth"
BEST_CONFIG_PATH = MODEL_DIR / "optimized_config.json"

COMPARISON_PATH = REPORT_DIR / "experiment_comparison.csv"
REPORT_PATH = REPORT_DIR / "optimized_evaluation_report.txt"

MLFLOW_DB = PROJECT_ROOT / "mlflow.db"

EXPERIMENT_NAME = "NetGuard AI - Optimization"

EPOCHS = 15
PATIENCE = 4
RANDOM_SEED = 42

DEVICE = torch.device("cpu")


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# 3. MODEL ARCHITECTURE
# ============================================================

class TunableNetGuard(nn.Module):

    def __init__(self, input_features, hidden_layers, activation):

        super().__init__()

        if activation == "ReLU":
            activation_function = nn.ReLU

        elif activation == "LeakyReLU":
            activation_function = nn.LeakyReLU

        else:
            raise ValueError("Unsupported activation function")

        layers = []

        previous_features = input_features

        for hidden_size in hidden_layers:

            layers.append(
                nn.Linear(previous_features, hidden_size)
            )

            layers.append(
                activation_function()
            )

            previous_features = hidden_size

        layers.append(
            nn.Linear(previous_features, 1)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)


# ============================================================
# 4. LOAD DATASET
# ============================================================

print("=" * 65)
print("NETGUARD AI - PHASE 6: MODEL OPTIMIZATION")
print("=" * 65)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

dataset = np.load(DATA_PATH)

X_train = dataset["X_train"].astype(np.float32)
y_train = dataset["y_train"].astype(np.float32)

X_val = dataset["X_val"].astype(np.float32)
y_val = dataset["y_val"].astype(np.float32)

X_test = dataset["X_test"].astype(np.float32)
y_test = dataset["y_test"].astype(np.int32)

input_features = X_train.shape[1]

print("\nDataset loaded successfully!")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ============================================================
# 5. CHECK CLASS DISTRIBUTION
# ============================================================

negative_count = int(np.sum(y_train == 0))
positive_count = int(np.sum(y_train == 1))

print("\nTraining class distribution:")

print("Benign connections:", negative_count)
print("Attack connections:", positive_count)

imbalance_ratio = (
    max(negative_count, positive_count)
    / max(1, min(negative_count, positive_count))
)

print(f"Class imbalance ratio: {imbalance_ratio:.2f}")

# Positive class means attack (label 1).
# This weight increases the penalty for missing attacks
# when attacks are the minority class.

positive_weight = negative_count / max(1, positive_count)


# ============================================================
# 6. DEFINE EXPERIMENTS
# ============================================================

experiments = [

    {
        "name": "baseline",
        "learning_rate": 0.001,
        "batch_size": 1024,
        "hidden_layers": [128, 64],
        "optimizer": "Adam",
        "activation": "ReLU",
        "class_weighted": False
    },

    {
        "name": "learning_rate_0005",
        "learning_rate": 0.0005,
        "batch_size": 1024,
        "hidden_layers": [128, 64],
        "optimizer": "Adam",
        "activation": "ReLU",
        "class_weighted": False
    },

    {
        "name": "learning_rate_003",
        "learning_rate": 0.003,
        "batch_size": 1024,
        "hidden_layers": [128, 64],
        "optimizer": "Adam",
        "activation": "ReLU",
        "class_weighted": False
    },

    {
        "name": "batch_size_512",
        "learning_rate": 0.001,
        "batch_size": 512,
        "hidden_layers": [128, 64],
        "optimizer": "Adam",
        "activation": "ReLU",
        "class_weighted": False
    },

    {
        "name": "batch_size_2048",
        "learning_rate": 0.001,
        "batch_size": 2048,
        "hidden_layers": [128, 64],
        "optimizer": "Adam",
        "activation": "ReLU",
        "class_weighted": False
    },

    {
        "name": "smaller_architecture",
        "learning_rate": 0.001,
        "batch_size": 1024,
        "hidden_layers": [64, 32],
        "optimizer": "Adam",
        "activation": "ReLU",
        "class_weighted": False
    },

    {
        "name": "deeper_architecture",
        "learning_rate": 0.001,
        "batch_size": 1024,
        "hidden_layers": [128, 64, 32],
        "optimizer": "Adam",
        "activation": "ReLU",
        "class_weighted": False
    },

    {
        "name": "adamw_optimizer",
        "learning_rate": 0.001,
        "batch_size": 1024,
        "hidden_layers": [128, 64],
        "optimizer": "AdamW",
        "activation": "ReLU",
        "class_weighted": False
    },

    {
        "name": "sgd_optimizer",
        "learning_rate": 0.001,
        "batch_size": 1024,
        "hidden_layers": [128, 64],
        "optimizer": "SGD",
        "activation": "ReLU",
        "class_weighted": False
    },

    {
        "name": "leaky_relu_activation",
        "learning_rate": 0.001,
        "batch_size": 1024,
        "hidden_layers": [128, 64],
        "optimizer": "Adam",
        "activation": "LeakyReLU",
        "class_weighted": False
    }
]


# Only test class weighting when meaningful imbalance exists.
if imbalance_ratio >= 1.2:

    experiments.append({

        "name": "class_weighted",
        "learning_rate": 0.001,
        "batch_size": 1024,
        "hidden_layers": [128, 64],
        "optimizer": "Adam",
        "activation": "ReLU",
        "class_weighted": True
    })

    print("\nClass weighting experiment enabled.")

else:

    print(
        "\nClasses are reasonably balanced. "
        "Skipping class weighting for now."
    )


# ============================================================
# 7. PREPARE MLFLOW
# ============================================================

mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)

mlflow.set_experiment(EXPERIMENT_NAME)


# ============================================================
# 8. PREPARE DATA
# ============================================================

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.float32
).reshape(-1, 1)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32)

y_val_tensor = torch.tensor(
    y_val,
    dtype=torch.float32
).reshape(-1, 1)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)


# ============================================================
# 9. RUN EXPERIMENTS
# ============================================================

results = []

best_validation_f1 = -1.0
best_validation_recall = -1.0

best_run_id = None
best_experiment = None
best_model_state = None

print("\nTotal experiments:", len(experiments))


for experiment_number, config in enumerate(experiments, start=1):

    print("\n" + "=" * 65)
    print(
        f"EXPERIMENT {experiment_number}/{len(experiments)}: "
        f"{config['name']}"
    )
    print("=" * 65)

    # Reset seed for a fairer comparison.
    torch.manual_seed(RANDOM_SEED)

    # ----------------------------
    # Create model
    # ----------------------------

    model = TunableNetGuard(
        input_features=input_features,
        hidden_layers=config["hidden_layers"],
        activation=config["activation"]
    ).to(DEVICE)

    # ----------------------------
    # Create loss function
    # ----------------------------

    if config["class_weighted"]:

        pos_weight_tensor = torch.tensor(
            [positive_weight],
            dtype=torch.float32
        )

        criterion = nn.BCEWithLogitsLoss(
            pos_weight=pos_weight_tensor
        )

    else:

        criterion = nn.BCEWithLogitsLoss()

    # ----------------------------
    # Create optimizer
    # ----------------------------

    if config["optimizer"] == "Adam":

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["learning_rate"]
        )

    elif config["optimizer"] == "AdamW":

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["learning_rate"]
        )

    elif config["optimizer"] == "SGD":

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config["learning_rate"],
            momentum=0.9
        )

    # ----------------------------
    # Create DataLoader
    # ----------------------------

    train_dataset = TensorDataset(
        X_train_tensor,
        y_train_tensor
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True
    )

    val_dataset = TensorDataset(
        X_val_tensor,
        y_val_tensor
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=2048,
        shuffle=False
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    # ----------------------------
    # Start MLflow run
    # ----------------------------

    with mlflow.start_run(
        run_name=config["name"]
    ) as run:

        mlflow.log_params({

            "learning_rate": config["learning_rate"],
            "batch_size": config["batch_size"],
            "hidden_layers": str(config["hidden_layers"]),
            "optimizer": config["optimizer"],
            "activation": config["activation"],
            "class_weighted": config["class_weighted"],
            "epochs": EPOCHS,
            "patience": PATIENCE,
            "input_features": input_features,
            "random_seed": RANDOM_SEED

        })

        # ----------------------------
        # Training loop
        # ----------------------------

        for epoch in range(EPOCHS):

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

                training_loss += (
                    loss.item() * inputs.size(0)
                )

            training_loss /= len(train_dataset)

            # ------------------------
            # Validation
            # ------------------------

            model.eval()

            validation_loss = 0.0

            validation_probabilities = []
            validation_labels = []

            with torch.no_grad():

                for inputs, labels in val_loader:

                    inputs = inputs.to(DEVICE)
                    labels = labels.to(DEVICE)

                    outputs = model(inputs)

                    loss = criterion(outputs, labels)

                    validation_loss += (
                        loss.item() * inputs.size(0)
                    )

                    probabilities = torch.sigmoid(outputs)

                    validation_probabilities.extend(
                        probabilities.cpu().numpy().flatten()
                    )

                    validation_labels.extend(
                        labels.cpu().numpy().flatten()
                    )

            validation_loss /= len(val_dataset)

            validation_probabilities = np.array(
                validation_probabilities
            )

            validation_labels = np.array(
                validation_labels
            ).astype(int)

            validation_predictions = (
                validation_probabilities >= 0.5
            ).astype(int)

            val_precision = precision_score(
                validation_labels,
                validation_predictions,
                zero_division=0
            )

            val_recall = recall_score(
                validation_labels,
                validation_predictions,
                zero_division=0
            )

            val_f1 = f1_score(
                validation_labels,
                validation_predictions,
                zero_division=0
            )

            mlflow.log_metrics({

                "training_loss": training_loss,
                "validation_loss": validation_loss,
                "validation_precision": val_precision,
                "validation_recall": val_recall,
                "validation_f1": val_f1

            }, step=epoch + 1)

            print(
                f"Epoch {epoch + 1:02d}/{EPOCHS} | "
                f"Train Loss: {training_loss:.5f} | "
                f"Val Loss: {validation_loss:.5f} | "
                f"Val Recall: {val_recall:.4f} | "
                f"Val F1: {val_f1:.4f}"
            )

            # ------------------------
            # Early stopping
            # ------------------------

            if validation_loss < best_val_loss:

                best_val_loss = validation_loss
                epochs_without_improvement = 0

                best_epoch_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

            else:

                epochs_without_improvement += 1

                if epochs_without_improvement >= PATIENCE:

                    print("Early stopping triggered.")
                    break

        # ----------------------------
        # Restore best validation-loss
        # checkpoint for this run
        # ----------------------------

        model.load_state_dict(best_epoch_state)

        model.eval()

        with torch.no_grad():

            val_outputs = model(X_val_tensor)

            val_probabilities = torch.sigmoid(
                val_outputs
            ).numpy().flatten()

        val_predictions = (
            val_probabilities >= 0.5
        ).astype(int)

        final_val_precision = precision_score(
            y_val.astype(int),
            val_predictions,
            zero_division=0
        )

        final_val_recall = recall_score(
            y_val.astype(int),
            val_predictions,
            zero_division=0
        )

        final_val_f1 = f1_score(
            y_val.astype(int),
            val_predictions,
            zero_division=0
        )

        final_val_accuracy = accuracy_score(
            y_val.astype(int),
            val_predictions
        )

        final_val_balanced_accuracy = balanced_accuracy_score(
            y_val.astype(int),
            val_predictions
        )

        mlflow.log_metrics({

            "final_validation_accuracy": final_val_accuracy,
            "final_validation_precision": final_val_precision,
            "final_validation_recall": final_val_recall,
            "final_validation_f1": final_val_f1,
            "final_validation_balanced_accuracy": (
                final_val_balanced_accuracy
            )

        })

        # ----------------------------
        # Store experiment results
        # ----------------------------

        results.append({

            "experiment": config["name"],
            "learning_rate": config["learning_rate"],
            "batch_size": config["batch_size"],
            "architecture": str(config["hidden_layers"]),
            "optimizer": config["optimizer"],
            "activation": config["activation"],
            "class_weighted": config["class_weighted"],
            "validation_accuracy": final_val_accuracy,
            "validation_precision": final_val_precision,
            "validation_recall": final_val_recall,
            "validation_f1": final_val_f1,
            "balanced_accuracy": final_val_balanced_accuracy

        })

        # ----------------------------
        # Select best experiment
        # ----------------------------

        is_better = (
            final_val_f1 > best_validation_f1
            or (
                np.isclose(final_val_f1, best_validation_f1)
                and final_val_recall > best_validation_recall
            )
        )

        if is_better:

            best_validation_f1 = final_val_f1
            best_validation_recall = final_val_recall

            best_experiment = config.copy()

            best_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            best_run_id = run.info.run_id

            print("\nNew best configuration found!")


# ============================================================
# 10. SAVE EXPERIMENT COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["validation_f1", "validation_recall"],
    ascending=False
)

results_df.to_csv(
    COMPARISON_PATH,
    index=False
)

print("\n" + "=" * 65)
print("EXPERIMENT COMPARISON")
print("=" * 65)

print(
    results_df[
        [
            "experiment",
            "validation_precision",
            "validation_recall",
            "validation_f1",
            "balanced_accuracy"
        ]
    ].to_string(index=False)
)

print("\nComparison saved:", COMPARISON_PATH)


# ============================================================
# 11. SAVE OPTIMIZED MODEL
# ============================================================

best_model = TunableNetGuard(
    input_features=input_features,
    hidden_layers=best_experiment["hidden_layers"],
    activation=best_experiment["activation"]
).to(DEVICE)

best_model.load_state_dict(best_model_state)

best_model.eval()

torch.save(
    best_model.state_dict(),
    BEST_MODEL_PATH
)

with open(BEST_CONFIG_PATH, "w", encoding="utf-8") as file:

    json.dump(
        best_experiment,
        file,
        indent=4
    )

print("\nBest configuration:")
print(json.dumps(best_experiment, indent=4))

print("\nOptimized model saved:", BEST_MODEL_PATH)


# ============================================================
# 12. FINAL TEST EVALUATION
# ============================================================

with torch.no_grad():

    test_outputs = best_model(X_test_tensor)

    test_probabilities = torch.sigmoid(
        test_outputs
    ).numpy().flatten()

test_predictions = (
    test_probabilities >= 0.5
).astype(int)

accuracy = accuracy_score(
    y_test,
    test_predictions
)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    test_predictions
)

cm = confusion_matrix(
    y_test,
    test_predictions
)

report = classification_report(
    y_test,
    test_predictions,
    target_names=["Benign", "Attack"],
    zero_division=0
)

print("\n" + "=" * 65)
print("OPTIMIZED MODEL - FINAL TEST PERFORMANCE")
print("=" * 65)

print(f"Accuracy          : {accuracy:.6f}")
print(f"Precision         : {precision:.6f}")
print(f"Recall            : {recall:.6f}")
print(f"F1-score          : {f1:.6f}")
print(f"Balanced Accuracy : {balanced_accuracy:.6f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)


# ============================================================
# 13. SAVE FINAL EVALUATION REPORT
# ============================================================

report_text = f"""
NETGUARD AI - OPTIMIZED MODEL EVALUATION

Best Configuration:

{json.dumps(best_experiment, indent=4)}

Test Performance:

Accuracy: {accuracy:.6f}
Precision: {precision:.6f}
Recall: {recall:.6f}
F1-score: {f1:.6f}
Balanced Accuracy: {balanced_accuracy:.6f}

Confusion Matrix:

{cm}

Classification Report:

{report}
"""

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    file.write(report_text)


# ============================================================
# 14. LOG FINAL MODEL TO ITS BEST MLFLOW RUN
# ============================================================

with mlflow.start_run(run_id=best_run_id):

    mlflow.log_metrics({

        "test_accuracy": accuracy,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
        "test_balanced_accuracy": balanced_accuracy

    })

    mlflow.log_artifact(str(BEST_MODEL_PATH))
    mlflow.log_artifact(str(BEST_CONFIG_PATH))
    mlflow.log_artifact(str(COMPARISON_PATH))
    mlflow.log_artifact(str(REPORT_PATH))

    mlflow.pytorch.log_model(
        pytorch_model=best_model,
        name="optimized_netguard_model",
        input_example=X_train[:5].astype(np.float32)
    )


# ============================================================
# 15. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("PHASE 6 OPTIMIZATION COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nOptimized model:", BEST_MODEL_PATH)
print("Best configuration:", BEST_CONFIG_PATH)
print("Comparison report:", COMPARISON_PATH)
print("Evaluation report:", REPORT_PATH)

print("\nMLflow experiment:", EXPERIMENT_NAME)
