
# ============================================================
# NETGUARD AI
# PHASE 2: DATA CLEANING AND PREPROCESSING
# Dataset: CIC-IDS2017
# ============================================================

import pandas as pd
import numpy as np
import json
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# ------------------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50000

MAX_PER_CLASS_PER_CHUNK = 2000

MAX_SAMPLES_PER_CLASS = 50000

RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)


# ------------------------------------------------------------
# 2. IDENTIFY CSV FILES
# ------------------------------------------------------------

csv_files = sorted(RAW_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in {RAW_DIR}"
    )

print("=" * 65)
print("NETGUARD AI - DATA PREPROCESSING")
print("=" * 65)

print("\nCSV files found:", len(csv_files))


# ------------------------------------------------------------
# 3. LOAD AND CLEAN DATA IN CHUNKS
# ------------------------------------------------------------

samples = []

ignored_columns = [
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Unnamed: 0"
]

for file in csv_files:

    print("\nProcessing:", file.name)

    file_sample_count = 0

    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        # Clean column names
        chunk.columns = chunk.columns.str.strip()

        if "Label" not in chunk.columns:
            raise ValueError(
                f"Label column missing in {file.name}"
            )

        # Remove records with missing labels
        chunk = chunk.dropna(subset=["Label"])

        # Clean label text
        chunk["Label"] = (
            chunk["Label"]
            .astype(str)
            .str.strip()
        )

        # Convert original labels into binary labels
        chunk["Target"] = np.where(
            chunk["Label"].str.upper() == "BENIGN",
            0,
            1
        )

        # Remove original text labels
        chunk = chunk.drop(columns=["Label"])

        # Remove irrelevant identifier columns
        columns_to_drop = [
            col for col in ignored_columns
            if col in chunk.columns
        ]

        chunk = chunk.drop(
            columns=columns_to_drop,
            errors="ignore"
        )

        # Replace infinite values with missing values
        chunk.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        # Remove exact duplicate records within this chunk
        chunk = chunk.drop_duplicates()

        # Keep a manageable sample from each class
        for class_value in [0, 1]:

            class_data = chunk[
                chunk["Target"] == class_value
            ]

            if len(class_data) > MAX_PER_CLASS_PER_CHUNK:

                class_data = class_data.sample(
                    n=MAX_PER_CLASS_PER_CHUNK,
                    random_state=RANDOM_STATE
                )

            if not class_data.empty:

                samples.append(class_data)

                file_sample_count += len(class_data)

        del chunk

    print(
        "Candidate records collected:",
        file_sample_count
    )


# ------------------------------------------------------------
# 4. COMBINE SAMPLED DATA
# ------------------------------------------------------------

print("\nCombining sampled records...")

df = pd.concat(
    samples,
    ignore_index=True
)

del samples

print("Records before final cleaning:", len(df))


# ------------------------------------------------------------
# 5. REMOVE DUPLICATES
# ------------------------------------------------------------

duplicates = df.duplicated().sum()

print("Duplicate records found:", duplicates)

df = df.drop_duplicates().reset_index(drop=True)

print("Records after duplicate removal:", len(df))


# ------------------------------------------------------------
# 6. REMOVE USELESS FEATURES
# ------------------------------------------------------------

# Remove columns that contain no useful information.
# Also remove constant columns.

feature_columns = [
    col for col in df.columns
    if col != "Target"
]

empty_columns = [
    col for col in feature_columns
    if df[col].isna().all()
]

df.drop(
    columns=empty_columns,
    inplace=True
)

constant_columns = [
    col for col in df.columns
    if col != "Target" and df[col].nunique(dropna=True) <= 1
]

df.drop(
    columns=constant_columns,
    inplace=True
)

print("\nEmpty columns removed:", empty_columns)
print("Constant columns removed:", constant_columns)


# ------------------------------------------------------------
# 7. HANDLE MISSING AND INFINITE VALUES
# ------------------------------------------------------------

df.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)

# The imputer in our pipeline will handle missing feature values.
# Remove records with missing target labels, if any.

df = df.dropna(subset=["Target"])

print("\nMissing feature values before imputation:")
print(df.drop(columns=["Target"]).isnull().sum().sum())


# ------------------------------------------------------------
# 8. HANDLE CLASS IMBALANCE
# ------------------------------------------------------------

print("\nClass distribution before balancing:")

print(df["Target"].value_counts())

balanced_samples = []

for class_value in [0, 1]:

    class_data = df[
        df["Target"] == class_value
    ]

    sample_count = min(
        len(class_data),
        MAX_SAMPLES_PER_CLASS
    )

    class_data = class_data.sample(
        n=sample_count,
        random_state=RANDOM_STATE
    )

    balanced_samples.append(class_data)

df = pd.concat(
    balanced_samples,
    ignore_index=True
)

# Shuffle the dataset
df = df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

print("\nClass distribution after balancing:")

print(df["Target"].value_counts())

print("\nTotal records:", len(df))


# ------------------------------------------------------------
# 9. SEPARATE FEATURES AND TARGET
# ------------------------------------------------------------

X = df.drop(columns=["Target"])

y = df["Target"].astype("int64")

# Protocol is a numeric identifier, not a continuous measurement.
# Treat it as a categorical feature.

if "Protocol" in X.columns:

    X["Protocol"] = X["Protocol"].apply(
        lambda value: (
            str(int(value))
            if pd.notna(value)
            else np.nan
        )
    )


# ------------------------------------------------------------
# 10. SPLIT DATA INTO TRAIN, VALIDATION AND TEST
# ------------------------------------------------------------

# First split: 70% training, 30% temporary.

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

# Second split: divide the remaining 30% equally.
# Final proportions: 70% / 15% / 15%.

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\nDataset split:")

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))


# ------------------------------------------------------------
# 11. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ------------------------------------------------------------

numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

print("\nNumerical features:", len(numeric_features))
print("Categorical features:", len(categorical_features))


# ------------------------------------------------------------
# 12. CREATE PREPROCESSING PIPELINE
# ------------------------------------------------------------

# Numerical features:
# 1. Replace missing values with median.
# 2. Standardize numerical values.

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


# Categorical features:
# 1. Replace missing values with most frequent category.
# 2. Apply one-hot encoding.

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)


# Combine both pipelines.

transformers = [
    (
        "numeric",
        numeric_pipeline,
        numeric_features
    )
]

if categorical_features:

    transformers.append(
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    )

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop"
)


# ------------------------------------------------------------
# 13. FIT ON TRAINING DATA ONLY
# ------------------------------------------------------------

print("\nFitting preprocessing pipeline...")

X_train_processed = preprocessor.fit_transform(
    X_train
)

# Apply the same fitted transformations to validation and test.

X_val_processed = preprocessor.transform(
    X_val
)

X_test_processed = preprocessor.transform(
    X_test
)


# Convert features to float32 for efficient neural network use.

X_train_processed = np.asarray(
    X_train_processed,
    dtype=np.float32
)

X_val_processed = np.asarray(
    X_val_processed,
    dtype=np.float32
)

X_test_processed = np.asarray(
    X_test_processed,
    dtype=np.float32
)

y_train = y_train.to_numpy(dtype=np.int64)
y_val = y_val.to_numpy(dtype=np.int64)
y_test = y_test.to_numpy(dtype=np.int64)


# ------------------------------------------------------------
# 14. SAVE PROCESSED DATASETS
# ------------------------------------------------------------

output_file = PROCESSED_DIR / "network_data.npz"

np.savez_compressed(
    output_file,
    X_train=X_train_processed,
    y_train=y_train,
    X_val=X_val_processed,
    y_val=y_val,
    X_test=X_test_processed,
    y_test=y_test
)

print("\nProcessed datasets saved:", output_file)


# ------------------------------------------------------------
# 15. SAVE PREPROCESSING PIPELINE
# ------------------------------------------------------------

pipeline_file = MODEL_DIR / "preprocessor.joblib"

joblib.dump(
    preprocessor,
    pipeline_file
)

print("Preprocessing pipeline saved:", pipeline_file)


# ------------------------------------------------------------
# 16. SAVE PREPROCESSING CONFIGURATION
# ------------------------------------------------------------

config = {
    "dataset": "CIC-IDS2017",
    "task": "Binary classification",
    "labels": {
        "0": "BENIGN",
        "1": "ATTACK"
    },
    "ignored_columns": ignored_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "training_records": int(len(y_train)),
    "validation_records": int(len(y_val)),
    "testing_records": int(len(y_test)),
    "input_features": int(X_train_processed.shape[1]),
    "random_state": RANDOM_STATE,
    "split": {
        "training": 0.70,
        "validation": 0.15,
        "testing": 0.15
    }
}

config_file = REPORT_DIR / "preprocessing_config.json"

with open(config_file, "w") as file:

    json.dump(
        config,
        file,
        indent=4
    )

print("Configuration saved:", config_file)


# ------------------------------------------------------------
# 17. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)

print("PREPROCESSING COMPLETED SUCCESSFULLY")

print("=" * 65)

print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Testing shape:", X_test_processed.shape)

print("\nTraining labels:")
print(pd.Series(y_train).value_counts())

print("\nValidation labels:")
print(pd.Series(y_val).value_counts())

print("\nTesting labels:")
print(pd.Series(y_test).value_counts())

print("\nNumber of input features:", X_train_processed.shape[1])

print("\nAll preprocessing files have been saved.")

print("=" * 65)
