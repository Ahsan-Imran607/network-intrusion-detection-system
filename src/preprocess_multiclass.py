
from pathlib import Path
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MODEL_DIR = PROJECT_ROOT / "models"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = PROCESSED_DIR / "multiclass_data.npz"

PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"

RANDOM_STATE = 42

CHUNK_SIZE = 200000

MAX_PER_CLASS = 50000

SAMPLES_PER_CLASS_PER_CHUNK = 2000


# ============================================================
# 2. CLASS MAPPING
# ============================================================

CLASS_NAMES = [
    "Normal",
    "DDoS",
    "DoS",
    "Port Scan",
    "Brute Force",
    "Web Attack",
    "Botnet",
    "Other"
]

CLASS_TO_ID = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}


def map_label(original_label):

    label = str(original_label).strip().lower()

    if label == "benign":
        return "Normal"

    if label == "ddos":
        return "DDoS"

    if label.startswith("dos "):
        return "DoS"

    if label == "portscan":
        return "Port Scan"

    if label in ["ftp-patator", "ssh-patator"]:
        return "Brute Force"

    if label.startswith("web attack"):
        return "Web Attack"

    if label == "bot":
        return "Botnet"

    if label in ["infiltration", "heartbleed"]:
        return "Other"

    return None


# ============================================================
# 3. LOAD EXISTING PREPROCESSOR
# ============================================================

print("=" * 65)
print("NETGUARD AI - MULTICLASS PREPROCESSING")
print("=" * 65)

if not PREPROCESSOR_PATH.exists():

    raise FileNotFoundError(
        "Existing Phase 2 preprocessor not found: "
        f"{PREPROCESSOR_PATH}"
    )

preprocessor = joblib.load(PREPROCESSOR_PATH)

expected_features = list(
    preprocessor.feature_names_in_
)

print("\nExisting Phase 2 preprocessor loaded!")

print("Expected input features:", len(expected_features))


# ============================================================
# 4. FIND ORIGINAL CSV FILES
# ============================================================

csv_files = sorted(RAW_DIR.glob("*.csv"))

if not csv_files:

    raise FileNotFoundError(
        f"No CSV files found in {RAW_DIR}"
    )

print("\nFound CSV files:", len(csv_files))


# ============================================================
# 5. COLLECT MULTICLASS SAMPLES
# ============================================================

collected = defaultdict(list)

collected_counts = defaultdict(int)

unmapped_counts = defaultdict(int)

removed_duplicate_count = 0

identifier_columns = [
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Unnamed: 0"
]

print("\nReading original CSV files...\n")


for file_number, file_path in enumerate(csv_files, start=1):

    print(
        f"[{file_number}/{len(csv_files)}] "
        f"Reading {file_path.name}"
    )

    for chunk in pd.read_csv(
        file_path,
        encoding="latin1",
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        if "Label" not in chunk.columns:

            raise ValueError(
                f"Label column missing in {file_path.name}"
            )

        # Clean original labels.
        chunk["Label"] = (
            chunk["Label"]
            .astype(str)
            .str.strip()
        )

        # Convert original labels into multiclass categories.
        chunk["_Class"] = chunk["Label"].apply(map_label)

        # Count labels that cannot be mapped.
        unmapped = chunk["_Class"].isna()

        if unmapped.any():

            counts = chunk.loc[
                unmapped, "Label"
            ].value_counts()

            for label, count in counts.items():

                unmapped_counts[label] += int(count)

        # Remove unsupported labels.
        chunk = chunk.dropna(subset=["_Class"])

        if chunk.empty:
            continue

        # Remove unnecessary identifier columns.
        chunk = chunk.drop(
            columns=identifier_columns,
            errors="ignore"
        )

        # Replace infinite values.
        feature_columns = [
            column
            for column in chunk.columns
            if column not in ["Label", "_Class"]
        ]

        chunk[feature_columns] = (
            chunk[feature_columns]
            .replace([np.inf, -np.inf], np.nan)
        )

        # Remove duplicate records within this chunk.
        before = len(chunk)

        chunk = chunk.drop_duplicates(
            subset=feature_columns
        )

        removed_duplicate_count += before - len(chunk)

        # Sample each category.
        for class_name, group in chunk.groupby("_Class"):

            remaining = (
                MAX_PER_CLASS - collected_counts[class_name]
            )

            if remaining <= 0:
                continue

            sample_count = min(
                SAMPLES_PER_CLASS_PER_CHUNK,
                remaining,
                len(group)
            )

            if sample_count <= 0:
                continue

            sample = group.sample(
                n=sample_count,
                random_state=RANDOM_STATE
            )

            collected[class_name].append(sample)

            collected_counts[class_name] += len(sample)


# ============================================================
# 6. COMBINE COLLECTED SAMPLES
# ============================================================

print("\nCombining collected records...")

frames = []

for class_name in CLASS_NAMES:

    if collected[class_name]:

        class_data = pd.concat(
            collected[class_name],
            ignore_index=True
        )

        frames.append(class_data)

if not frames:

    raise ValueError("No supported records were collected!")

data = pd.concat(
    frames,
    ignore_index=True
)

# Remove duplicates again across chunks/files.
before = len(data)

data = data.drop_duplicates(
    subset=expected_features
)

removed_duplicate_count += before - len(data)

print("\nCollected class distribution:")

print(
    data["_Class"]
    .value_counts()
    .reindex(CLASS_NAMES, fill_value=0)
)


# ============================================================
# 7. PREPARE FEATURES AND LABELS
# ============================================================

missing_features = [
    feature
    for feature in expected_features
    if feature not in data.columns
]

if missing_features:

    raise ValueError(
        "The raw dataset is missing features required by "
        f"the Phase 2 preprocessor: {missing_features}"
    )

X_raw = data[expected_features].copy()

y = data["_Class"].map(CLASS_TO_ID).to_numpy(
    dtype=np.int64
)

print("\nRaw feature shape:", X_raw.shape)


# ============================================================
# 8. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

# 70% training, 15% validation, 15% testing.

X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
    X_raw,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val_raw, X_test_raw, y_val, y_test = train_test_split(
    X_temp_raw,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\nSplit completed!")

print("Training:", X_train_raw.shape)
print("Validation:", X_val_raw.shape)
print("Testing:", X_test_raw.shape)


# ============================================================
# 9. TRANSFORM USING EXISTING PREPROCESSOR
# ============================================================

print("\nTransforming features using Phase 2 preprocessor...")

X_train = preprocessor.transform(X_train_raw)
X_val = preprocessor.transform(X_val_raw)
X_test = preprocessor.transform(X_test_raw)

X_train = np.asarray(X_train, dtype=np.float32)
X_val = np.asarray(X_val, dtype=np.float32)
X_test = np.asarray(X_test, dtype=np.float32)

print("\nTransformation completed!")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Testing features:", X_test.shape)


# ============================================================
# 10. SAVE MULTICLASS DATASET
# ============================================================

np.savez_compressed(

    OUTPUT_PATH,

    X_train=X_train,
    y_train=y_train,

    X_val=X_val,
    y_val=y_val,

    X_test=X_test,
    y_test=y_test,

    class_names=np.array(CLASS_NAMES)

)

print("\nMulticlass dataset saved successfully!")

print("Output:", OUTPUT_PATH)

print("\nFinal class distribution:")

for split_name, labels in [
    ("Training", y_train),
    ("Validation", y_val),
    ("Testing", y_test)
]:

    print(f"\n{split_name}:")

    counts = np.bincount(
        labels,
        minlength=len(CLASS_NAMES)
    )

    for class_id, class_name in enumerate(CLASS_NAMES):

        print(
            f"{class_name:15s}: {counts[class_id]}"
        )


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\nDuplicates removed:", removed_duplicate_count)

if unmapped_counts:

    print("\nUnsupported original labels:")

    for label, count in unmapped_counts.items():

        print(f"{label}: {count}")

print("\n" + "=" * 65)
print("MULTICLASS PREPROCESSING COMPLETED!")
print("=" * 65)
