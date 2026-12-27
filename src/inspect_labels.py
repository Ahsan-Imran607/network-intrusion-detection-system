
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FOLDER = PROJECT_ROOT / "data" / "raw" 

label_counts = {} 

print("=" * 60)
print("NETGUARD AI - ORIGINAL DATASET LABEL INSPECTION")
print("=" * 60)

csv_files = list(DATA_FOLDER.glob("*.csv"))

print(f"\nFound {len(csv_files)} CSV files.\n")

if not csv_files:
    raise FileNotFoundError("No CSV files found!")

for file_path in csv_files:

    print(f"Reading: {file_path.name}")

    try:

        for chunk in pd.read_csv(
            file_path,
            encoding="latin1",
            usecols=lambda col: col.strip() == "Label",
            chunksize=200000
        ):

            chunk.columns = chunk.columns.str.strip()

            counts = chunk["Label"].astype(str).str.strip().value_counts()

            for label, count in counts.items():

                label_counts[label] = (
                    label_counts.get(label, 0) + int(count)
                )

    except Exception as error:

        print(f"Error reading {file_path.name}: {error}")
        raise

print("\n" + "=" * 60)
print("ORIGINAL LABEL DISTRIBUTION")
print("=" * 60)

results = pd.Series(
    label_counts,
    name="Number of Records"
).sort_values(ascending=False)

print(results.to_string())

print("\nTotal records:", results.sum())

print("\nInspection completed!")
