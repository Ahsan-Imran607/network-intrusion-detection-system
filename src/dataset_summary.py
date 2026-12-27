import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent 

DATA_DIR = PROJECT_ROOT / "data" / "raw"

csv_files = list(DATA_DIR.glob("*.csv"))

if not csv_files:
    print("No CSV files found!")
    raise SystemExit

print("Found", len(csv_files), "CSV files\n")

for file in csv_files:

    print("=" * 70)
    print("FILE:", file.name)

    df = pd.read_csv(file, low_memory=False)

    # Clean column names
    df.columns = df.columns.str.strip()

    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    # Label distribution
    if "Label" in df.columns:
        print("\nLabel distribution:")
        print(df["Label"].value_counts())

    # Missing values
    print("\nTotal missing values:", df.isnull().sum().sum())

    # Duplicate records
    print("Duplicate rows:", df.duplicated().sum())

    # Infinite values
    numeric_df = df.select_dtypes(include=np.number)
    infinite_count = np.isinf(numeric_df).sum().sum()

    print("Infinite values:", infinite_count)

    del df

print("\nDataset exploration completed!")
