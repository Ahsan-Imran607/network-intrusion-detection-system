import numpy as np
import pandas as pd


def clean_uploaded_frame(frame, expected_features):

    if frame.empty:
        raise ValueError("The CSV contains no network-flow records.")

    frame = frame.copy()

    frame.columns = frame.columns.astype(str).str.strip()

    expected = list(expected_features)

    duplicate_columns = frame.columns[
        frame.columns.duplicated(keep=False)
    ].unique().tolist()

    duplicate_features = [
        name for name in duplicate_columns
        if name in expected
    ]

    if duplicate_features:

        raise ValueError(
            "Duplicate feature columns: "
            + ", ".join(duplicate_features)
        )

    missing = [
        name for name in expected
        if name not in frame.columns
    ]

    if missing:

        preview = ", ".join(missing[:12])

        raise ValueError(
            f"Missing {len(missing)} required "
            f"CIC-IDS2017 feature columns: {preview}"
        )

    frame = frame[expected].copy()

    for name in expected:

        original = frame[name].replace(
            r"^\s*$",
            np.nan,
            regex=True
        )

        numeric = pd.to_numeric(
            original,
            errors="coerce"
        )

        invalid = original.notna() & numeric.isna()

        if invalid.any():

            raise ValueError(
                f"Feature '{name}' contains "
                f"{int(invalid.sum())} non-numeric value(s)."
            )

        frame[name] = numeric

    frame = frame.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if frame.isna().all(axis=1).any():

        raise ValueError(
            "One or more records contain no usable model features."
        )

    return frame