"""Data loading and splitting.

The real Bosch dataset can be dropped in here later: keep the same
`load_data` / `split_features_target` interface and only change the file path.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "Response"  # 1 = defective part, 0 = pass (same name Bosch uses)


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Load a sensor-measurement table from CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate the sample data first: "
            "python data/make_sample_data.py"
        )
    return pd.read_csv(path)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the sensor features (X) from the pass/fail label (y)."""
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"expected a '{TARGET_COLUMN}' column, got {list(df.columns)}")
    x = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return x, y


def train_test(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split into train/test, keeping the class balance (stratify)."""
    x, y = split_features_target(df)
    return train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )
