"""Model definition and training.

A scikit-learn Pipeline keeps preprocessing and the classifier together, so the
exact same steps run at train and inference time (no train/serve skew).
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model(random_state: int = 42) -> Pipeline:
    """Build the preprocessing + classifier pipeline."""
    return Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),  # sensor data has gaps
            ("scale", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",  # defects are rare -> imbalanced
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_model(x_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42) -> Pipeline:
    """Fit the pipeline on the training data."""
    model = build_model(random_state=random_state)
    model.fit(x_train, y_train)
    return model
