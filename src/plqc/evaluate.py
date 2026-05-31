"""Evaluation metrics.

For rare-defect detection, plain accuracy is misleading (a model that predicts
"always pass" can score 99%). ROC-AUC and average precision are the honest metrics.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline


def evaluate(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Return ROC-AUC and average precision on the held-out test set."""
    proba = model.predict_proba(x_test)[:, 1]  # P(defective)
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "average_precision": float(average_precision_score(y_test, proba)),
    }
