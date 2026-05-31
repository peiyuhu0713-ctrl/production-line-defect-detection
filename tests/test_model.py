"""Tests for model training and evaluation."""

import numpy as np
import pandas as pd

from plqc.evaluate import evaluate
from plqc.model import build_model, train_model


def _synthetic(n: int = 300):
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"sensor_{i}" for i in range(5)])
    # Label depends on the features, so a model can actually learn it.
    y = pd.Series((x.sum(axis=1) > 0).astype(int), name="Response")
    return x, y


def test_build_model_has_expected_steps():
    model = build_model()
    assert list(dict(model.named_steps)) == ["impute", "scale", "clf"]


def test_predict_proba_in_unit_interval():
    x, y = _synthetic()
    model = train_model(x, y)
    proba = model.predict_proba(x)[:, 1]
    assert proba.min() >= 0.0
    assert proba.max() <= 1.0


def test_model_learns_better_than_chance():
    x, y = _synthetic()
    model = train_model(x.iloc[:200], y.iloc[:200])
    metrics = evaluate(model, x.iloc[200:], y.iloc[200:])
    assert metrics["roc_auc"] > 0.7  # a learnable signal should beat chance (0.5)
