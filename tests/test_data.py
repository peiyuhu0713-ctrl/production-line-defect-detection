"""Tests for data loading and splitting."""

import pandas as pd
import pytest

from plqc.data import TARGET_COLUMN, split_features_target, train_test


def _toy_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sensor_00": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "sensor_01": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
            TARGET_COLUMN: [0, 0, 0, 0, 1, 0, 0, 1, 0, 0],
        }
    )


def test_split_features_target_separates_label():
    x, y = split_features_target(_toy_df())
    assert TARGET_COLUMN not in x.columns
    assert y.name == TARGET_COLUMN
    assert len(x) == len(y) == 10


def test_split_features_target_missing_label_raises():
    df = pd.DataFrame({"sensor_00": [1, 2, 3]})
    with pytest.raises(KeyError):
        split_features_target(df)


def test_train_test_shapes_add_up():
    x_train, x_test, y_train, y_test = train_test(_toy_df(), test_size=0.3)
    assert len(x_train) + len(x_test) == 10
    assert len(y_train) + len(y_test) == 10
