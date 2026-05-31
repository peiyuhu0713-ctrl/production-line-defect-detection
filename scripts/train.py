"""Train and evaluate the defect-detection model end to end.

Usage:
    python scripts/train.py
    python scripts/train.py --data data/sample.csv
"""

from __future__ import annotations

import argparse

from plqc.data import load_data, train_test
from plqc.evaluate import evaluate
from plqc.model import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the defect-detection model.")
    parser.add_argument("--data", default="data/sample.csv", help="path to the CSV")
    args = parser.parse_args()

    df = load_data(args.data)
    x_train, x_test, y_train, y_test = train_test(df)

    model = train_model(x_train, y_train)
    metrics = evaluate(model, x_test, y_test)

    print("Evaluation on held-out test set:")
    for name, value in metrics.items():
        print(f"  {name:18s} = {value:.3f}")


if __name__ == "__main__":
    main()
