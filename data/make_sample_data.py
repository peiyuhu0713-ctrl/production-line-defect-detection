"""Generate a small synthetic 'production line' dataset.

This stands in for the real Bosch sensor data so the project runs with zero
downloads. Each row = one part; columns = anonymized sensor readings; the
'Response' label = 1 if the part is defective. Defects are rare (~5%), like reality.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

OUT_PATH = Path(__file__).parent / "sample.csv"
N_SAMPLES = 2000
N_SENSORS = 20


def main() -> None:
    x, y = make_classification(
        n_samples=N_SAMPLES,
        n_features=N_SENSORS,
        n_informative=8,
        weights=[0.95, 0.05],  # ~5% defective -> imbalanced, like a real line
        random_state=42,
    )
    cols = [f"sensor_{i:02d}" for i in range(N_SENSORS)]
    df = pd.DataFrame(x, columns=cols)
    df["Response"] = y

    # Inject a few missing values to mimic real sensor dropouts.
    rng = np.random.default_rng(42)
    mask = rng.random(df[cols].shape) < 0.02
    df[cols] = df[cols].mask(mask)

    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUT_PATH} ({df['Response'].mean():.1%} defective)")


if __name__ == "__main__":
    main()
