# Production-Line Defect Detection

A small, **tested, CI/CD-automated** machine-learning pipeline that predicts which
manufactured parts will fail quality control from anonymized sensor measurements —
the same problem framing as the [Bosch Production Line Performance](https://www.kaggle.com/c/bosch-production-line-performance)
dataset. The repository ships with synthetic sample data so it runs with zero downloads;
the real Bosch data can be dropped in behind the same `load_data` interface.

## Why this repo is structured this way

| Piece | Purpose |
|-------|---------|
| `src/plqc/` | The library: data, model, evaluation as separate, importable modules |
| `scripts/train.py` | Thin command-line entry point (orchestration only) |
| `tests/` | `pytest` tests that prove the pipeline works |
| `.github/workflows/ci.yml` | **CI/CD**: every push runs linting + tests automatically |
| `pyproject.toml` | Project config: package layout, ruff (linter), pytest settings |

## Quickstart

```bash
# 1. Install dependencies + the package itself (ideally in a virtual environment)
pip install -r requirements.txt
pip install -e .

# 2. Generate the synthetic sample data
python data/make_sample_data.py

# 3. Train and evaluate
python scripts/train.py

# 4. Run the test suite and the linter (the same checks CI runs)
pytest -v
ruff check .
```

## Metrics

Defects are rare (~5%), so the model is evaluated with **ROC-AUC** and **average
precision** rather than accuracy (a "predict everything passes" baseline would score
~95% accuracy while catching zero defects).

## Swapping in the real Bosch data

Point `--data` at the Bosch CSV and keep the `Response` column name:

```bash
python scripts/train.py --data path/to/bosch_train.csv
```
