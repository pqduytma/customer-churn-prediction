"""Train, select and compare the churn models on the training split (Milestone 4).

Same as ``python -m src.models.train``. Outputs:
    models/logistic_regression.joblib, models/random_forest.joblib
    reports/metrics/ (search tables, CV fold scores, summary, training_run.json)
    reports/model_training_report.md
"""
from __future__ import annotations

from src.models.train import main

if __name__ == "__main__":
    raise SystemExit(main())
