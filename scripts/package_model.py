"""Package the evaluated churn model for inference (Milestone 6).

Same as ``python -m src.models.persistence`` or ``python -m src.models.train --package``. Needs models/<name>.joblib from
scripts/train_models.py and reports/metrics/evaluation_run.json from
scripts/evaluate_models.py. Nothing is refitted. Outputs:
    models/churn_model.joblib   complete fitted pipeline + threshold + feature schema
    models/churn_model.json     metadata and the artifact's SHA-256
"""
from __future__ import annotations

from src.models.persistence import package_main

if __name__ == "__main__":
    raise SystemExit(package_main())
