"""Evaluate the trained models once on the held-out test split (Milestone 5).

Same as ``python -m src.models.evaluate``. Needs models/*.joblib from
scripts/train_models.py. Outputs:
    reports/model_evaluation_report.md
    reports/metrics/model_comparison.csv, test_bootstrap_ci.csv, test_paired_differences.csv,
        oof_threshold_curves.csv, evaluation_run.json
    reports/figures/confusion_matrix.png, roc_curve.png, precision_recall_curve.png,
        threshold_analysis.png
"""
from __future__ import annotations

from src.models.evaluate import main

if __name__ == "__main__":
    raise SystemExit(main())
