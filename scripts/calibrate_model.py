"""Calibrate the evaluated churn model and define risk bands (after Milestone 8).

Same as ``python -m src.models.calibrate``. Run it after scripts/evaluate_models.py and
before scripts/package_model.py. The calibrator and the bands are fixed on out-of-fold
training scores; the test split is then read once, only to report them. Outputs:
    reports/calibration_report.md
    reports/metrics/calibration_run.json, calibration_comparison.csv,
        calibration_reliability.csv, risk_bands.csv
    reports/figures/calibration_reliability.png, risk_bands.png
"""
from __future__ import annotations

from src.models.calibrate import main

if __name__ == "__main__":
    raise SystemExit(main())
