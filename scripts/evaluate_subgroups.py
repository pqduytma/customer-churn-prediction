"""Evaluate the packaged churn model per subgroup (after Milestone 8, testing priority 2).

Same as ``python -m src.models.subgroups``. Run it after scripts/calibrate_model.py.
Recall, precision and calibration per gender, senior status, contract type and tenure
band, with 95% intervals, on out-of-fold training predictions; the test split is not
read. Outputs:
    reports/subgroup_report.md
    reports/metrics/subgroup_run.json, subgroup_metrics.csv
    reports/figures/subgroup_metrics.png
"""
from __future__ import annotations

from src.models.subgroups import main

if __name__ == "__main__":
    raise SystemExit(main())
