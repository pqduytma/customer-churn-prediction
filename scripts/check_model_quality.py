"""Fail when the packaged model got worse (run at the end of the CI full-pipeline job).

Same as ``python -m src.models.quality_gate``. Reads only reports/metrics/evaluation_run.json
and calibration_run.json. With --baseline DIR (the committed copies), it also fails on a fall
in test ROC-AUC, PR-AUC, recall or precision beyond quality_gate.max_metric_drop, a changed
model or threshold, or a risk-band churn rate outside the baseline's interval.
Exit code: 0 = every check passed, 1 = a check failed or a file is missing.
"""
from __future__ import annotations

from src.models.quality_gate import main

if __name__ == "__main__":
    raise SystemExit(main())
