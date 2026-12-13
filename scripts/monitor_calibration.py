"""Check or refresh the packaged model's calibration on newly labelled customers (after Milestone 8).

Same as ``python -m src.models.monitor``:
    check        measure calibration on labelled customers (exit 0 = OK, 3 = refit needed, 2 = error)
    recalibrate  refit the two calibration parameters on them and write a NEW artifact
    adjust       shift the calibrator to a new overall churn rate when no labels exist yet

The pipeline, the threshold and every churn_prediction stay unchanged; the packaged
artifact is never overwritten.
"""
from __future__ import annotations

from src.models.monitor import main

if __name__ == "__main__":
    raise SystemExit(main())
