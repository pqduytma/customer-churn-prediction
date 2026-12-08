"""Score new customers with the packaged churn model (Milestone 6).

Same as ``python -m src.models.predict``. Example:
    python scripts/predict.py --input new_customers.csv --output predictions.csv
"""
from __future__ import annotations

from src.models.predict import main

if __name__ == "__main__":
    raise SystemExit(main())
