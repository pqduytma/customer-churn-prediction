"""Load the raw IBM Telco churn CSV exactly as it is on disk.

No cleaning happens here. In particular ``na_filter=False`` keeps blank and
whitespace-only cells as strings instead of turning them into NaN, so a column
such as ``TotalCharges`` that contains a few blanks stays ``object`` dtype and
the problem stays visible to validation. Fixing it is preprocessing's job.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.config import ProjectConfig, get_config


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_data(path: Path | str | None = None, config: ProjectConfig | None = None) -> pd.DataFrame:
    """Return the raw dataset as a DataFrame with pandas-inferred dtypes.

    ``path`` defaults to ``data.raw_path`` from the config.
    """
    config = config or get_config()
    path = Path(path) if path is not None else config.raw_data_path
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Run `python scripts/download_data.py` first."
        )
    return pd.read_csv(path, na_filter=False)
