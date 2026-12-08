"""Load the raw Telco churn file and check it is the file we expect.

This module deals with the *raw* layer only: every value is read as the exact
string in the CSV, with no type conversion and no cleaning. Turning strings into
numbers and handling blanks is preprocessing (Milestone 2), and keeping it out of
here means an investigation of the raw data sees the file as it really is.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from churn.config import (
    ID_COLUMN,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)

RAW_COLUMNS: tuple[str, ...] = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)

VALID_TARGET_VALUES = frozenset({POSITIVE_LABEL, NEGATIVE_LABEL})


class DataValidationError(ValueError):
    """The raw data does not have the shape this project was built for."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Raw data failed validation:\n- " + "\n- ".join(problems))


def load_raw_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV with every column as an unmodified string.

    ``keep_default_na=False`` stops pandas turning text such as "NA" or "" into
    NaN behind our back: blanks stay visible as blanks until preprocessing
    decides what they mean.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Run `python scripts/download_data.py` first."
        )
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def validate_raw_data(df: pd.DataFrame) -> None:
    """Raise :class:`DataValidationError` listing every problem found, or return None."""
    problems: list[str] = []

    if df.empty:
        problems.append("the dataset has no rows")

    missing = [column for column in RAW_COLUMNS if column not in df.columns]
    unexpected = [column for column in df.columns if column not in RAW_COLUMNS]
    if missing:
        problems.append(f"missing columns: {missing}")
    if unexpected:
        problems.append(f"unexpected columns: {unexpected}")

    if ID_COLUMN in df.columns:
        duplicated_ids = df.loc[df[ID_COLUMN].duplicated(), ID_COLUMN].unique().tolist()
        if duplicated_ids:
            problems.append(
                f"{len(duplicated_ids)} duplicated {ID_COLUMN} values, e.g. {duplicated_ids[:5]}"
            )
        blank_ids = int((df[ID_COLUMN].str.strip() == "").sum())
        if blank_ids:
            problems.append(f"{blank_ids} rows with a blank {ID_COLUMN}")

    if TARGET_COLUMN in df.columns:
        invalid_targets = sorted(set(df[TARGET_COLUMN]) - VALID_TARGET_VALUES)
        if invalid_targets:
            problems.append(
                f"{TARGET_COLUMN} has values outside {sorted(VALID_TARGET_VALUES)}: "
                f"{invalid_targets[:10]}"
            )

    if problems:
        raise DataValidationError(problems)


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    n_unique: int
    n_blank: int
    numeric_share: float
    top_values: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetProfile:
    n_rows: int
    n_columns: int
    n_duplicate_rows: int
    target_counts: dict[str, int]
    columns: tuple[ColumnProfile, ...]

    @property
    def churn_rate(self) -> float:
        total = sum(self.target_counts.values())
        return self.target_counts.get(POSITIVE_LABEL, 0) / total if total else 0.0


def profile_raw_data(df: pd.DataFrame, top_n: int = 5) -> DatasetProfile:
    """Summarise the raw strings column by column.

    ``n_blank`` counts empty or whitespace-only values. ``numeric_share`` is the
    share of non-blank values that parse as numbers, which shows columns that
    *should* be numeric and the ones where some values are not.
    """
    column_profiles = []
    for name in df.columns:
        values = df[name]
        stripped = values.str.strip()
        is_blank = stripped == ""
        non_blank = stripped[~is_blank]
        parsed = pd.to_numeric(non_blank, errors="coerce")
        numeric_share = float(parsed.notna().mean()) if len(non_blank) else 0.0
        column_profiles.append(
            ColumnProfile(
                name=name,
                n_unique=int(values.nunique()),
                n_blank=int(is_blank.sum()),
                numeric_share=numeric_share,
                top_values={str(k): int(v) for k, v in values.value_counts().head(top_n).items()},
            )
        )

    target_counts = (
        {str(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().items()}
        if TARGET_COLUMN in df.columns
        else {}
    )
    return DatasetProfile(
        n_rows=len(df),
        n_columns=df.shape[1],
        n_duplicate_rows=int(df.duplicated().sum()),
        target_counts=target_counts,
        columns=tuple(column_profiles),
    )
