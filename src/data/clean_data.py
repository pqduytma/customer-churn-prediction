"""Turn the raw Telco frame into a typed, model-ready frame, and log every change.

Cleaning applies only **deterministic, row-wise rules**: each output row depends
on that row alone. Nothing here learns a statistic from the data (no means, no
medians, no modes), so cleaning the full dataset before the train/test split
cannot leak information. Statistical imputation and scaling are fitted later, on
the training split only, in ``src/features/preprocessing.py``.

Every rule that changes or removes records adds a :class:`CleaningStep`, with
the number of rows affected and the reason, so nothing is discarded silently.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import SchemaConfig
from src.data.validate_data import parse_numeric, validate_raw_data

SENIOR_CITIZEN_LABELS = {"0": "No", "1": "Yes"}


@dataclass(frozen=True)
class CleaningStep:
    name: str
    rows_affected: int
    action: str
    reason: str


@dataclass
class CleaningResult:
    data: pd.DataFrame
    rows_in: int
    steps: list[CleaningStep] = field(default_factory=list)

    @property
    def rows_out(self) -> int:
        return len(self.data)

    def log(self) -> pd.DataFrame:
        return pd.DataFrame([step.__dict__ for step in self.steps]).set_index("name")


class CleanDataError(ValueError):
    """The cleaned frame broke an invariant: a bug in the cleaning rules."""


def _strip_text(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Strip surrounding whitespace from text cells; return the number of rows changed."""
    df = df.copy()
    changed = pd.Series(False, index=df.index)
    for column in df.select_dtypes(include="object").columns:
        stripped = df[column].str.strip()
        changed |= stripped != df[column]
        df[column] = stripped
    return df, int(changed.sum())


def _clean_total_charges(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Convert TotalCharges to float.

    A blank on a ``tenure == 0`` row means the customer has not been billed yet,
    so its true value is 0.0, a fact rather than an estimate. A blank on any other
    row has no such meaning and is left as NaN for the pipeline's imputer, which
    is fitted on training data only.
    """
    df = df.copy()
    is_blank = df["TotalCharges"].astype(str).str.strip() == ""
    new_customer = df["tenure"] == 0
    billed_zero = is_blank & new_customer
    unexplained = is_blank & ~new_customer
    values = parse_numeric(df["TotalCharges"])
    values[billed_zero] = 0.0
    df["TotalCharges"] = values.astype("float64")
    return df, int(billed_zero.sum()), int(unexplained.sum())


def clean_raw_data(raw: pd.DataFrame, schema: SchemaConfig) -> CleaningResult:
    """Validate, then clean. Raises ``DataValidationError`` on a file with errors."""
    validate_raw_data(raw, schema).raise_if_invalid()
    result = CleaningResult(data=raw.copy(), rows_in=len(raw))
    steps = result.steps

    df, billed_zero, unexplained = _clean_total_charges(result.data)
    steps.append(CleaningStep(
        "total_charges_new_customers", billed_zero, "blank TotalCharges -> 0.0",
        "blank only where tenure == 0: not billed yet, so the true total is 0",
    ))
    steps.append(CleaningStep(
        "total_charges_unexplained_blanks", unexplained, "left as NaN for the pipeline imputer",
        "no row-level rule explains it; imputation must be learned on training data only",
    ))

    df, stripped = _strip_text(df)
    steps.append(CleaningStep(
        "strip_whitespace", stripped, "removed surrounding spaces from text values",
        "padding is not information and would create spurious categories",
    ))

    exact_duplicates = df.duplicated()
    steps.append(CleaningStep(
        "drop_exact_duplicates", int(exact_duplicates.sum()), "dropped repeated rows (first kept)",
        "an identical row, ID included, is the same record entered twice",
    ))
    df = df.loc[~exact_duplicates]

    attributes = [c for c in df.columns if c != schema.identifier_column]
    lookalike_mask = df.duplicated(subset=attributes, keep=False)
    lookalike_tenures = sorted(int(t) for t in df.loc[lookalike_mask, "tenure"].unique())
    steps.append(CleaningStep(
        "keep_lookalike_customers", int(lookalike_mask.sum()), "kept (no change)",
        "rows identical except customerID have distinct IDs, so they are different "
        f"customers on the same plan (tenure values: {lookalike_tenures})",
    ))


    df["tenure"] = df["tenure"].astype("int64")
    df["MonthlyCharges"] = df["MonthlyCharges"].astype("float64")
    steps.append(CleaningStep(
        "numeric_types", len(df), "tenure -> int64, MonthlyCharges/TotalCharges -> float64",
        "numerical features must be numbers, not text",
    ))

    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str).map(SENIOR_CITIZEN_LABELS)
    steps.append(CleaningStep(
        "senior_citizen_labels", len(df), "0/1 -> No/Yes",
        "a yes/no flag, encoded like every other binary categorical column",
    ))

    df[schema.target_column] = (
        df[schema.target_column].map({schema.target_positive_label: 1, schema.target_negative_label: 0})
        .astype("int64")
    )
    steps.append(CleaningStep(
        "encode_target", len(df),
        f"{schema.target_positive_label} -> 1, {schema.target_negative_label} -> 0",
        "binary classification target: 1 = churned, 0 = retained",
    ))

    result.data = df.reset_index(drop=True)
    check_clean_data(result.data, schema)
    return result


def check_clean_data(df: pd.DataFrame, schema: SchemaConfig) -> None:
    """Assert the invariants every downstream step relies on."""
    problems = []
    for column in schema.numerical_features:
        if not pd.api.types.is_numeric_dtype(df[column]):
            problems.append(f"{column} is {df[column].dtype}, expected numeric")
        elif np.isinf(df[column]).any():
            problems.append(f"{column} contains infinite values")
    for column in schema.categorical_features:
        if df[column].isna().any():
            problems.append(f"{column} has missing values after cleaning")
    if not df[schema.target_column].isin([0, 1]).all():
        problems.append(f"{schema.target_column} is not 0/1")
    if not df[schema.identifier_column].is_unique:
        problems.append(f"{schema.identifier_column} is not unique")
    if problems:
        raise CleanDataError("; ".join(problems))


def split_features_target(df: pd.DataFrame, schema: SchemaConfig) -> tuple[pd.DataFrame, pd.Series]:
    """Select the configured features and the target.

    Columns are chosen explicitly from the schema, so the identifier (and anything
    else not declared as a feature) can never reach the model.
    """
    features = df.loc[:, list(schema.feature_columns)].copy()
    target = df[schema.target_column].copy()
    return features, target
