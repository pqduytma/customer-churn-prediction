"""Validate the raw churn dataset against the schema in configs/config.yaml.

Each check returns a list of :class:`ValidationIssue`. There are two severities:

* ``error``: the file is not the dataset this project was built for (wrong
  columns, one ID on different rows, unknown target labels, impossible values).
  Nothing downstream should run on it.
* ``warning``: a known data-quality problem that preprocessing must handle
  (blank ``TotalCharges``, stray whitespace, exact duplicate rows,
  rows identical apart from the ID).

``validate_raw_data`` runs every check and returns one report, so a bad file
shows all of its problems at once instead of one per run.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from src.config import SchemaConfig

Severity = Literal["error", "warning"]

# Lower bounds that hold for any real customer: tenure is whole months, charges
# cannot be negative, and every customer in the file pays a monthly charge.
NUMERIC_LOWER_BOUNDS: dict[str, tuple[float, bool]] = {
    # column: (bound, strictly_greater)
    "tenure": (0, False),
    "MonthlyCharges": (0, True),
    "TotalCharges": (0, False),
}


@dataclass(frozen=True)
class ValidationIssue:
    check: str
    severity: Severity
    message: str
    count: int = 0


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def raise_if_invalid(self) -> None:
        if self.errors:
            raise DataValidationError(self.errors)

    def to_text(self) -> str:
        if not self.issues:
            return "No validation issues."
        return "\n".join(f"[{i.severity.upper()}] {i.check}: {i.message}" for i in self.issues)


class DataValidationError(ValueError):
    def __init__(self, errors: list[ValidationIssue]) -> None:
        self.errors = errors
        super().__init__(
            "Raw data failed validation:\n" + "\n".join(f"- {e.check}: {e.message}" for e in errors)
        )


def _text(series: pd.Series) -> pd.Series:
    """Values as stripped strings, whatever dtype pandas inferred."""
    return series.astype(str).str.strip()


def parse_numeric(series: pd.Series) -> pd.Series:
    """Numbers where the value parses, NaN for blanks and text. For checking only."""
    text = _text(series)
    return pd.to_numeric(text.where(text != ""), errors="coerce")


def check_not_empty(df: pd.DataFrame) -> list[ValidationIssue]:
    if df.empty:
        return [ValidationIssue("not_empty", "error", "the dataset has no rows")]
    return []


def check_columns(df: pd.DataFrame, schema: SchemaConfig) -> list[ValidationIssue]:
    expected = schema.expected_columns
    issues = []
    missing = [c for c in expected if c not in df.columns]
    unexpected = [c for c in df.columns if c not in expected]
    if missing:
        issues.append(ValidationIssue("columns", "error", f"missing columns: {missing}", len(missing)))
    if unexpected:
        issues.append(
            ValidationIssue("columns", "error", f"unexpected columns: {unexpected}", len(unexpected))
        )
    return issues


def check_identifier(df: pd.DataFrame, schema: SchemaConfig) -> list[ValidationIssue]:
    column = schema.identifier_column
    if column not in df.columns:
        return []
    # Exact duplicate rows are reported by check_duplicates and removed in
    # cleaning; only an ID shared by *different* rows is a conflict here.
    ids = _text(df.loc[~df.duplicated(), column])
    issues = []
    blank = int((ids == "").sum())
    if blank:
        issues.append(ValidationIssue("identifier", "error", f"{blank} rows with a blank {column}", blank))
    duplicated = ids[(ids != "") & ids.duplicated(keep=False)]
    if not duplicated.empty:
        examples = sorted(duplicated.unique())[:5]
        issues.append(
            ValidationIssue(
                "identifier",
                "error",
                f"{duplicated.nunique()} {column} values appear more than once, e.g. {examples}",
                int(duplicated.nunique()),
            )
        )
    return issues


def check_target(df: pd.DataFrame, schema: SchemaConfig) -> list[ValidationIssue]:
    column = schema.target_column
    if column not in df.columns:
        return []
    values = df[column].astype(str)
    invalid = values[~values.isin(schema.target_labels)]
    if invalid.empty:
        return []
    return [
        ValidationIssue(
            "target",
            "error",
            f"{len(invalid)} {column} values outside {sorted(schema.target_labels)}: "
            f"{sorted(invalid.unique())[:10]}",
            len(invalid),
        )
    ]


def check_numeric_columns(df: pd.DataFrame, schema: SchemaConfig) -> list[ValidationIssue]:
    """Blank numeric values are a warning (preprocessing decides what they mean);
    non-blank text in a numeric column is an error (the column is not what we think)."""
    issues = []
    for column in schema.numerical_features:
        if column not in df.columns:
            continue
        text = _text(df[column])
        blank = int((text == "").sum())
        unparseable = text[(text != "") & parse_numeric(df[column]).isna()]
        if blank:
            issues.append(
                ValidationIssue(
                    "numeric_blank",
                    "warning",
                    f"{column} has {blank} blank values (stored as text, dtype {df[column].dtype})",
                    blank,
                )
            )
        if not unparseable.empty:
            issues.append(
                ValidationIssue(
                    "numeric_text",
                    "error",
                    f"{column} has {len(unparseable)} non-numeric values, e.g. "
                    f"{sorted(unparseable.unique())[:5]}",
                    len(unparseable),
                )
            )
    return issues


def check_numeric_ranges(df: pd.DataFrame, schema: SchemaConfig) -> list[ValidationIssue]:
    issues = []
    for column in schema.numerical_features:
        if column not in df.columns or column not in NUMERIC_LOWER_BOUNDS:
            continue
        bound, strict = NUMERIC_LOWER_BOUNDS[column]
        values = parse_numeric(df[column])
        out_of_range = values <= bound if strict else values < bound
        count = int(out_of_range.sum())
        if count:
            comparison = ">" if strict else ">="
            issues.append(
                ValidationIssue(
                    "numeric_range",
                    "error",
                    f"{column} has {count} values that are not {comparison} {bound}",
                    count,
                )
            )
    if "tenure" in schema.numerical_features and "tenure" in df.columns:
        tenure = parse_numeric(df["tenure"])
        fractional = int((tenure.notna() & (tenure % 1 != 0)).sum())
        if fractional:
            issues.append(
                ValidationIssue(
                    "numeric_range", "error", f"tenure has {fractional} non-whole month values", fractional
                )
            )
    return issues


def check_duplicates(df: pd.DataFrame, schema: SchemaConfig) -> list[ValidationIssue]:
    """Both are warnings. An exact duplicate row (ID included) is the same record
    twice: cleaning drops the copy and logs it. Rows identical apart from the ID
    are different customers who can share every attribute; they are worth knowing
    about because they can sit on both sides of a train/test split."""
    issues = []
    exact = int(df.duplicated().sum())
    if exact:
        issues.append(
            ValidationIssue("duplicates", "warning", f"{exact} exact duplicate rows (ID included)", exact)
        )
    attribute_columns = [c for c in df.columns if c != schema.identifier_column]
    if attribute_columns:
        same_attributes = int(df.duplicated(subset=attribute_columns).sum())
        if same_attributes > exact:
            issues.append(
                ValidationIssue(
                    "duplicates",
                    "warning",
                    f"{same_attributes} rows repeat another row in every column except "
                    f"{schema.identifier_column}",
                    same_attributes,
                )
            )
    return issues


def check_whitespace(df: pd.DataFrame) -> list[ValidationIssue]:
    """Leading/trailing whitespace in text cells (blank cells are reported elsewhere)."""
    issues = []
    for column in df.select_dtypes(include="object").columns:
        raw = df[column].astype(str)
        padded = int(((raw != raw.str.strip()) & (raw.str.strip() != "")).sum())
        if padded:
            issues.append(
                ValidationIssue(
                    "whitespace", "warning", f"{column} has {padded} values with surrounding spaces", padded
                )
            )
    return issues


def validate_raw_data(df: pd.DataFrame, schema: SchemaConfig) -> ValidationReport:
    """Run every check and collect all issues into one report."""
    return ValidationReport(
        [
            *check_not_empty(df),
            *check_columns(df, schema),
            *check_identifier(df, schema),
            *check_target(df, schema),
            *check_numeric_columns(df, schema),
            *check_numeric_ranges(df, schema),
            *check_duplicates(df, schema),
            *check_whitespace(df),
        ]
    )
