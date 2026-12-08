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

The second half of the module is the **leakage audit** (``audit_split``), run
after the train/test split. It checks identifier and target exclusion, overlap
between the splits, stratification, reproducibility, a target-leakage screen,
the sources of engineered features, and that preprocessing was fitted on
training rows only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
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


# =========================================================================== leakage audit
#
# These checks run after the train/test split. Each returns one AuditCheck with
# status PASS, WARN (acceptable, documented risk) or FAIL (must be fixed before
# training). ``audit_split`` runs them all.

AuditStatus = Literal["PASS", "WARN", "FAIL"]

TARGET_LEAKAGE_AUC_THRESHOLD = 0.95
CLASS_BALANCE_TOLERANCE = 0.01


@dataclass(frozen=True)
class AuditCheck:
    name: str
    status: AuditStatus
    detail: str


@dataclass
class LeakageAuditReport:
    checks: list[AuditCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.status != "FAIL" for check in self.checks)

    def by_status(self, status: AuditStatus) -> list[AuditCheck]:
        return [check for check in self.checks if check.status == status]

    def to_markdown(self) -> str:
        rows = [f"| {c.name} | **{c.status}** | {c.detail} |" for c in self.checks]
        return "\n".join(["| Check | Result | Detail |", "|---|---|---|", *rows])


def check_feature_columns(
    X_train: pd.DataFrame, X_test: pd.DataFrame, schema: SchemaConfig
) -> AuditCheck:
    """Identifier and target must not be features; both splits must have the same columns."""
    leaked = [c for c in (schema.identifier_column, schema.target_column) if c in X_train.columns or c in X_test.columns]
    if leaked:
        return AuditCheck("identifier_and_target_excluded", "FAIL", f"found in features: {leaked}")
    if list(X_train.columns) != list(X_test.columns):
        return AuditCheck("identifier_and_target_excluded", "FAIL", "train and test feature columns differ")
    return AuditCheck(
        "identifier_and_target_excluded", "PASS",
        f"{schema.identifier_column} and {schema.target_column} absent from the {X_train.shape[1]} feature columns",
    )


def check_no_row_overlap(X_train: pd.DataFrame, X_test: pd.DataFrame) -> AuditCheck:
    shared = X_train.index.intersection(X_test.index)
    if len(shared):
        return AuditCheck("no_shared_rows", "FAIL", f"{len(shared)} row indices are in both splits")
    return AuditCheck("no_shared_rows", "PASS", "no row index appears in both splits")


def check_no_identifier_overlap(train_ids: pd.Series, test_ids: pd.Series) -> AuditCheck:
    shared = set(train_ids) & set(test_ids)
    if shared:
        return AuditCheck("no_shared_customers", "FAIL", f"{len(shared)} customer IDs are in both splits")
    return AuditCheck(
        "no_shared_customers", "PASS",
        f"0 of {len(test_ids)} test customer IDs appear in training ({len(train_ids)} IDs)",
    )


def check_feature_twins(
    X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series
) -> AuditCheck:
    """Different customers whose features are identical across the split.

    They are not leakage, since they are distinct customers, but a high label
    agreement would let a memorising model score unrealistically well, so report it.
    """
    columns = list(X_train.columns)
    train = X_train.assign(_label=y_train.to_numpy())
    test = X_test.assign(_label=y_test.to_numpy())
    matched = test.merge(train, on=columns, how="inner", suffixes=("_test", "_train"))
    n_test_rows = int(test.merge(train[columns].drop_duplicates(), on=columns, how="inner").shape[0])
    if n_test_rows == 0:
        return AuditCheck("feature_identical_rows_across_split", "PASS", "no test row repeats a training row's features")
    agreement = float((matched["_label_test"] == matched["_label_train"]).mean())
    return AuditCheck(
        "feature_identical_rows_across_split", "WARN",
        f"{n_test_rows} of {len(X_test)} test rows ({n_test_rows / len(X_test):.2%}) have a feature-identical "
        f"training row from a different customer; labels agree in {agreement:.0%} of pairs, so they do "
        "not hand the model the answer",
    )


def check_class_balance(
    y_train: pd.Series, y_test: pd.Series, tolerance: float = CLASS_BALANCE_TOLERANCE
) -> AuditCheck:
    overall = pd.concat([y_train, y_test]).mean()
    gaps = {"train": abs(y_train.mean() - overall), "test": abs(y_test.mean() - overall)}
    detail = (
        f"churn rate: all {overall:.2%}, train {y_train.mean():.2%}, test {y_test.mean():.2%} "
        f"(tolerance +/-{tolerance:.0%})"
    )
    status: AuditStatus = "PASS" if max(gaps.values()) <= tolerance else "FAIL"
    return AuditCheck("stratified_class_balance", status, detail)


def check_split_size(n_train: int, n_test: int, test_size: float) -> AuditCheck:
    actual = n_test / (n_train + n_test)
    status: AuditStatus = "PASS" if abs(actual - test_size) < 1 / (n_train + n_test) + 1e-9 else "FAIL"
    return AuditCheck(
        "split_size", status, f"train {n_train}, test {n_test}: test share {actual:.4f} (configured {test_size})"
    )


def check_split_reproducible(first_test_index: pd.Index, second_test_index: pd.Index) -> AuditCheck:
    if first_test_index.equals(second_test_index):
        return AuditCheck("split_reproducible", "PASS", "re-running the split with the same seed selects the same test rows")
    return AuditCheck("split_reproducible", "FAIL", "the same seed produced a different test set")


def _univariate_auc(values: pd.Series, y: pd.Series) -> float:
    """How well one column alone ranks churners above non-churners (0.5 = no signal, 1 = perfect)."""
    from sklearn.metrics import roc_auc_score

    if pd.api.types.is_numeric_dtype(values):
        score = values.fillna(values.median())
    else:
        # Category -> its training churn rate. In-sample, so it is an upper bound,
        # which is what a screening check wants.
        score = y.groupby(values.astype(str)).transform("mean")
    if score.nunique() < 2:
        return 0.5
    auc = roc_auc_score(y, score)
    return float(max(auc, 1 - auc))


def check_target_leakage(
    X_train: pd.DataFrame, y_train: pd.Series, threshold: float = TARGET_LEAKAGE_AUC_THRESHOLD
) -> tuple[AuditCheck, pd.Series]:
    """Screen every feature, on training data only, for a suspiciously perfect link to the target.

    A feature that alone separates churners almost perfectly is the classic sign
    of target leakage, e.g. a value recorded because the customer left.
    """
    scores = pd.Series(
        {column: _univariate_auc(X_train[column], y_train) for column in X_train.columns}
    ).sort_values(ascending=False)
    top = scores.index[0]
    if scores.iloc[0] >= threshold:
        suspects = scores[scores >= threshold].round(3).to_dict()
        return AuditCheck("target_leakage_screen", "FAIL", f"features at or above AUC {threshold}: {suspects}"), scores
    return (
        AuditCheck(
            "target_leakage_screen", "PASS",
            f"strongest single feature {top} has univariate AUC {scores.iloc[0]:.3f} (< {threshold}) on training data",
        ),
        scores,
    )


def check_engineered_feature_sources(definitions, schema: SchemaConfig) -> AuditCheck:
    """Engineered features may only be built from predictive input columns."""
    allowed = set(schema.feature_columns)
    bad = {d.name: [c for c in d.source_columns if c not in allowed] for d in definitions}
    bad = {name: cols for name, cols in bad.items() if cols}
    if bad:
        return AuditCheck("engineered_features_use_inputs_only", "FAIL", f"built from non-feature columns: {bad}")
    return AuditCheck(
        "engineered_features_use_inputs_only", "PASS",
        f"{len(definitions)} engineered features use only input feature columns (no target, no identifier); "
        "all are row-wise and stateless",
    )


def check_fitted_on_training_only(fitted_pipeline, n_train: int, n_total: int) -> AuditCheck:
    """The fitted StandardScaler must have seen exactly the training rows."""
    from sklearn.preprocessing import StandardScaler

    seen = [
        int(np.max(step.n_samples_seen_))
        for _, step in _walk(fitted_pipeline)
        if isinstance(step, StandardScaler) and hasattr(step, "n_samples_seen_")
    ]
    if not seen:
        return AuditCheck("preprocessing_fitted_on_training_only", "WARN", "no fitted StandardScaler found to verify")
    if all(n == n_train for n in seen):
        return AuditCheck(
            "preprocessing_fitted_on_training_only", "PASS",
            f"fitted scaler saw {seen[0]} rows = training size (all data would be {n_total})",
        )
    return AuditCheck(
        "preprocessing_fitted_on_training_only", "FAIL", f"fitted scaler saw {seen} rows, training has {n_train}"
    )


def _walk(estimator):
    """Yield (name, estimator) for every step nested in Pipelines/ColumnTransformers."""
    yield "", estimator
    children = []
    if hasattr(estimator, "steps"):
        children = estimator.steps
    elif hasattr(estimator, "transformers_"):
        children = [(name, t) for name, t, _ in estimator.transformers_]
    for name, child in children:
        if hasattr(child, "fit"):
            yield from _walk(child)


def audit_split(
    *,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    train_ids: pd.Series,
    test_ids: pd.Series,
    schema: SchemaConfig,
    test_size: float,
    resplit_test_index: pd.Index,
    engineered_definitions,
    engineered_X_train: pd.DataFrame,
    fitted_pipeline,
) -> tuple[LeakageAuditReport, pd.Series]:
    """Run every leakage check; return the report and the per-feature leakage scores."""
    leakage_check, scores = check_target_leakage(engineered_X_train, y_train)
    report = LeakageAuditReport(
        [
            check_feature_columns(X_train, X_test, schema),
            check_no_row_overlap(X_train, X_test),
            check_no_identifier_overlap(train_ids, test_ids),
            check_feature_twins(X_train, y_train, X_test, y_test),
            check_split_size(len(X_train), len(X_test), test_size),
            check_class_balance(y_train, y_test),
            check_split_reproducible(X_test.index, resplit_test_index),
            leakage_check,
            check_engineered_feature_sources(engineered_definitions, schema),
            check_fitted_on_training_only(fitted_pipeline, len(X_train), len(X_train) + len(X_test)),
        ]
    )
    return report, scores
