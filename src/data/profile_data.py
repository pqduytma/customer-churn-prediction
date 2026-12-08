"""Describe the raw dataset: structure, types, missing values, duplicates, target.

These functions only *measure*; they never change the data. They are shared by
the exploration notebook and ``scripts/investigate_data.py`` so both report the
same numbers.
"""
from __future__ import annotations

import pandas as pd

from src.config import SchemaConfig
from src.data.validate_data import parse_numeric

ROLE_EXPECTED_TYPE = {
    "identifier": "string identifier",
    "target": "binary label",
    "numerical": "numeric",
    "categorical": "categorical",
}


def column_role(column: str, schema: SchemaConfig) -> str:
    if column == schema.identifier_column:
        return "identifier"
    if column == schema.target_column:
        return "target"
    if column in schema.numerical_features:
        return "numerical"
    if column in schema.categorical_features:
        return "categorical"
    return "unassigned"


def _blank_mask(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip() == ""


def column_overview(df: pd.DataFrame, schema: SchemaConfig, n_examples: int = 4) -> pd.DataFrame:
    """One row per column: role, pandas dtype vs expected type, uniques, missing, blanks.

    ``dtype_ok`` is False when a numerical feature was not read as a number, which
    is how text-encoded numbers such as ``TotalCharges`` show up.
    """
    rows = []
    for column in df.columns:
        series = df[column]
        role = column_role(column, schema)
        is_numeric_dtype = pd.api.types.is_numeric_dtype(series)
        rows.append(
            {
                "column": column,
                "role": role,
                "pandas_dtype": str(series.dtype),
                "expected_type": ROLE_EXPECTED_TYPE.get(role, "unknown"),
                "dtype_ok": is_numeric_dtype if role == "numerical" else True,
                "n_unique": int(series.nunique()),
                "n_missing": int(series.isna().sum()),
                "n_blank": int(_blank_mask(series).sum()),
                "examples": ", ".join(map(str, series.drop_duplicates().head(n_examples))),
            }
        )
    return pd.DataFrame(rows).set_index("column")


def target_distribution(df: pd.DataFrame, schema: SchemaConfig) -> pd.DataFrame:
    counts = df[schema.target_column].astype(str).value_counts()
    encoding = {schema.target_positive_label: 1, schema.target_negative_label: 0}
    return pd.DataFrame(
        {
            "encoded_as": [encoding.get(label) for label in counts.index],
            "count": counts.to_numpy(),
            "share": (counts / counts.sum()).round(4).to_numpy(),
        },
        index=counts.index.rename(schema.target_column),
    )


def duplicate_summary(df: pd.DataFrame, schema: SchemaConfig) -> dict[str, int]:
    attribute_columns = [c for c in df.columns if c != schema.identifier_column]
    return {
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_identifiers": int(df[schema.identifier_column].duplicated().sum()),
        "rows_duplicated_except_identifier": int(df.duplicated(subset=attribute_columns).sum()),
    }


def numeric_summary(df: pd.DataFrame, schema: SchemaConfig) -> pd.DataFrame:
    """Descriptive statistics of the numerical features after a check-only parse.

    ``n_unparsed`` counts the values (blanks included) that are not numbers.
    """
    summaries = {}
    for column in schema.numerical_features:
        values = parse_numeric(df[column])
        stats = values.describe()
        stats["n_unparsed"] = int(values.isna().sum())
        summaries[column] = stats
    return pd.DataFrame(summaries).T.round(2)


def identifier_assessment(df: pd.DataFrame, schema: SchemaConfig) -> dict[str, object]:
    """Evidence for treating the identifier as a non-feature."""
    ids = df[schema.identifier_column].astype(str)
    return {
        "column": schema.identifier_column,
        "n_rows": len(ids),
        "n_unique": int(ids.nunique()),
        "unique_ratio": round(ids.nunique() / len(ids), 4) if len(ids) else 0.0,
        "pattern_NNNN-AAAAA_share": round(float(ids.str.fullmatch(r"\d{4}-[A-Z]{5}").mean()), 4)
        if len(ids)
        else 0.0,
        "listed_as_feature": schema.identifier_column in schema.feature_columns,
    }
