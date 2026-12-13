"""Shared fixtures: the real schema from configs/config.yaml and a small, valid raw frame."""
from __future__ import annotations

import matplotlib

# Tests only save figures to files. The non-interactive backend needs no display and no Tk, whose
# interpreter intermittently failed on Windows when many figures were created in one session.
matplotlib.use("Agg")

import pandas as pd  # noqa: E402
import pytest

from src.config import ProjectConfig, SchemaConfig, get_config


@pytest.fixture(scope="session")
def config() -> ProjectConfig:
    return get_config()


@pytest.fixture(scope="session")
def schema(config: ProjectConfig) -> SchemaConfig:
    return config.schema


def build_raw_frame(schema: SchemaConfig, n_rows: int = 6) -> pd.DataFrame:
    """A frame shaped like the raw CSV after loading: valid, with distinct rows."""
    rows = []
    for i in range(n_rows):
        row = {column: f"value{i % 3}" for column in schema.categorical_features}
        row.update(
            {
                schema.identifier_column: f"{1000 + i:04d}-ABCDE",
                "SeniorCitizen": i % 2,
                "tenure": i,
                "MonthlyCharges": 20.0 + i,
                "TotalCharges": (20.0 + i) * i,
                schema.target_column: schema.target_positive_label
                if i % 2
                else schema.target_negative_label,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=list(schema.expected_columns))


@pytest.fixture
def raw_frame(schema: SchemaConfig) -> pd.DataFrame:
    return build_raw_frame(schema)
