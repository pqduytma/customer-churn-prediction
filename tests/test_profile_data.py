"""Tests for src/data/profile_data.py."""
from __future__ import annotations

import pandas as pd
import pytest

from src.data import profile_data


def test_column_overview_assigns_roles_and_flags_text_numbers(raw_frame, schema):
    raw_frame["TotalCharges"] = raw_frame["TotalCharges"].astype(str)
    raw_frame.loc[0, "TotalCharges"] = " "
    overview = profile_data.column_overview(raw_frame, schema)

    assert overview.loc[schema.identifier_column, "role"] == "identifier"
    assert overview.loc[schema.target_column, "role"] == "target"
    assert overview.loc["SeniorCitizen", "role"] == "categorical"
    assert overview.loc["tenure", "dtype_ok"]
    assert not overview.loc["TotalCharges", "dtype_ok"]
    assert overview.loc["TotalCharges", "n_blank"] == 1
    assert overview.loc["TotalCharges", "n_missing"] == 0


def test_target_distribution_counts_shares_and_encoding(raw_frame, schema):
    raw_frame.loc[:, schema.target_column] = ["Yes", "No", "No", "No", "Yes", "No"]
    target = profile_data.target_distribution(raw_frame, schema)
    assert target.loc["No", "count"] == 4 and target.loc["Yes", "count"] == 2
    assert target.loc["Yes", "encoded_as"] == 1 and target.loc["No", "encoded_as"] == 0
    assert target["share"].sum() == pytest.approx(1.0)


def test_duplicate_summary_separates_exact_and_id_only_duplicates(raw_frame, schema):
    renamed = raw_frame.iloc[[1]].copy()
    renamed[schema.identifier_column] = "9999-ZZZZZ"
    frame = pd.concat([raw_frame, raw_frame.iloc[[0]], renamed], ignore_index=True)
    assert profile_data.duplicate_summary(frame, schema) == {
        "exact_duplicate_rows": 1,
        "duplicate_identifiers": 1,
        "rows_duplicated_except_identifier": 2,
    }


def test_numeric_summary_counts_unparsed_values(raw_frame, schema):
    raw_frame["TotalCharges"] = raw_frame["TotalCharges"].astype(str)
    raw_frame.loc[[0, 1], "TotalCharges"] = ["", " "]
    summary = profile_data.numeric_summary(raw_frame, schema)
    assert summary.loc["TotalCharges", "n_unparsed"] == 2
    assert summary.loc["TotalCharges", "count"] == len(raw_frame) - 2
    assert summary.loc["tenure", "n_unparsed"] == 0


def test_identifier_assessment(raw_frame, schema):
    assessment = profile_data.identifier_assessment(raw_frame, schema)
    assert assessment["unique_ratio"] == 1.0
    assert assessment["pattern_NNNN-AAAAA_share"] == 1.0
    assert assessment["listed_as_feature"] is False
