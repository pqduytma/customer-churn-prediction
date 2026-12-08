"""Tests for src/data/validate_data.py."""
from __future__ import annotations

import pandas as pd
import pytest

from src.data.load_data import load_raw_data
from src.data.validate_data import (
    DataValidationError,
    check_columns,
    check_duplicates,
    check_identifier,
    check_numeric_columns,
    check_numeric_ranges,
    check_target,
    check_whitespace,
    validate_raw_data,
)


def checks(issues) -> list[tuple[str, str]]:
    return [(issue.check, issue.severity) for issue in issues]


class TestValidRawData:
    def test_valid_frame_has_no_issues(self, raw_frame, schema):
        report = validate_raw_data(raw_frame, schema)
        assert report.issues == []
        assert report.is_valid
        report.raise_if_invalid()

    def test_empty_frame_is_an_error(self, raw_frame, schema):
        report = validate_raw_data(raw_frame.iloc[0:0], schema)
        assert ("not_empty", "error") in checks(report.issues)


class TestColumns:
    def test_missing_and_unexpected_columns_are_errors(self, raw_frame, schema):
        frame = raw_frame.drop(columns=["tenure"]).assign(extra=1)
        issues = check_columns(frame, schema)
        messages = " ".join(issue.message for issue in issues)
        assert checks(issues) == [("columns", "error"), ("columns", "error")]
        assert "['tenure']" in messages and "['extra']" in messages


class TestIdentifier:
    def test_duplicated_ids_are_errors(self, raw_frame, schema):
        raw_frame.loc[1, schema.identifier_column] = raw_frame.loc[0, schema.identifier_column]
        assert checks(check_identifier(raw_frame, schema)) == [("identifier", "error")]

    def test_blank_ids_are_errors(self, raw_frame, schema):
        raw_frame.loc[[1, 2], schema.identifier_column] = ["", "  "]
        issues = check_identifier(raw_frame, schema)
        assert checks(issues) == [("identifier", "error")]
        assert issues[0].count == 2


class TestTarget:
    @pytest.mark.parametrize("bad_label", ["yes", "", "1", "Maybe"])
    def test_labels_other_than_yes_no_are_errors(self, raw_frame, schema, bad_label):
        raw_frame.loc[0, schema.target_column] = bad_label
        issues = check_target(raw_frame, schema)
        assert checks(issues) == [("target", "error")]
        assert issues[0].count == 1


class TestNumericColumns:
    def test_blank_total_charges_is_a_warning_not_an_error(self, raw_frame, schema):
        # Mirrors the real file: blanks make pandas read the column as text.
        raw_frame["TotalCharges"] = raw_frame["TotalCharges"].astype(str)
        raw_frame.loc[[0, 3], "TotalCharges"] = [" ", ""]
        report = validate_raw_data(raw_frame, schema)
        assert checks(report.issues) == [("numeric_blank", "warning")]
        assert report.warnings[0].count == 2
        assert report.is_valid

    def test_text_in_a_numeric_column_is_an_error(self, raw_frame, schema):
        raw_frame["MonthlyCharges"] = raw_frame["MonthlyCharges"].astype(str)
        raw_frame.loc[0, "MonthlyCharges"] = "n/a"
        assert checks(check_numeric_columns(raw_frame, schema)) == [("numeric_text", "error")]

    @pytest.mark.parametrize(
        ("column", "value"),
        [("tenure", -1), ("MonthlyCharges", 0.0), ("MonthlyCharges", -5.0), ("TotalCharges", -0.01)],
    )
    def test_impossible_values_are_errors(self, raw_frame, schema, column, value):
        raw_frame.loc[0, column] = value
        assert checks(check_numeric_ranges(raw_frame, schema)) == [("numeric_range", "error")]

    def test_fractional_tenure_is_an_error(self, raw_frame, schema):
        raw_frame["tenure"] = raw_frame["tenure"].astype(float)
        raw_frame.loc[1, "tenure"] = 1.5
        assert checks(check_numeric_ranges(raw_frame, schema)) == [("numeric_range", "error")]

    def test_zero_tenure_and_zero_total_charges_are_allowed(self, raw_frame, schema):
        raw_frame.loc[0, ["tenure", "TotalCharges"]] = [0, 0.0]
        assert check_numeric_ranges(raw_frame, schema) == []


class TestDuplicates:
    def test_exact_duplicate_rows_are_a_warning_not_an_id_conflict(self, raw_frame, schema):
        frame = pd.concat([raw_frame, raw_frame.iloc[[0]]], ignore_index=True)
        report = validate_raw_data(frame, schema)
        assert checks(report.issues) == [("duplicates", "warning")]
        assert report.is_valid

    def test_same_id_on_different_rows_is_still_an_error(self, raw_frame, schema):
        conflicting = raw_frame.iloc[[0]].copy()
        conflicting["tenure"] = 99
        frame = pd.concat([raw_frame, conflicting], ignore_index=True)
        assert ("identifier", "error") in checks(validate_raw_data(frame, schema).issues)

    def test_rows_identical_except_id_are_a_warning(self, raw_frame, schema):
        copy = raw_frame.iloc[[0]].copy()
        copy[schema.identifier_column] = "9999-ZZZZZ"
        frame = pd.concat([raw_frame, copy], ignore_index=True)
        issues = check_duplicates(frame, schema)
        assert checks(issues) == [("duplicates", "warning")]
        assert issues[0].count == 1


class TestWhitespace:
    def test_padded_text_is_a_warning(self, raw_frame):
        raw_frame.loc[0, "gender"] = " value0 "
        assert checks(check_whitespace(raw_frame)) == [("whitespace", "warning")]


class TestReport:
    def test_collects_every_error_and_raises_with_all_of_them(self, raw_frame, schema):
        frame = raw_frame.drop(columns=["gender"])
        frame.loc[0, schema.target_column] = "Maybe"
        frame.loc[1, "tenure"] = -3
        report = validate_raw_data(frame, schema)
        assert {issue.check for issue in report.errors} == {"columns", "target", "numeric_range"}
        with pytest.raises(DataValidationError) as excinfo:
            report.raise_if_invalid()
        assert len(excinfo.value.errors) == 3


class TestRealDataset:
    """Runs against the downloaded file; skipped (and reported) if it is absent."""

    @pytest.fixture(scope="class")
    def real_frame(self, config):
        if not config.raw_data_path.exists():
            pytest.skip("raw dataset not downloaded: run scripts/download_data.py")
        return load_raw_data(config=config)

    def test_has_no_validation_errors(self, real_frame, schema):
        report = validate_raw_data(real_frame, schema)
        assert report.errors == [], report.to_text()

    def test_reports_the_known_quality_issues(self, real_frame, schema):
        warnings = {issue.message for issue in validate_raw_data(real_frame, schema).warnings}
        assert any(message.startswith("TotalCharges has 11 blank values") for message in warnings)

    def test_identifier_is_unique_and_not_a_feature(self, real_frame, schema):
        assert real_frame[schema.identifier_column].is_unique
        assert schema.identifier_column not in schema.feature_columns
