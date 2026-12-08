"""Tests for the raw-layer loader, validator and profiler in churn.data."""
from __future__ import annotations

import pandas as pd
import pytest

from churn.config import ID_COLUMN, RAW_DATA_PATH, TARGET_COLUMN
from churn.data import (
    RAW_COLUMNS,
    DataValidationError,
    load_raw_data,
    profile_raw_data,
    validate_raw_data,
)


def make_raw_frame(n_rows: int = 4) -> pd.DataFrame:
    """A small raw frame with the real schema; every value a string, as on disk."""
    rows = []
    for i in range(n_rows):
        row = {column: "x" for column in RAW_COLUMNS}
        row.update(
            {
                ID_COLUMN: f"ID-{i:04d}",
                "SeniorCitizen": str(i % 2),
                "tenure": str(i),
                "MonthlyCharges": f"{20 + i}.5",
                "TotalCharges": f"{(20 + i) * i}.5",
                TARGET_COLUMN: "Yes" if i % 2 else "No",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=list(RAW_COLUMNS))


@pytest.fixture
def raw_csv(tmp_path):
    def write(df: pd.DataFrame):
        path = tmp_path / "raw.csv"
        df.to_csv(path, index=False)
        return path

    return write


class TestLoadRawData:
    def test_reads_every_column_as_string(self, raw_csv):
        df = load_raw_data(raw_csv(make_raw_frame()))
        assert all(df[column].map(type).eq(str).all() for column in df.columns)

    def test_keeps_blank_and_na_text_instead_of_converting_to_nan(self, raw_csv):
        frame = make_raw_frame()
        frame.loc[0, "TotalCharges"] = " "
        frame.loc[1, "MultipleLines"] = "NA"
        df = load_raw_data(raw_csv(frame))
        assert df.loc[0, "TotalCharges"] == " "
        assert df.loc[1, "MultipleLines"] == "NA"
        assert not df.isna().any().any()

    def test_missing_file_names_the_download_script(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="download_data.py"):
            load_raw_data(tmp_path / "absent.csv")


class TestValidateRawData:
    def test_accepts_a_well_formed_frame(self):
        validate_raw_data(make_raw_frame())

    def test_rejects_an_empty_frame(self):
        with pytest.raises(DataValidationError, match="no rows"):
            validate_raw_data(make_raw_frame(0))

    def test_reports_missing_and_unexpected_columns(self):
        frame = make_raw_frame().drop(columns=["tenure"]).assign(extra="1")
        with pytest.raises(DataValidationError) as excinfo:
            validate_raw_data(frame)
        message = str(excinfo.value)
        assert "missing columns: ['tenure']" in message
        assert "unexpected columns: ['extra']" in message

    def test_rejects_duplicated_and_blank_customer_ids(self):
        frame = make_raw_frame()
        frame.loc[1, ID_COLUMN] = frame.loc[0, ID_COLUMN]
        frame.loc[2, ID_COLUMN] = "  "
        with pytest.raises(DataValidationError) as excinfo:
            validate_raw_data(frame)
        assert len(excinfo.value.problems) == 2

    def test_rejects_target_values_other_than_yes_no(self):
        frame = make_raw_frame()
        frame.loc[0, TARGET_COLUMN] = "yes"
        with pytest.raises(DataValidationError, match="'yes'"):
            validate_raw_data(frame)

    def test_collects_every_problem_in_one_error(self):
        frame = make_raw_frame().drop(columns=["gender"])
        frame.loc[0, TARGET_COLUMN] = "Maybe"
        with pytest.raises(DataValidationError) as excinfo:
            validate_raw_data(frame)
        assert len(excinfo.value.problems) == 2


class TestProfileRawData:
    def test_counts_rows_target_and_churn_rate(self):
        profile = profile_raw_data(make_raw_frame(4))
        assert profile.n_rows == 4
        assert profile.n_columns == len(RAW_COLUMNS)
        assert profile.target_counts == {"No": 2, "Yes": 2}
        assert profile.churn_rate == pytest.approx(0.5)

    def test_counts_whitespace_only_values_as_blank(self):
        frame = make_raw_frame()
        frame.loc[[0, 2], "TotalCharges"] = [" ", ""]
        column = {c.name: c for c in profile_raw_data(frame).columns}["TotalCharges"]
        assert column.n_blank == 2
        assert column.numeric_share == pytest.approx(1.0)

    def test_numeric_share_exposes_non_numeric_text(self):
        frame = make_raw_frame()
        frame.loc[0, "MonthlyCharges"] = "n/a"
        column = {c.name: c for c in profile_raw_data(frame).columns}["MonthlyCharges"]
        assert column.numeric_share == pytest.approx(0.75)

    def test_counts_fully_duplicated_rows(self):
        frame = make_raw_frame()
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        assert profile_raw_data(frame).n_duplicate_rows == 1


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="raw dataset not downloaded")
def test_downloaded_dataset_passes_validation():
    df = load_raw_data()
    validate_raw_data(df)
    assert len(df) > 0
