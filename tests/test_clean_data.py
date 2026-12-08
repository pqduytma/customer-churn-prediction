"""Tests for src/data/clean_data.py and src/data/split_data.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.clean_data import (
    CleanDataError,
    check_clean_data,
    clean_raw_data,
    split_features_target,
)
from src.data.load_data import load_raw_data
from src.data.split_data import split_train_test
from src.data.validate_data import DataValidationError
from tests.conftest import build_raw_frame


def step(result, name):
    return result.log().loc[name, "rows_affected"]


class TestCleanRawData:
    def test_types_target_and_labels(self, raw_frame, schema):
        cleaned = clean_raw_data(raw_frame, schema).data
        assert cleaned["tenure"].dtype == "int64"
        assert cleaned["MonthlyCharges"].dtype == "float64"
        assert cleaned["TotalCharges"].dtype == "float64"
        assert set(cleaned["SeniorCitizen"]) == {"No", "Yes"}
        assert cleaned[schema.target_column].tolist() == [0, 1, 0, 1, 0, 1]

    def test_no_rows_dropped_from_a_clean_frame_and_every_step_logged(self, raw_frame, schema):
        result = clean_raw_data(raw_frame, schema)
        assert result.rows_in == result.rows_out == len(raw_frame)
        assert {"drop_exact_duplicates", "total_charges_new_customers", "encode_target"} <= set(result.log().index)
        assert result.log()["reason"].str.len().gt(0).all()

    def test_blank_total_charges_for_new_customer_becomes_zero(self, raw_frame, schema):
        raw_frame["TotalCharges"] = raw_frame["TotalCharges"].astype(str)
        raw_frame.loc[0, ["tenure", "TotalCharges"]] = [0, " "]
        result = clean_raw_data(raw_frame, schema)
        assert result.data.loc[0, "TotalCharges"] == 0.0
        assert step(result, "total_charges_new_customers") == 1
        assert step(result, "total_charges_unexplained_blanks") == 0

    def test_blank_total_charges_for_existing_customer_is_left_for_the_imputer(self, raw_frame, schema):
        raw_frame["TotalCharges"] = raw_frame["TotalCharges"].astype(str)
        raw_frame.loc[3, "TotalCharges"] = ""  # tenure == 3
        result = clean_raw_data(raw_frame, schema)
        assert np.isnan(result.data.loc[3, "TotalCharges"])
        assert step(result, "total_charges_unexplained_blanks") == 1

    def test_exact_duplicate_is_dropped_and_logged(self, raw_frame, schema):
        frame = pd.concat([raw_frame, raw_frame.iloc[[2]]], ignore_index=True)
        result = clean_raw_data(frame, schema)
        assert result.rows_in == len(frame) and result.rows_out == len(raw_frame)
        assert step(result, "drop_exact_duplicates") == 1

    def test_lookalike_customers_are_kept_and_logged(self, raw_frame, schema):
        copy = raw_frame.iloc[[1]].copy()
        copy[schema.identifier_column] = "9999-ZZZZZ"
        frame = pd.concat([raw_frame, copy], ignore_index=True)
        result = clean_raw_data(frame, schema)
        assert result.rows_out == len(frame)
        assert step(result, "keep_lookalike_customers") == 2

    def test_whitespace_is_stripped_and_counted(self, raw_frame, schema):
        raw_frame.loc[0, "gender"] = " value0 "
        result = clean_raw_data(raw_frame, schema)
        assert result.data.loc[0, "gender"] == "value0"
        assert step(result, "strip_whitespace") == 1

    def test_invalid_file_is_rejected_not_silently_repaired(self, raw_frame, schema):
        raw_frame.loc[0, schema.target_column] = "Maybe"
        with pytest.raises(DataValidationError):
            clean_raw_data(raw_frame, schema)

    def test_input_frame_is_not_modified(self, raw_frame, schema):
        before = raw_frame.copy()
        clean_raw_data(raw_frame, schema)
        pd.testing.assert_frame_equal(raw_frame, before)


class TestCheckCleanData:
    def test_rejects_text_numbers_and_bad_target(self, raw_frame, schema):
        cleaned = clean_raw_data(raw_frame, schema).data
        cleaned["tenure"] = cleaned["tenure"].astype(str)
        cleaned.loc[0, schema.target_column] = 2
        with pytest.raises(CleanDataError, match="tenure.*Churn"):
            check_clean_data(cleaned, schema)


class TestSplitFeaturesTarget:
    def test_identifier_and_target_are_excluded_from_features(self, raw_frame, schema):
        X, y = split_features_target(clean_raw_data(raw_frame, schema).data, schema)
        assert list(X.columns) == list(schema.feature_columns)
        assert schema.identifier_column not in X.columns
        assert schema.target_column not in X.columns
        assert y.name == schema.target_column


class TestSplitTrainTest:
    @pytest.fixture
    def xy(self, schema):
        cleaned = clean_raw_data(build_raw_frame(schema, n_rows=200), schema).data
        return split_features_target(cleaned, schema)

    def test_sizes_disjoint_and_stratified(self, xy):
        X, y = xy
        split = split_train_test(X, y, test_size=0.25, random_seed=0)
        assert len(split.X_test) == 50 and len(split.X_train) == 150
        assert set(split.X_train.index).isdisjoint(split.X_test.index)
        assert split.y_train.mean() == pytest.approx(y.mean())
        assert split.y_test.mean() == pytest.approx(y.mean())

    def test_same_seed_same_split_different_seed_different_split(self, xy):
        X, y = xy
        a = split_train_test(X, y, 0.25, random_seed=42)
        b = split_train_test(X, y, 0.25, random_seed=42)
        c = split_train_test(X, y, 0.25, random_seed=7)
        assert a.X_test.index.equals(b.X_test.index)
        assert not a.X_test.index.equals(c.X_test.index)


class TestRealDataset:
    @pytest.fixture(scope="class")
    def result(self, config):
        if not config.raw_data_path.exists():
            pytest.skip("raw dataset not downloaded: run scripts/download_data.py")
        return clean_raw_data(load_raw_data(config=config), config.schema)

    def test_keeps_every_record_and_leaves_no_missing_values(self, result):
        assert result.rows_in == result.rows_out == 7043
        assert result.data.isna().sum().sum() == 0

    def test_new_customers_have_zero_total_charges(self, result):
        new = result.data["tenure"] == 0
        assert new.sum() == 11
        assert (result.data.loc[new, "TotalCharges"] == 0.0).all()

    def test_target_is_binary_with_known_rate(self, result, schema):
        assert result.data[schema.target_column].sum() == 1869
