"""Tests for the leakage audit in src/data/validate_data.py.

Each check is shown to PASS on a clean split and to FAIL (or WARN) on a split
that has exactly the problem it is meant to catch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.clean_data import clean_raw_data, split_features_target
from src.data.split_data import split_train_test
from src.data.validate_data import (
    check_class_balance,
    check_engineered_feature_sources,
    check_feature_columns,
    check_feature_twins,
    check_fitted_on_training_only,
    check_no_identifier_overlap,
    check_no_row_overlap,
    check_split_reproducible,
    check_split_size,
    check_target_leakage,
)
from src.features.feature_engineering import ENGINEERED_FEATURES, FeatureDefinition
from src.features.preprocessing import build_feature_pipeline
from tests.conftest import build_raw_frame


@pytest.fixture
def data(schema):
    cleaned = clean_raw_data(build_raw_frame(schema, n_rows=100), schema).data
    X, y = split_features_target(cleaned, schema)
    ids = cleaned[schema.identifier_column]
    split = split_train_test(X, y, test_size=0.2, random_seed=0)
    return split, ids


def test_identifier_or_target_in_features_fails(data, schema):
    split, ids = data
    assert check_feature_columns(split.X_train, split.X_test, schema).status == "PASS"
    leaky = split.X_train.assign(**{schema.target_column: 1})
    assert check_feature_columns(leaky, split.X_test, schema).status == "FAIL"
    with_id = split.X_test.assign(**{schema.identifier_column: "x"})
    assert check_feature_columns(split.X_train, with_id, schema).status == "FAIL"


def test_shared_rows_and_customers_fail(data):
    split, ids = data
    assert check_no_row_overlap(split.X_train, split.X_test).status == "PASS"
    overlapping = pd.concat([split.X_test, split.X_train.head(2)])
    assert check_no_row_overlap(split.X_train, overlapping).status == "FAIL"

    train_ids, test_ids = ids.loc[split.X_train.index], ids.loc[split.X_test.index]
    assert check_no_identifier_overlap(train_ids, test_ids).status == "PASS"
    assert check_no_identifier_overlap(train_ids, pd.concat([test_ids, train_ids.head(1)])).status == "FAIL"


def test_feature_twins_are_reported_as_warning(data):
    split, _ = data
    assert check_feature_twins(split.X_train, split.y_train, split.X_test, split.y_test).status == "PASS"
    twin = split.X_train.head(1).set_axis([10_000])
    X_test = pd.concat([split.X_test, twin])
    y_test = pd.concat([split.y_test, pd.Series([1 - split.y_train.iloc[0]], index=[10_000])])
    check = check_feature_twins(split.X_train, split.y_train, X_test, y_test)
    assert check.status == "WARN"
    assert "1 of" in check.detail and "labels agree in 0%" in check.detail


def test_class_balance_tolerance():
    y_train = pd.Series([1] * 25 + [0] * 75)
    assert check_class_balance(y_train, pd.Series([1] * 5 + [0] * 15)).status == "PASS"
    assert check_class_balance(y_train, pd.Series([1] * 10 + [0] * 10)).status == "FAIL"


def test_split_size_and_reproducibility():
    assert check_split_size(5634, 1409, 0.2).status == "PASS"
    assert check_split_size(5000, 2043, 0.2).status == "FAIL"
    index = pd.Index([3, 1, 2])
    assert check_split_reproducible(index, pd.Index([3, 1, 2])).status == "PASS"
    assert check_split_reproducible(index, pd.Index([3, 1, 4])).status == "FAIL"


def test_target_leakage_screen_flags_a_feature_that_encodes_the_target():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 500))
    X = pd.DataFrame({"noise": rng.normal(size=500), "plan": rng.choice(["a", "b"], 500)})
    check, scores = check_target_leakage(X, y)
    assert check.status == "PASS" and scores.max() < 0.6

    leaked = X.assign(cancellation_fee=y * 50 + rng.normal(0, 1, 500), exit_survey=y.map({1: "done", 0: "none"}))
    check, scores = check_target_leakage(leaked, y)
    assert check.status == "FAIL"
    assert scores.index[:2].tolist() in (["cancellation_fee", "exit_survey"], ["exit_survey", "cancellation_fee"])


def test_engineered_features_built_from_target_fail(schema):
    assert check_engineered_feature_sources(ENGINEERED_FEATURES, schema).status == "PASS"
    bad = FeatureDefinition("churn_flag", "numerical", "d", "r", (schema.target_column,))
    assert check_engineered_feature_sources((*ENGINEERED_FEATURES, bad), schema).status == "FAIL"


def test_preprocessing_fitted_on_all_rows_fails(data, config):
    split, _ = data
    on_train = build_feature_pipeline(config).fit(split.X_train)
    n_total = len(split.X_train) + len(split.X_test)
    assert check_fitted_on_training_only(on_train, len(split.X_train), n_total).status == "PASS"
    on_all = build_feature_pipeline(config).fit(pd.concat([split.X_train, split.X_test]))
    assert check_fitted_on_training_only(on_all, len(split.X_train), n_total).status == "FAIL"
