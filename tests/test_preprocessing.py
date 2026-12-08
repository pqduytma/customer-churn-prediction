"""Tests for src/features/preprocessing.py.

The leakage tests check the central guarantee: every statistic the
preprocessor uses (imputation values, scaling mean/std, category lists) comes
from the training rows, and transforming other data never changes it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from src.config import PreprocessingConfig
from src.data.clean_data import clean_raw_data, split_features_target
from src.data.load_data import load_raw_data
from src.data.split_data import split_train_test
from src.features.preprocessing import (
    build_preprocessor,
    build_preprocessor_from_config,
    get_feature_names,
)

NUMERICAL = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "InternetService"]


@pytest.fixture
def train() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customerID": ["a", "b", "c", "d", "e", "f"],
            "tenure": [1, 2, 3, 4, 5, 60],
            "MonthlyCharges": [20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
            "TotalCharges": [20.0, 60.0, np.nan, 200.0, 300.0, 4200.0],
            "Contract": ["Month-to-month", "Month-to-month", "One year", "Two year", np.nan, "Month-to-month"],
            "InternetService": ["DSL", "Fiber optic", "No", "DSL", "DSL", "Fiber optic"],
        }
    )


@pytest.fixture
def test() -> pd.DataFrame:
    """Very different from training: extreme values, an unseen category, missing values."""
    return pd.DataFrame(
        {
            "customerID": ["x", "y"],
            "tenure": [1000, 2000],
            "MonthlyCharges": [999.0, np.nan],
            "TotalCharges": [np.nan, 1e6],
            "Contract": ["Ten year", np.nan],
            "InternetService": ["Satellite", "DSL"],
        }
    )


@pytest.fixture
def preprocessor():
    return build_preprocessor(NUMERICAL, CATEGORICAL)


class TestStructure:
    def test_output_columns_are_scaled_numbers_then_one_hot_levels(self, preprocessor, train):
        out = preprocessor.fit_transform(train)
        names = get_feature_names(preprocessor)
        assert out.shape == (6, len(names))
        assert names[:3] == ["numerical__tenure", "numerical__MonthlyCharges", "numerical__TotalCharges"]
        assert "categorical__Contract_Two year" in names
        assert not np.isnan(out).any()

    def test_identifier_and_undeclared_columns_are_dropped(self, preprocessor, train):
        preprocessor.fit(train.assign(Churn=[0, 1, 0, 1, 0, 1]))
        names = " ".join(get_feature_names(preprocessor))
        assert "customerID" not in names and "Churn" not in names

    def test_numerical_columns_are_standardised_on_training_data(self, preprocessor, train):
        out = preprocessor.fit_transform(train)[:, :3]
        np.testing.assert_allclose(out.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(out.std(axis=0), 1, atol=1e-12)

    def test_scaling_can_be_turned_off(self, train):
        settings = PreprocessingConfig("median", "most_frequent", scale_numerical=False)
        out = build_preprocessor(NUMERICAL, CATEGORICAL, settings).fit_transform(train)
        assert out[0, 0] == 1.0  # raw tenure

    def test_feature_in_both_lists_is_rejected(self):
        with pytest.raises(ValueError, match="tenure"):
            build_preprocessor(["tenure"], ["tenure"])

    def test_config_builds_the_full_feature_set(self, config):
        preprocessor = build_preprocessor_from_config(config)
        numerical, categorical = (t[2] for t in preprocessor.transformers)
        assert numerical == list(config.schema.numerical_features)
        assert categorical == list(config.schema.categorical_features)


class TestMissingValues:
    def test_numerical_missing_value_gets_the_training_median(self, train):
        settings = PreprocessingConfig("median", "most_frequent", scale_numerical=False)
        preprocessor = build_preprocessor(NUMERICAL, CATEGORICAL, settings).fit(train)
        assert preprocessor.transform(train)[2, 2] == train["TotalCharges"].median()

    def test_categorical_missing_value_gets_the_training_mode(self, preprocessor, train):
        preprocessor.fit(train)
        row = pd.Series(preprocessor.transform(train)[4], index=get_feature_names(preprocessor))
        assert row["categorical__Contract_Month-to-month"] == 1.0

    def test_constant_strategy_creates_an_explicit_missing_level(self, train):
        settings = PreprocessingConfig("median", "constant", scale_numerical=True)
        preprocessor = build_preprocessor(NUMERICAL, CATEGORICAL, settings).fit(train)
        assert "categorical__Contract_missing" in get_feature_names(preprocessor)


class TestUnseenCategories:
    def test_unseen_category_is_encoded_as_all_zeros_without_error(self, preprocessor, train, test):
        preprocessor.fit(train)
        out = pd.DataFrame(preprocessor.transform(test), columns=get_feature_names(preprocessor))
        contract = out.filter(like="categorical__Contract_")
        internet = out.filter(like="categorical__InternetService_")
        assert contract.iloc[0].sum() == 0  # "Ten year" was never seen
        assert internet.iloc[0].sum() == 0  # "Satellite" was never seen
        assert internet.iloc[1]["categorical__InternetService_DSL"] == 1
        assert not out.isna().any().any()


class TestNoLeakage:
    def _statistics(self, preprocessor):
        numerical = preprocessor.named_transformers_["numerical"]
        categorical = preprocessor.named_transformers_["categorical"]
        return {
            "median": numerical.named_steps["imputer"].statistics_.copy(),
            "mean": numerical.named_steps["scaler"].mean_.copy(),
            "scale": numerical.named_steps["scaler"].scale_.copy(),
            "mode": categorical.named_steps["imputer"].statistics_.copy(),
            "categories": [c.copy() for c in categorical.named_steps["encoder"].categories_],
        }

    def test_learned_statistics_equal_training_statistics(self, preprocessor, train):
        preprocessor.fit(train)
        stats = self._statistics(preprocessor)
        np.testing.assert_allclose(stats["median"], train[NUMERICAL].median().to_numpy())
        imputed = train[NUMERICAL].fillna(train[NUMERICAL].median())
        np.testing.assert_allclose(stats["mean"], imputed.mean().to_numpy())
        np.testing.assert_allclose(stats["scale"], imputed.std(ddof=0).to_numpy())
        assert list(stats["categories"][0]) == ["Month-to-month", "One year", "Two year"]

    def test_transforming_test_data_does_not_change_the_fitted_statistics(self, preprocessor, train, test):
        preprocessor.fit(train)
        before = self._statistics(preprocessor)
        preprocessor.transform(test)
        after = self._statistics(preprocessor)
        for key in ("median", "mean", "scale", "mode"):
            np.testing.assert_array_equal(before[key], after[key])
        assert all((b == a).all() for b, a in zip(before["categories"], after["categories"]))

    def test_test_rows_would_have_changed_the_statistics_if_they_had_leaked(self, train, test):
        """Guards the test above: it would catch a leak, because the test data is different."""
        on_train = build_preprocessor(NUMERICAL, CATEGORICAL).fit(train)
        on_all = build_preprocessor(NUMERICAL, CATEGORICAL).fit(pd.concat([train, test]))
        assert not np.allclose(
            self._statistics(on_train)["mean"], self._statistics(on_all)["mean"]
        )

    def test_test_rows_are_scaled_with_training_mean_and_std(self, preprocessor, train, test):
        preprocessor.fit(train)
        scaler = preprocessor.named_transformers_["numerical"].named_steps["scaler"]
        expected = (test["tenure"] - scaler.mean_[0]) / scaler.scale_[0]
        np.testing.assert_allclose(preprocessor.transform(test)[:, 0], expected)


class TestRealDataPipeline:
    @pytest.fixture(scope="class")
    def split(self, config):
        if not config.raw_data_path.exists():
            pytest.skip("raw dataset not downloaded: run scripts/download_data.py")
        cleaned = clean_raw_data(load_raw_data(config=config), config.schema).data
        X, y = split_features_target(cleaned, config.schema)
        return split_train_test(X, y, config.test_size, config.random_seed)

    def test_fits_on_training_split_and_transforms_test_split(self, split, config):
        preprocessor = build_preprocessor_from_config(config).fit(split.X_train)
        out = preprocessor.transform(split.X_test)
        assert out.shape[0] == len(split.X_test)
        assert out.shape[1] == len(get_feature_names(preprocessor)) == 46
        assert np.isfinite(out).all()

    def test_works_as_first_step_of_a_model_pipeline_in_cross_validation(self, split, config):
        pipeline = Pipeline(
            [
                ("preprocess", build_preprocessor_from_config(config)),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        )
        scores = cross_val_score(pipeline, split.X_train, split.y_train, cv=3, scoring="roc_auc")
        assert scores.shape == (3,) and np.isfinite(scores).all()
