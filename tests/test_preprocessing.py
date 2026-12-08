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


class TestOutputValues:
    def test_output_is_finite_numeric_with_one_column_per_feature_name(self, preprocessor, train, test):
        preprocessor.fit(train)
        names = get_feature_names(preprocessor)
        for frame in (train, test):
            out = preprocessor.transform(frame)
            assert out.shape == (len(frame), len(names))
            assert out.dtype.kind == "f"
            assert np.isfinite(out).all()  # missing values imputed, nothing infinite

    def test_one_hot_blocks_are_binary_with_one_level_per_known_row(self, preprocessor, train, test):
        preprocessor.fit(train)
        names = get_feature_names(preprocessor)
        for frame, unseen_allowed in ((train, False), (test, True)):
            out = preprocessor.transform(frame)
            for column in CATEGORICAL:
                block = out[:, [i for i, n in enumerate(names) if n.startswith(f"categorical__{column}_")]]
                assert set(np.unique(block)) <= {0.0, 1.0}
                sums = block.sum(axis=1)
                assert ((sums == 1) | (unseen_allowed & (sums == 0))).all()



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


# =========================================================================== Milestone 3
from dataclasses import replace  # noqa: E402

from src.features.feature_engineering import (  # noqa: E402
    ALL_ENGINEERED,
    ENGINEERED_FEATURES,
    ChurnFeatureEngineer,
)
from src.features.preprocessing import build_feature_pipeline, feature_lists  # noqa: E402


@pytest.fixture
def customers() -> pd.DataFrame:
    """Cleaned-style rows covering the edge cases of every engineered feature."""
    addons = {s: ["No"] * 5 for s in ("OnlineSecurity", "OnlineBackup", "DeviceProtection",
                                      "TechSupport", "StreamingTV", "StreamingMovies")}
    addons["OnlineSecurity"] = ["Yes", "No", "No internet service", "Yes", "No"]
    addons["TechSupport"] = ["Yes", "No", "No internet service", "No", "Yes"]
    return pd.DataFrame(
        {
            "tenure": [0, 12, 13, 72, 100],
            "MonthlyCharges": [50.0, 30.0, 20.0, 100.0, 80.0],
            "TotalCharges": [0.0, 300.0, np.nan, 7200.0, 8000.0],
            "Contract": ["Month-to-month", "One year", "Two year", "Two year", "Ten year"],
            "PaymentMethod": ["Electronic check", "Bank transfer (automatic)", "Mailed check",
                              "Credit card (automatic)", "Electronic check"],
            "MultipleLines": ["No phone service", "Yes", "No", "Yes", "No"],
            **addons,
        }
    )


class TestChurnFeatureEngineer:
    def test_tenure_group_bands_are_inclusive_and_open_ended(self, customers):
        out = ChurnFeatureEngineer().fit_transform(customers)
        assert out["tenure_group"].tolist() == ["0-12", "0-12", "13-24", "61+", "61+"]

    def test_monthly_charge_change(self, customers):
        out = ChurnFeatureEngineer().fit_transform(customers)
        assert out.loc[0, "monthly_charge_change"] == 0.0  # new customer, no history
        assert out.loc[1, "monthly_charge_change"] == pytest.approx(30.0 - 300.0 / 12)
        assert np.isnan(out.loc[2, "monthly_charge_change"])  # unknown total stays unknown
        assert out.loc[3, "monthly_charge_change"] == pytest.approx(0.0)

    def test_contract_months_and_unknown_contract(self, customers):
        out = ChurnFeatureEngineer().fit_transform(customers)
        assert out["contract_months"].tolist()[:4] == [1.0, 12.0, 24.0, 24.0]
        assert np.isnan(out.loc[4, "contract_months"])  # unseen contract -> imputed later

    def test_is_auto_payment(self, customers):
        out = ChurnFeatureEngineer().fit_transform(customers)
        assert out["is_auto_payment"].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0]

    def test_addon_service_count_counts_only_yes(self, customers):
        out = ChurnFeatureEngineer().fit_transform(customers)
        assert out["addon_service_count"].tolist() == [2.0, 0.0, 0.0, 1.0, 1.0]

    def test_collapses_structural_no_service_levels(self, customers):
        out = ChurnFeatureEngineer(collapse_no_service_levels=True).fit_transform(customers)
        assert out.loc[0, "MultipleLines"] == "No"
        assert out.loc[2, "OnlineSecurity"] == "No"
        kept = ChurnFeatureEngineer(collapse_no_service_levels=False).fit_transform(customers)
        assert kept.loc[0, "MultipleLines"] == "No phone service"

    def test_adds_only_the_selected_features(self, customers):
        engineer = ChurnFeatureEngineer(features=("tenure_group",)).fit(customers)
        out = engineer.transform(customers)
        added = set(out.columns) - set(customers.columns)
        assert added == {"tenure_group"}
        assert list(engineer.get_feature_names_out())[-1] == "tenure_group"

    def test_is_stateless_fitting_on_other_rows_changes_nothing(self, customers):
        fitted_on_first_two = ChurnFeatureEngineer().fit(customers.iloc[:2])
        fitted_on_all = ChurnFeatureEngineer().fit(customers)
        pd.testing.assert_frame_equal(fitted_on_first_two.transform(customers), fitted_on_all.transform(customers))

    def test_ignores_the_target(self, customers):
        y_a, y_b = pd.Series([0, 1, 0, 1, 0]), pd.Series([1, 1, 1, 1, 1])
        a = ChurnFeatureEngineer().fit(customers, y_a).transform(customers)
        b = ChurnFeatureEngineer().fit(customers, y_b).transform(customers)
        pd.testing.assert_frame_equal(a, b)

    def test_each_row_depends_only_on_itself(self, customers):
        whole = ChurnFeatureEngineer().fit_transform(customers)
        for i in range(len(customers)):
            alone = ChurnFeatureEngineer().fit_transform(customers.iloc[[i]])
            pd.testing.assert_frame_equal(alone, whole.iloc[[i]], check_dtype=False)

    def test_does_not_modify_its_input(self, customers):
        before = customers.copy()
        ChurnFeatureEngineer().fit_transform(customers)
        pd.testing.assert_frame_equal(customers, before)

    def test_rejects_missing_columns_and_unknown_features(self, customers):
        with pytest.raises(ValueError, match="missing input columns"):
            ChurnFeatureEngineer().fit(customers.drop(columns=["Contract"]))
        with pytest.raises(ValueError, match="unknown engineered features"):
            ChurnFeatureEngineer(features=("churn_probability",)).fit(customers)

    def test_every_feature_is_documented_and_built_from_inputs_only(self, schema):
        assert {f.name for f in ENGINEERED_FEATURES} == set(ALL_ENGINEERED)
        for feature in ENGINEERED_FEATURES:
            assert feature.definition and feature.rationale
            assert set(feature.source_columns) <= set(schema.feature_columns)


class TestFeaturePipeline:
    @pytest.fixture(scope="class")
    def split(self, config):
        if not config.raw_data_path.exists():
            pytest.skip("raw dataset not downloaded: run scripts/download_data.py")
        cleaned = clean_raw_data(load_raw_data(config=config), config.schema).data
        X, y = split_features_target(cleaned, config.schema)
        return split_train_test(X, y, config.test_size, config.random_seed)

    def test_config_default_adds_tenure_group_and_collapses_levels(self, config, split):
        pipeline = build_feature_pipeline(config).fit(split.X_train)
        names = list(pipeline.get_feature_names_out())
        assert len(names) == 45
        assert "categorical__tenure_group_61+" in names
        assert not any("No internet service" in n or "No phone service" in n for n in names)

    def test_engineering_can_be_switched_off(self, config, split):
        pipeline = build_feature_pipeline(config, engineer_features=False).fit(split.X_train)
        assert "engineer" not in pipeline.named_steps
        assert len(pipeline.get_feature_names_out()) == 46

    def test_all_features_enabled(self, config, split):
        everything = replace(config, feature_engineering=replace(config.feature_engineering, features=ALL_ENGINEERED))
        pipeline = build_feature_pipeline(everything).fit(split.X_train)
        assert len(pipeline.get_feature_names_out()) == 49
        numerical, categorical = feature_lists(everything)
        assert numerical[-4:] == ["monthly_charge_change", "contract_months", "is_auto_payment", "addon_service_count"]
        assert categorical[-1] == "tenure_group"

    def test_learned_steps_see_only_training_rows(self, config, split):
        pipeline = build_feature_pipeline(config).fit(split.X_train)
        scaler = pipeline.named_steps["preprocess"].named_transformers_["numerical"].named_steps["scaler"]
        assert scaler.n_samples_seen_ == len(split.X_train)
        encoder = pipeline.named_steps["preprocess"].named_transformers_["categorical"].named_steps["encoder"]
        before = [c.copy() for c in encoder.categories_]
        pipeline.transform(split.X_test)
        assert all((b == a).all() for b, a in zip(before, encoder.categories_))

    def test_new_customer_with_unseen_values_is_transformed_safely(self, config, split):
        pipeline = build_feature_pipeline(config).fit(split.X_train)
        customer = split.X_test.head(1).copy()
        customer[["Contract", "PaymentMethod", "tenure"]] = ["Three year", "Crypto", 95]
        out = pipeline.transform(customer)
        assert out.shape == (1, 45) and np.isfinite(out).all()

    def test_full_model_pipeline_cross_validates_on_training_split(self, config, split):
        model = Pipeline(build_feature_pipeline(config).steps + [("model", LogisticRegression(max_iter=2000))])
        scores = cross_val_score(model, split.X_train, split.y_train, cv=3, scoring="roc_auc")
        assert np.isfinite(scores).all()
