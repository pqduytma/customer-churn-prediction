"""Tests for model persistence and inference (Milestone 6).

Most tests fit small pipelines on a synthetic training frame that uses the real
schema and the real category levels, so they run in seconds and need no data
files. Tests marked ``real_artifact`` check the packaged model in ``models/``
and are skipped when it has not been built.
"""
from __future__ import annotations

import json
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import src.models.predict as predict_module
from src.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from src.data.clean_data import clean_raw_data, split_features_target
from src.models.predict import (
    PREDICTION_COLUMNS,
    InvalidInputError,
    ModelIntegrityError,
    ModelValidationError,
    load_model,
    main as predict_main,
    metadata_path,
    predict,
    predict_one,
    prepare_input,
    validate_model,
)
import src.models.persistence as persistence_module
from src.models.persistence import (
    ProvenanceError,
    build_model_bundle,
    known_categories,
    model_metadata,
    package_selected_model,
    save_model,
)
from src.models.calibrate import resolve_risk_bands
from src.models.train import Candidate, build_model_pipeline

# A fixed, increasing calibrator for the synthetic bundles: threshold 0.5 calibrates to sigmoid(-0.5) = 0.378,
# which falls between the configured band starts 0.10 and 0.50.
CALIBRATION = {"method": "sigmoid", "slope": 1.0, "intercept": -0.5, "clip_epsilon": 1e-6}


def _calibration(config, threshold: float) -> dict:
    """Keyword arguments for build_model_bundle: the test calibrator and the bands resolved for ``threshold``."""
    return {"calibration": dict(CALIBRATION),
            "risk_bands": resolve_risk_bands(config.calibration.risk_bands, CALIBRATION, threshold)}

LEVELS = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["No", "Yes"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
}


def synthetic_training_frame(schema, n_rows: int = 300, seed: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Cleaned-looking (X, y, ids) with the real columns and levels; churn depends on contract and tenure."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({c: rng.choice(LEVELS[c], size=n_rows) for c in schema.categorical_features})
    X["tenure"] = rng.integers(0, 73, size=n_rows)
    X["MonthlyCharges"] = rng.uniform(18, 120, size=n_rows).round(2)
    X["TotalCharges"] = (X["tenure"] * X["MonthlyCharges"]).round(2)
    X = X[list(schema.feature_columns)]
    logit = -1.0 + 1.5 * (X["Contract"] == "Month-to-month") - 0.04 * X["tenure"] + rng.normal(0, 0.5, n_rows)
    y = pd.Series((logit > 0).astype("int64"), name=schema.target_column)
    ids = pd.Series([f"{i:04d}-SYNTH" for i in range(n_rows)], name=schema.identifier_column)
    return X, y, ids


@pytest.fixture(scope="module")
def training_data(config):
    return synthetic_training_frame(config.schema)


def _fit(config, model: str, engineer: bool, X, y) -> Pipeline:
    spec = config.training.model(model)
    params = {"logistic_regression": {**spec.params, "C": 1.0, "class_weight": "balanced"},
              "random_forest": {"n_estimators": 25, "max_depth": 5, "class_weight": "balanced", "n_jobs": 1}}[model]
    return build_model_pipeline(spec, Candidate(model, engineer, params), config).fit(X, y)


@pytest.fixture(scope="module", params=[("random_forest", False), ("logistic_regression", True)],
                ids=["rf_plain", "lr_engineered"])
def bundle(request, config, training_data):
    X, y, ids = training_data
    model, engineer = request.param
    pipeline = _fit(config, model, engineer, X, y)
    return build_model_bundle(pipeline, model_name=model, threshold=0.5, X_train=X, config=config, train_ids=ids,
                              threshold_source={"setting": "selected", "policy": "test"}, **_calibration(config, 0.5))


@pytest.fixture
def saved(bundle, config, tmp_path):
    paths = save_model(bundle, tmp_path / "churn_model.joblib", config)
    return paths["model"]


@pytest.fixture
def customer() -> dict:
    """One new customer, as a raw record (SeniorCitizen 0/1, TotalCharges as text)."""
    return {
        "customerID": "9999-NEWCU", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5, "TotalCharges": "427.5",
    }


# --------------------------------------------------------------------------- config


class TestInferenceConfig:
    def test_real_config(self, config):
        inference = config.inference
        assert inference.artifact == "churn_model.joblib"
        assert inference.model == "recommended"
        assert inference.threshold == "selected"

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"artifact": "../elsewhere/model.joblib"}, "inference.artifact"),
            ({"artifact": "model.pkl"}, "inference.artifact"),
            ({"model": "xgboost"}, "inference.model"),
            ({"threshold": "best_on_test"}, "inference.threshold"),
            ({"reference_rows": 0}, "inference.reference_rows"),
            ({"max_missing_features": -1}, "inference.max_missing_features"),
            ({"max_missing_features": 19}, "inference.max_missing_features"),
            ({"max_missing_features": True}, "inference.max_missing_features"),
            ({"numerical_limits": {"tenure": [0, 240], "MonthlyCharges": [0, 1000]}}, "inference.numerical_limits"),
            ({"numerical_limits": {"tenure": [10, 5], "MonthlyCharges": [0, 1000], "TotalCharges": [0, 1]}},
             "numerical_limits.tenure"),
            ({"numerical_limits": {"tenure": [-1, 5], "MonthlyCharges": [0, 1000], "TotalCharges": [0, 1]}},
             "numerical_limits.tenure"),
        ],
    )
    def test_invalid_values_are_rejected(self, tmp_path, change, message):
        data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        data["inference"].update(change)
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(ConfigError, match=message):
            load_config(path)


# --------------------------------------------------------------------------- the bundle


class TestBundle:
    def test_complete_pipeline_is_persisted(self, bundle):
        pipeline = bundle["pipeline"]
        assert isinstance(pipeline, Pipeline)
        assert isinstance(pipeline.named_steps["preprocess"], ColumnTransformer)
        assert isinstance(pipeline[-1], RandomForestClassifier | LogisticRegression)
        transformers = dict((name, t) for name, t, _ in pipeline.named_steps["preprocess"].transformers_)
        assert {"numerical", "categorical"} <= set(transformers)
        if bundle["model_name"] == "logistic_regression":
            assert list(pipeline.named_steps) == ["engineer", "preprocess", "model"]

    def test_threshold_and_schema_are_stored(self, bundle, config):
        assert bundle["threshold"] == 0.5
        assert bundle["feature_columns"] == list(config.schema.feature_columns)
        assert bundle["numerical_features"] == list(config.schema.numerical_features)
        assert config.schema.identifier_column not in bundle["feature_columns"]
        assert config.schema.target_column not in bundle["feature_columns"]
        assert bundle["value_aliases"] == {"SeniorCitizen": {"0": "No", "1": "Yes"}}

    def test_known_categories_come_from_training_rows(self, bundle, training_data, config):
        X, _, _ = training_data
        assert bundle["known_categories"] == known_categories(X, config.schema.categorical_features)
        assert bundle["known_categories"]["Contract"] == sorted(LEVELS["Contract"])

    def test_input_policy_and_training_ranges_are_stored(self, bundle, config, training_data):
        X, _, _ = training_data
        assert bundle["input_policy"]["max_missing_features"] == config.inference.max_missing_features
        assert bundle["input_policy"]["numerical_limits"] == {
            c: list(b) for c, b in config.inference.numerical_limits.items()}
        assert bundle["numerical_ranges"] == {c: [float(X[c].min()), float(X[c].max())]
                                              for c in config.schema.numerical_features}

    def test_reference_rows_are_recorded(self, bundle, config):
        assert len(bundle["reference_input"]) == config.inference.reference_rows
        assert len(bundle["reference_proba"]) == config.inference.reference_rows
        assert bundle["training_data"]["rows"] == 300
        assert bundle["environment"]["scikit-learn"] == sklearn.__version__

    def test_refuses_a_pipeline_with_a_different_schema(self, config, training_data):
        X, y, _ = training_data
        pipeline = _fit(config, "random_forest", False, X, y)
        with pytest.raises(ValueError, match="configured features"):
            build_model_bundle(pipeline, model_name="rf", threshold=0.5, X_train=X[X.columns[::-1]],
                               config=replace(config, schema=replace(config.schema,
                                              numerical_features=("tenure",))), **_calibration(config, 0.5))

    def test_metadata_is_json_and_has_no_pickled_objects(self, bundle):
        metadata = model_metadata(bundle)
        text = json.dumps(metadata)
        assert "pipeline" not in metadata and "reference_input" not in metadata
        assert json.loads(text)["threshold"] == 0.5
        assert metadata["pipeline_steps"][-1].startswith("model: ")


# --------------------------------------------------------------------------- save / load


class TestSaveAndLoad:
    def test_save_writes_artifact_and_sidecar(self, saved):
        assert saved.is_file() and saved.stat().st_size > 0
        sidecar = metadata_path(saved)
        assert sidecar.name == "churn_model.json"
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        assert metadata["sha256"] == predict_module.file_sha256(saved)
        assert metadata["artifact"] == "churn_model.joblib"
        assert "trusted" in metadata["warning"]
        assert not list(saved.parent.glob("*.tmp"))

    def test_load_returns_a_valid_bundle(self, saved, bundle, config):
        loaded = load_model(saved, config)
        assert loaded["model_name"] == bundle["model_name"]
        assert loaded["threshold"] == bundle["threshold"]
        assert loaded["feature_columns"] == bundle["feature_columns"]
        assert loaded["pipeline"] is not bundle["pipeline"]

    def test_predictions_identical_before_and_after_serialisation(self, saved, bundle, config, training_data):
        X, _, ids = training_data
        records = X.assign(customerID=ids)
        before = predict(records, bundle)
        after = predict(records, load_model(saved, config))
        pd.testing.assert_frame_equal(before, after)
        np.testing.assert_array_equal(
            bundle["pipeline"].predict_proba(X), load_model(saved, config)["pipeline"].predict_proba(X)
        )

    def test_loaded_preprocessing_statistics_are_the_fitted_ones(self, saved, bundle, config):
        loaded = load_model(saved, config)["pipeline"].named_steps["preprocess"]
        original = bundle["pipeline"].named_steps["preprocess"]
        np.testing.assert_array_equal(
            loaded.named_transformers_["numerical"].named_steps["imputer"].statistics_,
            original.named_transformers_["numerical"].named_steps["imputer"].statistics_,
        )
        for a, b in zip(loaded.named_transformers_["categorical"].named_steps["encoder"].categories_,
                        original.named_transformers_["categorical"].named_steps["encoder"].categories_, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_default_path_comes_from_config(self, bundle, config, tmp_path):
        local = replace(config, models_dir=tmp_path)
        paths = save_model(bundle, config=local)
        assert paths["model"] == tmp_path / config.inference.artifact
        assert load_model(config=local)["model_name"] == bundle["model_name"]

    def test_missing_artifact_raises(self, config, tmp_path):
        with pytest.raises(FileNotFoundError, match="package_model.py"):
            load_model(tmp_path / "nothing.joblib", config)

    def test_invalid_bundle_is_never_saved(self, bundle, config, tmp_path):
        broken = {**bundle, "threshold": 1.5}
        with pytest.raises(ModelValidationError, match="threshold"):
            save_model(broken, tmp_path / "m.joblib", config)
        assert not (tmp_path / "m.joblib").exists()


class TestIntegrityChecks:
    @pytest.fixture
    def no_unpickling(self, monkeypatch):
        def refuse(*args, **kwargs):
            raise AssertionError("joblib.load must not be called on an unverified file")
        monkeypatch.setattr(predict_module.joblib, "load", refuse)

    def test_tampered_file_is_not_unpickled(self, saved, config, no_unpickling):
        with saved.open("ab") as handle:
            handle.write(b"tampered")
        with pytest.raises(ModelIntegrityError, match="refusing to unpickle"):
            load_model(saved, config)

    def test_missing_sidecar_is_not_unpickled(self, saved, config, no_unpickling):
        metadata_path(saved).unlink()
        with pytest.raises(ModelIntegrityError, match="cannot be verified"):
            load_model(saved, config)

    def test_wrong_explicit_hash_is_not_unpickled(self, saved, config, no_unpickling):
        with pytest.raises(ModelIntegrityError):
            load_model(saved, config, expected_sha256="0" * 64)

    def test_explicit_hash_without_sidecar(self, saved, config):
        digest = predict_module.file_sha256(saved)
        metadata_path(saved).unlink()
        assert load_model(saved, config, expected_sha256=digest)["threshold"] == 0.5


class TestAtomicSave:
    def test_no_temporary_files_are_left(self, saved):
        assert sorted(p.name for p in saved.parent.iterdir()) == ["churn_model.joblib", "churn_model.json"]

    def test_a_failed_save_never_leaves_a_loadable_stale_pair(self, bundle, saved, config, monkeypatch):
        """Audit finding L6: the old sidecar is removed before the new artifact is written."""
        def failing_dump(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(persistence_module.joblib, "dump", failing_dump)
        with pytest.raises(OSError, match="disk full"):
            save_model(bundle, saved, config)
        assert not metadata_path(saved).exists()
        with pytest.raises(ModelIntegrityError):
            load_model(saved, config)


class TestValidateModel:
    def test_accepts_the_bundle(self, bundle, config):
        validate_model(bundle, config.schema)

    @pytest.mark.parametrize(
        ("mutate", "message"),
        [
            (lambda b: "not a dict", "expected a dict"),
            (lambda b: {k: v for k, v in b.items() if k != "threshold"}, "missing keys"),
            (lambda b: {**b, "format_version": 99}, "unsupported format"),
            (lambda b: {**b, "pipeline": b["pipeline"][-1]}, "not a scikit-learn Pipeline"),
            (lambda b: {**b, "pipeline": Pipeline([("model", b["pipeline"][-1])])}, "preprocessing was not persisted"),
            (lambda b: {**b, "threshold": 0.0}, "threshold"),
            (lambda b: {**b, "threshold": True}, "threshold"),
            (lambda b: {**b, "feature_columns": b["feature_columns"][::-1]}, "feature_columns"),
            (lambda b: {**b, "known_categories": {}}, "known_categories"),
            (lambda b: {**b, "environment": {**b["environment"], "scikit-learn": "0.24.2"}}, "scikit-learn 0.24.2"),
            (lambda b: {**b, "reference_proba": [p + 0.01 for p in b["reference_proba"]]}, "reference predictions"),
            (lambda b: {**b, "format_version": 1}, "unsupported format"),
            (lambda b: {**b, "numerical_ranges": {"tenure": [0, 72]}}, "numerical_ranges"),
            (lambda b: {**b, "input_policy": {**b["input_policy"], "max_missing_features": 99}},
             "max_missing_features"),
            (lambda b: {**b, "input_policy": {**b["input_policy"], "numerical_limits": {}}}, "numerical_limits"),
            (lambda b: {**b, "format_version": 2}, "unsupported format"),
            (lambda b: {k: v for k, v in b.items() if k != "calibration"}, "missing keys"),
            (lambda b: {**b, "calibration": {**b["calibration"], "method": "isotonic"}}, "calibration.method"),
            (lambda b: {**b, "calibration": {**b["calibration"], "slope": -1.0}}, "slope > 0"),
            (lambda b: {**b, "calibration": {**b["calibration"], "intercept": float("nan")}}, "finite intercept"),
            (lambda b: {**b, "calibration": {**b["calibration"], "clip_epsilon": 0.7}}, "clip_epsilon"),
            (lambda b: {**b, "calibration": {**b["calibration"], "base_churn_rate": 1.0}}, "base_churn_rate"),
            (lambda b: {**b, "risk_bands": b["risk_bands"][:1]}, "at least two bands"),
            (lambda b: {**b, "risk_bands": b["risk_bands"][::-1]}, "strictly increasing"),
            (lambda b: {**b, "risk_bands": [{**r, "name": "Same"} for r in b["risk_bands"]]}, "unique"),
            (lambda b: {**b, "threshold": 0.6}, "calibrates to"),
            (lambda b: {**b, "risk_bands": [{**r, "edge": "decision_threshold"} for r in b["risk_bands"]]},
             "at most one"),
        ],
    )
    def test_rejects_broken_bundles(self, bundle, config, mutate, message):
        with pytest.raises(ModelValidationError, match=message):
            validate_model(mutate(bundle), config.schema)

    def test_rejects_an_unfitted_pipeline(self, bundle, config):
        unfitted = build_model_pipeline(config.training.model("random_forest"),
                                        Candidate("random_forest", False, {"n_estimators": 5}), config)
        with pytest.raises(ModelValidationError, match="not fitted"):
            validate_model({**bundle, "pipeline": unfitted}, config.schema)

    def test_rejects_a_schema_different_from_the_config(self, bundle, config):
        other = replace(config.schema, identifier_column="account_id")
        with pytest.raises(ModelValidationError, match="identifier"):
            validate_model(bundle, other)

    def test_version_mismatch_can_be_allowed_explicitly(self, bundle):
        older = {**bundle, "environment": {**bundle["environment"], "scikit-learn": "0.0.0"}}
        validate_model(older, allow_version_mismatch=True)


# --------------------------------------------------------------------------- prediction


class TestPredict:
    def test_returns_class_and_probability(self, bundle, customer):
        result = predict(customer, bundle)
        assert list(result.columns) == ["customerID", *PREDICTION_COLUMNS]
        row = result.iloc[0]
        assert row["customerID"] == "9999-NEWCU"
        assert 0.0 <= row["churn_score"] <= 1.0
        assert row["churn_prediction"] == int(row["churn_score"] >= 0.5)
        assert row["churn_label"] == ("Yes" if row["churn_prediction"] else "No")
        assert row["imputed_features"] == "" and row["unseen_categories"] == ""

    def test_matches_the_pipeline_on_training_rows(self, bundle, training_data):
        """Inference uses exactly the training feature schema: same probabilities as the raw pipeline."""
        X, _, _ = training_data
        result = predict(X, bundle)
        np.testing.assert_allclose(result["churn_score"], bundle["pipeline"].predict_proba(X)[:, 1],
                                   rtol=0, atol=1e-12)

    def test_threshold_decides_the_class(self, bundle, training_data):
        X, _, _ = training_data
        result = predict(X, bundle)
        strict = predict(X, bundle, threshold=0.9)
        np.testing.assert_array_equal(strict["churn_prediction"], (result["churn_score"] >= 0.9).astype(int))
        assert strict["churn_prediction"].sum() <= result["churn_prediction"].sum()
        assert (strict["threshold"] == 0.9).all()
        with pytest.raises(ValueError, match="threshold"):
            predict(X, bundle, threshold=1.0)

    def test_accepts_dict_list_and_dataframe(self, bundle, customer):
        one = predict(customer, bundle)
        many = predict([customer, customer], bundle)
        frame = predict(pd.DataFrame([customer]), bundle)
        assert len(one) == 1 and len(many) == 2 and len(frame) == 1
        assert many["churn_score"].nunique() == 1
        assert frame["churn_score"].iloc[0] == one["churn_score"].iloc[0]

    def test_column_order_and_extra_columns_do_not_matter(self, bundle, customer):
        shuffled = dict(reversed(list(customer.items())))
        extra = {**customer, "Churn": "Yes", "favourite_colour": "green"}
        base = predict(customer, bundle)["churn_score"].iloc[0]
        assert predict(shuffled, bundle)["churn_score"].iloc[0] == base
        assert predict(extra, bundle)["churn_score"].iloc[0] == base
        assert prepare_input(extra, bundle).dropped_columns == ["Churn", "favourite_colour"]

    def test_identifier_is_optional_and_never_a_feature(self, bundle, customer):
        without = {k: v for k, v in customer.items() if k != "customerID"}
        other_id = {**customer, "customerID": "0000-OTHER"}
        result = predict(without, bundle)
        assert "customerID" not in result.columns
        assert result["churn_score"].iloc[0] == predict(other_id, bundle)["churn_score"].iloc[0]

    def test_keeps_the_dataframe_index(self, bundle, customer):
        frame = pd.DataFrame([customer, customer], index=["a", "b"])
        assert list(predict(frame, bundle).index) == ["a", "b"]

    def test_predict_one_returns_plain_python(self, bundle, customer):
        result = predict_one(customer, bundle)
        assert isinstance(result["churn_score"], float)
        assert isinstance(result["churn_prediction"], int)
        assert result["customerID"] == "9999-NEWCU"

    def test_loads_the_configured_model_when_none_is_given(self, bundle, config, customer, tmp_path):
        local = replace(config, models_dir=tmp_path)
        save_model(bundle, config=local)
        assert predict(customer, config=local)["churn_score"].iloc[0] == \
            predict(customer, bundle)["churn_score"].iloc[0]


class TestInputCleaning:
    def test_same_rules_as_training_cleaning(self, bundle, config, training_data):
        """Raw rows (0/1 flag, text charges, padding, blank TotalCharges at tenure 0) give the cleaned features."""
        X, y, ids = training_data
        raw = X.head(20).copy()
        raw["SeniorCitizen"] = raw["SeniorCitizen"].map({"No": "0", "Yes": "1"})
        raw["TotalCharges"] = raw["TotalCharges"].map(lambda v: f" {v} ")
        raw.loc[raw.index[0], ["tenure", "TotalCharges"]] = [0, " "]
        raw["Contract"] = raw["Contract"] + "  "
        raw[config.schema.identifier_column] = ids.head(20)
        raw[config.schema.target_column] = y.head(20).map({1: "Yes", 0: "No"})

        cleaned = clean_raw_data(raw[list(config.schema.expected_columns)], config.schema).data
        expected, _ = split_features_target(cleaned, config.schema)
        prepared = prepare_input(raw, bundle).features
        pd.testing.assert_frame_equal(prepared, expected, check_dtype=False)
        assert prepared.loc[prepared.index[0], "TotalCharges"] == 0.0

    def test_senior_citizen_codes_and_labels_are_equivalent(self, bundle, customer):
        scores = {value: predict({**customer, "SeniorCitizen": value}, bundle)["churn_score"].iloc[0]
                  for value in (1, "1", 1.0, "Yes")}
        assert len(set(scores.values())) == 1

    @pytest.mark.parametrize(
        ("change", "expected"),
        [
            ({"Contract": "month-to-month"}, {"Contract": "Month-to-month"}),
            ({"Contract": "  TWO   year "}, {"Contract": "Two year"}),
            ({"PaymentMethod": "electronic CHECK"}, {"PaymentMethod": "Electronic check"}),
            ({"SeniorCitizen": "1.0"}, {"SeniorCitizen": "Yes"}),
            ({"SeniorCitizen": "yes"}, {"SeniorCitizen": "Yes"}),
        ],
    )
    def test_case_spacing_and_number_format_map_to_the_training_label(self, bundle, customer, change, expected):
        """Audit finding L2: these used to become unseen categories and change the score."""
        prepared = prepare_input({**customer, **change}, bundle)
        for column, label in expected.items():
            assert prepared.features[column].iloc[0] == label
        assert prepared.unseen == [{}]
        assert predict({**customer, **change}, bundle)["churn_score"].iloc[0] == \
            predict({**customer, **expected}, bundle)["churn_score"].iloc[0]

    def test_a_genuinely_new_label_is_still_unseen(self, bundle, customer):
        prepared = prepare_input({**customer, "Contract": "month to month"}, bundle)
        assert prepared.unseen == [{"Contract": "month to month"}]

    def test_numbers_given_as_text(self, bundle, customer):
        as_text = {**customer, "tenure": "5", "MonthlyCharges": " 85.5 "}
        assert predict(as_text, bundle)["churn_score"].iloc[0] == \
            predict(customer, bundle)["churn_score"].iloc[0]


class TestMissingAndInvalidInput:
    @pytest.mark.parametrize("blank", [None, np.nan, "", "   "])
    def test_missing_values_are_imputed_and_reported(self, bundle, customer, blank):
        record = {**customer, "MonthlyCharges": blank, "Contract": blank}
        result = predict(record, bundle).iloc[0]
        assert 0.0 <= result["churn_score"] <= 1.0
        assert result["imputed_features"] == "MonthlyCharges, Contract"

    def test_blank_total_charges_for_a_new_customer_is_zero_not_imputed(self, bundle, customer):
        prepared = prepare_input({**customer, "tenure": 0, "TotalCharges": " "}, bundle)
        assert prepared.features["TotalCharges"].iloc[0] == 0.0
        assert prepared.imputed == [[]]

    def test_blank_total_charges_for_a_billed_customer_is_imputed(self, bundle, customer):
        prepared = prepare_input({**customer, "TotalCharges": ""}, bundle)
        assert prepared.imputed == [["TotalCharges"]]

    def test_missing_column_is_an_error(self, bundle, customer):
        record = {k: v for k, v in customer.items() if k not in ("tenure", "Contract")}
        with pytest.raises(InvalidInputError, match="missing required columns") as error:
            predict(record, bundle)
        assert "tenure" in str(error.value) and "Contract" in str(error.value)

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"tenure": "five"}, "tenure='five' is not a number"),
            ({"MonthlyCharges": -10}, "is negative"),
            ({"TotalCharges": float("inf")}, "is not finite"),
            ({"tenure": True}, "is not a number"),
            ({"Contract": 3.5}, "is not a category label"),
            ({"PaymentMethod": ["Electronic check"]}, "is not a category label"),
        ],
    )
    def test_invalid_values_are_errors(self, bundle, customer, change, message):
        with pytest.raises(InvalidInputError, match=message):
            predict({**customer, **change}, bundle)

    def test_all_problems_are_reported_together(self, bundle, customer):
        rows = [{**customer, "tenure": "x"}, customer, {**customer, "MonthlyCharges": -1, "TotalCharges": "y"}]
        with pytest.raises(InvalidInputError) as error:
            predict(rows, bundle)
        assert len(error.value.problems) == 3
        assert all(p.startswith(("row 0", "row 2")) for p in error.value.problems)

    def test_up_to_the_missing_limit_is_imputed(self, bundle, customer, config):
        limit = config.inference.max_missing_features
        blanks = ["MonthlyCharges", "Contract", "PaymentMethod", "TechSupport"][:limit]
        result = predict({**customer, **dict.fromkeys(blanks)}, bundle).iloc[0]
        assert result["imputed_features"].split(", ") == [c for c in bundle["feature_columns"] if c in blanks]

    def test_more_missing_features_than_the_limit_is_an_error(self, bundle, customer, config):
        limit = config.inference.max_missing_features
        blanks = ["MonthlyCharges", "Contract", "PaymentMethod", "TechSupport", "gender"][: limit + 1]
        with pytest.raises(InvalidInputError, match=f"{limit + 1} of 19 features are missing") as error:
            predict([customer, {**customer, **dict.fromkeys(blanks)}], bundle)
        assert error.value.problems[0].startswith("row 1")

    def test_nearly_empty_record_is_an_error(self, bundle, customer):
        """Audit finding M1: only tenure given used to return a confident 'Yes'."""
        only_tenure = {**dict.fromkeys(customer), "tenure": 5}
        with pytest.raises(InvalidInputError, match="18 of 19 features are missing"):
            predict(only_tenure, bundle)

    @pytest.mark.parametrize(
        ("change", "column"),
        [({"tenure": 10_000}, "tenure"), ({"MonthlyCharges": 1e6}, "MonthlyCharges"),
         ({"TotalCharges": "1e9"}, "TotalCharges")],
    )
    def test_value_beyond_the_hard_limits_is_an_error(self, bundle, customer, change, column):
        """Audit finding M2: impossible values used to be scored silently."""
        with pytest.raises(InvalidInputError, match=f"{column}=.* is outside the accepted range"):
            predict({**customer, **change}, bundle)

    def test_value_outside_the_training_range_is_scored_and_reported(self, bundle, customer, caplog):
        low, high = bundle["numerical_ranges"]["tenure"]
        with caplog.at_level("WARNING", logger="src.models.predict"):
            result = predict({**customer, "tenure": high + 20, "TotalCharges": ""}, bundle).iloc[0]
        assert 0.0 <= result["churn_score"] <= 1.0
        assert result["out_of_range_features"] == f"tenure={high + 20:g} (training {low:g}-{high:g})"
        assert "outside the training range" in caplog.text

    def test_values_inside_the_training_range_are_not_flagged(self, bundle, customer):
        assert predict(customer, bundle)["out_of_range_features"].iloc[0] == ""

    def test_row_with_every_feature_missing_is_an_error(self, bundle, customer):
        empty = {k: None for k in customer}
        with pytest.raises(InvalidInputError, match="every feature is missing"):
            predict([customer, empty], bundle)

    @pytest.mark.parametrize("records", [[], pd.DataFrame(), "a string", 42, [1, 2]])
    def test_empty_or_malformed_input_is_an_error(self, bundle, records):
        with pytest.raises(InvalidInputError):
            predict(records, bundle)

    def test_duplicated_columns_are_an_error(self, bundle, customer):
        frame = pd.DataFrame([customer])
        frame = pd.concat([frame, frame[["tenure"]]], axis=1)
        with pytest.raises(InvalidInputError, match="duplicated column"):
            predict(frame, bundle)


class TestUnseenCategories:
    def test_unseen_category_is_scored_and_reported(self, bundle, customer, caplog):
        record = {**customer, "PaymentMethod": "Crypto wallet", "Contract": "Weekly"}
        with caplog.at_level("WARNING", logger="src.models.predict"):
            result = predict(record, bundle).iloc[0]
        assert 0.0 <= result["churn_score"] <= 1.0
        assert result["unseen_categories"] == "Contract=Weekly, PaymentMethod=Crypto wallet"
        assert "not seen in training" in caplog.text

    def test_unseen_category_becomes_an_all_zero_block(self, bundle, customer):
        pipeline = bundle["pipeline"]
        features = prepare_input({**customer, "PaymentMethod": "Crypto wallet"}, bundle).features
        encoded = pd.DataFrame(pipeline[:-1].transform(features), columns=pipeline[:-1].get_feature_names_out())
        payment = [c for c in encoded.columns if c.startswith("categorical__PaymentMethod_")]
        assert len(payment) == 4
        assert (encoded[payment] == 0).all(axis=None)


class TestCalibratedOutput:
    """churn_probability and risk_band (calibration after Milestone 8)."""

    @pytest.fixture
    def scored(self, bundle, training_data):
        X, _, ids = training_data
        return predict(X.assign(customerID=ids), bundle)

    def test_probability_is_the_calibrated_score(self, scored):
        expected = predict_module.apply_calibration(CALIBRATION, scored["churn_score"])
        np.testing.assert_allclose(scored["churn_probability"], expected, rtol=0, atol=1e-15)
        assert scored["churn_probability"].between(0, 1, inclusive="neither").all()

    def test_calibration_keeps_the_ranking(self, scored):
        order = np.argsort(scored["churn_score"].to_numpy(), kind="stable")
        assert (np.diff(scored["churn_probability"].to_numpy()[order]) >= 0).all()

    def test_decision_band_and_above_are_exactly_the_flagged_customers(self, scored, bundle):
        names = [b["name"] for b in bundle["risk_bands"]]
        edge = next(i for i, b in enumerate(bundle["risk_bands"]) if b["edge"] == "decision_threshold")
        high_or_above = scored["risk_band"].isin(names[edge:])
        assert (high_or_above == (scored["churn_prediction"] == 1)).all()
        assert scored["risk_band"].isin(names).all()

    def test_bands_follow_the_calibrated_probability(self, scored, bundle):
        starts = {b["name"]: b["from_probability"] for b in bundle["risk_bands"]}
        assert (scored["churn_probability"] >= scored["risk_band"].map(starts) - 1e-12).all()

    def test_a_threshold_override_changes_the_prediction_not_the_bands(self, bundle, training_data):
        X, _, ids = training_data
        default = predict(X.assign(customerID=ids), bundle)
        strict = predict(X.assign(customerID=ids), bundle, threshold=0.9)
        pd.testing.assert_series_equal(default["risk_band"], strict["risk_band"])
        assert strict["churn_prediction"].sum() <= default["churn_prediction"].sum()

    def test_the_cli_reports_the_band_counts(self, saved, customer, tmp_path, capsys):
        source = tmp_path / "new.csv"
        pd.DataFrame([customer]).to_csv(source, index=False)
        assert predict_main(["--input", str(source), "--model", str(saved)]) == 0
        assert "risk bands: Low " in capsys.readouterr().err


class TestAssignRiskBands:
    BANDS = [{"name": "Low", "from_probability": 0.0, "edge": "fixed"},
             {"name": "Medium", "from_probability": 0.1, "edge": "fixed"},
             {"name": "High", "from_probability": 0.3, "edge": "decision_threshold"},
             {"name": "Very high", "from_probability": 0.5, "edge": "fixed"}]

    def test_band_starts_are_inclusive(self):
        names = predict_module.assign_risk_bands([0.1, 0.2, 0.6, 0.9], [0.0, 0.1, 0.3, 0.5], self.BANDS, 0.6)
        assert list(names) == ["Low", "Medium", "High", "Very high"]

    def test_the_decision_edge_is_decided_on_the_score(self):
        # Probabilities that round to the wrong side of 0.3 still follow score >= threshold.
        names = predict_module.assign_risk_bands([0.6, 0.5999], [0.2999999, 0.3000001], self.BANDS, 0.6)
        assert list(names) == ["High", "Medium"]

    def test_without_a_decision_edge_only_the_probability_counts(self):
        fixed = [{**b, "edge": "fixed"} for b in self.BANDS]
        assert list(predict_module.assign_risk_bands([0.99, 0.01], [0.2, 0.35], fixed, 0.5)) == ["Medium", "High"]


# --------------------------------------------------------------------------- packaging and CLI


def write_calibration_record(project, name: str, setting: str, threshold: float) -> dict:
    """A calibration record for one evaluated model, as scripts/calibrate_model.py writes it."""
    metrics = project.reports_dir / "metrics"
    record = {
        "model": {"name": name, "pipeline_sha256": predict_module.file_sha256(project.models_dir / f"{name}.joblib"),
                  "threshold_setting": setting, "threshold": threshold,
                  "evaluation_record_sha256": predict_module.file_sha256(metrics / "evaluation_run.json")},
        "calibrator": {**CALIBRATION, "fitted_on": "test fixture"},
        "risk_bands": resolve_risk_bands(project.calibration.risk_bands, CALIBRATION, threshold),
    }
    (metrics / "calibration_run.json").write_text(json.dumps(record), encoding="utf-8")
    return record


class TestPackageSelectedModel:
    @pytest.fixture
    def project(self, config, training_data, tmp_path):
        """A models/ and reports/metrics/ layout with both fitted pipelines and an evaluation record."""
        X, y, ids = training_data
        local = replace(config, models_dir=tmp_path / "models", reports_dir=tmp_path / "reports")
        local.models_dir.mkdir()
        (local.reports_dir / "metrics").mkdir(parents=True)
        for name, engineer in (("random_forest", False), ("logistic_regression", True)):
            joblib.dump(_fit(config, name, engineer, X, y), local.models_dir / f"{name}.joblib")
        sha = {name: predict_module.file_sha256(local.models_dir / f"{name}.joblib")
               for name in ("random_forest", "logistic_regression")}
        record = {
            "threshold_policy": "max_f1",
            "decision": {"recommended": "random_forest", "reason": "test"},
            "models": {
                "random_forest": {"pipeline_sha256": sha["random_forest"],
                                  "thresholds": {"selected": 0.42, "default_0.5": 0.5, "recall_target": 0.3},
                                  "test_metrics": {"selected": {"roc_auc": 0.8}}},
                "logistic_regression": {"pipeline_sha256": sha["logistic_regression"],
                                        "thresholds": {"selected": 0.55, "default_0.5": 0.5, "recall_target": 0.4}},
            },
        }
        (local.reports_dir / "metrics" / "evaluation_run.json").write_text(json.dumps(record), encoding="utf-8")
        write_calibration_record(local, "random_forest", "selected", 0.42)
        return local

    def test_packages_the_recommended_model_with_its_threshold(self, project, training_data):
        X, _, ids = training_data
        paths = package_selected_model(project, X, ids)
        bundle = load_model(paths["model"], project)
        assert bundle["model_name"] == "random_forest"
        assert bundle["threshold"] == 0.42
        assert bundle["threshold_source"]["policy"] == "max_f1"
        assert bundle["evaluation"]["test_metrics"] == {"roc_auc": 0.8}
        source = joblib.load(project.models_dir / "random_forest.joblib")
        np.testing.assert_array_equal(bundle["pipeline"].predict_proba(X), source.predict_proba(X))

    def test_model_and_threshold_can_be_chosen_in_config(self, project, training_data):
        X, _, ids = training_data
        chosen = replace(project, inference=replace(project.inference, model="logistic_regression",
                                                    threshold="default_0.5"))
        write_calibration_record(chosen, "logistic_regression", "default_0.5", 0.5)
        bundle = load_model(package_selected_model(chosen, X, ids)["model"], chosen)
        assert bundle["model_name"] == "logistic_regression"
        assert bundle["threshold"] == 0.5
        assert "engineer" in bundle["pipeline"].named_steps

    def test_needs_the_trained_pipeline(self, project, training_data):
        (project.models_dir / "random_forest.joblib").unlink()
        with pytest.raises(FileNotFoundError, match="train_models.py"):
            package_selected_model(project, *training_data[::2])

    def test_train_command_with_package_flag(self, project, training_data, monkeypatch, capsys):
        X, _, ids = training_data
        import src.models.train as train_module
        monkeypatch.setattr(persistence_module, "get_config", lambda: project)
        monkeypatch.setattr(persistence_module, "load_split", lambda name, config: (X, None, ids))
        assert train_module.main(["--package"]) == 0
        out = capsys.readouterr().out
        assert "Packaged random_forest with threshold 0.42" in out
        assert "preprocess -> model" in out
        assert (project.models_dir / "churn_model.json").is_file()

    def test_refuses_a_pipeline_retrained_after_the_evaluation(self, project, training_data, config):
        """Audit finding M3: the evaluated threshold must never be attached to a different model."""
        X, y, ids = training_data
        retrained = _fit(config, "random_forest", True, X, y)   # a different pipeline under the same name
        joblib.dump(retrained, project.models_dir / "random_forest.joblib")
        with pytest.raises(ProvenanceError, match="not the pipeline that was evaluated"):
            package_selected_model(project, X, ids)
        assert not (project.models_dir / "churn_model.joblib").exists()

    def test_refuses_a_record_that_does_not_pin_the_pipeline(self, project, training_data):
        path = project.reports_dir / "metrics" / "evaluation_run.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        del record["models"]["random_forest"]["pipeline_sha256"]
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ProvenanceError, match="no pipeline_sha256"):
            package_selected_model(project, *training_data[::2])

    def test_packages_the_calibrator_and_bands_of_the_calibration_record(self, project, training_data):
        X, _, ids = training_data
        bundle = load_model(package_selected_model(project, X, ids)["model"], project)
        record = json.loads((project.reports_dir / "metrics" / "calibration_run.json").read_text(encoding="utf-8"))
        assert {k: bundle["calibration"][k] for k in ("method", "slope", "intercept")} == \
            {k: record["calibrator"][k] for k in ("method", "slope", "intercept")}
        assert bundle["calibration"]["calibration_record"].endswith("calibration_run.json")
        assert bundle["risk_bands"] == record["risk_bands"]
        sidecar = json.loads(metadata_path(project.models_dir / "churn_model.joblib").read_text(encoding="utf-8"))
        assert sidecar["format_version"] == 3 and sidecar["risk_bands"] == record["risk_bands"]

    def test_needs_the_calibration_record(self, project, training_data):
        (project.reports_dir / "metrics" / "calibration_run.json").unlink()
        with pytest.raises(FileNotFoundError, match="calibrate_model.py"):
            package_selected_model(project, *training_data[::2])

    @pytest.mark.parametrize("change", [
        {"threshold": 0.5}, {"threshold_setting": "recall_target"}, {"name": "logistic_regression"},
        {"pipeline_sha256": "0" * 64}, {"evaluation_record_sha256": "0" * 64},
    ], ids=["threshold", "setting", "model", "pipeline", "evaluation_run"])
    def test_refuses_a_calibration_made_for_something_else(self, project, training_data, change):
        path = project.reports_dir / "metrics" / "calibration_run.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["model"].update(change)
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ProvenanceError, match="calibrate_model.py"):
            package_selected_model(project, *training_data[::2])
        assert not (project.models_dir / "churn_model.joblib").exists()

    def test_needs_the_evaluation_record(self, project, training_data):
        (project.reports_dir / "metrics" / "evaluation_run.json").unlink()
        with pytest.raises(FileNotFoundError, match="evaluate_models.py"):
            package_selected_model(project, *training_data[::2])


class TestCommandLine:
    def test_scores_a_csv(self, saved, customer, tmp_path, capsys):
        source = tmp_path / "new.csv"
        pd.DataFrame([customer, {**customer, "customerID": "1-B", "TotalCharges": " ", "tenure": 0}]).to_csv(
            source, index=False)
        output = tmp_path / "out" / "predictions.csv"
        assert predict_main(["--input", str(source), "--output", str(output), "--model", str(saved)]) == 0
        result = pd.read_csv(output)
        assert list(result["customerID"]) == ["9999-NEWCU", "1-B"]
        assert result["churn_prediction"].isin([0, 1]).all()
        assert "flagged as likely to churn" in capsys.readouterr().err

    def test_invalid_input_exits_with_code_2(self, saved, customer, tmp_path, capsys):
        source = tmp_path / "bad.csv"
        pd.DataFrame([{**customer, "tenure": "abc"}]).to_csv(source, index=False)
        assert predict_main(["--input", str(source), "--model", str(saved)]) == 2
        assert "is not a number" in capsys.readouterr().err

    @pytest.mark.parametrize("threshold", ["1.5", "0", "-0.2"])
    def test_out_of_range_threshold_is_a_usage_error(self, saved, customer, tmp_path, capsys, threshold):
        source = tmp_path / "new.csv"
        pd.DataFrame([customer]).to_csv(source, index=False)
        with pytest.raises(SystemExit) as exit_info:
            predict_main(["--input", str(source), "--model", str(saved), "--threshold", threshold])
        assert exit_info.value.code == 2
        assert "--threshold must be strictly between 0 and 1" in capsys.readouterr().err


# --------------------------------------------------------------------------- the real artifact


@pytest.fixture(scope="module")
def real_bundle(config):
    path = config.models_dir / config.inference.artifact
    if not path.is_file():
        pytest.skip("models/churn_model.joblib not built; run scripts/package_model.py")
    return load_model(path, config)


class TestRealArtifact:
    def test_is_the_evaluated_recommended_pipeline(self, real_bundle, config):
        record = json.loads((config.reports_dir / "metrics" / "evaluation_run.json").read_text(encoding="utf-8"))
        name = record["decision"]["recommended"]
        assert real_bundle["model_name"] == name
        assert real_bundle["threshold"] == record["models"][name]["thresholds"]["selected"]
        source = config.models_dir / f"{name}.joblib"
        assert real_bundle["evaluation"]["source_pipeline_sha256"] == predict_module.file_sha256(source)
        # The pipeline that was packaged is the one the evaluation scored (audit finding M3).
        assert record["models"][name]["pipeline_sha256"] == predict_module.file_sha256(source)

    def test_matches_the_training_pipeline_on_training_rows(self, real_bundle, config):
        from src.data.prepare_data import load_split
        try:
            X, _, ids = load_split("train", config)
        except FileNotFoundError:
            pytest.skip("training split not prepared")
        source = joblib.load(config.models_dir / f"{real_bundle['model_name']}.joblib")
        result = predict(X.assign(customerID=ids), real_bundle)
        np.testing.assert_allclose(result["churn_score"], source.predict_proba(X)[:, 1], rtol=0, atol=1e-12)
        assert (result["imputed_features"] == "").all() and (result["unseen_categories"] == "").all()

    def test_carries_the_calibration_record(self, real_bundle, config):
        path = config.reports_dir / "metrics" / "calibration_run.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["model"]["name"] == real_bundle["model_name"]
        assert record["model"]["threshold"] == real_bundle["threshold"]
        for key in ("method", "slope", "intercept"):
            assert real_bundle["calibration"][key] == record["calibrator"][key]
        assert real_bundle["risk_bands"] == record["risk_bands"]
        assert real_bundle["calibration"]["calibration_record_sha256"] == predict_module.file_sha256(path)

    def test_bands_match_the_flags_on_the_training_customers(self, real_bundle, config):
        from src.data.prepare_data import load_split
        try:
            X, _, ids = load_split("train", config)
        except FileNotFoundError:
            pytest.skip("training split not prepared")
        result = predict(X.assign(customerID=ids), real_bundle)
        names = [b["name"] for b in real_bundle["risk_bands"]]
        edge = next(i for i, b in enumerate(real_bundle["risk_bands"]) if b["edge"] == "decision_threshold")
        assert (result["risk_band"].isin(names[edge:]) == (result["churn_prediction"] == 1)).all()
