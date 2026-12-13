"""End-to-end integration test of the whole workflow (Milestone 7).

    raw CSV -> load -> validate -> clean + split + leakage audit -> train (CV selection)
    -> evaluate (out-of-fold thresholds, then the held-out part)
    -> calibrate (out-of-fold calibrator and risk bands, then the held-out part) -> package + save
    -> reload -> predict on raw records

Every stage runs the project's own functions, in the order the scripts run
them, with the real config except a small search grid and fewer resamples.
All outputs go to a temporary folder, so the repository's data, reports and
models are never touched.

The workflow runs on two sources:

* ``synthetic``: a raw file generated here in the real format (text
  ``TotalCharges`` with blanks at tenure 0, ``SeniorCitizen`` 0/1, ``Churn``
  Yes/No, structural "No internet service" levels). It always runs.
* ``real_training_customers``: the real raw file restricted to the customers
  of the frozen *training* split, so the suite still never reads a held-out
  test customer. It is skipped until the data has been downloaded and split.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import CVConfig, ProjectConfig
from src.data.load_data import file_sha256, load_raw_data
from src.data.prepare_data import MANIFEST_FILE, PreparedData, load_split, prepare_train_test, save_split
from src.data.validate_data import ValidationReport, audit_split, validate_raw_data
from src.features.feature_engineering import ALL_ENGINEERED, ENGINEERED_FEATURES, ChurnFeatureEngineer
from src.features.preprocessing import build_feature_pipeline
from src.models.calibrate import SIGMOID, CalibrationRun, run_calibration, save_calibration_outputs
from src.models.calibration_report import write_calibration_report
from src.models.evaluate import SELECTED, EvaluationRun, run_evaluation, save_evaluation_outputs
from src.models.evaluation_report import write_evaluation_report
from src.models.predict import load_model, metadata_path, predict
from src.models.persistence import package_selected_model
from src.models.train import TrainingRun, run_training, save_training_outputs
from src.models.training_report import write_training_report

pytestmark = pytest.mark.integration

ADDONS = ("OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies")
PAYMENT = ("Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)")


def synthetic_raw_csv(path: Path, n_rows: int = 800, seed: int = 7) -> Path:
    """Write a raw file in the exact format of Telco-Customer-Churn.csv, with a learnable but noisy target."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, n_rows)
    tenure[:8] = 0                                     # new customers: TotalCharges is blank, as in the real file
    monthly = rng.uniform(18.25, 118.75, n_rows).round(2)
    internet = rng.choice(["DSL", "Fiber optic", "No"], n_rows, p=[0.35, 0.45, 0.20])
    phone = rng.choice(["Yes", "No"], n_rows, p=[0.9, 0.1])
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n_rows, p=[0.55, 0.2, 0.25])
    payment = rng.choice(PAYMENT, n_rows)
    frame = pd.DataFrame({
        "customerID": [f"{i:04d}-SYNTH" for i in range(n_rows)],
        "gender": rng.choice(["Female", "Male"], n_rows),
        "SeniorCitizen": rng.choice([0, 1], n_rows, p=[0.84, 0.16]),
        "Partner": rng.choice(["Yes", "No"], n_rows),
        "Dependents": rng.choice(["Yes", "No"], n_rows, p=[0.3, 0.7]),
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": np.where(phone == "No", "No phone service", rng.choice(["Yes", "No"], n_rows)),
        "InternetService": internet,
        **{a: np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_rows)) for a in ADDONS},
        "Contract": contract,
        "PaperlessBilling": rng.choice(["Yes", "No"], n_rows),
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": np.where(tenure == 0, " ", (tenure * monthly).round(2).astype(str)),
    })
    logit = (-1.2 + 1.6 * (contract == "Month-to-month") - 0.035 * tenure + 0.8 * (internet == "Fiber optic")
             + 0.5 * (payment == "Electronic check") + rng.normal(0, 1.0, n_rows))
    frame["Churn"] = np.where(logit > 0, "Yes", "No")
    frame.to_csv(path, index=False)
    return path


def real_training_customers_csv(path: Path, config: ProjectConfig) -> Path:
    """The real raw rows (unchanged text) of the frozen training split's customers only."""
    if not config.raw_data_path.is_file() or not (config.processed_data_dir / MANIFEST_FILE).is_file():
        pytest.skip("real data not downloaded and split: run download_data.py and prepare_data.py")
    _, _, train_ids = load_split("train", config)
    raw = pd.read_csv(config.raw_data_path, dtype=str, keep_default_na=False)
    raw[raw[config.schema.identifier_column].isin(set(train_ids))].to_csv(path, index=False)
    return path


def workflow_config(config: ProjectConfig, root: Path, raw_path: Path) -> ProjectConfig:
    """The real config, pointed at ``root``, with a small grid so the run takes seconds."""
    training = config.training
    lr = replace(training.model("logistic_regression"), engineer_features=(True,),
                 search=MappingProxyType({"C": (0.1, 1.0), "class_weight": ("balanced",)}))
    rf = replace(training.model("random_forest"), engineer_features=(False,),
                 search=MappingProxyType({"n_estimators": (40,), "max_depth": (6,), "min_samples_leaf": (5,),
                                          "class_weight": ("balanced",)}))
    return replace(
        config,
        raw_data_path=raw_path,
        processed_data_dir=root / "data" / "processed",
        reports_dir=root / "reports",
        figures_dir=root / "reports" / "figures",
        models_dir=root / "models",
        training=replace(training, models=(lr, rf), search_cv=CVConfig(3, 1), comparison_cv=CVConfig(3, 1)),
        evaluation=replace(config.evaluation, oof_cv=CVConfig(3, 1), bootstrap_resamples=200),
    )


@dataclass
class Workflow:
    config: ProjectConfig
    raw: pd.DataFrame
    validation: ValidationReport
    prepared: PreparedData
    audit: Any
    training: TrainingRun
    training_paths: dict[str, Path]
    evaluation: EvaluationRun
    evaluation_paths: dict[str, Path]
    calibration: CalibrationRun
    calibration_paths: dict[str, Path]
    package_paths: dict[str, Path]
    bundle: dict[str, Any]
    new_customers: pd.DataFrame
    predictions: pd.DataFrame
    stages: list[str]


def run_workflow(config: ProjectConfig) -> Workflow:
    """The scripts' sequence: prepare_data -> train_models -> evaluate_models -> calibrate_model
    -> package_model -> predict."""
    schema = config.schema
    stages = []

    raw = load_raw_data(config=config)
    stages.append("load")
    validation = validate_raw_data(raw, schema)
    stages.append("validate")

    prepared = prepare_train_test(config)                      # cleans (raises on validation errors) and splits
    save_split(prepared, config)
    split = prepared.split
    audit, _ = audit_split(
        X_train=split.X_train, X_test=split.X_test, y_train=split.y_train, y_test=split.y_test,
        train_ids=prepared.train_ids, test_ids=prepared.test_ids, schema=schema, test_size=config.test_size,
        resplit_test_index=prepared.resplit_test_index, engineered_definitions=ENGINEERED_FEATURES,
        engineered_X_train=ChurnFeatureEngineer(features=ALL_ENGINEERED).fit_transform(split.X_train),
        fitted_pipeline=build_feature_pipeline(config).fit(split.X_train, split.y_train),
    )
    stages.append("preprocess")

    training = run_training(config)
    training_paths = save_training_outputs(training)
    training_paths["report"] = write_training_report(training, training_paths)
    stages.append("train")

    evaluation = run_evaluation(config)
    evaluation_paths = save_evaluation_outputs(evaluation)
    evaluation_paths["report"] = write_evaluation_report(evaluation, evaluation_paths)
    stages.append("evaluate")

    calibration = run_calibration(config)
    calibration_paths = save_calibration_outputs(calibration)
    calibration_paths["report"] = write_calibration_report(calibration, calibration_paths)
    stages.append("calibrate")

    package_paths = package_selected_model(config)
    stages.append("persist")

    bundle = load_model(package_paths["model"], config)
    held_out = set(prepared.test_ids)
    new_customers = raw[raw[schema.identifier_column].isin(held_out)]   # raw text rows, Churn column included
    predictions = predict(new_customers, bundle)
    stages.append("inference")

    return Workflow(config, raw, validation, prepared, audit, training, training_paths, evaluation,
                    evaluation_paths, calibration, calibration_paths, package_paths, bundle, new_customers,
                    predictions, stages)


@pytest.fixture(scope="module", params=["synthetic", "real_training_customers"])
def workflow(request, config, tmp_path_factory) -> Workflow:
    root = tmp_path_factory.mktemp(request.param)
    (root / "data" / "raw").mkdir(parents=True)
    raw_path = root / "data" / "raw" / "Telco-Customer-Churn.csv"
    if request.param == "synthetic":
        synthetic_raw_csv(raw_path)
    else:
        real_training_customers_csv(raw_path, config)
    return run_workflow(workflow_config(config, root, raw_path))


# --------------------------------------------------------------------------- stage by stage


def test_every_stage_ran_in_order(workflow):
    assert workflow.stages == ["load", "validate", "preprocess", "train", "evaluate", "calibrate", "persist",
                               "inference"]


def test_load_and_validate(workflow):
    schema = workflow.config.schema
    assert sorted(workflow.raw.columns) == sorted(schema.expected_columns)
    assert workflow.validation.errors == []
    assert set(workflow.raw[schema.target_column]) == schema.target_labels
    assert workflow.raw[schema.identifier_column].is_unique


def test_split_and_leakage_audit(workflow):
    prepared, config = workflow.prepared, workflow.config
    n_total = len(workflow.raw)
    assert len(prepared.split.X_train) + len(prepared.split.X_test) == n_total   # cleaning dropped nothing
    assert len(prepared.split.X_test) == pytest.approx(config.test_size * n_total, abs=1)
    assert not set(prepared.train_ids) & set(prepared.test_ids)
    assert workflow.audit.passed, workflow.audit.by_status("FAIL")
    for name in ("train.csv", "test.csv", MANIFEST_FILE):
        assert (config.processed_data_dir / name).is_file()


def test_training(workflow):
    X_train = workflow.prepared.split.X_train
    assert set(workflow.training.models) == {"logistic_regression", "random_forest"}
    for trained in workflow.training.models.values():
        assert trained.pipeline.predict_proba(X_train).shape == (len(X_train), 2)
        assert set(trained.pipeline.predict(X_train)) <= {0, 1}
        assert trained.pipeline.named_steps["preprocess"].named_transformers_["numerical"] \
            .named_steps["scaler"].n_samples_seen_ == len(X_train)       # fitted on training rows only
    for key in ("model_logistic_regression", "model_random_forest", "training_run", "report"):
        assert workflow.training_paths[key].is_file()


def test_evaluation(workflow):
    run, y_test = workflow.evaluation, workflow.prepared.split.y_test
    assert run.events.index("thresholds fixed from out-of-fold training predictions") < \
        run.events.index("loaded test split")
    assert run.decision.recommended in run.models
    for result in run.models.values():
        assert ((result.test_proba >= 0) & (result.test_proba <= 1)).all()
        metrics = result.test_metrics[SELECTED]
        assert metrics["tp"] + metrics["fp"] + metrics["fn"] + metrics["tn"] == len(y_test)
        assert metrics["tp"] + metrics["fn"] == int(y_test.sum())
        assert all(0.0 <= metrics[m] <= 1.0 for m in ("accuracy", "precision", "recall", "f1", "roc_auc"))
        assert metrics["roc_auc"] > 0.7                                  # the workflow learns real signal
    for key in ("model_comparison", "evaluation_run", "figure_confusion_matrix", "figure_roc_curve", "report"):
        assert workflow.evaluation_paths[key].is_file()


def test_calibration(workflow):
    run = workflow.calibration
    name = workflow.evaluation.decision.recommended
    assert run.model.name == name and run.model.threshold == workflow.evaluation.models[name].thresholds[SELECTED]
    assert run.oof_check["reproduced"]
    events = run.events
    assert events.index("calibrator and risk bands fixed from training data") < \
        next(i for i, e in enumerate(events) if e.startswith("loaded test split"))
    np.testing.assert_allclose(run.test_score, workflow.evaluation.models[name].test_proba, rtol=0, atol=1e-12)
    assert all(c["disagreements"] == 0 for c in run.consistency.values())
    for key in ("calibration_run", "risk_bands", "figure_reliability", "report"):
        assert workflow.calibration_paths[key].is_file()


def test_persistence(workflow):
    paths, bundle = workflow.package_paths, workflow.bundle
    name = workflow.evaluation.decision.recommended
    assert paths["model"].is_file() and metadata_path(paths["model"]).is_file()
    assert bundle["model_name"] == name
    assert bundle["threshold"] == workflow.evaluation.models[name].thresholds[SELECTED]
    reloaded = load_model(paths["model"], workflow.config)
    X_test = workflow.prepared.split.X_test
    np.testing.assert_array_equal(reloaded["pipeline"].predict_proba(X_test),
                                  workflow.training.models[name].pipeline.predict_proba(X_test))
    assert file_sha256(paths["model"]) == bundle_sha(paths["model"])


def bundle_sha(path: Path) -> str:
    import json
    return json.loads(metadata_path(path).read_text(encoding="utf-8"))["sha256"]


def test_inference_on_raw_records_reproduces_the_evaluation(workflow):
    """Raw text rows through predict() give exactly the probabilities the evaluation computed on the split."""
    schema = workflow.config.schema
    predictions = workflow.predictions
    name = workflow.evaluation.decision.recommended
    evaluated = pd.Series(workflow.evaluation.models[name].test_proba,
                          index=workflow.prepared.test_ids.to_numpy())
    by_id = predictions.set_index(schema.identifier_column)["churn_score"]
    assert len(by_id) == len(evaluated)
    np.testing.assert_allclose(by_id.loc[evaluated.index].to_numpy(), evaluated.to_numpy(), rtol=0, atol=1e-12)

    threshold = workflow.bundle["threshold"]
    assert (predictions["churn_prediction"] == (predictions["churn_score"] >= threshold)).all()
    assert set(predictions["churn_label"]) <= {schema.target_positive_label, schema.target_negative_label}
    assert (predictions["unseen_categories"] == "").all()
    assert (predictions["imputed_features"] == "").all()       # blank TotalCharges at tenure 0 is 0.0, not imputed

    # The calibrated probability and the band are the ones the calibration reported for these customers.
    calibrated = pd.Series(workflow.calibration.test_probability[SIGMOID], index=workflow.prepared.test_ids.to_numpy())
    np.testing.assert_allclose(predictions.set_index(schema.identifier_column)["churn_probability"]
                               .loc[calibrated.index].to_numpy(), calibrated.to_numpy(), rtol=0, atol=1e-12)
    names = [band["name"] for band in workflow.bundle["risk_bands"]]
    edge = next(i for i, band in enumerate(workflow.bundle["risk_bands"]) if band["edge"] == "decision_threshold")
    assert (predictions["risk_band"].isin(names[edge:]) == (predictions["churn_prediction"] == 1)).all()

    # The packaged threshold reproduces the evaluation's confusion counts on the held-out rows.
    actual = workflow.new_customers.set_index(schema.identifier_column)[schema.target_column] \
        .map({schema.target_positive_label: 1, schema.target_negative_label: 0})
    predicted = predictions.set_index(schema.identifier_column)["churn_prediction"]
    tp = int(((predicted == 1) & (actual.loc[predicted.index] == 1)).sum())
    assert tp == workflow.evaluation.models[name].test_metrics[SELECTED]["tp"]
