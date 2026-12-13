"""Tests for src/models/evaluate.py, the evaluation report and the evaluation config.

The metric helpers are checked against hand-computed values. The end-to-end
tests train small pipelines on part of the *training* split and use the rest
as a stand-in test set: the real test split is never read by the test suite.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

import src.models.evaluate as evaluate_module
from src.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from src.data.prepare_data import MANIFEST_FILE, load_split
from src.models.evaluate import (
    DEFAULT,
    METRICS,
    RECALL_TARGET,
    SELECTED,
    bootstrap_metrics,
    classification_metrics,
    decide,
    out_of_fold_probabilities,
    run_evaluation,
    save_evaluation_outputs,
    select_threshold,
    threshold_curve,
)
from src.models.evaluation_report import render_evaluation_report, write_evaluation_report
from src.models.train import Candidate, build_model_pipeline

Y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
P = np.array([0.9, 0.6, 0.3, 0.7, 0.2, 0.1, 0.4, 0.8])


# --------------------------------------------------------------------------- config


class TestEvaluationConfig:
    def test_real_config(self, config):
        evaluation = config.evaluation
        assert evaluation.models == ("logistic_regression", "random_forest")
        assert evaluation.oof_cv.n_repeats == 1
        assert evaluation.threshold_grid[0] == 0.05 and evaluation.threshold_grid[-1] == 0.95
        assert len(evaluation.threshold_grid) == 91
        assert evaluation.primary_metric == "average_precision"
        assert evaluation.baselines == ("majority_class", "contract_only")

    @pytest.fixture
    def write_config(self, tmp_path):
        def write(mutate):
            data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
            mutate(data["evaluation"])
            path = tmp_path / "config.yaml"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            return path
        return write

    @pytest.mark.parametrize(
        ("mutate", "message"),
        [
            (lambda e: e.update(models=["xgboost"]), "evaluation.models"),
            (lambda e: e["threshold"].update(policy="youden"), "policy"),
            (lambda e: e["threshold"]["oof_cv"].update(n_repeats=3), "one partition"),
            (lambda e: e["threshold"].update(recall_target=1.2), "recall_target"),
            (lambda e: e["threshold"]["grid"].update(start=0.9, stop=0.1), "grid"),
            (lambda e: e["bootstrap"].update(n_resamples=10), "bootstrap"),
            (lambda e: e["decision"].update(primary_metric="log_loss"), "primary_metric"),
            (lambda e: e["decision"].update(prefer_when_no_clear_difference="svm"), "prefer_when"),
            (lambda e: e.update(baselines=["random_guess"]), "evaluation.baselines"),
            (lambda e: e.update(baselines=["majority_class", "majority_class"]), "evaluation.baselines"),
        ],
    )
    def test_invalid_settings_are_rejected(self, write_config, mutate, message):
        with pytest.raises(ConfigError, match=message):
            load_config(write_config(mutate))


# --------------------------------------------------------------------------- metrics


class TestClassificationMetrics:
    def test_hand_computed_values(self):
        # threshold 0.5 -> predicted [1,1,0,1,0,0,0,1]: TP 3, FP 1, FN 1, TN 3
        m = classification_metrics(Y, P, 0.5)
        assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 1, 3)
        assert m["accuracy"] == pytest.approx(6 / 8)
        assert m["precision"] == pytest.approx(3 / 4)
        assert m["recall"] == pytest.approx(3 / 4)
        assert m["f1"] == pytest.approx(3 / 4)
        assert m["predicted_positive"] == 4
        assert m["roc_auc"] == pytest.approx(roc_auc_score(Y, P))
        assert m["average_precision"] == pytest.approx(average_precision_score(Y, P))

    def test_threshold_is_inclusive(self):
        assert classification_metrics(Y, P, 0.6)["tp"] == 3  # 0.6 itself counts as churn

    def test_threshold_free_metrics_do_not_depend_on_the_threshold(self):
        low, high = classification_metrics(Y, P, 0.1), classification_metrics(Y, P, 0.9)
        assert low["roc_auc"] == high["roc_auc"]
        assert low["average_precision"] == high["average_precision"]

    def test_nothing_flagged_gives_zero_precision_without_error(self):
        m = classification_metrics(Y, P, 0.99)
        assert m["predicted_positive"] == 0 and m["precision"] == 0.0 and m["recall"] == 0.0


class TestConfusionMatrixAndLabels:
    def test_counts_form_the_2x2_matrix_over_every_row(self):
        m = classification_metrics(Y, P, 0.5)
        matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        assert matrix.shape == (2, 2)
        assert matrix.sum() == len(Y)
        np.testing.assert_array_equal(matrix, confusion_matrix(Y, (P >= 0.5).astype(int), labels=[0, 1]))

    def test_matrix_stays_2x2_when_only_one_class_is_predicted(self):
        m = classification_metrics(Y, P, 0.95)
        assert (m["tp"], m["fp"]) == (0, 0)
        assert m["tn"] + m["fn"] == len(Y)

    def test_churn_1_is_the_positive_class(self):
        # at 0.65: predicted [1,0,0,1,0,0,0,1] -> tp=2, fn=2, fp=1, tn=3
        m = classification_metrics(Y, P, 0.65)
        assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 2, 1, 3)
        assert m["recall"] == pytest.approx(2 / 4)       # recall of churners, not of retained (3/4)
        assert m["precision"] == pytest.approx(2 / 3)
        assert m["roc_auc"] == pytest.approx(roc_auc_score(Y, P))

    def test_labels_must_be_0_1_not_yes_no(self):
        with pytest.raises(ValueError):
            classification_metrics(np.where(Y == 1, "Yes", "No"), P, 0.5)


class TestThresholds:
    def test_curve_matches_classification_metrics(self):
        grid = [0.2, 0.5, 0.75]
        curve = threshold_curve(Y, P, grid).set_index("threshold")
        for t in grid:
            m = classification_metrics(Y, P, t)
            for key in ("precision", "recall", "f1", "accuracy", "tp", "fp", "fn"):
                assert curve.loc[t, key] == pytest.approx(m[key])

    def test_precision_is_undefined_when_nothing_is_flagged(self):
        row = threshold_curve(Y, P, [0.95]).iloc[0]
        assert np.isnan(row["precision"]) and row["f1"] == 0.0 and row["flagged_share"] == 0.0

    def test_max_f1_policy(self):
        curve = pd.DataFrame({"threshold": [0.3, 0.4, 0.5], "f1": [0.5, 0.7, 0.6], "recall": [0.9, 0.8, 0.6]})
        assert select_threshold(curve, "max_f1", 0.8) == 0.4

    def test_recall_target_policy_takes_the_highest_threshold_that_reaches_it(self):
        curve = pd.DataFrame({"threshold": [0.3, 0.4, 0.5], "f1": [0.5, 0.7, 0.6], "recall": [0.9, 0.8, 0.6]})
        assert select_threshold(curve, "recall_target", 0.8) == 0.4
        assert select_threshold(curve, "recall_target", 0.95) == 0.3  # unreachable -> lowest threshold

    def test_unknown_policy_raises(self):
        with pytest.raises(ValueError, match="unknown threshold policy"):
            select_threshold(pd.DataFrame({"threshold": [0.5], "f1": [0.5], "recall": [0.5]}), "youden", 0.8)


class TestBootstrap:
    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 300)
        a = np.clip(y * 0.4 + rng.random(300) * 0.6, 0, 1)
        b = rng.random(300)
        return y, a, b

    def test_identical_models_have_zero_paired_difference(self, data):
        y, a, _ = data
        _, paired = bootstrap_metrics(y, {"a": a, "b": a.copy()}, {"a": 0.5, "b": 0.5}, 200, 0.95, 42)
        assert (paired["mean_difference"] == 0).all()
        assert (paired["ci_low"] == 0).all() and (paired["ci_high"] == 0).all()

    def test_is_reproducible_and_brackets_the_point_estimate(self, data):
        y, a, b = data
        args = (y, {"a": a, "b": b}, {"a": 0.5, "b": 0.5}, 300, 0.95, 42)
        first, paired_first = bootstrap_metrics(*args)
        second, paired_second = bootstrap_metrics(*args)
        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_frame_equal(paired_first, paired_second)
        ci = first.set_index(["model", "metric"])
        for name, proba in (("a", a), ("b", b)):
            point = classification_metrics(y, proba, 0.5)
            for metric in METRICS:
                assert ci.loc[(name, metric), "ci_low"] <= point[metric] <= ci.loc[(name, metric), "ci_high"]

    def test_a_much_better_model_is_a_clear_difference(self, data):
        y, a, b = data  # a carries signal, b is noise
        _, paired = bootstrap_metrics(y, {"a": a, "b": b}, {"a": 0.5, "b": 0.5}, 300, 0.95, 42)
        assert paired.set_index("metric").loc["roc_auc", "ci_low"] > 0


class TestDecide:
    @staticmethod
    def _paired(low, high):
        return pd.DataFrame([{"model_a": "lr", "model_b": "rf", "metric": "average_precision",
                              "mean_difference": (low + high) / 2, "ci_low": low, "ci_high": high,
                              "share_a_higher": 0.5, "n_resamples": 100}])

    metrics = {"lr": {"average_precision": 0.66}, "rf": {"average_precision": 0.65}}

    def test_clear_difference_wins(self):
        assert decide(self._paired(0.01, 0.03), self.metrics, "average_precision", "rf").recommended == "lr"
        assert decide(self._paired(-0.03, -0.01), self.metrics, "average_precision", "lr").recommended == "rf"

    def test_no_clear_difference_uses_the_pre_declared_preference(self):
        decision = decide(self._paired(-0.01, 0.02), self.metrics, "average_precision", "rf")
        assert decision.recommended == "rf" and not decision.clear_difference
        assert "contains zero" in decision.reason


# --------------------------------------------------------------------------- end to end (training data only)


@pytest.fixture(scope="module")
def stand_in(config):
    """Training split cut into a stand-in train (70%) and stand-in test (30%)."""
    if not (config.processed_data_dir / MANIFEST_FILE).exists():
        pytest.skip("split not prepared: run scripts/prepare_data.py")
    X, y, ids = load_split("train", config)
    X_a, X_b, y_a, y_b, _, ids_b = train_test_split(X, y, ids, test_size=0.3, stratify=y, random_state=0)
    return (X_a, y_a), (X_b, y_b, ids_b)


@pytest.fixture(scope="module")
def small_config(config, tmp_path_factory):
    out = tmp_path_factory.mktemp("evaluation")
    return replace(config, reports_dir=out / "reports", figures_dir=out / "reports" / "figures",
                   models_dir=out / "models",
                   evaluation=replace(config.evaluation, bootstrap_resamples=200))


@pytest.fixture(scope="module")
def fitted_models(small_config, stand_in):
    (X_a, y_a), _ = stand_in
    training = small_config.training
    candidates = {
        "logistic_regression": Candidate("logistic_regression", True,
                                         {**training.model("logistic_regression").params, "C": 0.1,
                                          "class_weight": "balanced"}),
        "random_forest": Candidate("random_forest", False,
                                   {**training.model("random_forest").params, "n_estimators": 40, "max_depth": 6,
                                    "min_samples_leaf": 10, "class_weight": "balanced"}),
    }
    return {name: build_model_pipeline(training.model(name), c, small_config).fit(X_a, y_a)
            for name, c in candidates.items()}


@pytest.fixture(scope="module")
def run(small_config, fitted_models, stand_in):
    train, test = stand_in
    return run_evaluation(small_config, fitted_models, train=train, test=test)


class TestRunEvaluation:
    def test_thresholds_are_fixed_before_the_test_split_is_loaded(self, run):
        assert run.events.index("thresholds fixed from out-of-fold training predictions") < run.events.index(
            "loaded test split")

    def test_loads_the_test_split_once_and_only_after_the_thresholds(self, small_config, fitted_models,
                                                                     stand_in, monkeypatch):
        train, test = stand_in
        calls = []
        real_oof = evaluate_module.out_of_fold_probabilities

        def recording_load_split(name, *args, **kwargs):
            calls.append(("load_split", name, kwargs))
            return (*train, None) if name == "train" else test

        def recording_oof(*args, **kwargs):
            calls.append(("oof",))
            return real_oof(*args, **kwargs)

        monkeypatch.setattr(evaluate_module, "load_split", recording_load_split)
        monkeypatch.setattr(evaluate_module, "out_of_fold_probabilities", recording_oof)
        run_evaluation(small_config, fitted_models)
        assert calls[0] == ("load_split", "train", {})
        test_calls = [c for c in calls if c[0] == "load_split" and c[1] == "test"]
        assert test_calls == [("load_split", "test", {"final_evaluation": True})]
        assert calls.index(test_calls[0]) > max(i for i, c in enumerate(calls) if c[0] == "oof")

    def test_test_labels_cannot_change_the_thresholds(self, small_config, fitted_models, stand_in, run):
        train, (X_b, y_b, ids_b) = stand_in
        flipped = run_evaluation(small_config, fitted_models, train=train, test=(X_b, 1 - y_b, ids_b))
        for name in run.models:
            assert flipped.models[name].thresholds == run.models[name].thresholds

    def test_both_models_scored_on_the_same_rows_with_correct_metrics(self, run, fitted_models, stand_in):
        _, (X_b, y_b, _) = stand_in
        for row in run.comparison.itertuples():
            assert row.tp + row.fp + row.fn + row.tn == len(y_b)
        for name, model in fitted_models.items():
            proba = model.predict_proba(X_b)[:, 1]
            np.testing.assert_array_equal(run.models[name].test_proba, proba)
            for setting, t in run.models[name].thresholds.items():
                assert run.models[name].test_metrics[setting] == classification_metrics(y_b, proba, t)

    def test_probabilities_are_valid_and_labels_are_0_1(self, run, stand_in):
        _, (_, y_test, _) = stand_in
        assert set(run.y_test.unique()) == {0, 1}
        for result in run.models.values():
            assert result.test_proba.shape == (len(y_test),)
            assert ((result.test_proba >= 0) & (result.test_proba <= 1)).all()
            for metrics in result.test_metrics.values():
                assert metrics["tp"] + metrics["fp"] + metrics["fn"] + metrics["tn"] == len(y_test)
                assert metrics["tp"] + metrics["fn"] == int(y_test.sum())   # positives are the churners

    def test_every_model_has_all_threshold_settings(self, run, small_config):
        assert set(run.comparison["model"]) == set(small_config.evaluation.models)
        assert set(run.comparison["threshold_setting"]) == {DEFAULT, SELECTED, RECALL_TARGET}
        for result in run.models.values():
            assert result.thresholds[DEFAULT] == 0.5
            assert result.thresholds[SELECTED] in small_config.evaluation.threshold_grid
            assert result.oof_metrics[RECALL_TARGET]["recall"] >= small_config.evaluation.recall_target
            assert "Churned (1)" in result.classification_reports[SELECTED]

    def test_out_of_fold_predictions_do_not_touch_the_fitted_model(self, small_config, fitted_models, stand_in):
        (X_a, y_a), _ = stand_in
        model = fitted_models["random_forest"]
        before = model.predict_proba(X_a)[:, 1]
        oof = out_of_fold_probabilities(model, X_a, y_a, small_config)
        np.testing.assert_array_equal(model.predict_proba(X_a)[:, 1], before)
        assert oof.shape == (len(X_a),)
        # In-sample scores are optimistic; out-of-fold ones are not.
        assert roc_auc_score(y_a, oof) < roc_auc_score(y_a, before)

    def test_baselines_are_scored_but_never_recommended(self, run, small_config):
        baselines = run.baselines
        assert set(baselines.loc[baselines["kind"] == "baseline", "model"]) == set(small_config.evaluation.baselines)
        assert set(baselines.loc[baselines["kind"] == "evaluated", "model"]) == set(run.models)
        assert set(baselines["split"]) == {"train_out_of_fold", "test"}
        assert run.decision.recommended not in small_config.evaluation.baselines
        scores = baselines.set_index(["model", "split"])
        assert scores.loc[("majority_class", "test"), "roc_auc"] == pytest.approx(0.5)
        for name in run.models:   # the real models beat both references on the ranking metrics
            for baseline in small_config.evaluation.baselines:
                assert scores.loc[(name, "test"), "average_precision"] > scores.loc[(baseline, "test"), "average_precision"]

    def test_evaluated_scores_match_the_model_comparison(self, run):
        evaluated = run.baselines[(run.baselines["kind"] == "evaluated") & (run.baselines["split"] == "test")]
        for row in evaluated.itertuples():
            assert row.roc_auc == run.models[row.model].test_metrics[DEFAULT]["roc_auc"]

    def test_in_memory_models_are_not_pinned(self, run):
        assert run.pipeline_sha256 == dict.fromkeys(run.models)

    def test_pipelines_loaded_from_disk_are_pinned_by_hash(self, small_config, fitted_models, stand_in):
        """Audit finding M3: the record names exactly which pipeline files were evaluated."""
        import joblib

        from src.data.load_data import file_sha256

        small_config.models_dir.mkdir(parents=True, exist_ok=True)
        for name, model in fitted_models.items():
            joblib.dump(model, small_config.models_dir / f"{name}.joblib")
        train, test = stand_in
        pinned = run_evaluation(small_config, train=train, test=test)
        for name in fitted_models:
            assert pinned.pipeline_sha256[name] == file_sha256(small_config.models_dir / f"{name}.joblib")

    def test_decision_follows_the_rule(self, run, small_config):
        row = run.paired.set_index("metric").loc[small_config.evaluation.primary_metric]
        if row["ci_low"] > 0 or row["ci_high"] < 0:
            assert run.decision.clear_difference
        else:
            assert run.decision.recommended == small_config.evaluation.prefer_when_no_clear_difference


def test_outputs_figures_and_report(run, small_config):
    paths = save_evaluation_outputs(run)
    for key in ("figure_confusion_matrix", "figure_roc_curve", "figure_precision_recall_curve",
                "figure_threshold_analysis"):
        assert paths[key].suffix == ".png" and paths[key].stat().st_size > 10_000
    assert {p.name for k, p in paths.items() if k.startswith("figure_")} >= {
        "confusion_matrix.png", "roc_curve.png", "precision_recall_curve.png"}

    comparison = pd.read_csv(paths["model_comparison"])
    assert set(METRICS) <= set(comparison.columns)
    assert len(comparison) == len(small_config.evaluation.models) * 3

    record = json.loads(paths["evaluation_run"].read_text(encoding="utf-8"))
    assert record["data"]["threshold_selection"]["split"] == "train"
    assert set(record["baselines"]["description"]) == set(small_config.evaluation.baselines)
    assert all("pipeline_sha256" in m for m in record["models"].values())
    baselines = pd.read_csv(paths["baseline_comparison"])
    assert list(baselines.columns) == ["model", "kind", "split", "roc_auc", "average_precision"]
    assert record["order_of_operations"].index("loaded test split") > record["order_of_operations"].index(
        "thresholds fixed from out-of-fold training predictions")

    report_path = write_evaluation_report(run, paths)
    report = report_path.read_text(encoding="utf-8")
    for heading in ("## 2. Threshold analysis", "### 3.1 Model comparison", "### 3.4 Confusion matrices",
                    "### 3.5 Classification reports", "## 4. Business interpretation",
                    "### 3.7 Baselines", "## 5. Recommendation and rationale"):
        assert heading in report
    for question in range(1, 7):
        assert f"**{question}. " in report
    assert "](figures/confusion_matrix.png)" in report
    assert render_evaluation_report(run, paths) == report
    assert "### 3.8 Generalisation" not in report   # no training record in this folder


def test_report_shows_generalisation_when_the_training_record_exists(run, small_config):
    """Audit finding L3: in-sample, CV and test ROC-AUC side by side."""
    record = {"models": {name: {"train_roc_auc_in_sample": 0.95, "comparison_cv": {"roc_auc": {"mean": 0.80}}}
                         for name in run.models}}
    metrics_dir = small_config.reports_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "training_run.json").write_text(json.dumps(record), encoding="utf-8")
    try:
        report = render_evaluation_report(run, save_evaluation_outputs(run))
    finally:
        (metrics_dir / "training_run.json").unlink()
    assert "### 3.8 Generalisation" in report
    name = next(iter(run.models))
    test_auc = run.models[name].test_metrics[DEFAULT]["roc_auc"]
    assert f"| 0.950 | 0.800 | {test_auc:.3f} | +0.150 | {test_auc - 0.80:+.3f} |" in report


class TestCommandLine:
    """``python scripts/evaluate_models.py`` drives ``main()``: it saves, reports and prints the run."""

    def test_evaluates_saves_and_reports(self, run, small_config, monkeypatch, capsys):
        monkeypatch.setattr(evaluate_module, "get_config", lambda: small_config)
        monkeypatch.setattr(evaluate_module, "run_evaluation", lambda config: run)
        assert evaluate_module.main([]) == 0
        out = capsys.readouterr().out
        assert out.startswith("Choosing thresholds from out-of-fold training predictions")
        assert f"Recommended: {run.decision.recommended}" in out
        assert "wrote reports/metrics/evaluation_run.json" in out and "wrote reports/model_evaluation_report.md" in out
        assert (small_config.reports_dir / "model_evaluation_report.md").is_file()
