"""Tests for the calibration and risk bands (src/models/calibrate.py, after Milestone 8).

Unit tests check the calibrator, the calibration metrics and the band logic on
small arrays. ``TestRunCalibration`` runs the whole stage on a synthetic
project layout (two fitted pipelines, an evaluation record with real
out-of-fold metrics), so it needs no data files.
"""
from __future__ import annotations

import json
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import brier_score_loss

import src.models.predict as predict_module
from src.config import DEFAULT_CONFIG_PATH, DECISION_THRESHOLD_EDGE, ConfigError, RiskBand, load_config
from src.models.calibrate import (
    SIGMOID,
    calibration_fit,
    drift_reasons,
    TEST,
    TRAIN,
    UNCALIBRATED,
    CalibrationError,
    calibration_metrics,
    calibration_record,
    cross_fitted_probabilities,
    equal_count_bins,
    fit_sigmoid,
    reliability_table,
    resolve_risk_bands,
    risk_band_table,
    run_calibration,
    save_calibration_outputs,
    wilson_interval,
)
from src.models.calibration_report import render_calibration_report, write_calibration_report
from src.models.evaluate import classification_metrics, out_of_fold_probabilities
from src.models.persistence import ProvenanceError, package_selected_model
from src.models.predict import apply_calibration, assign_risk_bands, load_model, predict, score_log_odds
from src.models.train import Candidate, build_model_pipeline
from tests.test_model_persistence import synthetic_training_frame


def logistic(z):
    return 1.0 / (1.0 + np.exp(-z))


# --------------------------------------------------------------------------- config


def _config_with(tmp_path, change) -> object:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    change(raw["calibration"])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(path)


class TestCalibrationConfig:
    def test_real_config(self, config):
        settings = config.calibration
        assert settings.method == SIGMOID
        assert settings.compare_methods == (UNCALIBRATED, "isotonic")
        assert [b.name for b in settings.risk_bands] == ["Low", "Medium", "High", "Very high"]
        assert settings.risk_bands[2] == RiskBand("High", DECISION_THRESHOLD_EDGE)
        assert settings.risk_bands[0].start == 0.0
        assert (settings.max_mean_gap, settings.slope_range) == (0.02, (0.8, 1.25))
        assert (settings.min_customers, settings.min_churners) == (500, 50)

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            (lambda c: c.update(method="isotonic"), "calibration.method"),
            (lambda c: c.update(compare_methods=["isotonic", "isotonic"]), "compare_methods"),
            (lambda c: c.update(compare_methods=["platt"]), "compare_methods"),
            (lambda c: c.update(reliability_bins=1), "reliability_bins"),
            (lambda c: c.update(reliability_bins=True), "reliability_bins"),
            (lambda c: c["cv"].update(n_repeats=2), "one partition"),
            (lambda c: c.update(risk_bands=[{"name": "All", "from": 0.0}]), "at least two"),
            (lambda c: c["risk_bands"][0].update({"from": 0.05}), "start at 0.0"),
            (lambda c: c["risk_bands"][1].update({"from": 0.6}), "increase strictly"),
            (lambda c: c["risk_bands"][3].update({"from": 1.0}), "increase strictly"),
            (lambda c: c["risk_bands"][1].update(name="Low"), "unique"),
            (lambda c: c["risk_bands"][1].update({"from": DECISION_THRESHOLD_EDGE}), "at most one"),
            (lambda c: c["risk_bands"][1].update({"from": "high"}), "must be a probability"),
            (lambda c: c["risk_bands"][1].update(colour="red"), "must be {name"),
            (lambda c: c["tolerance"].update(max_mean_gap=0), "max_mean_gap"),
            (lambda c: c["tolerance"].update(max_mean_gap=True), "max_mean_gap"),
            (lambda c: c["tolerance"].update(slope_range=[1.1, 1.3]), "slope_range"),
            (lambda c: c["tolerance"].update(slope_range=[0.8]), "slope_range"),
            (lambda c: c["recalibration"].update(min_churners=600), "min_customers >= min_churners"),
            (lambda c: c["recalibration"].update(min_customers=5.5), "min_customers >= min_churners"),
        ],
    )
    def test_rejects_invalid_settings(self, tmp_path, change, message):
        with pytest.raises(ConfigError, match=message):
            _config_with(tmp_path, change)


# --------------------------------------------------------------------------- the calibrator


class TestSigmoidCalibrator:
    def test_recovers_known_parameters(self):
        rng = np.random.default_rng(0)
        score = rng.uniform(0.01, 0.99, 20000)
        y = rng.binomial(1, logistic(1.3 * score_log_odds(score) - 0.8))
        fitted = fit_sigmoid(score, y)
        assert fitted["slope"] == pytest.approx(1.3, abs=0.06)
        assert fitted["intercept"] == pytest.approx(-0.8, abs=0.06)

    def test_is_strictly_increasing_and_finite_at_the_extremes(self):
        calibrator = {"method": SIGMOID, "slope": 1.1, "intercept": -0.9}
        p = apply_calibration(calibrator, [0.0, 1e-9, 0.2, 0.5, 0.8, 1.0])
        assert np.isfinite(p).all() and (p > 0).all() and (p < 1).all()
        assert (np.diff(p[1:-1]) > 0).all()

    def test_identity_parameters_return_the_score(self):
        score = np.array([0.05, 0.3, 0.7, 0.95])
        np.testing.assert_allclose(apply_calibration({"method": SIGMOID, "slope": 1.0, "intercept": 0.0}, score),
                                   score, rtol=0, atol=1e-12)

    def test_a_score_unrelated_or_reversed_is_refused(self):
        score = np.linspace(0.05, 0.95, 200)
        with pytest.raises(CalibrationError, match="slope"):
            fit_sigmoid(score, (score < 0.5).astype(int))

    def test_uses_the_clipping_epsilon_stored_with_the_calibrator(self):
        wide = {"method": SIGMOID, "slope": 1.0, "intercept": 0.0, "clip_epsilon": 0.01}
        np.testing.assert_allclose(apply_calibration(wide, [0.0, 1.0]), [0.01, 0.99], rtol=0, atol=1e-12)

    def test_unknown_method_is_refused(self):
        with pytest.raises(ValueError, match="unsupported calibration method"):
            apply_calibration({"method": "isotonic"}, [0.5])

    def test_cross_fitting_never_scores_a_row_with_its_own_calibrator(self, config):
        rng = np.random.default_rng(1)
        score = rng.uniform(0.05, 0.95, 500)
        y = rng.binomial(1, score)
        np.testing.assert_array_equal(cross_fitted_probabilities(score, y, UNCALIBRATED, config), score)
        crossed = cross_fitted_probabilities(score, y, SIGMOID, config)
        from src.models.train import make_cv
        fit_rows, score_rows = next(make_cv(config.calibration.cv, config.random_seed).split(score.reshape(-1, 1), y))
        own = apply_calibration(fit_sigmoid(score[fit_rows], y[fit_rows]), score[score_rows])
        np.testing.assert_allclose(crossed[score_rows], own, rtol=0, atol=1e-15)
        everything = apply_calibration(fit_sigmoid(score, y), score[score_rows])
        assert not np.allclose(crossed[score_rows], everything, rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- measuring calibration


class TestCalibrationMetrics:
    def test_wilson_interval(self):
        low, high = wilson_interval(50, 100, 0.95)
        assert (low, high) == (pytest.approx(0.4038, abs=1e-4), pytest.approx(0.5962, abs=1e-4))
        assert wilson_interval(0, 40, 0.95)[0] == 0.0
        assert wilson_interval(40, 40, 0.95)[1] == 1.0
        assert all(np.isnan(v) for v in wilson_interval(0, 0, 0.95))

    def test_equal_count_bins(self):
        index = equal_count_bins(np.random.default_rng(2).uniform(size=103), 10)
        sizes = np.bincount(index)
        assert len(sizes) == 10 and sizes.max() - sizes.min() <= 1

    def test_bins_follow_the_probability_order(self):
        p = np.array([0.9, 0.1, 0.5, 0.3])
        assert list(equal_count_bins(p, 2)) == [1, 0, 1, 0]

    def test_a_calibrated_model_has_a_small_error_and_an_inflated_one_does_not(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(0.0, 1.0, 20000)
        y = rng.binomial(1, p)
        good = calibration_metrics(y, p, 10, 0.95)
        inflated = calibration_metrics(y, np.sqrt(p), 10, 0.95)
        assert good["ece"] < 0.02 < inflated["ece"]
        assert good["brier"] == pytest.approx(brier_score_loss(y, p))
        assert good["mean_predicted"] == pytest.approx(good["observed_rate"], abs=0.01)
        assert inflated["roc_auc"] == pytest.approx(good["roc_auc"])   # an increasing map keeps the ranking

    def test_reliability_table(self):
        y = np.array([0, 0, 1, 0, 1, 1])
        table = reliability_table(y, np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9]), 2, 0.95)
        assert list(table["n"]) == [3, 3]
        assert list(table["churners"]) == [1, 2]
        assert table["mean_predicted"].tolist() == pytest.approx([0.2, 0.7333333])
        assert (table["ci_low"] <= table["observed_rate"]).all() and (table["observed_rate"] <= table["ci_high"]).all()


# --------------------------------------------------------------------------- risk bands


class TestDrift:
    def _probabilities(self, n, seed, slope=1.0, offset=0.0):
        """Outcomes drawn from p; the probabilities returned are p distorted by slope and offset."""
        rng = np.random.default_rng(seed)
        z = rng.normal(-1.0, 1.3, n)
        y = (rng.uniform(size=n) < logistic(z)).astype(int)
        return y, logistic(z / slope - offset)

    def test_perfect_calibration_has_slope_one_and_no_gap(self, config):
        y, p = self._probabilities(20000, 1)
        fit = calibration_fit(y, p, 0.95)
        assert fit["slope_ci"][0] < 1.0 < fit["slope_ci"][1]
        assert abs(fit["intercept"]) < 0.05 and abs(fit["mean_gap"]) < 0.01
        assert drift_reasons(fit, config.calibration) == []

    def test_too_extreme_probabilities_have_a_slope_below_one(self, config):
        y, p = self._probabilities(20000, 2, slope=0.6)       # log-odds stretched by 1/0.6
        fit = calibration_fit(y, p, 0.95)
        assert fit["slope"] == pytest.approx(0.6, abs=0.05)
        assert any("too extreme" in reason for reason in drift_reasons(fit, config.calibration))

    def test_a_clear_gap_is_flagged_in_the_right_direction(self, config):
        y, p = self._probabilities(5000, 3, offset=-0.6)      # probabilities too high
        assert "overstate" in drift_reasons(calibration_fit(y, p, 0.95), config.calibration)[0]
        y, p = self._probabilities(5000, 3, offset=0.6)       # too low
        assert "understate" in drift_reasons(calibration_fit(y, p, 0.95), config.calibration)[0]

    def test_a_small_batch_cannot_trigger_a_refit_by_chance(self, config):
        y, p = self._probabilities(60, 4, offset=-0.3)
        fit = calibration_fit(y, p, 0.95)
        assert abs(fit["mean_gap"]) > config.calibration.max_mean_gap       # large, but not clear
        assert drift_reasons(fit, config.calibration) == []

    def test_needs_both_outcomes(self):
        with pytest.raises(CalibrationError, match="both churners and non-churners"):
            calibration_fit(np.zeros(50, dtype=int), np.full(50, 0.2), 0.95)


class TestRiskBands:
    CALIBRATOR = {"method": SIGMOID, "slope": 1.0, "intercept": -0.5}

    def test_the_decision_edge_is_the_calibrated_threshold(self, config):
        bands = resolve_risk_bands(config.calibration.risk_bands, self.CALIBRATOR, 0.5)
        assert [b["name"] for b in bands] == ["Low", "Medium", "High", "Very high"]
        assert bands[2] == {"name": "High", "from_probability": pytest.approx(logistic(-0.5)),
                            "edge": DECISION_THRESHOLD_EDGE}
        assert [b["edge"] for b in bands] == ["fixed", "fixed", DECISION_THRESHOLD_EDGE, "fixed"]

    @pytest.mark.parametrize("threshold", [0.05, 0.85])
    def test_a_threshold_outside_its_neighbours_is_refused(self, config, threshold):
        with pytest.raises(CalibrationError, match="risk_bands"):
            resolve_risk_bands(config.calibration.risk_bands, self.CALIBRATOR, threshold)

    def test_band_table_counts_every_customer_once(self, config):
        rng = np.random.default_rng(4)
        score = rng.uniform(size=1000)
        y = rng.binomial(1, score)
        bands = resolve_risk_bands(config.calibration.risk_bands, self.CALIBRATOR, 0.5)
        probability = apply_calibration(self.CALIBRATOR, score)
        table = risk_band_table(y, score, probability, bands, 0.5, 0.95)
        assert table["n"].sum() == 1000 and table["churners"].sum() == y.sum()
        assert table["share"].sum() == pytest.approx(1.0)
        assert table["share_of_all_churners"].sum() == pytest.approx(1.0)
        assert table["to_probability"].tolist()[:-1] == table["from_probability"].tolist()[1:]
        assert table["churn_rate"].is_monotonic_increasing
        flagged = assign_risk_bands(score, probability, bands, 0.5)
        assert set(flagged[score >= 0.5]) <= {"High", "Very high"}
        assert set(flagged[score < 0.5]) <= {"Low", "Medium"}


# --------------------------------------------------------------------------- the whole stage


def _fit_rf(config, X, y):
    spec = config.training.model("random_forest")
    params = {"n_estimators": 40, "max_depth": 6, "min_samples_leaf": 5, "class_weight": "balanced", "n_jobs": 1}
    return build_model_pipeline(spec, Candidate("random_forest", False, params), config).fit(X, y)


def churn_batch(config, n_rows: int, seed: int, label_seed: int, shift: float = 0.0):
    """Synthetic customers whose churn is drawn from a smooth probability (about 25% churn, ROC-AUC
    around 0.75), so scores carry a real but imperfect signal, as in the real data. ``shift`` adds to the
    churn log-odds for every customer: the churn rate changes, while churners and non-churners keep
    looking the same (label shift)."""
    X, y, ids = synthetic_training_frame(config.schema, n_rows=n_rows, seed=seed)
    z = -0.5 + 1.8 * (X["Contract"] == "Month-to-month") - 0.05 * X["tenure"] + 0.01 * (X["MonthlyCharges"] - 70)
    drawn = (np.random.default_rng(label_seed).uniform(size=n_rows) < logistic(z.to_numpy() + shift)).astype("int64")
    return X, pd.Series(drawn, name=y.name), ids


@pytest.fixture(scope="module")
def synthetic_splits(config):
    X, y, ids = churn_batch(config, n_rows=900, seed=11, label_seed=5)
    train = (X.iloc[:600].reset_index(drop=True), y.iloc[:600].reset_index(drop=True),
             ids.iloc[:600].reset_index(drop=True))
    test = (X.iloc[600:].reset_index(drop=True), y.iloc[600:].reset_index(drop=True),
            ids.iloc[600:].reset_index(drop=True))
    return train, test


def make_project(config, train, root):
    """models/ and reports/metrics/ with a fitted RF and an evaluation record holding its real OOF metrics."""
    X, y, _ = train
    local = replace(config, models_dir=root / "models", reports_dir=root / "reports",
                    figures_dir=root / "reports" / "figures")
    local.models_dir.mkdir()
    (local.reports_dir / "metrics").mkdir(parents=True)
    pipeline = _fit_rf(config, X, y)
    joblib.dump(pipeline, local.models_dir / "random_forest.joblib")
    oof = out_of_fold_probabilities(pipeline, X, y, local)
    record = {
        "threshold_policy": "max_f1",
        "decision": {"recommended": "random_forest", "reason": "test"},
        "models": {"random_forest": {
            "pipeline_sha256": predict_module.file_sha256(local.models_dir / "random_forest.joblib"),
            "thresholds": {"selected": 0.5, "default_0.5": 0.5, "recall_target": 0.4},
            "oof_metrics": {"selected": classification_metrics(y, oof, 0.5)},
        }},
    }
    (local.reports_dir / "metrics" / "evaluation_run.json").write_text(json.dumps(record), encoding="utf-8")
    return local


@pytest.fixture
def project(config, synthetic_splits, tmp_path):
    return make_project(config, synthetic_splits[0], tmp_path)


@pytest.fixture
def run(project, synthetic_splits):
    train, test = synthetic_splits
    return run_calibration(project, train=train, test=test)


class TestRunCalibration:
    def test_everything_is_fixed_before_the_test_split_is_read(self, run):
        events = run.events
        fixed = events.index("calibrator and risk bands fixed from training data")
        read = next(i for i, e in enumerate(events) if e.startswith("loaded test split"))
        assert fixed < read
        assert events[1] == "recomputed out-of-fold training scores; they reproduce the evaluation record"
        refit = next(i for i, e in enumerate(events) if e.startswith("refit check (training only)"))
        assert fixed < refit < read

    def test_refit_check_uses_training_data_only_and_passes(self, project, synthetic_splits, run):
        assert run.refit["passed"] and run.refit["reasons"] == []
        assert run.refit["n"] == len(run.y_train) and len(run.refit["folds"]) == 5
        assert all(f["fit_rows"] + f["check_rows"] == len(run.y_train) for f in run.refit["folds"])
        train, (X_test, y_test, ids) = synthetic_splits
        flipped = run_calibration(project, train=train, test=(X_test, 1 - y_test, ids))
        np.testing.assert_array_equal(flipped.refit["probability"], run.refit["probability"])

    def test_the_stage_stops_when_the_refit_check_fails(self, project, synthetic_splits, monkeypatch):
        monkeypatch.setattr("src.models.calibrate.drift_reasons", lambda fit, settings: ["drifted"])
        with pytest.raises(CalibrationError, match="does not fit a model refitted on more rows"):
            run_calibration(project, train=synthetic_splits[0], test=synthetic_splits[1])

    def test_calibrator_records_the_churn_rate_it_was_fitted_on(self, run):
        assert run.calibrator["base_churn_rate"] == pytest.approx(run.y_train.mean())

    def test_test_labels_change_nothing_that_is_packaged(self, project, synthetic_splits, run):
        train, (X_test, y_test, ids) = synthetic_splits
        flipped = run_calibration(project, train=train, test=(X_test, 1 - y_test, ids))
        assert flipped.calibrator == run.calibrator
        assert flipped.risk_bands == run.risk_bands
        pd.testing.assert_frame_equal(flipped.methods[flipped.methods["split"] == TRAIN],
                                      run.methods[run.methods["split"] == TRAIN])

    def test_refuses_out_of_fold_scores_that_differ_from_the_evaluation(self, project, synthetic_splits):
        path = project.reports_dir / "metrics" / "evaluation_run.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["models"]["random_forest"]["oof_metrics"]["selected"]["tp"] += 1
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ProvenanceError, match="do not reproduce the evaluation"):
            run_calibration(project, train=synthetic_splits[0], test=synthetic_splits[1])

    def test_refuses_a_retrained_pipeline(self, project, synthetic_splits, config):
        (X, y, _), _ = synthetic_splits
        joblib.dump(_fit_rf(config, X.iloc[::-1], y.iloc[::-1]), project.models_dir / "random_forest.joblib")
        with pytest.raises(ProvenanceError, match="not the pipeline that was evaluated"):
            run_calibration(project, train=synthetic_splits[0], test=synthetic_splits[1])

    def test_calibration_fixes_the_inflated_scores(self, run):
        methods = run.methods.set_index(["split", "method"])
        for split in (TRAIN, TEST):
            assert methods.loc[(split, UNCALIBRATED), "mean_predicted"] > methods.loc[(split, SIGMOID), "mean_predicted"]
        assert methods.loc[(TRAIN, SIGMOID), "mean_predicted"] == pytest.approx(
            methods.loc[(TRAIN, SIGMOID), "observed_rate"], abs=0.03)
        assert methods.loc[(TRAIN, SIGMOID), "brier"] < methods.loc[(TRAIN, UNCALIBRATED), "brier"]
        # A strictly increasing map leaves the test ranking exactly as it was.
        assert methods.loc[(TEST, SIGMOID), "roc_auc"] == pytest.approx(methods.loc[(TEST, UNCALIBRATED), "roc_auc"],
                                                                     abs=1e-12)

    def test_calibrator_is_fitted_on_the_out_of_fold_scores(self, run):
        expected = fit_sigmoid(run.train_score, run.y_train)
        assert run.calibrator["slope"] == pytest.approx(expected["slope"])
        assert run.calibrator["intercept"] == pytest.approx(expected["intercept"])
        assert "out-of-fold scores of the training split (600 rows" in run.calibrator["fitted_on"]

    def test_bands_agree_with_the_threshold_on_both_splits(self, run):
        for split in (TRAIN, TEST):
            c = run.consistency[split]
            assert c["disagreements"] == 0 and c["flagged"] == c["in_decision_band_or_above"]
        edge = next(b for b in run.risk_bands if b["edge"] == DECISION_THRESHOLD_EDGE)
        assert edge["from_probability"] == pytest.approx(float(apply_calibration(run.calibrator, [0.5])[0]))

    def test_record_and_outputs(self, run):
        paths = save_calibration_outputs(run)
        for key in ("calibration_comparison", "calibration_reliability", "risk_bands", "calibration_run",
                    "figure_reliability", "figure_risk_bands"):
            assert paths[key].is_file() and paths[key].stat().st_size > 0
        record = json.loads(paths["calibration_run"].read_text(encoding="utf-8"))
        assert record == json.loads(json.dumps(calibration_record(run)))
        assert record["model"]["name"] == "random_forest" and record["model"]["threshold"] == 0.5
        assert record["data"]["calibration"]["out_of_fold_check"]["reproduced"] is True
        assert record["data"]["report"]["rows"] == 300
        assert record["refit_check"]["passed"] is True and "probability" not in record["refit_check"]
        assert record["refit_check"]["tolerance"] == {"max_mean_gap": 0.02, "slope_range": [0.8, 1.25]}
        bands = pd.read_csv(paths["risk_bands"])
        assert set(bands["split"]) == {TRAIN, TEST}
        assert bands.groupby("split")["n"].sum().to_dict() == {TRAIN: 600, TEST: 300}
        assert b"\r\n" not in paths["risk_bands"].read_bytes()

    def test_report(self, run):
        paths = save_calibration_outputs(run)
        text = render_calibration_report(run, paths)
        assert text.startswith("# Calibration and risk bands")
        assert f"{run.calibrator['slope']:.4f} * logit(churn_score)" in text
        assert "**The test split was already used once, in Milestone 5.**" in text
        assert "![Reliability diagram](figures/calibration_reliability.png)" in text
        assert "0 disagreements" in text
        assert "## 6. Does it carry over to the final model?" in text and "**Within tolerance**" in text
        assert "scripts/monitor_calibration.py" in text and "## 9. Limitations" in text
        path = write_calibration_report(run, paths)
        assert path.name == "calibration_report.md" and path.read_text(encoding="utf-8") == text

    def test_the_packaged_model_uses_this_calibration(self, project, synthetic_splits, run):
        save_calibration_outputs(run)
        (X, _, ids), (X_test, _, test_ids) = synthetic_splits
        bundle = load_model(package_selected_model(project, X, ids)["model"], project)
        assert bundle["calibration"]["slope"] == run.calibrator["slope"]
        assert bundle["risk_bands"] == json.loads(json.dumps(run.risk_bands))
        result = predict(X_test.assign(customerID=test_ids), bundle)
        np.testing.assert_allclose(result["churn_probability"], run.test_probability[SIGMOID], rtol=0, atol=1e-12)
        expected = assign_risk_bands(run.test_score, run.test_probability[SIGMOID], run.risk_bands, 0.5)
        assert list(result["risk_band"]) == list(expected)


class TestCommandLine:
    """``python scripts/calibrate_model.py`` drives ``main()``: it saves, reports and prints the run."""

    def test_calibrates_saves_and_reports(self, project, run, monkeypatch, capsys):
        import src.models.calibrate as calibrate_module

        monkeypatch.setattr(calibrate_module, "get_config", lambda: project)
        monkeypatch.setattr(calibrate_module, "run_calibration", lambda config: run)
        assert calibrate_module.main([]) == 0
        out = capsys.readouterr().out
        assert f"random_forest: sigmoid slope {run.calibrator['slope']:.4f}" in out
        assert "wrote reports/metrics/calibration_run.json" in out and "wrote reports/calibration_report.md" in out
        assert (project.reports_dir / "calibration_report.md").is_file()
