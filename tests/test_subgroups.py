"""Tests for the subgroup evaluation (src/models/subgroups.py, testing priority 2).

Unit tests check the groups, the per-group metrics and the judging rule on small
arrays. ``TestRunSubgroups`` runs the whole stage on the synthetic project layout
of the calibration tests (a fitted RF and an evaluation record with its real
out-of-fold metrics), so it needs no data files and never touches a test split.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

import src.models.subgroups as subgroups_module
from src.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from src.models.evaluate import classification_metrics
from src.models.persistence import ProvenanceError
from src.models.subgroup_report import render_subgroup_report, write_subgroup_report
from src.models.subgroups import (
    ALL,
    TENURE_DIMENSION,
    auc_interval,
    group_masks,
    group_metrics,
    judge,
    run_subgroups,
    save_subgroup_outputs,
    subgroup_record,
    tenure_band_labels,
    tenure_bands,
)
from tests.test_calibration import churn_batch, make_project


# --------------------------------------------------------------------------- config


def _config_with(tmp_path, change):
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    change(raw["subgroups"])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(path)


class TestSubgroupConfig:
    def test_real_config(self, config):
        settings = config.subgroups
        assert settings.columns == ("gender", "SeniorCitizen", "Contract")
        assert settings.tenure_band_edges == (12, 24, 36, 48, 60)
        assert settings.min_churners == 30

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            (lambda s: s.update(columns=["tenure"]), "categorical_features"),
            (lambda s: s.update(columns=["gender", "gender"]), "distinct"),
            (lambda s: s.update(columns="gender"), "distinct"),
            (lambda s: s.update(tenure_band_edges=[24, 12]), "strictly increasing"),
            (lambda s: s.update(tenure_band_edges=[12.5]), "whole months"),
            (lambda s: s.update(tenure_band_edges=[-1, 12]), "whole months"),
            (lambda s: s.update(columns=[], tenure_band_edges=[]), "at least one"),
            (lambda s: s.update(min_churners=2), "min_churners"),
            (lambda s: s.update(min_churners=True), "min_churners"),
            (lambda s: s.pop("min_churners"), "subgroups.min_churners"),
        ],
    )
    def test_rejects_invalid_settings(self, tmp_path, change, message):
        with pytest.raises(ConfigError, match=message):
            _config_with(tmp_path, change)


# --------------------------------------------------------------------------- groups


class TestGroups:
    def test_tenure_band_labels_match_the_engineered_feature(self):
        assert tenure_band_labels([12, 24, 36, 48, 60]) == ["0-12", "13-24", "25-36", "37-48", "49-60", "61+"]
        assert tenure_band_labels([]) == ["0+"]

    def test_tenure_band_edges_are_inclusive(self):
        bands = tenure_bands(pd.Series([0, 12, 13, 24, 25, 61, 72, np.nan]), [12, 24])
        assert list(bands.astype(object).fillna("missing")) == ["0-12", "0-12", "13-24", "13-24", "25+", "25+",
                                                                "25+", "missing"]

    def test_each_dimension_splits_the_customers_without_overlap(self, config):
        X, _, _ = churn_batch(config, n_rows=200, seed=1, label_seed=2)
        groups = group_masks(X, config.subgroups)
        dimensions = {d for d, _, _ in groups}
        assert dimensions == {"gender", "SeniorCitizen", "Contract", TENURE_DIMENSION}
        for dimension in dimensions:
            masks = np.array([m for d, _, m in groups if d == dimension])
            np.testing.assert_array_equal(masks.sum(axis=0), np.ones(len(X)))
        assert [g for d, g, _ in groups if d == "Contract"] == ["Month-to-month", "One year", "Two year"]


# --------------------------------------------------------------------------- metrics


class TestGroupMetrics:
    def test_counts_and_rates(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        score = np.array([0.9, 0.8, 0.7, 0.2, 0.6, 0.1, 0.1, 0.1, 0.1, 0.1])
        m = group_metrics(y, score, score, threshold=0.5, confidence=0.95, min_churners=30)
        assert (m["n"], m["churners"], m["tp"], m["fp"], m["fn"], m["flagged"]) == (10, 4, 3, 1, 1, 4)
        assert m["recall"] == pytest.approx(0.75) and m["precision"] == pytest.approx(0.75)
        assert m["recall_ci_low"] < 0.75 < m["recall_ci_high"]
        assert m["churn_rate"] == pytest.approx(0.4) and m["mean_gap"] == pytest.approx(score.mean() - 0.4)
        # Too few churners: reported, not judged, no slope or AUC.
        assert not m["judged"] and np.isnan(m["slope"]) and np.isnan(m["roc_auc"])

    def test_nothing_flagged_has_no_precision(self):
        m = group_metrics(np.array([0, 1, 0]), np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.2, 0.3]),
                          threshold=0.5, confidence=0.95, min_churners=5)
        assert m["recall"] == 0.0 and np.isnan(m["precision"]) and np.isnan(m["precision_ci_low"])

    def test_a_calibrated_group_has_slope_near_one(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0.02, 0.9, 4000)
        y = rng.binomial(1, p)
        m = group_metrics(y, p, p, threshold=0.5, confidence=0.95, min_churners=30)
        assert m["judged"]
        assert m["slope_ci_low"] < 1.0 < m["slope_ci_high"]
        assert m["roc_auc_ci_low"] < m["roc_auc"] < m["roc_auc_ci_high"]

    def test_auc_interval(self):
        low, high = auc_interval(0.8, 50, 150, 0.95)
        assert low < 0.8 < high
        wide, narrow = auc_interval(0.8, 20, 60, 0.95), auc_interval(0.8, 2000, 6000, 0.95)
        assert narrow[1] - narrow[0] < wide[1] - wide[0]
        assert auc_interval(1.0, 5, 5, 0.95) == (1.0, 1.0)
        assert auc_interval(0.99, 3, 3, 0.95)[1] <= 1.0


class TestJudge:
    @staticmethod
    def _row(**changes):
        row = {"judged": True, "recall": 0.78, "recall_ci_low": 0.74, "recall_ci_high": 0.82,
               "precision": 0.53, "precision_ci_low": 0.50, "precision_ci_high": 0.56,
               "churn_rate": 0.25, "churn_rate_ci_low": 0.22, "churn_rate_ci_high": 0.28,
               "mean_predicted": 0.255, "mean_gap": 0.005, "slope": 1.0, "slope_ci_low": 0.8, "slope_ci_high": 1.2}
        return {**row, **changes}

    OVERALL = {"recall": 0.784, "precision": 0.536}

    def test_a_group_like_the_whole_split_passes(self, config):
        assert judge(self._row(), self.OVERALL, config) == {"decisions": [], "calibration": []}

    def test_recall_and_precision_intervals_that_exclude_the_whole_split(self, config):
        found = judge(self._row(recall=0.2, recall_ci_low=0.12, recall_ci_high=0.3,
                                precision=0.7, precision_ci_low=0.65, precision_ci_high=0.75), self.OVERALL, config)
        assert found["decisions"][0].startswith("recall 0.200 [0.120, 0.300] is below")
        assert "precision 0.700 [0.650, 0.750] is above" in found["decisions"][1]
        assert found["calibration"] == []

    def test_calibration_drift_uses_the_monitoring_rule(self, config):
        # Beyond the 0.02 tolerance AND outside the observed interval: drift.
        found = judge(self._row(mean_predicted=0.35, mean_gap=0.10), self.OVERALL, config)
        assert found["calibration"] and "overstate" in found["calibration"][0]
        # Beyond the tolerance but inside the interval (a small group): not drift.
        assert judge(self._row(mean_predicted=0.275, mean_gap=0.025), self.OVERALL, config)["calibration"] == []
        # A slope outside 0.8-1.25 whose interval excludes 1: drift.
        found = judge(self._row(slope=0.6, slope_ci_low=0.5, slope_ci_high=0.7), self.OVERALL, config)
        assert "too extreme" in found["calibration"][0]

    def test_a_group_too_small_to_judge_is_never_flagged(self, config):
        row = self._row(judged=False, recall=0.0, recall_ci_low=0.0, recall_ci_high=0.1, mean_gap=0.3)
        assert judge(row, self.OVERALL, config) == {"decisions": [], "calibration": []}


# --------------------------------------------------------------------------- the whole stage


@pytest.fixture(scope="module")
def synthetic_train(config):
    X, y, ids = churn_batch(config, n_rows=900, seed=21, label_seed=8)
    return X, y, ids


@pytest.fixture
def project(config, synthetic_train, tmp_path):
    return make_project(config, synthetic_train, tmp_path)


@pytest.fixture
def run(project, synthetic_train, monkeypatch):
    requested = []

    def fake_load_split(split, config, final_evaluation=False):
        requested.append((split, final_evaluation))
        if split != "train":
            raise AssertionError("the subgroup stage must not read the test split")
        return synthetic_train

    monkeypatch.setattr(subgroups_module, "load_split", fake_load_split)
    result = run_subgroups(project)
    assert requested == [("train", False)]
    return result


class TestRunSubgroups:
    def test_reads_only_the_training_split(self, run):
        assert any("test split is not read" in event for event in run.events)
        assert subgroup_record(run)["data"]["test_split_read"] is False

    def test_the_first_row_is_the_whole_split_at_the_packaged_threshold(self, run):
        overall = run.groups.iloc[0]
        assert (overall["dimension"], overall["group"]) == ("all", ALL)
        expected = classification_metrics(run.y, run.score, run.model.threshold)
        assert overall["recall"] == pytest.approx(expected["recall"])
        assert overall["precision"] == pytest.approx(expected["precision"])
        assert int(overall["tp"]) == expected["tp"] and int(overall["fp"]) == expected["fp"]

    def test_every_dimension_counts_every_customer_and_churner_once(self, run):
        groups = run.groups.iloc[1:]
        for _, frame in groups.groupby("dimension"):
            assert frame["n"].sum() == len(run.y)
            assert frame["churners"].sum() == run.y.sum()
            assert frame["tp"].sum() == run.groups.iloc[0]["tp"]
            assert frame["share"].sum() == pytest.approx(1.0)

    def test_probabilities_are_cross_fitted_and_calibrated(self, run):
        assert run.probability.mean() == pytest.approx(run.y.mean(), abs=0.03)
        assert not np.allclose(run.probability, run.score)

    def test_refuses_out_of_fold_scores_that_differ_from_the_evaluation(self, project, synthetic_train):
        path = project.reports_dir / "metrics" / "evaluation_run.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["models"]["random_forest"]["oof_metrics"]["selected"]["tp"] += 1
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ProvenanceError, match="do not reproduce"):
            run_subgroups(project, train=synthetic_train)

    def test_outputs_and_report(self, run):
        paths = save_subgroup_outputs(run)
        assert {p.name for p in paths.values()} == {"subgroup_metrics.csv", "subgroup_run.json",
                                                   "subgroup_metrics.png"}
        table = pd.read_csv(paths["subgroup_metrics"], keep_default_na=False)
        assert len(table) == len(run.groups) and table.loc[0, "group"] == ALL
        record = json.loads(paths["subgroup_run"].read_text(encoding="utf-8"))
        assert record["model"]["name"] == "random_forest" and record["data"]["rows"] == len(run.y)
        assert len(record["groups"]) == len(run.groups)
        assert set(record["calibration_drift_groups"]) <= {f"{d} = {g}" for d, g in
                                                           zip(run.groups["dimension"], run.groups["group"])}
        report = render_subgroup_report(run, paths)
        assert "the test split is not read" in report
        assert "## 2. Recall and precision per group" in report and "## 3. Calibration per group" in report
        assert "figures/subgroup_metrics.png" in report
        written = write_subgroup_report(run, paths)
        assert written.read_text(encoding="utf-8") == report


class TestCommandLine:
    """``python scripts/evaluate_subgroups.py`` drives ``main()``: it saves, reports and prints the run."""

    def test_measures_saves_and_reports(self, project, run, monkeypatch, capsys):
        monkeypatch.setattr(subgroups_module, "get_config", lambda: project)
        monkeypatch.setattr(subgroups_module, "run_subgroups", lambda config: run)
        assert subgroups_module.main([]) == 0
        out = capsys.readouterr().out
        assert "calibration drifts:" in out and "recall or precision differs" in out
        assert "wrote reports/metrics/subgroup_run.json" in out and "wrote reports/subgroup_report.md" in out
        assert (project.reports_dir / "subgroup_report.md").is_file()
