"""Tests for the model quality gate (src/models/quality_gate.py).

Each test copies the committed evaluation and calibration records (metric files
only, no data) into a temporary folder, changes one thing, and checks that the
gate notices exactly that.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.config import PROJECT_ROOT
from src.models.quality_gate import (
    CALIBRATION,
    EVALUATION,
    QualityGateError,
    main,
    read_snapshot,
    run_gate,
    summary_markdown,
)

COMMITTED = PROJECT_ROOT / "reports" / "metrics"


def _copy(target):
    target.mkdir(parents=True)
    for name in (EVALUATION, CALIBRATION):
        (target / name).write_text((COMMITTED / name).read_text(encoding="utf-8"), encoding="utf-8")
    return target


def _change(directory, name, edit):
    path = directory / name
    record = json.loads(path.read_text(encoding="utf-8"))
    edit(record)
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def dirs(tmp_path):
    return _copy(tmp_path / "current"), _copy(tmp_path / "baseline")


def _failed(checks):
    return [c.name for c in checks if not c.passed]


def _packaged(record):
    """The packaged model's test metrics at the packaged threshold, in an evaluation record."""
    return record["models"][record["decision"]["recommended"]]["test_metrics"]["selected"]


def _test_row(record, method="sigmoid"):
    return next(r for r in record["methods"] if r["split"] == "test" and r["method"] == method)


class TestCommittedOutputs:
    def test_the_committed_model_passes_every_check(self, config, dirs):
        checks = run_gate(*dirs, config)
        assert len(checks) == 17 and _failed(checks) == []

    def test_without_a_baseline_only_the_absolute_checks_run(self, config, dirs):
        checks = run_gate(dirs[0], None, config)
        assert len(checks) == 6 and _failed(checks) == []

    def test_reads_the_packaged_model_and_threshold(self, config):
        snapshot = read_snapshot(COMMITTED, config)
        assert (snapshot.model, snapshot.setting, snapshot.threshold) == ("random_forest", "selected", 0.5)
        assert snapshot.test["roc_auc"] == pytest.approx(0.8433, abs=1e-4)


class TestAbsoluteChecks:
    def test_roc_auc_below_the_floor(self, config, dirs):
        _change(dirs[0], EVALUATION, lambda r: _packaged(r).update(roc_auc=0.79))
        assert "test ROC-AUC floor" in _failed(run_gate(dirs[0], None, config))

    def test_pr_auc_below_the_floor(self, config, dirs):
        _change(dirs[0], EVALUATION, lambda r: _packaged(r).update(average_precision=0.55))
        assert _failed(run_gate(dirs[0], None, config)) == ["test PR-AUC floor"]

    def test_calibration_made_for_another_threshold(self, config, dirs):
        _change(dirs[0], CALIBRATION, lambda r: r["model"].update(threshold=0.45))
        assert _failed(run_gate(dirs[0], None, config)) == ["calibration matches the packaged model"]

    def test_failed_refit_check(self, config, dirs):
        _change(dirs[0], CALIBRATION, lambda r: r["refit_check"].update(passed=False, reasons=["drifted"]))
        checks = run_gate(dirs[0], None, config)
        assert _failed(checks) == ["refit check passed"]
        assert next(c for c in checks if not c.passed).detail == "drifted"

    def test_ece_above_the_ceiling(self, config, dirs):
        _change(dirs[0], CALIBRATION, lambda r: _test_row(r).update(ece=0.08))
        assert "test ECE ceiling" in _failed(run_gate(dirs[0], None, config))

    def test_bands_that_disagree_with_the_threshold(self, config, dirs):
        _change(dirs[0], CALIBRATION, lambda r: r["band_threshold_consistency"]["test"].update(disagreements=3))
        assert _failed(run_gate(dirs[0], None, config)) == ["bands agree with the threshold"]

    def test_floors_come_from_the_config(self, config, dirs):
        strict = replace(config, quality_gate=replace(config.quality_gate, min_test_roc_auc=0.9))
        assert _failed(run_gate(dirs[0], None, strict)) == ["test ROC-AUC floor"]


class TestBaselineChecks:
    @pytest.mark.parametrize("metric", ["roc_auc", "average_precision", "recall", "precision"])
    def test_a_fall_beyond_the_limit_fails(self, config, dirs, metric):
        _change(dirs[0], EVALUATION, lambda r: _packaged(r).update({metric: _packaged(r)[metric] - 0.011}))
        failed = _failed(run_gate(*dirs, config))
        assert len(failed) == 1 and failed[0].endswith("vs baseline")

    def test_a_fall_within_the_limit_and_any_rise_pass(self, config, dirs):
        _change(dirs[0], EVALUATION, lambda r: _packaged(r).update(
            roc_auc=_packaged(r)["roc_auc"] - 0.009, recall=_packaged(r)["recall"] + 0.05))
        assert _failed(run_gate(*dirs, config)) == []

    def test_a_different_recommended_model(self, config, dirs):
        def switch(record):
            record["decision"]["recommended"] = "logistic_regression"
        _change(dirs[0], EVALUATION, switch)
        _change(dirs[0], CALIBRATION, lambda r: r["model"].update(name="logistic_regression", threshold=0.52))
        failed = _failed(run_gate(*dirs, config))
        assert "recommended model unchanged" in failed and "packaged threshold unchanged" in failed

    def test_ece_rise_beyond_the_limit(self, config, dirs):
        _change(dirs[0], CALIBRATION, lambda r: _test_row(r).update(ece=_test_row(r)["ece"] + 0.011))
        assert _failed(run_gate(*dirs, config)) == ["test ECE vs baseline"]

    def test_band_rate_outside_the_baseline_interval(self, config, dirs):
        def move(record):
            band = next(b for b in record["risk_band_tables"] if b["split"] == "test" and b["band"] == "High")
            band["churn_rate"] = band["ci_high"] + 0.01
        _change(dirs[0], CALIBRATION, move)
        assert _failed(run_gate(*dirs, config)) == ["'High' band churn rate"]

    def test_renamed_bands_fail(self, config, dirs):
        def rename(record):
            for band in record["risk_band_tables"]:
                if band["band"] == "Very high":
                    band["band"] = "Critical"
        _change(dirs[0], CALIBRATION, rename)
        assert _failed(run_gate(*dirs, config)) == ["risk bands unchanged"]


class TestCommandLine:
    def test_exit_codes_output_and_job_summary(self, dirs, tmp_path, monkeypatch, capsys):
        summary = tmp_path / "summary.md"
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
        assert main(["--current", str(dirs[0]), "--baseline", str(dirs[1])]) == 0
        assert "17 of 17 checks passed" in capsys.readouterr().out
        assert summary.read_text(encoding="utf-8").startswith("### Model quality gate: passed (17 checks)")
        _change(dirs[0], EVALUATION, lambda r: _packaged(r).update(roc_auc=0.70))
        assert main(["--current", str(dirs[0]), "--baseline", str(dirs[1])]) == 1
        out = capsys.readouterr().out
        assert "FAIL  test ROC-AUC floor" in out and "the model got worse" in out
        assert "**FAIL**" in summary.read_text(encoding="utf-8")

    def test_missing_files_are_an_error(self, tmp_path, capsys):
        assert main(["--current", str(tmp_path)]) == 1
        assert "evaluation_run.json not found" in capsys.readouterr().err

    def test_a_record_without_the_packaged_model_is_an_error(self, config, dirs):
        _change(dirs[0], EVALUATION, lambda r: r["models"].pop("random_forest"))
        with pytest.raises(QualityGateError, match="no entry 'random_forest'"):
            read_snapshot(dirs[0], config)

    def test_summary_without_a_baseline(self, config, dirs):
        text = summary_markdown(run_gate(dirs[0], None, config), None)
        assert "none (absolute checks only)" in text and text.count("| pass |") == 6
