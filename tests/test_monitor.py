"""Tests for keeping the probabilities calibrated after deployment (src/models/monitor.py).

A synthetic project (2,000 training customers) is calibrated and packaged once.
New "labelled customers" come from the same generator: an unchanged batch, and
batches whose churn log-odds are shifted down (less churn, label shift), as
after a retention programme.
"""
from __future__ import annotations

import json
import math

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.calibrate import CalibrationError, run_calibration, save_calibration_outputs
from src.models.monitor import (
    DRIFT,
    ERROR,
    OK,
    adjust_to_churn_rate,
    check_calibration,
    main,
    read_labels,
    rebase_risk_bands,
    recalibrate,
)
from src.models.persistence import package_selected_model, save_model
from src.models.predict import InvalidInputError, apply_calibration, load_model, predict
from tests.test_calibration import churn_batch, make_project

SHIFT = -0.8   # churn log-odds -0.8: the churn rate falls from about 22% to about 12%


@pytest.fixture(scope="module")
def packaged(config, tmp_path_factory):
    """(project config, path of the packaged artifact, the loaded bundle)."""
    train = churn_batch(config, n_rows=2500, seed=11, label_seed=5)
    train, test = [tuple(part.iloc[rows].reset_index(drop=True) for part in train)
                   for rows in (slice(0, 2000), slice(2000, 2500))]
    project = make_project(config, train, tmp_path_factory.mktemp("monitor"))
    save_calibration_outputs(run_calibration(project, train=train, test=test))
    path = package_selected_model(project, train[0], train[2])["model"]
    return project, path, load_model(path, project)


def labelled(config, n_rows, seed, shift=0.0):
    """Raw-looking customers with their known outcome in the Churn column (Yes/No)."""
    X, y, ids = churn_batch(config, n_rows=n_rows, seed=seed, label_seed=seed + 1000, shift=shift)
    frame = X.assign(customerID=ids)
    frame["SeniorCitizen"] = frame["SeniorCitizen"].map({"No": 0, "Yes": 1})
    frame["Churn"] = np.where(y == 1, "Yes", "No")
    return frame


@pytest.fixture(scope="module")
def unchanged(config):
    return labelled(config, 2000, seed=21)


@pytest.fixture(scope="module")
def shifted(config):
    return labelled(config, 2000, seed=31, shift=SHIFT)


class TestReadLabels:
    def test_accepts_the_labels_in_any_case_and_as_numbers(self, packaged):
        frame = pd.DataFrame({"Churn": ["Yes", " no", "YES", "1", "0"]})
        assert read_labels(frame, packaged[2]).tolist() == [1, 0, 1, 1, 0]

    def test_needs_the_outcome_column(self, packaged):
        with pytest.raises(InvalidInputError, match="'Churn' is missing"):
            read_labels(pd.DataFrame({"tenure": [1]}), packaged[2])

    def test_lists_rows_without_a_usable_outcome(self, packaged):
        with pytest.raises(InvalidInputError, match=r"2 rows .* \[1, 3\]"):
            read_labels(pd.DataFrame({"Churn": ["Yes", "", "No", "maybe"]}), packaged[2])


class TestCheck:
    def test_unchanged_customers_are_within_tolerance(self, config, packaged, unchanged):
        result = check_calibration(unchanged, packaged[2], packaged[0])
        assert result["needs_recalibration"] is False and result["reasons"] == []
        assert result["n"] == 2000 and result["enough_to_recalibrate"] is True
        assert sum(band["n"] for band in result["risk_bands"]) == 2000
        assert abs(result["mean_gap"]) <= config.calibration.max_mean_gap

    def test_a_higher_churn_rate_is_detected(self, packaged, shifted):
        result = check_calibration(shifted, packaged[2], packaged[0])
        assert result["needs_recalibration"] is True
        assert "overstate churn" in result["reasons"][0]
        assert result["observed_rate"] < result["mean_predicted"] - 0.05

    def test_the_outcome_column_is_not_used_to_score(self, packaged, shifted):
        flipped = shifted.assign(Churn=np.where(shifted["Churn"] == "Yes", "No", "Yes"))
        a = check_calibration(shifted, packaged[2], packaged[0])
        b = check_calibration(flipped, packaged[2], packaged[0])
        assert a["mean_predicted"] == b["mean_predicted"]


class TestRecalibrate:
    def test_fixes_the_probabilities_and_changes_no_decision(self, config, packaged, shifted):
        project, _, bundle = packaged
        new, summary = recalibrate(shifted, bundle, project)
        assert abs(summary["after_cross_fitted"]["mean_gap"]) < abs(summary["before"]["mean_gap"])
        assert summary["after_cross_fitted"]["ece"] < summary["before"]["ece"]
        old_out = predict(shifted.drop(columns="Churn"), bundle)
        new_out = predict(shifted.drop(columns="Churn"), new)
        pd.testing.assert_series_equal(old_out["churn_score"], new_out["churn_score"])
        pd.testing.assert_series_equal(old_out["churn_prediction"], new_out["churn_prediction"])
        assert (new_out["churn_probability"] < old_out["churn_probability"]).all()   # less churn now
        # The bands still agree with the decisions.
        decision = [b["name"] for b in new["risk_bands"]].index("High")
        at_or_above = new_out["risk_band"].map({b["name"]: i for i, b in enumerate(new["risk_bands"])}) >= decision
        assert (at_or_above == (new_out["churn_prediction"] == 1)).all()
        assert new["calibration"]["previous"]["slope"] == bundle["calibration"]["slope"]

    def test_the_recalibrated_model_holds_on_other_shifted_customers(self, config, packaged, shifted, tmp_path):
        project, _, bundle = packaged
        new, _ = recalibrate(shifted, bundle, project)
        path = save_model(new, tmp_path / "recalibrated.joblib", project)["model"]
        later = labelled(config, 2000, seed=41, shift=SHIFT)
        old_check = check_calibration(later, bundle, project)
        new_check = check_calibration(later, load_model(path, project), project)
        assert "overstate churn" in old_check["reasons"][0]
        # A churn-rate change moves the level; the refit puts it back. (The slope estimated from a batch
        # this size, ~240 churners, is noisy, so only the level is asserted.)
        assert abs(new_check["mean_gap"]) < config.calibration.max_mean_gap < abs(old_check["mean_gap"])
        assert not any("state churn" in reason for reason in new_check["reasons"])

    def test_refuses_too_few_customers(self, packaged, shifted):
        with pytest.raises(CalibrationError, match="at least 500 labelled customers"):
            recalibrate(shifted.iloc[:200], packaged[2], packaged[0])


class TestAdjust:
    def test_shifts_the_log_odds_by_the_change_in_churn_rate(self, packaged):
        bundle = packaged[2]
        base = bundle["calibration"]["base_churn_rate"]
        new = adjust_to_churn_rate(bundle, 0.15)
        shift = math.log(0.15 / 0.85) - math.log(base / (1 - base))
        assert new["calibration"]["intercept"] == pytest.approx(bundle["calibration"]["intercept"] + shift)
        assert new["calibration"]["slope"] == bundle["calibration"]["slope"]
        assert new["calibration"]["base_churn_rate"] == 0.15

    def test_the_same_rate_changes_nothing(self, packaged):
        bundle = packaged[2]
        same = adjust_to_churn_rate(bundle, bundle["calibration"]["base_churn_rate"])
        scores = np.linspace(0.01, 0.99, 50)
        np.testing.assert_allclose(apply_calibration(same["calibration"], scores),
                                   apply_calibration(bundle["calibration"], scores), rtol=0, atol=1e-12)
        assert same["risk_bands"] == bundle["risk_bands"]

    def test_the_known_new_rate_brings_the_probabilities_closer(self, packaged, shifted):
        project, _, bundle = packaged
        observed = (shifted["Churn"] == "Yes").mean()
        before = check_calibration(shifted, bundle, project)
        after = check_calibration(shifted, adjust_to_churn_rate(bundle, observed), project)
        assert abs(after["mean_gap"]) < abs(before["mean_gap"])

    def test_needs_the_base_churn_rate(self, packaged):
        bundle = {**packaged[2], "calibration": {k: v for k, v in packaged[2]["calibration"].items()
                                                 if k != "base_churn_rate"}}
        with pytest.raises(CalibrationError, match="re-package"):
            adjust_to_churn_rate(bundle, 0.3)

    @pytest.mark.parametrize("rate", [0.0, 1.0, -0.1])
    def test_rejects_an_impossible_rate(self, packaged, rate):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            adjust_to_churn_rate(packaged[2], rate)

    def test_refuses_bands_that_would_cross(self, packaged):
        # At a 99% churn rate the calibrated threshold passes the fixed 50% edge of "Very high".
        with pytest.raises(CalibrationError, match="outside its neighbouring band starts"):
            adjust_to_churn_rate(packaged[2], 0.99)

    def test_rebase_keeps_the_fixed_edges(self, packaged):
        bundle = packaged[2]
        calibrator = {**bundle["calibration"], "intercept": bundle["calibration"]["intercept"] + 0.2}
        rebased = rebase_risk_bands(bundle["risk_bands"], calibrator, bundle["threshold"])
        for old, new in zip(bundle["risk_bands"], rebased, strict=True):
            if old["edge"] == "fixed":
                assert new == old
            else:
                assert new["from_probability"] == pytest.approx(apply_calibration(calibrator, [bundle["threshold"]])[0])


class TestCommandLine:
    def test_check_exit_codes_and_json(self, packaged, unchanged, shifted, tmp_path, capsys):
        _, model, _ = packaged
        unchanged.to_csv(tmp_path / "unchanged.csv", index=False)
        shifted.to_csv(tmp_path / "shifted.csv", index=False)
        assert main(["check", "--input", str(tmp_path / "unchanged.csv"), "--model", str(model)]) == OK
        assert "OK: the probabilities are within calibration.tolerance" in capsys.readouterr().out
        out = tmp_path / "check.json"
        assert main(["check", "--input", str(tmp_path / "shifted.csv"), "--model", str(model),
                     "--json", str(out)]) == DRIFT
        assert "RECALIBRATE: the probabilities overstate churn" in capsys.readouterr().out
        result = json.loads(out.read_text(encoding="utf-8"))
        assert result["needs_recalibration"] is True and len(result["input_sha256"]) == 64

    def test_recalibrate_and_adjust_write_a_new_artifact(self, packaged, shifted, tmp_path, capsys):
        _, model, bundle = packaged
        shifted.to_csv(tmp_path / "shifted.csv", index=False)
        before = model.read_bytes()
        for args in (["recalibrate", "--input", str(tmp_path / "shifted.csv")], ["adjust", "--churn-rate", "0.15"]):
            output = tmp_path / f"{args[0]}.joblib"
            assert main([*args, "--model", str(model), "--output", str(output)]) == OK
            assert "churn_score and churn_prediction are unchanged" in capsys.readouterr().out
            new = load_model(output)
            assert new["calibration"]["intercept"] != bundle["calibration"]["intercept"]
        assert model.read_bytes() == before

    def test_never_overwrites_the_model_it_reads(self, packaged, tmp_path, capsys):
        _, model, _ = packaged
        before = model.read_bytes()
        assert main(["adjust", "--churn-rate", "0.3", "--model", str(model), "--output", str(model)]) == ERROR
        assert "refusing to overwrite" in capsys.readouterr().err
        assert model.read_bytes() == before
        joblib.load(model)  # still a readable artifact

    def test_reports_bad_input_as_an_error(self, packaged, unchanged, tmp_path, capsys):
        _, model, _ = packaged
        unchanged.drop(columns="Churn").to_csv(tmp_path / "no_outcome.csv", index=False)
        assert main(["check", "--input", str(tmp_path / "no_outcome.csv"), "--model", str(model)]) == ERROR
        assert "'Churn' is missing" in capsys.readouterr().err
