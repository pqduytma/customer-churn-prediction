"""Keep the packaged model's probabilities honest after deployment (after Milestone 8).

The calibrator was fitted on customers of whom 26.5% churned. If the churn
rate or the customer mix changes, the ranking can still hold while the
probabilities drift. This module is the check and the fix:

* ``check``: score newly **labelled** customers (customers whose outcome is now
  known) with the packaged model and measure whether its probabilities still
  match what happened: mean predicted vs observed churn, the calibration slope,
  and the churn rate per risk band. It flags drift only when it is larger than
  ``calibration.tolerance`` *and* statistically clear, the same rule the
  calibration stage applies to itself.
* ``recalibrate``: refit the two calibration parameters on those customers and
  write a **new** artifact. The pipeline, the threshold and every
  ``churn_prediction`` stay exactly the same; only ``churn_probability`` and the
  edge of the band that starts at the decision threshold move.
* ``adjust``: when only the new churn rate is known (no labels yet), shift the
  calibrator's intercept by the change in log-odds of the churn rate. This is
  exact if only the churn rate changed and churners and non-churners still look
  the same (label shift); it cannot correct a change in who the customers are,
  which needs labelled data and ``recalibrate``.

The packaged artifact is never overwritten: a new one is written, loaded back
and validated, and replacing the old one is a deliberate step.

Command line::

    python scripts/monitor_calibration.py check --input labelled.csv
    python scripts/monitor_calibration.py recalibrate --input labelled.csv --output models/churn_model_recalibrated.joblib
    python scripts/monitor_calibration.py adjust --churn-rate 0.30 --output models/churn_model_adjusted.joblib

``check`` exits with 0 when the probabilities are within tolerance, 3 when
they need refitting, and 2 on an error, so a scheduled job can act on it.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DECISION_THRESHOLD_EDGE, ProjectConfig, get_config
from src.data.load_data import file_sha256
from src.models.calibrate import (
    SIGMOID,
    CalibrationError,
    calibration_fit,
    calibration_metrics,
    cross_fitted_probabilities,
    drift_reasons,
    fit_sigmoid,
    risk_band_table,
)
from src.models.persistence import save_model
from src.models.predict import (
    InvalidInputError,
    ModelLoadError,
    apply_calibration,
    default_model_path,
    load_model,
    predict,
    read_records_csv,
)
from src.models.train import _jsonable

OK, DRIFT, ERROR = 0, 3, 2


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def read_labels(records: pd.DataFrame, bundle: Mapping[str, Any]) -> np.ndarray:
    """The known outcome of each customer as 0/1, from the target column (``Yes``/``No``, or 1/0)."""
    target = bundle["target_column"]
    if target not in records.columns:
        raise InvalidInputError([f"checking calibration needs the outcome: column {target!r} is missing"])
    mapping = {str(bundle["positive_label"]).casefold(): 1, "1": 1,
               str(bundle["negative_label"]).casefold(): 0, "0": 0}
    text = records[target].astype(str).str.strip().str.casefold()
    labels = text.map(mapping)
    bad = labels.isna()
    if bad.any():
        rows = [int(i) for i in np.flatnonzero(bad.to_numpy())[:10]]
        raise InvalidInputError([
            f"{int(bad.sum())} rows have no usable {target!r} value (expected {bundle['positive_label']}/"
            f"{bundle['negative_label']}); first rows (0-based): {rows}"
        ])
    return labels.to_numpy(dtype="int64")


def check_calibration(
    records: pd.DataFrame, bundle: Mapping[str, Any], config: ProjectConfig | None = None,
) -> dict[str, Any]:
    """Do the packaged probabilities still match what happened to these labelled customers?"""
    config = config or get_config()
    settings = config.calibration
    confidence = config.evaluation.bootstrap_confidence
    y = read_labels(records, bundle)
    predictions = predict(records.drop(columns=[bundle["target_column"]]), bundle, config=config)
    score = predictions["churn_score"].to_numpy()
    probability = predictions["churn_probability"].to_numpy()
    fit = calibration_fit(y, probability, confidence)
    reasons = drift_reasons(fit, settings)
    bands = risk_band_table(y, score, probability, bundle["risk_bands"], float(bundle["threshold"]), confidence)
    enough = fit["n"] >= settings.min_customers and fit["churners"] >= settings.min_churners
    return {
        **fit,
        **{k: v for k, v in calibration_metrics(y, probability, settings.reliability_bins, confidence).items()
           if k in ("brier", "ece", "roc_auc")},
        "base_churn_rate": bundle["calibration"].get("base_churn_rate"),
        "tolerance": {"max_mean_gap": settings.max_mean_gap, "slope_range": list(settings.slope_range)},
        "reasons": reasons,
        "needs_recalibration": bool(reasons),
        "enough_to_recalibrate": enough,
        "risk_bands": bands.to_dict("records"),
    }


def rebase_risk_bands(bands: Sequence[Mapping[str, Any]], calibrator: Mapping[str, Any],
                      threshold: float) -> list[dict[str, Any]]:
    """The same bands under a new calibrator: the decision band moves to the new calibrated threshold."""
    edge = float(apply_calibration(calibrator, [threshold])[0])
    rebased = [{**band, "from_probability": edge} if band.get("edge") == DECISION_THRESHOLD_EDGE else dict(band)
               for band in bands]
    starts = [float(band["from_probability"]) for band in rebased]
    if any(a >= b for a, b in zip(starts, starts[1:])):
        raise CalibrationError(
            f"under the new calibrator the decision threshold {threshold:.2f} maps to {edge:.4f}, outside its "
            f"neighbouring band starts {[round(s, 4) for s in starts]}; change calibration.risk_bands, "
            "re-run scripts/calibrate_model.py and re-package instead"
        )
    return rebased


def _derived_bundle(bundle: Mapping[str, Any], calibrator: Mapping[str, Any]) -> dict[str, Any]:
    previous = bundle["calibration"]
    new = dict(bundle)
    new["calibration"] = {
        **calibrator,
        "previous": {k: previous.get(k) for k in ("slope", "intercept", "base_churn_rate", "fitted_on",
                                                 "calibration_record", "calibration_record_sha256")},
    }
    new["risk_bands"] = rebase_risk_bands(bundle["risk_bands"], calibrator, float(bundle["threshold"]))
    return new


def recalibrate(
    records: pd.DataFrame, bundle: Mapping[str, Any], config: ProjectConfig | None = None,
    source: str = "labelled customers",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Refit the calibrator on labelled customers; returns the new bundle and a before/after summary.

    "After" is measured by cross-fitting on the same customers (each scored by a
    calibrator fitted on the others), so it is not flattered by fitting and
    scoring on the same rows.
    """
    config = config or get_config()
    settings = config.calibration
    confidence = config.evaluation.bootstrap_confidence
    y = read_labels(records, bundle)
    churners = int(y.sum())
    if len(y) < settings.min_customers or churners < settings.min_churners or churners == len(y):
        raise CalibrationError(
            f"recalibrating needs at least {settings.min_customers} labelled customers and {settings.min_churners} "
            f"churners (calibration.recalibration); got {len(y)} customers, {churners} churners"
        )
    predictions = predict(records.drop(columns=[bundle["target_column"]]), bundle, config=config)
    score = predictions["churn_score"].to_numpy()
    calibrator = {
        **fit_sigmoid(score, y),
        "fitted_on": f"{source}: {len(y):,} labelled customers, {churners:,} churners "
                     f"(recalibrated {datetime.now(UTC).date().isoformat()})",
    }
    new = _derived_bundle(bundle, calibrator)
    before = predictions["churn_probability"].to_numpy()
    after = cross_fitted_probabilities(score, y, SIGMOID, config)
    bins = settings.reliability_bins
    summary = {
        "customers": int(len(y)), "churners": churners,
        "before": {**calibration_fit(y, before, confidence), **calibration_metrics(y, before, bins, confidence)},
        "after_cross_fitted": {**calibration_fit(y, after, confidence),
                               **calibration_metrics(y, after, bins, confidence)},
        "calibrator": {k: calibrator[k] for k in ("slope", "intercept", "base_churn_rate")},
        "previous": {k: bundle["calibration"].get(k) for k in ("slope", "intercept", "base_churn_rate")},
        "risk_bands": new["risk_bands"],
    }
    return new, summary


def adjust_to_churn_rate(bundle: Mapping[str, Any], churn_rate: float) -> dict[str, Any]:
    """Shift the calibrator to a new overall churn rate, assuming nothing else changed (label shift).

    The calibrated log-odds move by ``logit(new rate) - logit(base rate)``: Bayes'
    rule when the churn rate changes but churners and non-churners look the same.
    The ranking and every ``churn_prediction`` are unchanged.
    """
    if not 0.0 < float(churn_rate) < 1.0:
        raise ValueError(f"the churn rate must be strictly between 0 and 1, got {churn_rate}")
    calibration = bundle["calibration"]
    base = calibration.get("base_churn_rate")
    if base is None:
        raise CalibrationError("this artifact does not record the churn rate its calibrator was fitted on; "
                               "re-run scripts/calibrate_model.py and re-package")
    shift = _logit(float(churn_rate)) - _logit(float(base))
    calibrator = {
        **{k: v for k, v in calibration.items() if k not in ("previous", "calibration_record",
                                                             "calibration_record_sha256")},
        "intercept": float(calibration["intercept"]) + shift,
        "base_churn_rate": float(churn_rate),
        "fitted_on": (f"adjusted from a churn rate of {float(base):.1%} to {float(churn_rate):.1%} "
                      f"(intercept {shift:+.4f}, no labels; {datetime.now(UTC).date().isoformat()})"),
    }
    return _derived_bundle(bundle, calibrator)


# --------------------------------------------------------------------------- command line


def _print_check(result: Mapping[str, Any]) -> None:
    low, high = result["observed_ci"]
    slope_low, slope_high = result["slope_ci"]
    print(f"{result['n']:,} labelled customers, {result['churners']:,} churned ({result['observed_rate']:.1%} "
          f"[{low:.1%}, {high:.1%}]); the calibrator was fitted where {result['base_churn_rate']:.1%} churned"
          if result["base_churn_rate"] is not None else
          f"{result['n']:,} labelled customers, {result['churners']:,} churned ({result['observed_rate']:.1%})")
    print(f"mean predicted probability {result['mean_predicted']:.1%}; calibration slope {result['slope']:.2f} "
          f"[{slope_low:.2f}, {slope_high:.2f}]; ECE {result['ece']:.3f}; ROC-AUC {result['roc_auc']:.3f}")
    for band in result["risk_bands"]:
        print(f"  {band['band']:<10} {band['n']:>6,} customers, churn {band['churn_rate']:.1%} "
              f"[{band['ci_low']:.1%}, {band['ci_high']:.1%}], predicted {band['mean_predicted']:.1%}"
              if band["n"] else f"  {band['band']:<10}      0 customers")
    if result["needs_recalibration"]:
        print("RECALIBRATE: " + "; ".join(result["reasons"]))
        if not result["enough_to_recalibrate"]:
            print("  (too few labelled customers to refit; collect more, or use `adjust` with the new churn rate)")
    else:
        print("OK: the probabilities are within calibration.tolerance")


def _write(bundle: dict[str, Any], output: Path, source_model: Path, config: ProjectConfig) -> Path:
    if output.resolve() == source_model.resolve():
        raise CalibrationError(f"refusing to overwrite {output}: write a new artifact, review it, then replace "
                               "the old one deliberately")
    return save_model(bundle, output, config)["model"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or refresh the packaged model's calibration.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="measure calibration on labelled customers")
    recal = commands.add_parser("recalibrate", help="refit the calibrator on labelled customers (new artifact)")
    adjust = commands.add_parser("adjust", help="shift the calibrator to a new churn rate (new artifact)")
    for sub in (check, recal):
        sub.add_argument("--input", required=True, type=Path,
                         help="CSV with the raw customer columns and the known outcome (Churn)")
    for sub in (check, recal, adjust):
        sub.add_argument("--model", type=Path, help="model artifact (default: models/<inference.artifact>)")
    check.add_argument("--json", type=Path, help="also write the full result as JSON")
    for sub in (recal, adjust):
        sub.add_argument("--output", required=True, type=Path, help="where to write the new artifact")
    adjust.add_argument("--churn-rate", required=True, type=float, help="the new overall churn rate, e.g. 0.30")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    config = get_config()
    model_path = args.model or default_model_path(config)
    try:
        bundle = load_model(model_path, config)
        if args.command == "check":
            result = check_calibration(read_records_csv(args.input), bundle, config)
            _print_check(result)
            if args.json:
                args.json.parent.mkdir(parents=True, exist_ok=True)
                args.json.write_text(json.dumps(_jsonable({**result, "input_sha256": file_sha256(args.input)}),
                                                indent=2) + "\n", encoding="utf-8")
            return DRIFT if result["needs_recalibration"] else OK
        if args.command == "recalibrate":
            source = f"{args.input.name} (sha256 {file_sha256(args.input)[:12]})"
            new, summary = recalibrate(read_records_csv(args.input), bundle, config, source=source)
            path = _write(new, args.output, model_path, config)
            before, after = summary["before"], summary["after_cross_fitted"]
            print(f"refitted on {summary['customers']:,} customers ({summary['churners']:,} churners): slope "
                  f"{summary['previous']['slope']:.4f} -> {summary['calibrator']['slope']:.4f}, intercept "
                  f"{summary['previous']['intercept']:.4f} -> {summary['calibrator']['intercept']:.4f}")
            print(f"on these customers: mean predicted {before['mean_predicted']:.1%} -> {after['mean_predicted']:.1%} "
                  f"(observed {before['observed_rate']:.1%}), ECE {before['ece']:.3f} -> {after['ece']:.3f} "
                  "(after = cross-fitted)")
        else:
            new = adjust_to_churn_rate(bundle, args.churn_rate)
            path = _write(new, args.output, model_path, config)
            print(new["calibration"]["fitted_on"])
        print("risk bands: " + ", ".join(f"{b['name']} from {b['from_probability']:.3f}" for b in new["risk_bands"]))
        print(f"wrote {path}; churn_score and churn_prediction are unchanged. Review it, then replace "
              f"{model_path.name} deliberately.")
        return OK
    except (InvalidInputError, ModelLoadError, CalibrationError, FileNotFoundError, ValueError,
            pd.errors.ParserError) as error:
        print(f"error: {error}", file=sys.stderr)
        return ERROR


if __name__ == "__main__":
    sys.exit(main())
