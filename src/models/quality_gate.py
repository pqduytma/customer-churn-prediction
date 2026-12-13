"""Fail the pipeline when the packaged model got worse (CI full-pipeline job).

The full-pipeline job retrains, re-evaluates and re-calibrates from scratch.
Without this gate it passes as long as nothing crashes, even if the model it
produced is weaker than the committed one. This module reads only the metric
files the pipeline wrote; it opens no data and makes no modelling choice.

Checks on every run (absolute):
* the packaged model's test ROC-AUC and PR-AUC are at or above the floors in
  ``quality_gate``, and its calibrated test ECE is at or below the ceiling;
* the calibration was made for that model and threshold, its refit check
  passed, and the risk bands agree with the threshold (0 disagreements).

Checks against a baseline (the committed ``reports/metrics``, copied before
the pipeline overwrites it):
* the recommended model and the packaged threshold are unchanged;
* test ROC-AUC, PR-AUC, recall and precision fell by at most
  ``quality_gate.max_metric_drop``, and ECE rose by at most as much;
* every risk band's test churn rate is inside the baseline's 95% interval.

Run it with ``python scripts/check_model_quality.py [--baseline DIR]``. It
exits with 0 when every check passes and 1 otherwise, and appends a table to
the GitHub job summary when ``GITHUB_STEP_SUMMARY`` is set.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import RECOMMENDED_MODEL, ProjectConfig, get_config

EVALUATION = "evaluation_run.json"
CALIBRATION = "calibration_run.json"
COMPARED = ("roc_auc", "average_precision", "recall", "precision")
LABELS = {"roc_auc": "ROC-AUC", "average_precision": "PR-AUC", "recall": "recall", "precision": "precision"}


class QualityGateError(RuntimeError):
    """A metric file the gate needs is missing or does not have the expected shape."""


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class Snapshot:
    """What the gate needs from one set of metric files."""
    model: str
    setting: str
    threshold: float
    test: dict[str, float]          # roc_auc, average_precision, recall, precision at the packaged threshold
    calibration: dict[str, Any]


def _read(directory: Path, name: str) -> dict[str, Any]:
    path = directory / name
    if not path.is_file():
        raise QualityGateError(f"{path} not found; run the pipeline (evaluate, calibrate) first")
    return json.loads(path.read_text(encoding="utf-8"))


def read_snapshot(directory: Path | str, config: ProjectConfig) -> Snapshot:
    directory = Path(directory)
    evaluation, calibration = _read(directory, EVALUATION), _read(directory, CALIBRATION)
    try:
        model = (evaluation["decision"]["recommended"] if config.inference.model == RECOMMENDED_MODEL
                 else config.inference.model)
        setting = config.inference.threshold
        record = evaluation["models"][model]
        test = {k: float(record["test_metrics"][setting][k]) for k in COMPARED}
        threshold = float(record["thresholds"][setting])
    except KeyError as error:
        raise QualityGateError(f"{directory / EVALUATION} has no entry {error} for the packaged model") from None
    return Snapshot(model=model, setting=setting, threshold=threshold, test=test, calibration=calibration)


def _test_ece(calibration: Mapping[str, Any]) -> float:
    method = calibration["settings"]["method"]
    rows = [r for r in calibration["methods"] if r["split"] == "test" and r["method"] == method]
    if len(rows) != 1:
        raise QualityGateError(f"the calibration record has no test row for the packaged method {method!r}")
    return float(rows[0]["ece"])


def _test_bands(calibration: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {r["band"]: r for r in calibration["risk_band_tables"] if r["split"] == "test"}


def absolute_checks(now: Snapshot, config: ProjectConfig) -> list[Check]:
    gate = config.quality_gate
    calibration = now.calibration
    checks = [
        Check("test ROC-AUC floor", now.test["roc_auc"] >= gate.min_test_roc_auc,
              f"{now.test['roc_auc']:.4f} (floor {gate.min_test_roc_auc:.2f})"),
        Check("test PR-AUC floor", now.test["average_precision"] >= gate.min_test_average_precision,
              f"{now.test['average_precision']:.4f} (floor {gate.min_test_average_precision:.2f})"),
    ]
    made_for = calibration.get("model", {})
    matches = made_for.get("name") == now.model and made_for.get("threshold") == now.threshold
    checks.append(Check("calibration matches the packaged model", matches,
                        f"calibrated {made_for.get('name')} at {made_for.get('threshold')}; "
                        f"packaged {now.model} at {now.threshold}"))
    refit = calibration.get("refit_check", {})
    checks.append(Check("refit check passed", refit.get("passed") is True,
                        "; ".join(refit.get("reasons", [])) or "within calibration.tolerance"))
    ece = _test_ece(calibration)
    checks.append(Check("test ECE ceiling", ece <= gate.max_test_ece, f"{ece:.4f} (ceiling {gate.max_test_ece:.2f})"))
    disagreements = calibration.get("band_threshold_consistency", {}).get("test", {}).get("disagreements")
    checks.append(Check("bands agree with the threshold", disagreements == 0, f"{disagreements} disagreements"))
    return checks


def baseline_checks(now: Snapshot, before: Snapshot, config: ProjectConfig) -> list[Check]:
    limit = config.quality_gate.max_metric_drop
    checks = [
        Check("recommended model unchanged", now.model == before.model, f"{before.model} -> {now.model}"),
        Check("packaged threshold unchanged", now.threshold == before.threshold,
              f"{before.threshold:.2f} -> {now.threshold:.2f} ({now.setting})"),
    ]
    for metric in COMPARED:
        change = now.test[metric] - before.test[metric]
        checks.append(Check(f"test {LABELS[metric]} vs baseline", change >= -limit,
                            f"{before.test[metric]:.4f} -> {now.test[metric]:.4f} ({change:+.4f}; "
                            f"largest allowed fall {limit:.2f})"))
    ece_now, ece_before = _test_ece(now.calibration), _test_ece(before.calibration)
    checks.append(Check("test ECE vs baseline", ece_now - ece_before <= limit,
                        f"{ece_before:.4f} -> {ece_now:.4f} ({ece_now - ece_before:+.4f}; largest allowed rise "
                        f"{limit:.2f})"))
    bands_now, bands_before = _test_bands(now.calibration), _test_bands(before.calibration)
    if set(bands_now) != set(bands_before):
        checks.append(Check("risk bands unchanged", False, f"{sorted(bands_before)} -> {sorted(bands_now)}"))
        return checks
    for name, before_band in bands_before.items():
        rate = float(bands_now[name]["churn_rate"])
        low, high = float(before_band["ci_low"]), float(before_band["ci_high"])
        checks.append(Check(f"'{name}' band churn rate", low <= rate <= high,
                            f"{rate:.1%} (baseline {float(before_band['churn_rate']):.1%}, interval "
                            f"[{low:.1%}, {high:.1%}])"))
    return checks


def run_gate(current: Path | str, baseline: Path | str | None, config: ProjectConfig) -> list[Check]:
    now = read_snapshot(current, config)
    checks = absolute_checks(now, config)
    if baseline is not None:
        checks += baseline_checks(now, read_snapshot(baseline, config), config)
    return checks


def summary_markdown(checks: Sequence[Check], baseline: Path | str | None) -> str:
    failed = [c for c in checks if not c.passed]
    title = "Model quality gate: " + (f"FAILED ({len(failed)} of {len(checks)} checks)" if failed
                                      else f"passed ({len(checks)} checks)")
    lines = [f"### {title}", "", "Baseline: " + (f"`{baseline}`" if baseline else "none (absolute checks only)"),
             "", "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {c.name} | {'pass' if c.passed else '**FAIL**'} | {c.detail} |" for c in checks]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail when the packaged model got worse.")
    parser.add_argument("--baseline", type=Path,
                        help="directory with the committed evaluation_run.json and calibration_run.json")
    parser.add_argument("--current", type=Path, help="directory with the new metric files (default: reports/metrics)")
    args = parser.parse_args(argv)
    config = get_config()
    current = args.current or config.reports_dir / "metrics"
    try:
        checks = run_gate(current, args.baseline, config)
    except QualityGateError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for check in checks:
        print(f"{'PASS' if check.passed else 'FAIL'}  {check.name}: {check.detail}")
    text = summary_markdown(checks, args.baseline)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
            handle.write(text)
    failed = sum(not c.passed for c in checks)
    print(f"{len(checks) - failed} of {len(checks)} checks passed" + ("" if not failed else "; the model got worse"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
