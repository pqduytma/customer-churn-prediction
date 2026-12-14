"""Render a ``SubgroupRun`` as ``reports/subgroup_report.md``.

Every number in the text is computed from the run, so the report cannot drift
from ``subgroup_run.json`` and ``subgroup_metrics.csv``.
"""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.subgroups import TENURE_DIMENSION, SubgroupRun

REPORT_NAME = "subgroup_report.md"
DIMENSION_LABELS = {"gender": "Gender", "SeniorCitizen": "Senior citizen", "Contract": "Contract",
                    TENURE_DIMENSION: "Tenure band (months)"}


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *["| " + " | ".join(str(v) for v in row) + " |" for row in rows]]


def _pct(value: float, digits: int = 1) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}%}"


def _with_ci(value: float, low: float, high: float, as_pct: bool = True) -> str:
    if not np.isfinite(value):
        return "n/a"
    if as_pct:
        return f"{_pct(value)} [{_pct(low)}, {_pct(high)}]"
    if not np.isfinite(low):
        return f"{value:.3f}"
    return f"{value:.3f} [{low:.3f}, {high:.3f}]"


def _name(row: pd.Series | object) -> str:
    dimension, group = row["dimension"], row["group"]
    if dimension == "all":
        return "**All customers**"
    return f"{DIMENSION_LABELS.get(dimension, dimension)}: {group}"


def _summary(run: SubgroupRun) -> list[str]:
    groups = run.groups.iloc[1:]
    judged = groups[groups["judged"]]
    overall = run.overall
    tolerance = run.config.calibration
    lines = []
    drift = run.calibration_drift
    if drift.empty:
        lines.append(
            f"- **Calibration holds in every judged group ({len(judged)} of {len(groups)}).** No group's mean "
            f"calibrated probability is both more than {tolerance.max_mean_gap:.2f} from its observed churn "
            f"rate and outside that rate's interval, and no group's calibration slope is both outside "
            f"{tolerance.slope_range[0]:g}-{tolerance.slope_range[1]:g} and clearly different from 1. "
            f"Largest gap: {_largest_gap(judged)}."
        )
    else:
        lines.append(f"- **Calibration drifts in {len(drift)} of {len(judged)} judged groups:**")
        lines += [f"  - {_name(row)}: {row['calibration_drift']}" for _, row in drift.iterrows()]
    differ = run.decision_differences
    lines.append(
        f"- **Recall or precision differs from the whole split in {len(differ)} of {len(judged)} judged groups.** "
        f"Whole split: recall {_pct(overall['recall'])}, precision {_pct(overall['precision'])} at threshold "
        f"{run.model.threshold:.2f}. One threshold is applied to everyone, so groups that churn more are "
        f"flagged more: they get higher recall and precision, and groups that churn less get lower ones "
        f"(section 4)."
    )
    for dimension, frame in groups.groupby("dimension", sort=False):
        frame = frame[frame["judged"]]
        if len(frame) < 2:
            continue
        low, high = frame.loc[frame["recall"].idxmin()], frame.loc[frame["recall"].idxmax()]
        overlap = low["recall_ci_high"] >= high["recall_ci_low"]
        lines.append(
            f"- {DIMENSION_LABELS.get(dimension, dimension)}: recall from {_pct(low['recall'])} "
            f"({low['group']}, {int(low['tp'])} of {int(low['churners'])} churners flagged) to "
            f"{_pct(high['recall'])} ({high['group']}, {int(high['tp'])} of {int(high['churners'])}); "
            + ("the intervals overlap, so no clear difference." if overlap else "a clear difference.")
        )
    missed = groups[(groups["judged"]) & (groups["recall_ci_high"] < 0.5)]
    for _, row in missed.iterrows():
        lines.append(
            f"- **Mostly missed: {_name(row)}.** {int(row['fn'])} of its {int(row['churners'])} churners are "
            f"not flagged (recall {_with_ci(row['recall'], row['recall_ci_low'], row['recall_ci_high'])}); "
            f"they are {row['fn'] / overall['churners']:.1%} of all churners. Their churn probability is still "
            f"calibrated (mean {_pct(row['mean_predicted'])} vs {_pct(row['churn_rate'])} observed), so they "
            f"can be ranked within the group by `churn_probability`."
        )
    not_judged = groups[~groups["judged"]]
    if len(not_judged):
        lines.append(f"- Not judged (fewer than {run.config.subgroups.min_churners} churners or non-churners): "
                     + ", ".join(_name(row) for _, row in not_judged.iterrows()) + ".")
    return lines


def _differences(row: pd.Series, overall: Mapping[str, object]) -> str:
    """'recall lower, precision higher' for the intervals that exclude the whole-split value."""
    if row["dimension"] == "all":
        return "-"
    if not row["judged"]:
        return "not judged"
    found = []
    for metric in ("recall", "precision"):
        low, high = row[f"{metric}_ci_low"], row[f"{metric}_ci_high"]
        if np.isfinite(low) and not low <= overall[metric] <= high:
            found.append(f"{metric} {'lower' if high < overall[metric] else 'higher'}")
    return ", ".join(found) or "-"


def _largest_gap(judged: pd.DataFrame) -> str:
    if judged.empty:
        return "n/a"
    row = judged.loc[judged["mean_gap"].abs().idxmax()]
    return (f"{_name(row)}, mean {_pct(row['mean_predicted'])} vs {_pct(row['churn_rate'])} observed "
            f"[{_pct(row['churn_rate_ci_low'])}, {_pct(row['churn_rate_ci_high'])}]")


def render_subgroup_report(run: SubgroupRun, paths: Mapping[str, Path]) -> str:
    config = run.config
    model = run.model
    name = model.name.replace("_", " ").title()
    confidence = _pct(config.evaluation.bootstrap_confidence, 0)
    figure = Path(os.path.relpath(paths["figure"], config.reports_dir)).as_posix()
    rows = [row for _, row in run.groups.iterrows()]

    decision_rows = [[_name(r), f"{int(r['n']):,}", _pct(r["share"]), int(r["churners"]), _pct(r["churn_rate"]),
                      _pct(r["flagged_share"]), _with_ci(r["recall"], r["recall_ci_low"], r["recall_ci_high"]),
                      _with_ci(r["precision"], r["precision_ci_low"], r["precision_ci_high"]),
                      _differences(r, run.overall)]
                     for r in rows]
    calibration_rows = [[_name(r), _pct(r["mean_predicted"]),
                         _with_ci(r["churn_rate"], r["churn_rate_ci_low"], r["churn_rate_ci_high"]),
                         f"{r['mean_gap']:+.3f}",
                         _with_ci(r["slope"], r["slope_ci_low"], r["slope_ci_high"], as_pct=False),
                         _with_ci(r["roc_auc"], r["roc_auc_ci_low"], r["roc_auc_ci_high"], as_pct=False),
                         r["calibration_drift"] or ("-" if r["judged"] else "not judged")]
                        for r in rows]
    tolerance = config.calibration
    lines = [
        "# Subgroup evaluation",
        "",
        f"Does the packaged model ({name}, threshold {model.threshold:.2f}) work equally well for every kind of "
        f"customer? Recall, precision and calibration per group, with {confidence} intervals. Generated by "
        "`python scripts/evaluate_subgroups.py`; every number below is computed by that run.",
        "",
        "**Data: out-of-fold training predictions only; the test split is not read.** The test split has "
        "already been read twice (Milestone 5 and the calibration report). Each of the "
        f"{len(run.y):,} training customers is scored by a fold model that never saw them: the scores that "
        "chose the threshold, recomputed and checked against the evaluation record (confusion counts exact, "
        "AUCs to 1e-12). Probabilities are the packaged sigmoid, cross-fitted on those scores, so no customer "
        "is calibrated by a calibrator that learned from them.",
        "",
        "## 1. Summary",
        "",
        *_summary(run),
        "",
        "## 2. Recall and precision per group",
        "",
        f"At the packaged threshold {model.threshold:.2f}. Intervals: Wilson, {confidence}. *Flagged* = "
        "share of the group the model flags as likely to churn. The last column lists a judged group's "
        "intervals that exclude the whole-split value.",
        "",
        *_table(["Group", "Customers", "Share", "Churners", "Churn rate", "Flagged", "Recall", "Precision",
                 "Differs from all"], decision_rows),
        "",
        "## 3. Calibration per group",
        "",
        "Mean calibrated probability against the churn rate observed in the group (Wilson interval); the "
        "calibration slope inside the group (logistic regression of the outcome on the probability's log-odds, "
        "1 = perfect, Wald interval); and the within-group ROC-AUC (Hanley-McNeil interval) as context. A group "
        f"drifts only when the gap exceeds {tolerance.max_mean_gap:.2f} and the mean lies outside the observed "
        f"interval, or the slope is outside {tolerance.slope_range[0]:g}-{tolerance.slope_range[1]:g} and its "
        "interval excludes 1: the rule of the refit check and of monitoring (`calibration.tolerance`).",
        "",
        *_table(["Group", "Mean probability", "Observed churn", "Gap", "Slope", "ROC-AUC", "Drift"],
                calibration_rows),
        "",
        f"![Recall, precision and calibration per group]({figure})",
        "",
        "## 4. How to read this",
        "",
        "- **Calibration is the property that should hold in every group**, because it is what lets a retention "
        "team read `churn_probability` the same way for any customer. Recall and precision cannot all be equal "
        "across groups whose churn rates differ while the probabilities stay calibrated: with one threshold, a "
        "group that churns less has fewer customers above it, so lower recall, and a larger share of false "
        "alarms among those flagged, so lower precision. Differences in section 2 therefore describe *who* gets "
        "flagged; they are a business question (for example a separate offer for long-contract customers), not "
        "by themselves a defect.",
        "- **Within-group ROC-AUC is lower than the whole split's** for groups defined by a strong predictor "
        "(contract, tenure): grouping removes the differences between groups that the model ranks on, so only "
        "the harder within-group ranking is left.",
        "- **Many comparisons.** About one interval in twenty excludes a true value by chance, so a lone, "
        "borderline difference is weak evidence. The calibration rule needs a gap that is both larger than the "
        "tolerance and clear, which guards against that.",
        "- **The intervals treat the scores as fixed.** They show the sampling noise of the group's customers, "
        "not how much a retrained model would move.",
        "- **Groups overlap.** Senior citizens are more often on month-to-month contracts, for example; this "
        "report shows each dimension on its own and does not separate their effects.",
        "- **Gender and senior status are model inputs.** The behavioural tests show changing gender moves a "
        "customer's score by at most about 0.01 (`tests/test_model_behaviour.py`).",
        "",
        "## 5. Files",
        "",
        *[f"- `{Path(os.path.relpath(path, config.models_dir.parent)).as_posix()}`" for path in paths.values()],
        "",
    ]
    return "\n".join(lines)


def write_subgroup_report(run: SubgroupRun, paths: Mapping[str, Path]) -> Path:
    path = run.config.reports_dir / REPORT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_subgroup_report(run, paths), encoding="utf-8", newline="\n")
    return path
