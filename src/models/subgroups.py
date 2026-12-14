"""Subgroup evaluation on out-of-fold training predictions (after M8, testing priority 2).

Does the packaged model work as well for every kind of customer? For each group
in ``subgroups:`` (gender, senior status, contract type, tenure band) this
stage reports, with 95% intervals:

* **recall**: the share of the group's churners the model flags;
* **precision**: the share of the group's flagged customers who churn;
* **calibration**: the mean calibrated probability against the churn rate
  observed in the group, and the calibration slope inside the group;
* the within-group ROC-AUC, as context.

Which data, and why: the test split has already been read twice (Milestone 5 and
the calibration report), so it is not read here. The stage uses the scores that
chose the threshold: the packaged pipeline's **out-of-fold** training scores
(each customer scored by a fold model that never saw them), recomputed and
checked against the evaluation record exactly as the calibration stage does.
Probabilities are the packaged sigmoid **cross-fitted** on those scores (each
customer calibrated by a calibrator fitted on the other folds), so the
calibration of a group is not flattered by fitting and scoring on the same rows.

A group is *judged* only when it has ``min_churners`` churners and as many
non-churners. Two kinds of difference are reported separately (see :func:`judge`):
its calibration drifts, by the same rule the refit check and monitoring use
(``calibration.tolerance``); or its recall or precision interval excludes the
whole-split value, which one shared threshold produces wherever churn rates
differ. Nothing here changes the model, the threshold or the calibrator: the
stage only reports.

Run it with ``python -m src.models.subgroups`` (or ``python scripts/evaluate_subgroups.py``)
after ``scripts/calibrate_model.py``.
"""
from __future__ import annotations

import json
import platform
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from matplotlib.figure import Figure
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import ProjectConfig, SubgroupConfig, get_config
from src.data.prepare_data import ids_fingerprint, load_split
from src.models.calibrate import (
    _check_out_of_fold,
    calibration_fit,
    cross_fitted_probabilities,
    drift_reasons,
    wilson_interval,
)
from src.models.evaluate import out_of_fold_probabilities
from src.models.persistence import EvaluatedModel, _relative, resolve_evaluated_model
from src.models.train import METRICS_DIRNAME, _jsonable
from src.visualization.eda import GRID_COLOR, TEXT_PRIMARY, TEXT_SECONDARY, apply_style, save_figure

TENURE_DIMENSION = "tenure_band"
ALL = "all customers"
SUBGROUP_RECORD = "subgroup_run.json"
SUBGROUP_TABLE = "subgroup_metrics.csv"
FIGURE_NAME = "subgroup_metrics"
# Chart colours: the packaged model's calibrated output is purple, as in the calibration figures;
# the observed churn rate is the project's "Churned" orange.
MODEL_COLOR = "#7b4ff0"
OBSERVED_COLOR = "#f47230"


# --------------------------------------------------------------------------- groups


def tenure_band_labels(edges: Sequence[int]) -> list[str]:
    """``[12, 24]`` -> ``["0-12", "13-24", "25+"]``: each edge is the last month of its band."""
    lows = [0, *(edge + 1 for edge in edges)]
    return [f"{low}-{high}" for low, high in zip(lows, edges)] + [f"{lows[-1]}+"]


def tenure_bands(tenure: pd.Series, edges: Sequence[int]) -> pd.Series:
    """Band label per customer (tenure is in whole months); missing tenure stays missing."""
    bins = [-np.inf, *edges, np.inf]
    return pd.cut(pd.to_numeric(tenure, errors="coerce"), bins=bins, labels=tenure_band_labels(edges), right=True)


def group_masks(X: pd.DataFrame, settings: SubgroupConfig) -> list[tuple[str, str, np.ndarray]]:
    """(dimension, group, row mask) for every level of every configured column, then every tenure band."""
    groups = []
    for column in settings.columns:
        values = X[column].astype("string")
        for level in sorted(values.dropna().unique()):
            groups.append((column, str(level), (values == level).fillna(False).to_numpy(dtype=bool)))
    if settings.tenure_band_edges:
        bands = tenure_bands(X["tenure"], settings.tenure_band_edges)
        for label in bands.cat.categories:
            mask = (bands == label).to_numpy(dtype=bool)
            if mask.any():
                groups.append((TENURE_DIMENSION, str(label), mask))
    return groups


# --------------------------------------------------------------------------- metrics


def auc_interval(auc: float, n_positive: int, n_negative: int, confidence: float) -> tuple[float, float]:
    """Hanley & McNeil (1982) normal interval for a ROC-AUC, clipped to [0, 1]."""
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    variance = (auc * (1 - auc) + (n_positive - 1) * (q1 - auc * auc)
                + (n_negative - 1) * (q2 - auc * auc)) / (n_positive * n_negative)
    half = float(norm.ppf(0.5 + confidence / 2)) * float(np.sqrt(max(variance, 0.0)))
    return max(0.0, auc - half), min(1.0, auc + half)


def group_metrics(y: np.ndarray, score: np.ndarray, probability: np.ndarray, threshold: float,
                  confidence: float, min_churners: int) -> dict[str, Any]:
    """Recall, precision and calibration of one group, each with its interval.

    Recall, precision and the churn rate are proportions, so they get Wilson
    intervals. The calibration slope (and the ROC-AUC) is computed only when the
    group has ``min_churners`` churners and non-churners; below that it is NaN.
    """
    y = np.asarray(y).astype(int)
    score, probability = np.asarray(score, dtype=float), np.asarray(probability, dtype=float)
    flagged = score >= threshold
    n, churners = int(len(y)), int(y.sum())
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    nan = float("nan")

    def ratio(a: int, b: int) -> float:
        return a / b if b else nan

    rate_ci = wilson_interval(churners, n, confidence)
    recall_ci = wilson_interval(tp, churners, confidence)
    precision_ci = wilson_interval(tp, tp + fp, confidence)
    judged = churners >= min_churners and n - churners >= min_churners
    slope = slope_low = slope_high = auc = auc_low = auc_high = nan
    if judged:
        fit = calibration_fit(y, probability, confidence)
        slope, (slope_low, slope_high) = fit["slope"], fit["slope_ci"]
        auc = float(roc_auc_score(y, score))
        auc_low, auc_high = auc_interval(auc, churners, n - churners, confidence)
    mean_predicted = float(probability.mean()) if n else nan
    return {
        "n": n, "churners": churners, "churn_rate": ratio(churners, n),
        "churn_rate_ci_low": rate_ci[0], "churn_rate_ci_high": rate_ci[1],
        "flagged": int(flagged.sum()), "flagged_share": ratio(int(flagged.sum()), n),
        "tp": tp, "fp": fp, "fn": churners - tp,
        "recall": ratio(tp, churners), "recall_ci_low": recall_ci[0], "recall_ci_high": recall_ci[1],
        "precision": ratio(tp, tp + fp), "precision_ci_low": precision_ci[0], "precision_ci_high": precision_ci[1],
        "mean_predicted": mean_predicted, "mean_gap": mean_predicted - ratio(churners, n),
        "slope": slope, "slope_ci_low": slope_low, "slope_ci_high": slope_high,
        "roc_auc": auc, "roc_auc_ci_low": auc_low, "roc_auc_ci_high": auc_high,
        "judged": judged,
    }


def judge(row: Mapping[str, Any], overall: Mapping[str, Any], config: ProjectConfig) -> dict[str, list[str]]:
    """How a judged group differs from the whole split, in two kinds; both empty when it is not judged.

    ``decisions``: its recall or precision interval excludes the whole-split
    value. With one shared threshold this is expected wherever the group's churn
    rate differs, so it describes who gets flagged rather than a fault.
    ``calibration``: its probabilities drift by the rule the refit check and
    monitoring use (``calibration.tolerance``): beyond tolerance AND clear.
    """
    found: dict[str, list[str]] = {"decisions": [], "calibration": []}
    if not row["judged"]:
        return found
    for metric in ("recall", "precision"):
        low, high = row[f"{metric}_ci_low"], row[f"{metric}_ci_high"]
        if np.isfinite(low) and not low <= overall[metric] <= high:
            direction = "below" if high < overall[metric] else "above"
            found["decisions"].append(f"{metric} {row[metric]:.3f} [{low:.3f}, {high:.3f}] is {direction} "
                                      f"the whole split's {overall[metric]:.3f}")
    fit = {"observed_ci": [row["churn_rate_ci_low"], row["churn_rate_ci_high"]], "mean_gap": row["mean_gap"],
           "mean_predicted": row["mean_predicted"], "observed_rate": row["churn_rate"],
           "slope": row["slope"], "slope_ci": [row["slope_ci_low"], row["slope_ci_high"]]}
    found["calibration"] = drift_reasons(fit, config.calibration)
    return found


# --------------------------------------------------------------------------- the run


@dataclass
class SubgroupRun:
    config: ProjectConfig
    model: EvaluatedModel
    oof_check: dict[str, Any]
    overall: dict[str, Any]
    groups: pd.DataFrame           # one row per group; the first row is the whole split
    y: np.ndarray
    score: np.ndarray              # out-of-fold scores
    probability: np.ndarray        # cross-fitted calibrated probabilities
    train_ids_sha256: str
    events: list[str] = field(default_factory=list)

    @property
    def calibration_drift(self) -> pd.DataFrame:
        """Groups whose calibrated probabilities drift (the finding that would need action)."""
        return self.groups[self.groups["calibration_drift"].str.len() > 0]

    @property
    def decision_differences(self) -> pd.DataFrame:
        """Groups whose recall or precision interval excludes the whole-split value."""
        return self.groups[self.groups["decision_differences"].str.len() > 0]


def run_subgroups(
    config: ProjectConfig | None = None,
    evaluated: EvaluatedModel | None = None,
    pipeline: Pipeline | None = None,
    train: tuple[pd.DataFrame, pd.Series, pd.Series] | None = None,
) -> SubgroupRun:
    """Score every training customer out of fold, calibrate cross-fitted, and measure each group.

    ``evaluated``, ``pipeline`` and ``train`` default to the evaluation record,
    the evaluated pipeline file and the frozen training split; tests pass their
    own. The test split is never read.
    """
    config = config or get_config()
    confidence = config.evaluation.bootstrap_confidence
    settings = config.subgroups
    events: list[str] = []

    evaluated = evaluated or resolve_evaluated_model(config)
    if pipeline is None:
        pipeline = joblib.load(evaluated.model_file)  # this project's own file; its hash was checked above
    events.append(f"resolved the evaluated {evaluated.name} pipeline (threshold {evaluated.threshold:.2f})")
    X, y_series, ids = train if train is not None else load_split("train", config)
    y = y_series.to_numpy()

    score = out_of_fold_probabilities(pipeline, X, y_series, config)
    oof_check = _check_out_of_fold(evaluated, y, score)
    events.append("recomputed out-of-fold training scores; they reproduce the evaluation record")
    probability = cross_fitted_probabilities(score, y, config.calibration.method, config)
    events.append(f"calibrated them with the packaged method ({config.calibration.method}), cross-fitted")

    def measure(mask: np.ndarray) -> dict[str, Any]:
        return group_metrics(y[mask], score[mask], probability[mask], evaluated.threshold, confidence,
                             settings.min_churners)

    overall = {"dimension": "all", "group": ALL, **measure(np.ones(len(y), dtype=bool))}
    rows = [{"dimension": dimension, "group": group, **measure(mask)}
            for dimension, group, mask in group_masks(X, settings)]
    for row in rows:
        found = judge(row, overall, config)
        row.update(share=row["n"] / len(y), decision_differences="; ".join(found["decisions"]),
                   calibration_drift="; ".join(found["calibration"]))
    overall.update(share=1.0, decision_differences="", calibration_drift="")
    groups = pd.DataFrame([overall, *rows])
    first = ["dimension", "group", "n", "share"]
    groups = groups[first + [c for c in groups.columns if c not in first]]
    events.append(f"measured {len(rows)} groups on the training split only (the test split is not read)")
    return SubgroupRun(config=config, model=evaluated, oof_check=oof_check, overall=overall, groups=groups,
                       y=y, score=score, probability=probability, train_ids_sha256=ids_fingerprint(ids),
                       events=events)


# --------------------------------------------------------------------------- figure


def _label(dimension: str, group: str) -> str:
    if dimension == "all":
        return "All customers"
    if dimension == TENURE_DIMENSION:
        return f"Tenure {group} months"
    return f"{dimension} = {group}"


def plot_subgroups(run: SubgroupRun) -> Figure:
    """Recall, precision and calibration per group, each with its 95% interval; the whole split as a line."""
    table = run.groups.iloc[::-1].reset_index(drop=True)   # first group at the top
    labels = [_label(d, g) + ("" if j else " (not judged)") for d, g, j in
              zip(table["dimension"], table["group"], table["judged"])]
    y_pos = np.arange(len(table))
    fig, axes = plt.subplots(1, 3, figsize=(14, 0.42 * len(table) + 1.8), sharey=True)

    def interval_panel(ax, metric: str, title: str, color: str, marker: str, offset: float = 0.0,
                       label: str | None = None, lows: str | None = None, highs: str | None = None) -> None:
        values = table[metric].to_numpy(dtype=float)
        low = table[lows or f"{metric}_ci_low"].to_numpy(dtype=float)
        high = table[highs or f"{metric}_ci_high"].to_numpy(dtype=float)
        ax.errorbar(values, y_pos + offset, xerr=[values - low, high - values], fmt=marker, color=color,
                    markersize=7, elinewidth=2, capsize=3, label=label)
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=11)

    interval_panel(axes[0], "recall", "Recall: churners flagged", MODEL_COLOR, "o")
    interval_panel(axes[1], "precision", "Precision: flagged who churned", MODEL_COLOR, "o")
    for ax, metric in ((axes[0], "recall"), (axes[1], "precision")):
        ax.axvline(run.overall[metric], color=TEXT_SECONDARY, linestyle="--", linewidth=1.5, zorder=0)
        ax.set_xlim(0, 1)
    ax = axes[2]
    interval_panel(ax, "churn_rate", "Calibration: predicted vs observed", OBSERVED_COLOR, "s", offset=-0.15,
                   label="Observed churn rate (95% interval)")
    ax.plot(table["mean_predicted"], y_pos + 0.15, "D", color=MODEL_COLOR, markersize=7,
            label="Mean calibrated probability")
    ax.set_xlim(0, max(0.8, float(table["churn_rate_ci_high"].max()) + 0.05))
    ax.legend(loc="lower right", fontsize=8.5)
    for ax in axes:
        ax.grid(axis="x", color=GRID_COLOR)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y_pos, labels)
    fig.suptitle(f"{run.model.name.replace('_', ' ').title()} at threshold {run.model.threshold:.2f}: "
                 f"out-of-fold training predictions ({len(run.y):,} customers; dashed line = all customers)",
                 color=TEXT_PRIMARY, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- outputs


def subgroup_record(run: SubgroupRun) -> dict[str, Any]:
    config = run.config
    model = run.model
    return _jsonable({
        "random_seed": config.random_seed,
        "order_of_operations": run.events,
        "model": {"name": model.name, "pipeline_sha256": model.pipeline_sha256,
                  "threshold_setting": model.setting, "threshold": model.threshold,
                  "evaluation_record": _relative(model.record_path, config.models_dir.parent),
                  "evaluation_record_sha256": model.record_sha256},
        "data": {"split": "train", "rows": int(len(run.y)), "churned": int(run.y.sum()),
                 "customer_ids_sha256": run.train_ids_sha256,
                 "scores": "out-of-fold predict_proba, recomputed as in the evaluation",
                 "probabilities": f"{config.calibration.method}, cross-fitted "
                                  f"({config.calibration.cv.n_splits}-fold on the out-of-fold scores)",
                 "out_of_fold_check": run.oof_check, "test_split_read": False},
        "settings": {"columns": list(config.subgroups.columns),
                     "tenure_band_edges": list(config.subgroups.tenure_band_edges),
                     "min_churners": config.subgroups.min_churners,
                     "intervals": (f"{config.evaluation.bootstrap_confidence:.0%}: Wilson for proportions, "
                                   "Hanley-McNeil for ROC-AUC, Wald for the calibration slope"),
                     "calibration_tolerance": {"max_mean_gap": config.calibration.max_mean_gap,
                                               "slope_range": list(config.calibration.slope_range)}},
        "groups": json.loads(run.groups.to_json(orient="records")),
        "calibration_drift_groups": [f"{r.dimension} = {r.group}" for r in run.calibration_drift.itertuples()],
        "decision_difference_groups": [f"{r.dimension} = {r.group}"
                                       for r in run.decision_differences.itertuples()],
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    })


def save_subgroup_outputs(run: SubgroupRun) -> dict[str, Path]:
    metrics_dir = run.config.reports_dir / METRICS_DIRNAME
    metrics_dir.mkdir(parents=True, exist_ok=True)
    paths = {"subgroup_metrics": metrics_dir / SUBGROUP_TABLE, "subgroup_run": metrics_dir / SUBGROUP_RECORD}
    run.groups.to_csv(paths["subgroup_metrics"], index=False, float_format="%.6f", lineterminator="\n")
    paths["subgroup_run"].write_text(json.dumps(subgroup_record(run), indent=2) + "\n", encoding="utf-8")
    apply_style()
    fig = plot_subgroups(run)
    paths["figure"] = save_figure(fig, FIGURE_NAME, run.config.figures_dir)
    plt.close(fig)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    from src.models.subgroup_report import write_subgroup_report

    config = get_config()
    print("Measuring recall, precision and calibration per subgroup on out-of-fold training predictions "
          "(the test split is not read).", flush=True)
    run = run_subgroups(config)
    paths = save_subgroup_outputs(run)
    paths["report"] = write_subgroup_report(run, paths)
    columns = ["n", "churn_rate", "recall", "precision", "mean_predicted", "slope"]
    print(run.groups.set_index(["dimension", "group"])[columns].round(3).to_string())
    n_groups = len(run.groups) - 1
    for title, frame, column in (("calibration drifts", run.calibration_drift, "calibration_drift"),
                                 ("recall or precision differs from the whole split", run.decision_differences,
                                  "decision_differences")):
        print(f"{title}: {len(frame)} of {n_groups} groups" + (":" if len(frame) else ""))
        for row in frame.itertuples():
            print(f"  {row.dimension} = {row.group}: {getattr(row, column)}")
    for path in paths.values():
        print(f"  wrote {path.relative_to(config.models_dir.parent).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
