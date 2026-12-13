"""Calibrate the packaged model's score and define risk bands (after Milestone 8).

The Random Forest was trained with balanced class weights, so its score
overstates churn (mean ~0.40 against a 26.5% churn rate). This stage maps the
score onto a probability scale and groups customers into risk bands for the
retention team. The order of operations is the leakage guarantee:

1. Find the model that will be packaged (``inference.model`` /
   ``inference.threshold``) in ``evaluation_run.json`` and check that the
   pipeline file is the one that was evaluated.
2. Recompute its **out-of-fold training scores**, exactly as the evaluation did,
   and check that they reproduce the out-of-fold metrics in the evaluation
   record (so the calibrator sees the scores that chose the threshold).
3. Measure every configured method by **cross-fitting** on those scores (fit on
   4 folds' scores, score the 5th), so the comparison is not flattered by
   fitting and scoring on the same rows.
4. Fit the packaged method (``calibration.method``, a sigmoid of the score's
   log-odds) on all out-of-fold scores, and resolve the risk bands: the band
   that starts at the ``decision_threshold`` starts at the calibrated threshold.
5. **Refit check, training data only.** The calibrator learns from fold models
   but is applied to a model refitted on all rows. The same situation is
   rebuilt one level down: inside each outer fold, a calibrator is fitted on
   inner out-of-fold scores and applied to a model refitted on the whole outer
   training part, then scored on the outer held-out rows. The stage stops if
   those probabilities drift beyond ``calibration.tolerance``.
6. **Everything is now fixed.** Only then read the test split, once, to report
   how well the fixed calibrator and bands hold on customers no step has seen.

The test split was already used once, in Milestone 5. This second read changes
nothing that was decided: steps 1-4 never see it, and its results are only
reported. The sigmoid is strictly increasing, so the ranking, ROC-AUC, PR-AUC
and every ``churn_prediction`` are exactly as evaluated.

Run it with ``python -m src.models.calibrate`` (or ``python scripts/calibrate_model.py``),
after ``scripts/evaluate_models.py`` and before ``scripts/package_model.py``.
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
from sklearn.isotonic import IsotonicRegression
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import DECISION_THRESHOLD_EDGE, CalibrationConfig, ProjectConfig, RiskBand, get_config
from src.data.prepare_data import ids_fingerprint, load_split
from src.models.evaluate import classification_metrics, out_of_fold_probabilities
from src.models.persistence import (
    CALIBRATION_RECORD,
    EvaluatedModel,
    ProvenanceError,
    _relative,
    resolve_evaluated_model,
)
from src.models.predict import CALIBRATION_EPSILON, apply_calibration, assign_risk_bands, score_log_odds
from src.models.train import METRICS_DIRNAME, _jsonable, make_cv
from src.visualization.eda import GRID_COLOR, TEXT_PRIMARY, TEXT_SECONDARY, apply_style, save_figure

UNCALIBRATED, SIGMOID, ISOTONIC = "uncalibrated", "sigmoid", "isotonic"
METHOD_LABELS = {UNCALIBRATED: "Uncalibrated score", SIGMOID: "Sigmoid (packaged)", ISOTONIC: "Isotonic"}
METHOD_STYLES = {
    UNCALIBRATED: {"color": "#666666", "linestyle": ":", "marker": "^"},
    SIGMOID: {"color": "#7b4ff0", "linestyle": "-", "marker": "o"},
    ISOTONIC: {"color": "#c2185b", "linestyle": "--", "marker": "s"},
}
TRAIN, TEST = "train_cross_fitted", "test"
SPLIT_LABELS = {TRAIN: "Training, out of fold (cross-fitted)", TEST: "Test set"}
FIGURE_NAMES = {"reliability": "calibration_reliability", "risk_bands": "risk_bands"}
# Out-of-fold scores must reproduce the evaluation's metrics this closely (they are recomputed, not stored).
OOF_TOLERANCE = 1e-12
CALIBRATION_METRICS = ("brier", "log_loss", "ece", "max_calibration_error", "mean_predicted", "observed_rate",
                       "roc_auc", "average_precision")


class CalibrationError(RuntimeError):
    """The calibrator or the risk bands cannot be built as configured."""


# --------------------------------------------------------------------------- calibrators


def fit_sigmoid(score: Sequence[float] | np.ndarray, y: Sequence[int] | np.ndarray) -> dict[str, Any]:
    """Platt scaling on the log-odds: P(churn) = sigmoid(slope * logit(score) + intercept), unregularised."""
    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    model.fit(score_log_odds(score).reshape(-1, 1), np.asarray(y))
    slope, intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
    if not slope > 0:
        raise CalibrationError(f"the sigmoid slope is {slope:.4f}: a higher score does not mean more churn")
    # base_churn_rate: the churn rate of the customers it was fitted on, needed to adjust it to a new rate.
    return {"method": SIGMOID, "slope": slope, "intercept": intercept, "clip_epsilon": CALIBRATION_EPSILON,
            "base_churn_rate": float(np.mean(y))}


def fit_method(method: str, score: np.ndarray, y: np.ndarray) -> Any:
    if method == UNCALIBRATED:
        return None
    if method == SIGMOID:
        return fit_sigmoid(score, y)
    if method == ISOTONIC:   # reported for comparison only; never packaged
        return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(score, y)
    raise ValueError(f"unknown calibration method {method!r}")


def calibrate_with(method: str, fitted: Any, score: np.ndarray) -> np.ndarray:
    if method == UNCALIBRATED:
        return np.asarray(score, dtype=float)
    if method == SIGMOID:
        return apply_calibration(fitted, score)
    return np.asarray(fitted.predict(score), dtype=float)


def cross_fitted_probabilities(score: np.ndarray, y: np.ndarray, method: str, config: ProjectConfig) -> np.ndarray:
    """Each row calibrated by a calibrator fitted on the other folds' scores."""
    cv = make_cv(config.calibration.cv, config.random_seed)
    out = np.empty(len(score), dtype=float)
    for fit_rows, score_rows in cv.split(score.reshape(-1, 1), y):
        out[score_rows] = calibrate_with(method, fit_method(method, score[fit_rows], y[fit_rows]), score[score_rows])
    return out


# --------------------------------------------------------------------------- measuring calibration


def wilson_interval(successes: int, n: int, confidence: float) -> tuple[float, float]:
    """Wilson score interval for a proportion (well behaved near 0 and 1, unlike the normal approximation)."""
    if n == 0:
        return float("nan"), float("nan")
    z = float(norm.ppf(0.5 + confidence / 2))
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def equal_count_bins(probability: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin index per row: rows sorted by probability, cut into ``n_bins`` groups of (almost) equal size."""
    n = len(probability)
    order = np.argsort(probability, kind="stable")
    index = np.empty(n, dtype=int)
    index[order] = np.arange(n) * n_bins // n
    return index


def reliability_table(y: np.ndarray, probability: np.ndarray, n_bins: int, confidence: float) -> pd.DataFrame:
    """Per equal-count bin: the mean predicted probability against the churn rate actually observed."""
    y, probability = np.asarray(y), np.asarray(probability, dtype=float)
    bins = equal_count_bins(probability, min(n_bins, len(y)))
    rows = []
    for b in np.unique(bins):
        mask = bins == b
        churners, n = int(y[mask].sum()), int(mask.sum())
        low, high = wilson_interval(churners, n, confidence)
        rows.append({"bin": int(b) + 1, "n": n, "min_predicted": float(probability[mask].min()),
                     "max_predicted": float(probability[mask].max()),
                     "mean_predicted": float(probability[mask].mean()), "churners": churners,
                     "observed_rate": churners / n, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def calibration_metrics(y: np.ndarray, probability: np.ndarray, n_bins: int, confidence: float) -> dict[str, float]:
    """Brier score, log loss, expected / maximum calibration error (equal-count bins), and the ranking metrics."""
    y, probability = np.asarray(y), np.asarray(probability, dtype=float)
    table = reliability_table(y, probability, n_bins, confidence)
    gaps = (table["observed_rate"] - table["mean_predicted"]).abs()
    clipped = np.clip(probability, CALIBRATION_EPSILON, 1 - CALIBRATION_EPSILON)
    return {
        "brier": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, clipped, labels=[0, 1])),
        "ece": float((gaps * table["n"]).sum() / table["n"].sum()),
        "max_calibration_error": float(gaps.max()),
        "mean_predicted": float(probability.mean()),
        "observed_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
    }


# --------------------------------------------------------------------------- drift


def calibration_fit(y: Sequence[int] | np.ndarray, probability: Sequence[float] | np.ndarray,
                    confidence: float) -> dict[str, Any]:
    """How well probabilities match outcomes: mean gap, and the calibration slope with its interval.

    The slope and intercept come from a logistic regression of the outcome on the
    log-odds of the probability: perfect calibration is slope 1, intercept 0. A
    slope below 1 means the probabilities are too extreme, above 1 too timid.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(probability, dtype=float)
    churners = int(y.sum())
    if len(y) == 0 or churners in (0, len(y)):
        raise CalibrationError("measuring calibration needs both churners and non-churners")
    x = score_log_odds(p)
    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000).fit(x.reshape(-1, 1), y)
    slope, intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
    fitted = model.predict_proba(x.reshape(-1, 1))[:, 1]
    design = np.column_stack([np.ones_like(x), x])
    information = design.T @ (design * (fitted * (1.0 - fitted))[:, None])
    slope_se = float(np.sqrt(np.linalg.inv(information)[1, 1]))
    z = float(norm.ppf(0.5 + confidence / 2.0))
    low, high = wilson_interval(churners, len(y), confidence)
    return {
        "n": int(len(y)), "churners": churners, "observed_rate": churners / len(y), "observed_ci": [low, high],
        "mean_predicted": float(p.mean()), "mean_gap": float(p.mean()) - churners / len(y),
        "slope": slope, "slope_ci": [slope - z * slope_se, slope + z * slope_se], "intercept": intercept,
    }


def drift_reasons(fit: Mapping[str, Any], settings: CalibrationConfig) -> list[str]:
    """Why the probabilities need refitting; empty when they are within ``calibration.tolerance``.

    Drift counts only when it is larger than the tolerance AND clear at the
    confidence level, so a small batch cannot trigger a recalibration by chance.
    """
    reasons = []
    low, high = fit["observed_ci"]
    if abs(fit["mean_gap"]) > settings.max_mean_gap and not low <= fit["mean_predicted"] <= high:
        direction = "overstate" if fit["mean_gap"] > 0 else "understate"
        reasons.append(
            f"the probabilities {direction} churn: mean predicted {fit['mean_predicted']:.1%}, observed "
            f"{fit['observed_rate']:.1%} [{low:.1%}, {high:.1%}] (tolerance {settings.max_mean_gap:.2f})"
        )
    slope_low, slope_high = settings.slope_range
    ci_low, ci_high = fit["slope_ci"]
    if not slope_low <= fit["slope"] <= slope_high and not ci_low <= 1.0 <= ci_high:
        shape = "too extreme" if fit["slope"] < 1 else "too timid"
        reasons.append(
            f"the probabilities are {shape}: calibration slope {fit['slope']:.2f} [{ci_low:.2f}, {ci_high:.2f}], "
            f"outside {slope_low:g}-{slope_high:g}"
        )
    return reasons


def refit_check(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, config: ProjectConfig) -> dict[str, Any]:
    """Does a calibrator fitted on fold models' scores fit a model refitted on more rows? Training data only.

    The packaged situation, one level down: in each outer fold a calibrator is
    fitted on inner out-of-fold scores (fold models on 64% of the rows), applied
    to a model refitted on the whole outer training part (80%), and scored on
    the outer held-out rows (20%), which neither saw.
    """
    confidence = config.evaluation.bootstrap_confidence
    y_all = y.to_numpy()
    cv = make_cv(config.evaluation.oof_cv, config.random_seed)
    probability = np.empty(len(y_all), dtype=float)
    folds = []
    for fold, (fit_rows, check_rows) in enumerate(cv.split(X, y_all)):
        X_fit, y_fit = X.iloc[fit_rows], y.iloc[fit_rows]
        inner = out_of_fold_probabilities(pipeline, X_fit, y_fit, config)
        calibrator = fit_sigmoid(inner, y_fit.to_numpy())
        score = clone(pipeline).fit(X_fit, y_fit).predict_proba(X.iloc[check_rows])[:, 1]
        probability[check_rows] = apply_calibration(calibrator, score)
        folds.append({"fold": fold, "fit_rows": int(len(fit_rows)), "check_rows": int(len(check_rows)),
                      "slope": calibrator["slope"], "intercept": calibrator["intercept"],
                      "mean_fold_model_score": float(inner.mean()), "mean_refit_score": float(score.mean())})
    fit = calibration_fit(y_all, probability, confidence)
    metrics = calibration_metrics(y_all, probability, config.calibration.reliability_bins, confidence)
    reasons = drift_reasons(fit, config.calibration)
    return {**fit, "ece": metrics["ece"], "brier": metrics["brier"], "folds": folds,
            "reasons": reasons, "passed": not reasons, "probability": probability}


# --------------------------------------------------------------------------- risk bands


def resolve_risk_bands(bands: Sequence[RiskBand], calibrator: Mapping[str, Any], threshold: float) -> list[dict[str, Any]]:
    """Configured bands with every start as a probability; the decision edge becomes the calibrated threshold."""
    edge = float(apply_calibration(calibrator, [threshold])[0])
    resolved = [
        {"name": band.name,
         "from_probability": edge if band.start == DECISION_THRESHOLD_EDGE else float(band.start),
         "edge": DECISION_THRESHOLD_EDGE if band.start == DECISION_THRESHOLD_EDGE else "fixed"}
        for band in bands
    ]
    starts = [band["from_probability"] for band in resolved]
    if any(a >= b for a, b in zip(starts, starts[1:])):
        raise CalibrationError(
            f"the decision threshold {threshold:.2f} calibrates to {edge:.4f}, which does not fall between the "
            f"neighbouring band starts {[round(s, 4) for s in starts]}; change calibration.risk_bands"
        )
    return resolved


def band_index(names: np.ndarray, bands: Sequence[Mapping[str, Any]]) -> np.ndarray:
    position = {band["name"]: i for i, band in enumerate(bands)}
    return np.array([position[name] for name in names])


def risk_band_table(
    y: np.ndarray, score: np.ndarray, probability: np.ndarray,
    bands: Sequence[Mapping[str, Any]], threshold: float, confidence: float,
) -> pd.DataFrame:
    """Per band: size, churners, observed churn rate with a Wilson interval, mean calibrated probability."""
    y = np.asarray(y)
    assigned = assign_risk_bands(score, probability, bands, threshold)
    rows = []
    for i, band in enumerate(bands):
        mask = assigned == band["name"]
        n, churners = int(mask.sum()), int(y[mask].sum())
        low, high = wilson_interval(churners, n, confidence)
        rows.append({
            "band": band["name"],
            "from_probability": float(band["from_probability"]),
            "to_probability": float(bands[i + 1]["from_probability"]) if i + 1 < len(bands) else 1.0,
            "n": n, "share": n / len(y), "churners": churners,
            "share_of_all_churners": churners / max(int(y.sum()), 1),
            "churn_rate": churners / n if n else float("nan"), "ci_low": low, "ci_high": high,
            "mean_predicted": float(probability[mask].mean()) if n else float("nan"),
        })
    return pd.DataFrame(rows)


def band_consistency(score: np.ndarray, names: np.ndarray, bands: Sequence[Mapping[str, Any]],
                     threshold: float) -> dict[str, int]:
    """Customers flagged by the threshold vs customers in the decision band or above (must be the same set)."""
    edge = [i for i, band in enumerate(bands) if band["edge"] == DECISION_THRESHOLD_EDGE]
    flagged = np.asarray(score) >= threshold
    at_or_above = band_index(names, bands) >= edge[0] if edge else np.zeros(len(names), dtype=bool)
    return {"flagged": int(flagged.sum()), "in_decision_band_or_above": int(at_or_above.sum()),
            "disagreements": int((flagged != at_or_above).sum()) if edge else -1}


# --------------------------------------------------------------------------- the run


@dataclass
class CalibrationRun:
    config: ProjectConfig
    model: EvaluatedModel
    calibrator: dict[str, Any]
    risk_bands: list[dict[str, Any]]
    methods: pd.DataFrame          # split, method, calibration metrics
    reliability: pd.DataFrame      # split, method, bin, ...
    bands: pd.DataFrame            # split, band, ...
    consistency: dict[str, dict[str, int]]
    oof_check: dict[str, Any]
    refit: dict[str, Any]          # refit_check result (training data only)
    y_train: np.ndarray
    train_score: np.ndarray        # out-of-fold scores
    train_probability: dict[str, np.ndarray]   # method -> cross-fitted probability
    y_test: np.ndarray
    test_score: np.ndarray
    test_probability: dict[str, np.ndarray]    # method -> probability (calibrators fitted on all OOF scores)
    train_ids_sha256: str
    test_ids_sha256: str
    events: list[str] = field(default_factory=list)


def _check_out_of_fold(evaluated: EvaluatedModel, y: np.ndarray, score: np.ndarray) -> dict[str, Any]:
    """The recomputed out-of-fold scores must reproduce the evaluation's out-of-fold metrics at the threshold."""
    recorded = evaluated.record["models"][evaluated.name].get("oof_metrics", {}).get(evaluated.setting)
    if not recorded:
        raise ProvenanceError(f"{evaluated.record_path.name} has no out-of-fold metrics for "
                              f"{evaluated.name} ({evaluated.setting}); re-run scripts/evaluate_models.py")
    now = classification_metrics(y, score, evaluated.threshold)
    counts = ("tp", "fp", "fn", "tn")
    scores = ("roc_auc", "average_precision")
    differ = [k for k in counts if int(now[k]) != int(recorded[k])] + [
        k for k in scores if abs(now[k] - float(recorded[k])) > OOF_TOLERANCE
    ]
    if differ:
        raise ProvenanceError(
            f"the recomputed out-of-fold scores do not reproduce the evaluation ({', '.join(differ)} differ): "
            "the training split, the config or the library versions changed. Re-run scripts/evaluate_models.py."
        )
    return {"reproduced": True, "compared": [*counts, *scores], "roc_auc": now["roc_auc"],
            "average_precision": now["average_precision"]}


def run_calibration(
    config: ProjectConfig | None = None,
    evaluated: EvaluatedModel | None = None,
    pipeline: Pipeline | None = None,
    train: tuple[pd.DataFrame, pd.Series, pd.Series] | None = None,
    test: tuple[pd.DataFrame, pd.Series, pd.Series] | None = None,
) -> CalibrationRun:
    """Fix the calibrator and the bands on training data, then report them once on the test split.

    ``evaluated``, ``pipeline``, ``train`` and ``test`` default to the evaluation
    record, the evaluated pipeline file and the frozen splits; tests pass their
    own. When ``test`` is not given, the test split is read only after the
    calibrator and the bands are fixed.
    """
    config = config or get_config()
    settings: CalibrationConfig = config.calibration
    confidence = config.evaluation.bootstrap_confidence
    bins = settings.reliability_bins
    events: list[str] = []

    evaluated = evaluated or resolve_evaluated_model(config)
    if pipeline is None:
        pipeline = joblib.load(evaluated.model_file)  # this project's own file; its hash was checked above
    events.append(f"resolved the evaluated {evaluated.name} pipeline (threshold {evaluated.threshold:.2f})")
    X_train, y_series, train_ids = train if train is not None else load_split("train", config)
    y_train = y_series.to_numpy()

    # 1. The out-of-fold scores that chose the threshold.
    train_score = out_of_fold_probabilities(pipeline, X_train, y_series, config)
    oof_check = _check_out_of_fold(evaluated, y_train, train_score)
    events.append("recomputed out-of-fold training scores; they reproduce the evaluation record")

    # 2. Each method, cross-fitted on those scores.
    methods = [settings.method, *settings.compare_methods]
    train_probability = {m: cross_fitted_probabilities(train_score, y_train, m, config) for m in methods}
    events.append(f"measured {', '.join(methods)} by cross-fitting on the out-of-fold scores")

    # 3. The packaged calibrator and the bands, from all out-of-fold scores. Fixed from here on.
    calibrator = {
        **fit_sigmoid(train_score, y_train),
        "fitted_on": (f"out-of-fold scores of the training split ({len(y_train):,} rows, stratified "
                      f"{config.evaluation.oof_cv.n_splits}-fold, seed {config.random_seed})"),
    }
    risk_bands = resolve_risk_bands(settings.risk_bands, calibrator, evaluated.threshold)
    comparison_fits = {m: fit_method(m, train_score, y_train) for m in settings.compare_methods}
    events.append("calibrator and risk bands fixed from training data")
    refit = refit_check(pipeline, X_train, y_series, config)
    if not refit["passed"]:
        raise CalibrationError("a calibrator fitted on fold models does not fit a model refitted on more rows "
                               "(training data only): " + "; ".join(refit["reasons"]))
    events.append("refit check (training only): a calibrator from fold models fits a model refitted on more rows")

    # 4. The test split: read only now, and only reported.
    X_test, y_test_series, test_ids = test if test is not None else load_split("test", config, final_evaluation=True)
    events.append("loaded test split (second read, after Milestone 5; nothing below changes the calibrator or the bands)")
    y_test = y_test_series.to_numpy()
    test_score = pipeline.predict_proba(X_test)[:, 1]
    test_probability = {settings.method: apply_calibration(calibrator, test_score)}
    test_probability.update({m: calibrate_with(m, comparison_fits[m], test_score) for m in settings.compare_methods})
    test_probability = {m: test_probability[m] for m in methods}

    method_rows, reliability_frames, band_frames, consistency = [], [], [], {}
    for split, y, score, probabilities in ((TRAIN, y_train, train_score, train_probability),
                                           (TEST, y_test, test_score, test_probability)):
        for method, probability in probabilities.items():
            method_rows.append({"split": split, "method": method,
                                **calibration_metrics(y, probability, bins, confidence)})
            reliability_frames.append(reliability_table(y, probability, bins, confidence)
                                      .assign(split=split, method=method))
        packaged = probabilities[settings.method]
        band_frames.append(risk_band_table(y, score, packaged, risk_bands, evaluated.threshold, confidence)
                           .assign(split=split))
        names = assign_risk_bands(score, packaged, risk_bands, evaluated.threshold)
        consistency[split] = band_consistency(score, names, risk_bands, evaluated.threshold)
    if any(c["disagreements"] > 0 for c in consistency.values()):
        raise CalibrationError(f"risk bands disagree with the threshold: {consistency}")
    events.append("test calibration, reliability and risk bands computed")

    first = ["split", "method"]
    reliability = pd.concat(reliability_frames, ignore_index=True)
    bands = pd.concat(band_frames, ignore_index=True)
    return CalibrationRun(
        config=config, model=evaluated, calibrator=calibrator, risk_bands=risk_bands,
        methods=pd.DataFrame(method_rows),
        reliability=reliability[first + [c for c in reliability.columns if c not in first]],
        bands=bands[["split"] + [c for c in bands.columns if c != "split"]],
        consistency=consistency, oof_check=oof_check, refit=refit,
        y_train=y_train, train_score=train_score, train_probability=train_probability,
        y_test=y_test, test_score=test_score, test_probability=test_probability,
        train_ids_sha256=ids_fingerprint(train_ids), test_ids_sha256=ids_fingerprint(test_ids),
        events=events,
    )


# --------------------------------------------------------------------------- figures


def plot_reliability(run: CalibrationRun) -> Figure:
    """Mean predicted probability against the observed churn rate, per equal-count bin; the diagonal is perfect."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    for ax, split in zip(axes, (TRAIN, TEST), strict=True):
        ax.plot([0, 1], [0, 1], color=GRID_COLOR, linewidth=2, zorder=0, label="Perfect calibration")
        for method in run.methods.loc[run.methods["split"] == split, "method"]:
            table = run.reliability[(run.reliability["split"] == split) & (run.reliability["method"] == method)]
            style = METHOD_STYLES[method]
            ece = run.methods.set_index(["split", "method"]).loc[(split, method), "ece"]
            kwargs = {"color": style["color"], "linestyle": style["linestyle"], "marker": style["marker"],
                      "linewidth": 2, "markersize": 6, "label": f"{METHOD_LABELS[method]} (ECE {ece:.3f})"}
            if method == run.config.calibration.method:
                ax.errorbar(table["mean_predicted"], table["observed_rate"],
                            yerr=[table["observed_rate"] - table["ci_low"], table["ci_high"] - table["observed_rate"]],
                            capsize=3, **kwargs)
            else:
                ax.plot(table["mean_predicted"], table["observed_rate"], **kwargs)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted churn probability in the bin")
        ax.set_title(f"{SPLIT_LABELS[split]} ({len(run.y_train if split == TRAIN else run.y_test):,} customers)")
        ax.legend(loc="upper left", fontsize=8.5)
    axes[0].set_ylabel("Observed churn rate in the bin")
    fig.suptitle(f"Reliability: {run.config.calibration.reliability_bins} equal-size bins "
                 "(error bars: 95% interval of the observed rate, packaged method)",
                 color=TEXT_PRIMARY, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_risk_bands(run: CalibrationRun) -> Figure:
    """Observed churn rate per band, training (cross-fitted) next to test, with each band's share of customers."""
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    names = [band["name"] for band in run.risk_bands]
    x = np.arange(len(names))
    width = 0.38
    colours = {TRAIN: "#b9a6f7", TEST: METHOD_STYLES[SIGMOID]["color"]}
    for offset, split in ((-width / 2, TRAIN), (width / 2, TEST)):
        table = run.bands[run.bands["split"] == split].set_index("band").loc[names]
        ax.bar(x + offset, table["churn_rate"], width, color=colours[split], label=SPLIT_LABELS[split],
               yerr=[table["churn_rate"] - table["ci_low"], table["ci_high"] - table["churn_rate"]],
               capsize=3, error_kw={"ecolor": TEXT_SECONDARY, "linewidth": 1})
        for xi, (rate, share, high) in enumerate(zip(table["churn_rate"], table["share"], table["ci_high"])):
            ax.text(xi + offset, high + 0.015, f"{rate:.0%}\n{share:.0%} of\ncustomers", ha="center", va="bottom",
                    fontsize=7.5, color=TEXT_PRIMARY)
    labels = []
    for i, band in enumerate(run.risk_bands):
        upper = run.risk_bands[i + 1]["from_probability"] if i + 1 < len(run.risk_bands) else 1.0
        labels.append(f"{band['name']}\n{band['from_probability']:.0%}–{upper:.0%}")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Observed churn rate (95% interval)")
    ax.set_title("Churn rate per risk band (bands fixed on training data)")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    return fig


def save_figures(run: CalibrationRun) -> dict[str, Path]:
    apply_style()
    paths = {}
    for key, build in (("reliability", plot_reliability), ("risk_bands", plot_risk_bands)):
        fig = build(run)
        paths[f"figure_{key}"] = save_figure(fig, FIGURE_NAMES[key], run.config.figures_dir)
        plt.close(fig)
    return paths


# --------------------------------------------------------------------------- outputs


def calibration_record(run: CalibrationRun) -> dict[str, Any]:
    config = run.config
    root = config.models_dir.parent
    model = run.model
    return _jsonable({
        "random_seed": config.random_seed,
        "order_of_operations": run.events,
        "model": {
            "name": model.name,
            "pipeline_sha256": model.pipeline_sha256,
            "threshold_setting": model.setting,
            "threshold": model.threshold,
            "evaluation_record": _relative(model.record_path, root),
            "evaluation_record_sha256": model.record_sha256,
        },
        "data": {
            "calibration": {"split": "train", "rows": int(len(run.y_train)), "churned": int(run.y_train.sum()),
                            "customer_ids_sha256": run.train_ids_sha256,
                            "scores": "out-of-fold predict_proba, recomputed as in the evaluation",
                            "out_of_fold_check": run.oof_check},
            "report": {"split": "test", "rows": int(len(run.y_test)), "churned": int(run.y_test.sum()),
                       "customer_ids_sha256": run.test_ids_sha256},
        },
        "settings": {
            "method": config.calibration.method,
            "compare_methods": list(config.calibration.compare_methods),
            "cross_fitting": f"stratified {config.calibration.cv.n_splits}-fold on the out-of-fold scores",
            "reliability_bins": config.calibration.reliability_bins,
            "interval": f"Wilson, {config.evaluation.bootstrap_confidence:.0%}",
        },
        "calibrator": run.calibrator,
        "risk_bands": run.risk_bands,
        "refit_check": {
            "description": ("training data only: in each outer fold, a calibrator fitted on inner out-of-fold "
                            "scores, applied to a model refitted on the outer training part, scored on the "
                            "outer held-out rows"),
            "tolerance": {"max_mean_gap": config.calibration.max_mean_gap,
                          "slope_range": list(config.calibration.slope_range)},
            **{k: v for k, v in run.refit.items() if k != "probability"},
        },
        "methods": run.methods.to_dict("records"),
        "risk_band_tables": run.bands.to_dict("records"),
        "band_threshold_consistency": run.consistency,
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    })


def save_calibration_outputs(run: CalibrationRun) -> dict[str, Path]:
    metrics_dir = run.config.reports_dir / METRICS_DIRNAME
    metrics_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "calibration_comparison": metrics_dir / "calibration_comparison.csv",
        "calibration_reliability": metrics_dir / "calibration_reliability.csv",
        "risk_bands": metrics_dir / "risk_bands.csv",
        "calibration_run": metrics_dir / CALIBRATION_RECORD,
    }
    run.methods.to_csv(paths["calibration_comparison"], index=False, float_format="%.6f", lineterminator="\n")
    run.reliability.to_csv(paths["calibration_reliability"], index=False, float_format="%.6f", lineterminator="\n")
    run.bands.to_csv(paths["risk_bands"], index=False, float_format="%.6f", lineterminator="\n")
    paths["calibration_run"].write_text(json.dumps(calibration_record(run), indent=2) + "\n", encoding="utf-8")
    paths.update(save_figures(run))
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    from src.models.calibration_report import write_calibration_report

    config = get_config()
    print("Fitting the calibrator and the risk bands on out-of-fold training scores, "
          "then reporting them once on the test split.", flush=True)
    run = run_calibration(config)
    paths = save_calibration_outputs(run)
    paths["report"] = write_calibration_report(run, paths)
    c = run.calibrator
    print(f"{run.model.name}: sigmoid slope {c['slope']:.4f}, intercept {c['intercept']:+.4f}")
    print(run.methods.set_index(["split", "method"])[["brier", "log_loss", "ece", "mean_predicted",
                                                      "observed_rate", "roc_auc"]].round(4).to_string())
    print(run.bands.set_index(["split", "band"])[["from_probability", "n", "share", "churn_rate"]]
          .round(4).to_string())
    for path in paths.values():
        print(f"  wrote {path.relative_to(config.models_dir.parent).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
