"""Final evaluation of the trained models on the held-out test split (Milestone 5).

The order of operations is the leakage guarantee:

1. Load the fitted pipelines saved by ``src.models.train`` (fitted on the
   training split only).
2. **Choose every threshold before the test split is opened.** For each model,
   out-of-fold probabilities on the training split (``cross_val_predict`` with
   an unfitted copy of the selected pipeline) give a threshold curve; the
   configured policy picks one threshold from it. The recall-target threshold is
   computed the same way.
3. Open the test split once with ``load_split("test", final_evaluation=True)``,
   score both models on the same rows, and compute the metrics at 0.5, at the
   selected threshold and at the recall-target threshold.
4. Bootstrap the test rows (same resamples for both models) to show the
   uncertainty of every metric and of the paired differences.
5. Apply the pre-declared decision rule from ``evaluation.decision``.

Nothing in steps 3-5 feeds back into a model, a threshold or the rule.

Run it with ``python -m src.models.evaluate`` (or ``python scripts/evaluate_models.py``).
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import ProjectConfig, get_config
from src.data.load_data import file_sha256
from src.data.prepare_data import ids_fingerprint, load_split
from src.models.train import make_cv
from src.visualization.eda import GRID_COLOR, TEXT_PRIMARY, TEXT_SECONDARY, apply_style, save_figure

# The six required metrics, in report order. Threshold-free metrics last.
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "average_precision": "PR-AUC (AP)",
}
THRESHOLD_FREE = frozenset({"roc_auc", "average_precision"})

# Threshold settings reported for every model.
DEFAULT = "default_0.5"
SELECTED = "selected"
RECALL_TARGET = "recall_target"
SETTINGS = (DEFAULT, SELECTED, RECALL_TARGET)

# Model identity colours (validated categorical pair, light surface): aqua and
# yellow, so they never collide with blue = Retained / orange = Churned used in
# the EDA. Each model also gets its own line style, so colour is never the only cue.
MODEL_STYLES = {
    "logistic_regression": {"color": "#00b894", "linestyle": "-", "marker": "o", "label": "Logistic Regression"},
    "random_forest": {"color": "#f2a600", "linestyle": "--", "marker": "s", "label": "Random Forest"},
}
FALLBACK_STYLE = {"color": "#666666", "linestyle": ":", "marker": "^"}

FIGURE_NAMES = {
    "confusion_matrix": "confusion_matrix",
    "roc_curve": "roc_curve",
    "precision_recall_curve": "precision_recall_curve",
    "threshold_analysis": "threshold_analysis",
}


def model_style(name: str) -> dict[str, Any]:
    return MODEL_STYLES.get(name, {**FALLBACK_STYLE, "label": name.replace("_", " ").title()})


# --------------------------------------------------------------------------- metrics


def classification_metrics(y_true: Sequence[int], proba: Sequence[float], threshold: float) -> dict[str, float]:
    """The six required metrics plus the confusion-matrix counts at one threshold.

    A row is predicted "churn" when its probability is ``>= threshold``.
    Precision is 0 (not an error) when nothing is predicted positive.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "average_precision": float(average_precision_score(y_true, proba)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "predicted_positive": int(tp + fp),
    }


def threshold_curve(y_true: Sequence[int], proba: Sequence[float], thresholds: Sequence[float]) -> pd.DataFrame:
    """Precision, recall, F1, accuracy and share flagged at each threshold."""
    y_true = np.asarray(y_true).astype(bool)
    proba = np.asarray(proba)
    positives = y_true.sum()
    rows = []
    for t in thresholds:
        pred = proba >= t
        tp = int((pred & y_true).sum())
        fp = int((pred & ~y_true).sum())
        fn = int(positives - tp)
        # Nothing flagged: precision is undefined (NaN, so plotted lines end there); F1 is 0.
        precision = tp / (tp + fp) if tp + fp else float("nan")
        recall = tp / positives if positives else 0.0
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        rows.append({
            "threshold": float(t), "precision": precision, "recall": recall, "f1": f1,
            "accuracy": float((pred == y_true).mean()), "flagged_share": float(pred.mean()),
            "tp": tp, "fp": fp, "fn": fn,
        })
    return pd.DataFrame(rows)


def select_threshold(curve: pd.DataFrame, policy: str, recall_target: float) -> float:
    """Pick a threshold from an out-of-fold curve.

    * ``max_f1``: the threshold with the highest F1 (the lowest one if tied).
    * ``recall_target``: the highest threshold whose recall still reaches the
      target, i.e. the fewest customers flagged for that catch rate. If no
      threshold reaches it, the lowest threshold in the grid.
    """
    if policy == "max_f1":
        return float(curve.loc[curve["f1"].idxmax(), "threshold"])
    if policy == "recall_target":
        reaching = curve[curve["recall"] >= recall_target]
        return float(reaching["threshold"].max() if len(reaching) else curve["threshold"].min())
    raise ValueError(f"unknown threshold policy {policy!r}")


def out_of_fold_probabilities(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, config: ProjectConfig
) -> np.ndarray:
    """Churn probability for every training row from a model that never saw that row.

    ``clone`` gives an *unfitted* copy with the selected hyperparameters, so each
    fold refits preprocessing and model on its own training rows.
    """
    cv = make_cv(config.evaluation.oof_cv, config.random_seed)
    proba = cross_val_predict(clone(pipeline), X, y, cv=cv, method="predict_proba",
                              n_jobs=config.training.n_jobs)
    return proba[:, 1]


# --------------------------------------------------------------------------- baselines


BASELINE_DESCRIPTIONS = {
    "majority_class": "predicts the training churn rate for every customer (no skill)",
    "contract_only": "logistic regression on the one-hot Contract column alone (churn rate per contract type)",
}


def build_baseline(name: str, random_seed: int) -> BaseEstimator:
    """An unfitted reference model. Baselines are reported, never recommended."""
    if name == "majority_class":
        return DummyClassifier(strategy="prior")
    if name == "contract_only":
        select = ColumnTransformer([("contract", OneHotEncoder(handle_unknown="ignore"), ["Contract"])],
                                   remainder="drop")
        return Pipeline([("preprocess", select), ("model", LogisticRegression(random_state=random_seed))])
    raise ValueError(f"unknown baseline {name!r}; known: {sorted(BASELINE_DESCRIPTIONS)}")


def ranking_metrics(y_true: Sequence[int], score: Sequence[float]) -> dict[str, float]:
    return {"roc_auc": float(roc_auc_score(y_true, score)),
            "average_precision": float(average_precision_score(y_true, score))}


# --------------------------------------------------------------------------- bootstrap


def bootstrap_metrics(
    y_true: Sequence[int],
    probas: Mapping[str, np.ndarray],
    thresholds: Mapping[str, float],
    n_resamples: int,
    confidence: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Percentile intervals per model, and for the paired differences between models.

    Every resample draws the same row indices for all models, so a difference is
    measured on identical customers. Resamples with a single class are skipped
    (ROC-AUC is undefined there).
    """
    y_true = np.asarray(y_true)
    names = list(probas)
    rng = np.random.default_rng(random_seed)
    n = len(y_true)
    samples: dict[str, list[dict[str, float]]] = {name: [] for name in names}
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        for name in names:
            m = classification_metrics(y_true[idx], probas[name][idx], thresholds[name])
            samples[name].append({k: m[k] for k in METRICS})

    alpha = (1 - confidence) / 2
    frames = {name: pd.DataFrame(rows) for name, rows in samples.items()}
    ci_rows = []
    for name, frame in frames.items():
        for metric in METRICS:
            ci_rows.append({
                "model": name, "metric": metric,
                "ci_low": float(frame[metric].quantile(alpha)), "ci_high": float(frame[metric].quantile(1 - alpha)),
                "n_resamples": len(frame),
            })
    paired_rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for metric in METRICS:
                diff = frames[a][metric] - frames[b][metric]
                paired_rows.append({
                    "model_a": a, "model_b": b, "metric": metric,
                    "mean_difference": float(diff.mean()),
                    "ci_low": float(diff.quantile(alpha)), "ci_high": float(diff.quantile(1 - alpha)),
                    "share_a_higher": float((diff > 0).mean()),
                    "n_resamples": len(diff),
                })
    return pd.DataFrame(ci_rows), pd.DataFrame(paired_rows)


# --------------------------------------------------------------------------- decision


@dataclass(frozen=True)
class Decision:
    recommended: str
    primary_metric: str
    clear_difference: bool
    reason: str


def decide(paired: pd.DataFrame, test_metrics: Mapping[str, Mapping[str, float]],
           primary_metric: str, preferred: str) -> Decision:
    """The pre-declared rule: a clear primary-metric difference wins, otherwise the preferred model.

    "Clear" means the paired bootstrap interval of the difference excludes zero.
    """
    rows = paired[paired["metric"] == primary_metric]
    if len(rows) != 1:
        return Decision(preferred, primary_metric, False,
                        "only one model evaluated" if rows.empty else "more than two models: no pairwise rule")
    row = rows.iloc[0]
    label = METRIC_LABELS[primary_metric]
    a, b = row["model_a"], row["model_b"]
    if row["ci_low"] > 0 or row["ci_high"] < 0:
        winner = a if row["ci_low"] > 0 else b
        return Decision(winner, primary_metric, True,
                        f"{label} of `{winner}` is higher and the paired {label} interval "
                        f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] excludes zero")
    return Decision(preferred, primary_metric, False,
                    f"the paired {label} interval [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] contains zero, "
                    f"so the test set cannot separate the models ({label}: "
                    f"{a} {test_metrics[a][primary_metric]:.4f}, {b} {test_metrics[b][primary_metric]:.4f}); "
                    f"the pre-declared tie rule prefers `{preferred}`")


# --------------------------------------------------------------------------- the run


@dataclass
class ModelEvaluation:
    name: str
    thresholds: dict[str, float]                 # setting -> threshold (chosen from OOF / fixed 0.5)
    oof_curve: pd.DataFrame                      # training out-of-fold threshold curve
    oof_metrics: dict[str, dict[str, float]]     # setting -> OOF metrics at that threshold
    test_proba: np.ndarray
    test_metrics: dict[str, dict[str, float]]    # setting -> test metrics
    classification_reports: dict[str, str]       # setting -> sklearn text report on test


@dataclass
class EvaluationRun:
    config: ProjectConfig
    models: dict[str, ModelEvaluation]
    y_test: pd.Series
    monthly_charges_test: pd.Series
    n_train_rows: int
    test_ids_sha256: str
    comparison: pd.DataFrame
    bootstrap_ci: pd.DataFrame
    paired: pd.DataFrame
    decision: Decision
    events: list[str] = field(default_factory=list)   # order of operations, for the audit trail
    # Threshold-free scores of the baselines and the evaluated models, out of fold on training and on test.
    baselines: pd.DataFrame = field(default_factory=pd.DataFrame)
    # SHA-256 of each evaluated pipeline file (None when the pipeline was passed in memory).
    pipeline_sha256: dict[str, str | None] = field(default_factory=dict)


def model_path(config: ProjectConfig, name: str) -> Path:
    return config.models_dir / f"{name}.joblib"


def load_models(config: ProjectConfig, names: Sequence[str] | None = None) -> dict[str, Pipeline]:
    names = names or config.evaluation.models
    models = {}
    for name in names:
        path = model_path(config, name)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python scripts/train_models.py` first.")
        models[name] = joblib.load(path)
    return models


def run_evaluation(
    config: ProjectConfig | None = None,
    models: Mapping[str, Pipeline] | None = None,
    train: tuple[pd.DataFrame, pd.Series] | None = None,
    test: tuple[pd.DataFrame, pd.Series, pd.Series] | None = None,
) -> EvaluationRun:
    """Thresholds from the training split first, then one pass over the test split.

    ``models``, ``train`` and ``test`` default to the saved pipelines and the
    frozen splits; tests pass small frames instead. When ``test`` is not given,
    the test split is loaded only after every threshold is fixed.
    """
    config = config or get_config()
    evaluation = config.evaluation
    events: list[str] = []
    if models is None:
        # Pin exactly which files are evaluated (hashed before loading); packaging refuses any other file.
        names = list(evaluation.models)
        pipeline_sha256 = {name: file_sha256(model_path(config, name)) if model_path(config, name).exists() else None
                           for name in names}
        models = load_models(config, names)
    else:
        models = dict(models)
        pipeline_sha256 = dict.fromkeys(models)
    if train is None:
        X_train, y_train, _ = load_split("train", config)
    else:
        X_train, y_train = train
    events.append("loaded training split")

    # 1. Thresholds, from training data only.
    thresholds: dict[str, dict[str, float]] = {}
    oof_curves: dict[str, pd.DataFrame] = {}
    oof_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for name, pipeline in models.items():
        oof = out_of_fold_probabilities(pipeline, X_train, y_train, config)
        curve = threshold_curve(y_train, oof, evaluation.threshold_grid)
        thresholds[name] = {
            DEFAULT: 0.5,
            SELECTED: select_threshold(curve, evaluation.threshold_policy, evaluation.recall_target),
            RECALL_TARGET: select_threshold(curve, "recall_target", evaluation.recall_target),
        }
        oof_curves[name] = curve
        oof_metrics[name] = {s: classification_metrics(y_train, oof, t) for s, t in thresholds[name].items()}
    events.append("thresholds fixed from out-of-fold training predictions")

    # Baselines, fitted on the training split only (out of fold for the training score).
    baseline_models: dict[str, BaseEstimator] = {}
    baseline_rows: list[dict[str, Any]] = []
    for name in evaluation.baselines:
        estimator = build_baseline(name, config.random_seed)
        oof = out_of_fold_probabilities(estimator, X_train, y_train, config)
        baseline_models[name] = clone(estimator).fit(X_train, y_train)
        baseline_rows.append({"model": name, "kind": "baseline", "split": "train_out_of_fold",
                              **ranking_metrics(y_train, oof)})
    for name in oof_curves:
        baseline_rows.append({"model": name, "kind": "evaluated", "split": "train_out_of_fold",
                              "roc_auc": oof_metrics[name][DEFAULT]["roc_auc"],
                              "average_precision": oof_metrics[name][DEFAULT]["average_precision"]})

    # 2. The test split, once.
    if test is None:
        X_test, y_test, test_ids = load_split("test", config, final_evaluation=True)
    else:
        X_test, y_test, test_ids = test
    events.append("loaded test split")

    results: dict[str, ModelEvaluation] = {}
    comparison_rows = []
    for name, pipeline in models.items():
        proba = pipeline.predict_proba(X_test)[:, 1]
        metrics = {s: classification_metrics(y_test, proba, t) for s, t in thresholds[name].items()}
        reports = {
            s: classification_report(y_test, (proba >= t).astype(int), labels=[0, 1],
                                     target_names=["Retained (0)", "Churned (1)"], digits=4, zero_division=0)
            for s, t in thresholds[name].items()
        }
        results[name] = ModelEvaluation(name, thresholds[name], oof_curves[name], oof_metrics[name],
                                        proba, metrics, reports)
        for setting, m in metrics.items():
            comparison_rows.append({"model": name, "threshold_setting": setting, **m})
    comparison = pd.DataFrame(comparison_rows)

    for name, estimator in baseline_models.items():
        baseline_rows.append({"model": name, "kind": "baseline", "split": "test",
                              **ranking_metrics(y_test, estimator.predict_proba(X_test)[:, 1])})
    for name, r in results.items():
        baseline_rows.append({"model": name, "kind": "evaluated", "split": "test",
                              "roc_auc": r.test_metrics[DEFAULT]["roc_auc"],
                              "average_precision": r.test_metrics[DEFAULT]["average_precision"]})

    probas = {name: r.test_proba for name, r in results.items()}
    selected = {name: r.thresholds[SELECTED] for name, r in results.items()}
    bootstrap_ci, paired = bootstrap_metrics(
        y_test, probas, selected, evaluation.bootstrap_resamples, evaluation.bootstrap_confidence, config.random_seed
    )
    decision = decide(paired, {n: r.test_metrics[SELECTED] for n, r in results.items()},
                      evaluation.primary_metric, evaluation.prefer_when_no_clear_difference)
    events.append("test metrics, bootstrap and decision computed")

    return EvaluationRun(
        config=config,
        models=results,
        y_test=y_test,
        monthly_charges_test=X_test["MonthlyCharges"] if "MonthlyCharges" in X_test else pd.Series(dtype=float),
        n_train_rows=len(X_train),
        test_ids_sha256=ids_fingerprint(test_ids),
        comparison=comparison,
        bootstrap_ci=bootstrap_ci,
        paired=paired,
        decision=decision,
        events=events,
        pipeline_sha256=pipeline_sha256,
        baselines=pd.DataFrame(baseline_rows, columns=["model", "kind", "split", "roc_auc", "average_precision"]),
    )


# --------------------------------------------------------------------------- figures


def plot_confusion_matrices(run: EvaluationRun, setting: str = SELECTED) -> Figure:
    """One panel per model at the given threshold: counts and share of each actual class."""
    names = list(run.models)
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.6), squeeze=False)
    labels = ["Retained", "Churned"]
    cell_names = [["True negative", "False positive"], ["False negative", "True positive"]]
    for ax, name in zip(axes[0], names, strict=True):
        m = run.models[name].test_metrics[setting]
        matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        row_share = matrix / matrix.sum(axis=1, keepdims=True)
        style = model_style(name)
        cmap = LinearSegmentedColormap.from_list(name, ["#ffffff", style["color"]])
        ax.imshow(row_share, cmap=cmap, vmin=0, vmax=1)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i - 0.12, f"{matrix[i, j]:,}", ha="center", va="center",
                        fontsize=16, fontweight="bold", color=TEXT_PRIMARY)
                ax.text(j, i + 0.14, f"{row_share[i, j]:.1%} of actual {labels[i].lower()}",
                        ha="center", va="center", fontsize=8.5, color=TEXT_PRIMARY)
                ax.text(j, i + 0.32, cell_names[i][j], ha="center", va="center", fontsize=8, color=TEXT_SECONDARY)
        ax.set_xticks([0, 1], [f"Predicted {lab.lower()}" for lab in labels])
        ax.set_yticks([0, 1], [f"Actual {lab.lower()}" for lab in labels])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{style['label']} (threshold {m['threshold']:.2f})")
    fig.suptitle(f"Confusion matrices on the test set ({len(run.y_test):,} customers)",
                 color=TEXT_PRIMARY, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def _mark_operating_points(ax, points: Mapping[str, tuple[float, float, float]]) -> None:
    """``points``: model -> (x, y, threshold). Ringed markers, labelled with the threshold.

    Labels alternate below-right / above-left so two nearby points do not collide.
    """
    offsets = [(10, -16), (-62, 10)]
    for i, (name, (x, y, threshold)) in enumerate(points.items()):
        style = model_style(name)
        ax.plot(x, y, marker=style["marker"], markersize=9, color=style["color"],
                markeredgecolor="white", markeredgewidth=2, linestyle="none", zorder=5)
        ax.annotate(f"t = {threshold:.2f}", (x, y), xytext=offsets[i % len(offsets)],
                    textcoords="offset points", fontsize=8.5, color=TEXT_SECONDARY,
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.9})


def plot_roc_curves(run: EvaluationRun) -> Figure:
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.plot([0, 1], [0, 1], color=TEXT_SECONDARY, linestyle=":", linewidth=1.2, label="Chance (AUC 0.500)")
    for name, result in run.models.items():
        fpr, tpr, _ = roc_curve(run.y_test, result.test_proba)
        style = model_style(name)
        auc = result.test_metrics[SELECTED]["roc_auc"]
        ax.plot(fpr, tpr, color=style["color"], linestyle=style["linestyle"], linewidth=2,
                label=f"{style['label']} (AUC {auc:.3f})")
    _mark_operating_points(ax, {  # operating points sit on (FPR, recall)
        name: (m["fp"] / (m["fp"] + m["tn"]), m["recall"], m["threshold"])
        for name, m in ((n, r.test_metrics[SELECTED]) for n, r in run.models.items())
    })
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate (retained customers flagged)")
    ax.set_ylabel("True positive rate / recall (churners caught)")
    ax.set_title("ROC curve, test set")
    ax.legend(loc="lower right", title="Markers: selected threshold", title_fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_precision_recall_curves(run: EvaluationRun) -> Figure:
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    prevalence = float(np.mean(run.y_test))
    ax.axhline(prevalence, color=TEXT_SECONDARY, linestyle=":", linewidth=1.2,
               label=f"No skill: churn rate ({prevalence:.3f})")
    for name, result in run.models.items():
        precision, recall, _ = precision_recall_curve(run.y_test, result.test_proba)
        style = model_style(name)
        ap = result.test_metrics[SELECTED]["average_precision"]
        ax.plot(recall, precision, color=style["color"], linestyle=style["linestyle"], linewidth=2,
                label=f"{style['label']} (AP {ap:.3f})")
    _mark_operating_points(ax, {
        name: (r.test_metrics[SELECTED]["recall"], r.test_metrics[SELECTED]["precision"], r.thresholds[SELECTED])
        for name, r in run.models.items()
    })
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Recall (share of churners caught)")
    ax.set_ylabel("Precision (share of flagged customers who churn)")
    ax.set_title("Precision-recall curve, test set")
    ax.legend(loc="upper right", title="Markers: selected threshold", title_fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_threshold_analysis(run: EvaluationRun) -> Figure:
    """Out-of-fold (training) precision, recall and F1 against the threshold, one panel per metric."""
    metrics = ("precision", "recall", "f1")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharey=True)
    for ax, metric in zip(axes, metrics, strict=True):
        for name, result in run.models.items():
            style = model_style(name)
            curve = result.oof_curve
            ax.plot(curve["threshold"], curve[metric], color=style["color"], linestyle=style["linestyle"],
                    linewidth=2, label=style["label"])
            t = result.thresholds[SELECTED]
            ax.axvline(t, color=style["color"], linestyle=style["linestyle"], linewidth=1, alpha=0.7)
        ax.axvline(0.5, color=GRID_COLOR, linewidth=1.5, zorder=0)
        ax.text(0.505, 0.02, "0.5", color=TEXT_SECONDARY, fontsize=8.5)
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("Threshold (predict churn if probability ≥ threshold)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Out-of-fold score on the training split")
    axes[0].legend(loc="lower left", title="Vertical lines: selected thresholds", title_fontsize=8.5)
    fig.suptitle("Threshold analysis from out-of-fold training predictions (the test set is not used here)",
                 color=TEXT_PRIMARY, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def save_figures(run: EvaluationRun) -> dict[str, Path]:
    apply_style()
    figures_dir = run.config.figures_dir
    builders = {
        "confusion_matrix": plot_confusion_matrices,
        "roc_curve": plot_roc_curves,
        "precision_recall_curve": plot_precision_recall_curves,
        "threshold_analysis": plot_threshold_analysis,
    }
    paths = {}
    for key, build in builders.items():
        fig = build(run)
        paths[f"figure_{key}"] = save_figure(fig, FIGURE_NAMES[key], figures_dir)
        plt.close(fig)
    return paths


# --------------------------------------------------------------------------- outputs


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    return value


def evaluation_record(run: EvaluationRun) -> dict[str, Any]:
    config = run.config
    evaluation = config.evaluation
    return _jsonable({
        "random_seed": config.random_seed,
        "order_of_operations": run.events,
        "data": {
            "threshold_selection": {"split": "train", "rows": run.n_train_rows,
                                    "method": f"out-of-fold predict_proba, stratified {evaluation.oof_cv.n_splits}-fold"},
            "evaluation": {"split": "test", "rows": int(len(run.y_test)), "churned": int(run.y_test.sum()),
                           "customer_ids_sha256": run.test_ids_sha256},
        },
        "threshold_policy": evaluation.threshold_policy,
        "recall_target": evaluation.recall_target,
        "threshold_grid": [evaluation.threshold_grid[0], evaluation.threshold_grid[-1],
                           round(evaluation.threshold_grid[1] - evaluation.threshold_grid[0], 6)],
        "bootstrap": {"n_resamples": evaluation.bootstrap_resamples, "confidence": evaluation.bootstrap_confidence},
        "models": {
            name: {
                "pipeline_sha256": run.pipeline_sha256.get(name),
                "thresholds": r.thresholds,
                "oof_metrics": r.oof_metrics,
                "test_metrics": r.test_metrics,
            }
            for name, r in run.models.items()
        },
        "baselines": {
            "description": {name: BASELINE_DESCRIPTIONS[name] for name in evaluation.baselines},
            "scores": run.baselines.to_dict("records"),
        },
        "decision": {
            "rule": {"primary_metric": evaluation.primary_metric,
                     "prefer_when_no_clear_difference": evaluation.prefer_when_no_clear_difference},
            "recommended": run.decision.recommended,
            "clear_difference": run.decision.clear_difference,
            "reason": run.decision.reason,
        },
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    })


def save_evaluation_outputs(run: EvaluationRun) -> dict[str, Path]:
    config = run.config
    metrics_dir = config.reports_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    paths["model_comparison"] = metrics_dir / "model_comparison.csv"
    run.comparison.to_csv(paths["model_comparison"], index=False, float_format="%.6f")
    paths["test_bootstrap_ci"] = metrics_dir / "test_bootstrap_ci.csv"
    run.bootstrap_ci.to_csv(paths["test_bootstrap_ci"], index=False, float_format="%.6f")
    if not run.paired.empty:
        paths["test_paired_differences"] = metrics_dir / "test_paired_differences.csv"
        run.paired.to_csv(paths["test_paired_differences"], index=False, float_format="%.6f")
    if not run.baselines.empty:
        paths["baseline_comparison"] = metrics_dir / "baseline_comparison.csv"
        run.baselines.to_csv(paths["baseline_comparison"], index=False, float_format="%.6f")
    paths["oof_threshold_curves"] = metrics_dir / "oof_threshold_curves.csv"
    pd.concat([r.oof_curve.assign(model=name) for name, r in run.models.items()], ignore_index=True)[
        ["model", "threshold", "precision", "recall", "f1", "accuracy", "flagged_share", "tp", "fp", "fn"]
    ].to_csv(paths["oof_threshold_curves"], index=False, float_format="%.6f")
    paths["evaluation_run"] = metrics_dir / "evaluation_run.json"
    paths["evaluation_run"].write_text(json.dumps(evaluation_record(run), indent=2) + "\n", encoding="utf-8")
    paths.update(save_figures(run))
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    from src.models.evaluation_report import write_evaluation_report

    config = get_config()
    print("Choosing thresholds from out-of-fold training predictions, then evaluating once on the test split.",
          flush=True)
    run = run_evaluation(config)
    paths = save_evaluation_outputs(run)
    paths["report"] = write_evaluation_report(run, paths)
    table = run.comparison.set_index(["model", "threshold_setting"])[["threshold", *METRICS, "tp", "fp", "fn"]]
    print(table.round(4).to_string())
    print(f"Recommended: {run.decision.recommended} ({run.decision.reason})")
    for path in paths.values():
        print(f"  wrote {path.relative_to(config.models_dir.parent).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
