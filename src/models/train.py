"""Train, select and compare the churn models on the training split only.

The workflow (``run_training``):

1. Load the frozen training split with ``load_split("train")``. The test split
   is never read here: it is reserved for the single final evaluation in
   Milestone 5.
2. For each model in ``training.models`` build one pipeline per candidate:
   ``build_feature_pipeline`` (with or without the engineering step) followed
   by the estimator. Every learned statistic is therefore fitted inside each
   cross-validation fold, on that fold's training rows only.
3. **Selection** (``search_cv``): score every candidate on the same stratified
   folds and pick one per model with ``select_candidate`` (best mean of the
   selection metric, ties within one standard error broken by the
   tie-breaker metric).
4. **Comparison** (``comparison_cv``): re-score each selected candidate on
   repeated stratified folds that are identical for every model, so the
   per-fold scores can be paired.
5. Fit each selected pipeline on the whole training split and save it, with
   the search tables, fold scores and the full training configuration.

The deployable artifact (Milestone 6) is built in ``src/models/persistence.py``;
``python -m src.models.train --package`` is kept as a shortcut to it.

Every source of randomness (fold assignment, the forest's bootstrap and
feature sampling, the solver) uses ``project.random_seed``, so a re-run gives
the same folds, the same scores and the same fitted models.

Run it with ``python -m src.models.train`` (or ``python scripts/train_models.py``).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from scipy import stats
from sklearn.pipeline import Pipeline

from src.config import CVConfig, ModelSpec, ProjectConfig, get_config
from src.data.prepare_data import MANIFEST_FILE, ids_fingerprint, load_split
from src.features.preprocessing import build_feature_pipeline

ESTIMATORS: dict[str, type[BaseEstimator]] = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
}

METRICS_DIRNAME = "metrics"


# --------------------------------------------------------------------------- candidates


@dataclass(frozen=True)
class Candidate:
    """One configuration of a model: the feature-pipeline variant plus estimator params."""

    model: str
    engineer_features: bool
    params: Mapping[str, Any]

    @property
    def key(self) -> str:
        parts = [f"engineer_features={self.engineer_features}"]
        parts += [f"{k}={v}" for k, v in self.params.items()]
        return f"{self.model}[" + ", ".join(parts) + "]"


def candidate_grid(spec: ModelSpec) -> list[Candidate]:
    """Every combination of ``engineer_features`` and the ``search`` values, in config order."""
    names = list(spec.search)
    candidates = []
    for engineer in spec.engineer_features:
        for values in itertools.product(*(spec.search[n] for n in names)):
            params = {**spec.params, **dict(zip(names, values, strict=True))}
            candidates.append(Candidate(spec.name, engineer, params))
    return candidates


def build_estimator(estimator: str, params: Mapping[str, Any], random_seed: int) -> BaseEstimator:
    if estimator not in ESTIMATORS:
        raise ValueError(f"unknown estimator {estimator!r}; known: {sorted(ESTIMATORS)}")
    return ESTIMATORS[estimator](**params, random_state=random_seed)


def build_model_pipeline(spec: ModelSpec, candidate: Candidate, config: ProjectConfig) -> Pipeline:
    """Unfitted ``[engineer] -> preprocess -> model`` pipeline for one candidate."""
    features = build_feature_pipeline(config, engineer_features=candidate.engineer_features)
    model = build_estimator(spec.estimator, candidate.params, config.random_seed)
    return Pipeline(features.steps + [("model", model)])


# --------------------------------------------------------------------------- cross-validation


def make_cv(cv: CVConfig, random_seed: int) -> StratifiedKFold | RepeatedStratifiedKFold:
    """Stratified (and optionally repeated) K-fold, shuffled with the project seed."""
    if cv.n_repeats == 1:
        return StratifiedKFold(n_splits=cv.n_splits, shuffle=True, random_state=random_seed)
    return RepeatedStratifiedKFold(n_splits=cv.n_splits, n_repeats=cv.n_repeats, random_state=random_seed)


def _fit_and_score(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    train_index: np.ndarray,
    test_index: np.ndarray,
    scoring: Sequence[str],
) -> dict[str, Any]:
    """Fit on one fold's training rows, score on its validation rows."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        pipeline.fit(X.iloc[train_index], y.iloc[train_index])
        fit_time = perf_counter() - start
    X_val, y_val = X.iloc[test_index], y.iloc[test_index]
    scores = {name: float(get_scorer(name)(pipeline, X_val, y_val)) for name in scoring}
    scores["fit_time"] = fit_time
    scores["convergence_warnings"] = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    return scores


def cross_validate_pipelines(
    pipelines: Mapping[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    cv: CVConfig,
    scoring: Sequence[str],
    random_seed: int,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Score every pipeline on the *same* folds; one row per (pipeline, fold).

    All (pipeline, fold) fits run in one parallel pool. Each fit gets a fresh
    clone, and the results come back in submission order, so the table does
    not depend on ``n_jobs``.
    """
    folds = list(make_cv(cv, random_seed).split(X, y))
    jobs = [(key, i, train, test) for key in pipelines for i, (train, test) in enumerate(folds)]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_and_score)(clone(pipelines[key]), X, y, train, test, scoring)
        for key, _, train, test in jobs
    )
    rows = [
        {"candidate": key, "fold": i, "repeat": i // cv.n_splits, **result}
        for (key, i, _, _), result in zip(jobs, results, strict=True)
    ]
    return pd.DataFrame(rows)


def summarise_folds(fold_scores: pd.DataFrame, scoring: Sequence[str]) -> pd.DataFrame:
    """Mean and standard deviation (across folds) of every metric, per candidate."""
    grouped = fold_scores.groupby("candidate", sort=False)
    summary = pd.DataFrame(index=pd.Index(grouped.size().index, name="candidate"))
    for metric in scoring:
        summary[f"mean_{metric}"] = grouped[metric].mean()
        summary[f"std_{metric}"] = grouped[metric].std(ddof=1)
    summary["mean_fit_time"] = grouped["fit_time"].mean()
    summary["convergence_warnings"] = grouped["convergence_warnings"].sum()
    summary["n_folds"] = grouped.size()
    return summary


# --------------------------------------------------------------------------- selection


@dataclass(frozen=True)
class Selection:
    metric: str
    tie_breaker: str
    best_candidate: str       # highest mean selection metric
    best_mean: float
    standard_error: float     # of the best candidate's mean
    tied_candidates: tuple[str, ...]
    selected_candidate: str   # the tie-breaker's choice among the tied ones


def select_candidate(summary: pd.DataFrame, metric: str, tie_breaker: str) -> Selection:
    """One-standard-error rule.

    The candidate with the highest mean ``metric`` sets a bar of
    ``best mean - its standard error``. Every candidate at or above the bar is
    treated as tied, because the folds cannot tell them apart. Among those, the
    highest mean ``tie_breaker`` wins. A remaining exact tie goes to the
    earliest candidate in the grid (the table's order), so the choice is
    deterministic.
    """
    means = summary[f"mean_{metric}"]
    best = means.idxmax()
    se = float(summary.loc[best, f"std_{metric}"] / math.sqrt(summary.loc[best, "n_folds"]))
    bar = float(means[best]) - se
    tied = summary.index[means >= bar - 1e-12]
    selected = summary.loc[tied, f"mean_{tie_breaker}"].idxmax()
    return Selection(
        metric=metric,
        tie_breaker=tie_breaker,
        best_candidate=str(best),
        best_mean=float(means[best]),
        standard_error=se,
        tied_candidates=tuple(map(str, tied)),
        selected_candidate=str(selected),
    )


# --------------------------------------------------------------------------- comparison


def corrected_resampled_t_test(differences: Sequence[float], test_train_ratio: float) -> tuple[float, float]:
    """Nadeau and Bengio's corrected resampled t-test for paired differences over CV folds.

    Folds of (repeated) k-fold CV share training rows, so the naive t-test is far
    too confident. The correction inflates the variance by the test/train size
    ratio: ``var = (1/J + n_test/n_train) * s^2`` over ``J`` folds, with ``J - 1``
    degrees of freedom. For k-fold CV ``n_test/n_train = 1/(k - 1)``.
    Returns ``(t, two-sided p)``; both are NaN when every difference is identical.
    """
    diff = np.asarray(differences, dtype=float)
    n = len(diff)
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    if n < 2 or sd == 0.0:
        return float("nan"), float("nan")
    t = float(diff.mean() / math.sqrt((1.0 / n + test_train_ratio) * sd**2))
    return t, float(2 * stats.t.sf(abs(t), df=n - 1))


def paired_differences(fold_scores: pd.DataFrame, model_a: str, model_b: str, scoring: Sequence[str],
                       test_train_ratio: float | None = None) -> pd.DataFrame:
    """Per-metric ``a - b`` over identical folds: mean, SD, and how often ``a`` was higher.

    The folds of repeated CV share training rows, so they are not independent and
    the fold count is evidence of consistency, not a significance test. With
    ``test_train_ratio`` (``1/(k-1)`` for k-fold CV) the corrected resampled
    t-test (:func:`corrected_resampled_t_test`) is added.
    """
    scores = fold_scores.pivot(index="fold", columns="model", values=list(scoring))
    rows = []
    for metric in scoring:
        diff = scores[(metric, model_a)] - scores[(metric, model_b)]
        rows.append({
            "metric": metric,
            "model_a": model_a,
            "model_b": model_b,
            "mean_a": float(scores[(metric, model_a)].mean()),
            "mean_b": float(scores[(metric, model_b)].mean()),
            "mean_difference": float(diff.mean()),
            "std_difference": float(diff.std(ddof=1)),
            "folds_a_higher": int((diff > 0).sum()),
            "folds_b_higher": int((diff < 0).sum()),
            "n_folds": int(len(diff)),
        })
        if test_train_ratio is not None:
            rows[-1]["corrected_t"], rows[-1]["corrected_p_value"] = corrected_resampled_t_test(
                diff.to_numpy(), test_train_ratio)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the whole run


@dataclass
class TrainedModel:
    spec: ModelSpec
    candidate: Candidate
    selection: Selection
    search_summary: pd.DataFrame          # one row per candidate (search_cv)
    pipeline: Pipeline                    # fitted on the whole training split
    train_roc_auc: float                  # in-sample; compare with CV to gauge overfitting
    n_model_features: int


@dataclass
class TrainingRun:
    config: ProjectConfig
    n_train_rows: int
    train_churn_rate: float
    train_ids_sha256: str
    models: dict[str, TrainedModel]
    comparison_folds: pd.DataFrame        # one row per (model, fold) on comparison_cv
    comparison_summary: pd.DataFrame
    paired: pd.DataFrame = field(default_factory=pd.DataFrame)


def search_model(spec: ModelSpec, X: pd.DataFrame, y: pd.Series, config: ProjectConfig) -> tuple[pd.DataFrame, Selection, dict[str, Candidate]]:
    """Score every candidate of one model on ``search_cv`` and select one."""
    training = config.training
    candidates = {c.key: c for c in candidate_grid(spec)}
    pipelines = {key: build_model_pipeline(spec, c, config) for key, c in candidates.items()}
    folds = cross_validate_pipelines(
        pipelines, X, y, training.search_cv, training.scoring, config.random_seed, training.n_jobs
    )
    summary = summarise_folds(folds, training.scoring)
    params = pd.DataFrame(
        [{"engineer_features": c.engineer_features, **{k: c.params[k] for k in spec.search}} for c in candidates.values()],
        index=pd.Index(list(candidates), name="candidate"),
        dtype=object,  # keep None and ints as written, not NaN and floats
    )
    summary = params.join(summary)
    summary.insert(0, f"rank_{training.selection_metric}",
                   summary[f"mean_{training.selection_metric}"].rank(ascending=False, method="min").astype(int))
    selection = select_candidate(summary, training.selection_metric, training.tie_breaker)
    summary.insert(1, "selected", summary.index == selection.selected_candidate)
    return summary, selection, candidates


def run_training(config: ProjectConfig | None = None, X: pd.DataFrame | None = None,
                 y: pd.Series | None = None, ids: pd.Series | None = None) -> TrainingRun:
    """Select, compare and fit every configured model on the training split.

    ``X``/``y``/``ids`` default to ``load_split("train")``; tests pass small
    frames instead. There is deliberately no way to pass the test split.
    """
    config = config or get_config()
    if X is None or y is None:
        X, y, ids = load_split("train", config)
    training = config.training

    models: dict[str, TrainedModel] = {}
    selected_pipelines: dict[str, Pipeline] = {}
    for spec in training.models:
        summary, selection, candidates = search_model(spec, X, y, config)
        candidate = candidates[selection.selected_candidate]
        pipeline = build_model_pipeline(spec, candidate, config)
        selected_pipelines[spec.name] = pipeline
        fitted = clone(pipeline).fit(X, y)
        models[spec.name] = TrainedModel(
            spec=spec,
            candidate=candidate,
            selection=selection,
            search_summary=summary,
            pipeline=fitted,
            train_roc_auc=float(roc_auc_score(y, fitted.predict_proba(X)[:, 1])),
            n_model_features=int(fitted[:-1].transform(X.iloc[:1]).shape[1]),
        )

    comparison = cross_validate_pipelines(
        selected_pipelines, X, y, training.comparison_cv, training.scoring, config.random_seed, training.n_jobs
    ).rename(columns={"candidate": "model"})
    comparison_summary = summarise_folds(comparison.rename(columns={"model": "candidate"}), training.scoring)
    comparison_summary.index.name = "model"

    names = list(models)
    paired = pd.concat(
        [paired_differences(comparison, a, b, training.scoring,
                            test_train_ratio=1.0 / (training.comparison_cv.n_splits - 1))
         for a, b in itertools.combinations(names, 2)],
        ignore_index=True,
    ) if len(names) > 1 else pd.DataFrame()

    return TrainingRun(
        config=config,
        n_train_rows=len(X),
        train_churn_rate=float(y.mean()),
        train_ids_sha256=ids_fingerprint(ids) if ids is not None else "",
        models=models,
        comparison_folds=comparison,
        comparison_summary=comparison_summary,
        paired=paired,
    )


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


def run_record(run: TrainingRun, model_paths: Mapping[str, Path] | None = None) -> dict[str, Any]:
    """Everything needed to reproduce and audit the run, as plain JSON data."""
    config = run.config
    training = config.training
    root = config.models_dir.parent
    manifest_path = config.processed_data_dir / MANIFEST_FILE
    record: dict[str, Any] = {
        "random_seed": config.random_seed,
        "data": {
            "split": "train",
            "test_split_used": False,
            "rows": run.n_train_rows,
            "churn_rate": round(run.train_churn_rate, 6),
            "customer_ids_sha256": run.train_ids_sha256,
            "split_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            if manifest_path.exists() else None,
        },
        "cross_validation": {
            "search": {"type": type(make_cv(training.search_cv, 0)).__name__,
                       "n_splits": training.search_cv.n_splits, "n_repeats": training.search_cv.n_repeats,
                       "shuffle": True, "random_state": config.random_seed},
            "comparison": {"type": type(make_cv(training.comparison_cv, 0)).__name__,
                           "n_splits": training.comparison_cv.n_splits,
                           "n_repeats": training.comparison_cv.n_repeats,
                           "shuffle": True, "random_state": config.random_seed},
            "scoring": list(training.scoring),
            "selection": {"metric": training.selection_metric, "tie_breaker": training.tie_breaker,
                          "rule": "one standard error"},
        },
        "preprocessing": {
            "numerical_imputation": config.preprocessing.numerical_imputation,
            "categorical_imputation": config.preprocessing.categorical_imputation,
            "scale_numerical": config.preprocessing.scale_numerical,
            "engineered_features_when_enabled": list(config.feature_engineering.features),
            "collapse_no_service_levels": config.feature_engineering.collapse_no_service_levels,
        },
        "models": {},
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
    }
    for name, trained in run.models.items():
        estimator = trained.pipeline.named_steps["model"]
        cv_summary = run.comparison_summary.loc[name]
        record["models"][name] = {
            "estimator": f"{type(estimator).__module__}.{type(estimator).__name__}",
            "engineer_features": trained.candidate.engineer_features,
            "searched": {k: list(v) for k, v in trained.spec.search.items()},
            "engineer_features_tried": list(trained.spec.engineer_features),
            "n_candidates": len(trained.search_summary),
            "selected_params": {**trained.candidate.params, "random_state": config.random_seed},
            "all_estimator_params": {k: v for k, v in sorted(estimator.get_params().items())},
            "selection": {
                "best_candidate": trained.selection.best_candidate,
                "best_mean": trained.selection.best_mean,
                "standard_error": trained.selection.standard_error,
                "n_tied": len(trained.selection.tied_candidates),
                "selected_candidate": trained.selection.selected_candidate,
            },
            "comparison_cv": {
                metric: {"mean": float(cv_summary[f"mean_{metric}"]), "std": float(cv_summary[f"std_{metric}"])}
                for metric in training.scoring
            },
            "train_roc_auc_in_sample": trained.train_roc_auc,
            "n_model_features": trained.n_model_features,
            "model_file": (model_paths[name].relative_to(root) if model_paths else None),
        }
    return _jsonable(record)


def save_training_outputs(run: TrainingRun) -> dict[str, Path]:
    """Write the fitted pipelines to ``models/`` and the CV evidence to ``reports/metrics/``."""
    config = run.config
    metrics_dir = config.reports_dir / METRICS_DIRNAME
    metrics_dir.mkdir(parents=True, exist_ok=True)
    config.models_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    model_paths: dict[str, Path] = {}
    for name, trained in run.models.items():
        model_paths[name] = config.models_dir / f"{name}.joblib"
        joblib.dump(trained.pipeline, model_paths[name])
        paths[f"model_{name}"] = model_paths[name]
        paths[f"search_{name}"] = metrics_dir / f"search_{name}.csv"
        trained.search_summary.to_csv(paths[f"search_{name}"], float_format="%.6f")

    paths["cv_fold_scores"] = metrics_dir / "cv_fold_scores.csv"
    run.comparison_folds.to_csv(paths["cv_fold_scores"], index=False, float_format="%.6f")
    paths["cv_summary"] = metrics_dir / "cv_summary.csv"
    run.comparison_summary.to_csv(paths["cv_summary"], float_format="%.6f")
    if not run.paired.empty:
        paths["cv_paired_differences"] = metrics_dir / "cv_paired_differences.csv"
        run.paired.to_csv(paths["cv_paired_differences"], index=False, float_format="%.6f")

    paths["training_run"] = metrics_dir / "training_run.json"
    record = run_record(run, model_paths)
    paths["training_run"].write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    from src.models.training_report import write_training_report

    parser = argparse.ArgumentParser(description="Train and compare the churn models on the training split.")
    parser.add_argument("--package", action="store_true",
                        help="only package the evaluated model into models/<inference.artifact> (no training)")
    args = parser.parse_args(argv)
    if args.package:
        from src.models.persistence import package_main

        return package_main()

    config = get_config()
    training = config.training
    total = sum(spec.n_candidates for spec in training.models)
    print(f"Training {len(training.models)} models, {total} candidates, "
          f"{training.search_cv.n_folds}-fold selection + {training.comparison_cv.n_folds}-fold comparison "
          "on the training split only.", flush=True)
    start = perf_counter()
    run = run_training(config)
    paths = save_training_outputs(run)
    paths["report"] = write_training_report(run, paths)
    print(run.comparison_summary[[f"mean_{m}" for m in training.scoring]].round(4).to_string())
    for name, trained in run.models.items():
        print(f"{name}: selected {trained.selection.selected_candidate}")
    print(f"Done in {perf_counter() - start:.0f} s.")
    for path in paths.values():
        print(f"  wrote {path.relative_to(config.models_dir.parent).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
