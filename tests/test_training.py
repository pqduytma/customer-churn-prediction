"""Tests for src/models/train.py and the training section of the config.

Unit tests use small hand-built tables. Tests marked with the ``train_data``
fixture run a shrunk grid on (a sample of) the real training split and are
skipped when the split has not been prepared.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import replace
from types import MappingProxyType

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

import src.models.train as train_module
from src.config import DEFAULT_CONFIG_PATH, ConfigError, CVConfig, load_config
from src.data.prepare_data import MANIFEST_FILE, load_split
from src.models.train import (
    Candidate,
    build_estimator,
    build_model_pipeline,
    candidate_grid,
    cross_validate_pipelines,
    make_cv,
    corrected_resampled_t_test,
    paired_differences,
    run_training,
    save_training_outputs,
    select_candidate,
)
from src.models.training_report import render_training_report

SCORING = ("roc_auc", "f1")


# --------------------------------------------------------------------------- config


class TestTrainingConfig:
    def test_real_config_defines_both_required_models(self, config):
        training = config.training
        names = [spec.name for spec in training.models]
        assert names == ["logistic_regression", "random_forest"]
        assert training.selection_metric in training.scoring
        assert "accuracy" != training.selection_metric  # accuracy alone misleads at 26.5% churn

    def test_required_hyperparameters_are_explored(self, config):
        lr = config.training.model("logistic_regression")
        assert lr.params["max_iter"] >= 1000
        assert set(lr.search["class_weight"]) == {None, "balanced"}
        rf = config.training.model("random_forest")
        for key in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "class_weight"):
            assert len(rf.search[key]) >= 2, key

    def test_unknown_model_name_raises(self, config):
        with pytest.raises(KeyError):
            config.training.model("xgboost")

    @pytest.fixture
    def write_config(self, tmp_path):
        def write(mutate):
            data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
            mutate(data["training"])
            path = tmp_path / "config.yaml"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            return path
        return write

    @pytest.mark.parametrize(
        ("mutate", "message"),
        [
            (lambda t: t["selection"].update(metric="log_loss"), "selection.metric"),
            (lambda t: t["selection"].update(tie_breaker="mcc"), "selection.tie_breaker"),
            (lambda t: t["search_cv"].update(n_splits=1), "n_splits"),
            (lambda t: t["comparison_cv"].update(n_repeats=0), "n_repeats"),
            (lambda t: t["models"]["random_forest"]["params"].update(random_state=0), "random_state"),
            (lambda t: t["models"]["random_forest"]["params"].update(max_depth=4), "both params and search"),
            (lambda t: t["models"]["logistic_regression"]["search"].update(C=[]), "non-empty list"),
            (lambda t: t["models"]["logistic_regression"].update(engineer_features="yes"), "engineer_features"),
            (lambda t: t.update(models={}), "at least one model"),
        ],
    )
    def test_invalid_training_settings_are_rejected(self, write_config, mutate, message):
        with pytest.raises(ConfigError, match=message):
            load_config(write_config(mutate))


# --------------------------------------------------------------------------- building blocks


class TestCandidates:
    def test_grid_is_every_combination(self, config):
        for spec in config.training.models:
            grid = candidate_grid(spec)
            assert len(grid) == spec.n_candidates
            assert len({c.key for c in grid}) == len(grid)
            combos = {(c.engineer_features, *(c.params[k] for k in spec.search)) for c in grid}
            assert len(combos) == len(grid)

    def test_fixed_params_are_in_every_candidate_and_seed_is_not(self, config):
        spec = config.training.model("logistic_regression")
        for candidate in candidate_grid(spec):
            assert candidate.params["max_iter"] == spec.params["max_iter"]
            assert "random_state" not in candidate.params

    def test_estimators_get_the_project_seed(self, config):
        assert isinstance(build_estimator("logistic_regression", {"C": 1.0}, 42), LogisticRegression)
        forest = build_estimator("random_forest", {"n_estimators": 5}, config.random_seed)
        assert isinstance(forest, RandomForestClassifier)
        assert forest.random_state == config.random_seed

    def test_unknown_estimator_raises(self):
        with pytest.raises(ValueError, match="unknown estimator"):
            build_estimator("svm", {}, 42)

    @pytest.mark.parametrize("engineer", [True, False])
    def test_pipeline_is_the_shared_feature_pipeline_plus_the_model(self, config, engineer):
        spec = config.training.model("random_forest")
        candidate = Candidate(spec.name, engineer, {"n_estimators": 10})
        pipeline = build_model_pipeline(spec, candidate, config)
        names = [name for name, _ in pipeline.steps]
        assert names == (["engineer"] if engineer else []) + ["preprocess", "model"]
        assert pipeline.named_steps["model"].random_state == config.random_seed


class TestCrossValidationSplitter:
    def test_single_and_repeated_splitters(self):
        assert isinstance(make_cv(CVConfig(5, 1), 42), StratifiedKFold)
        assert isinstance(make_cv(CVConfig(5, 3), 42), RepeatedStratifiedKFold)
        assert make_cv(CVConfig(5, 3), 42).get_n_splits() == 15

    def test_folds_are_stratified_and_reproducible(self):
        y = pd.Series([1] * 30 + [0] * 70)
        X = pd.DataFrame({"x": range(100)})
        first = [test.tolist() for _, test in make_cv(CVConfig(5, 2), 42).split(X, y)]
        second = [test.tolist() for _, test in make_cv(CVConfig(5, 2), 42).split(X, y)]
        assert first == second
        for _, test in make_cv(CVConfig(5, 1), 42).split(X, y):
            assert y.iloc[test].mean() == pytest.approx(0.3)


def _summary(rows: dict[str, tuple[float, float, float]], n_folds: int = 4) -> pd.DataFrame:
    """candidate -> (mean_roc_auc, std_roc_auc, mean_f1)."""
    return pd.DataFrame(
        [{"candidate": k, "mean_roc_auc": m, "std_roc_auc": s, "mean_f1": f, "std_f1": 0.0, "n_folds": n_folds}
         for k, (m, s, f) in rows.items()]
    ).set_index("candidate")


class TestSelectCandidate:
    def test_clear_winner_is_selected(self):
        summary = _summary({"a": (0.80, 0.01, 0.9), "b": (0.85, 0.01, 0.1)})
        selection = select_candidate(summary, "roc_auc", "f1")
        assert selection.best_candidate == selection.selected_candidate == "b"
        assert selection.tied_candidates == ("b",)
        assert selection.standard_error == pytest.approx(0.01 / 2)

    def test_tie_within_one_standard_error_goes_to_the_tie_breaker(self):
        # best = b (0.850, SE 0.02/2 = 0.01): a (0.845) is within it, c (0.830) is not.
        summary = _summary({"a": (0.845, 0.02, 0.70), "b": (0.850, 0.02, 0.60), "c": (0.830, 0.02, 0.99)})
        selection = select_candidate(summary, "roc_auc", "f1")
        assert selection.best_candidate == "b"
        assert set(selection.tied_candidates) == {"a", "b"}
        assert selection.selected_candidate == "a"

    def test_exact_tie_goes_to_the_first_candidate(self):
        summary = _summary({"first": (0.8, 0.0, 0.5), "second": (0.8, 0.0, 0.5)})
        assert select_candidate(summary, "roc_auc", "f1").selected_candidate == "first"


def test_paired_differences_pair_scores_fold_by_fold():
    folds = pd.DataFrame({
        "model": ["a"] * 3 + ["b"] * 3,
        "fold": [0, 1, 2] * 2,
        "roc_auc": [0.80, 0.82, 0.84, 0.81, 0.80, 0.83],
        "f1": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    })
    table = paired_differences(folds, "a", "b", SCORING).set_index("metric")
    assert table.loc["roc_auc", "mean_difference"] == pytest.approx(np.mean([-0.01, 0.02, 0.01]))
    assert (table.loc["roc_auc", "folds_a_higher"], table.loc["roc_auc", "folds_b_higher"]) == (2, 1)
    assert (table.loc["f1", "folds_a_higher"], table.loc["f1", "folds_b_higher"]) == (0, 0)


def test_corrected_t_test_matches_the_formula():
    """Nadeau-Bengio: t = mean / sqrt((1/J + n_test/n_train) * s^2), J - 1 degrees of freedom."""
    from scipy import stats

    diff = np.array([0.01, 0.02, -0.005, 0.015, 0.0, 0.012])
    t, p = corrected_resampled_t_test(diff, 0.25)
    expected_t = diff.mean() / np.sqrt((1 / 6 + 0.25) * diff.var(ddof=1))
    assert t == pytest.approx(expected_t)
    assert p == pytest.approx(2 * stats.t.sf(abs(expected_t), df=5))
    naive_t = diff.mean() / np.sqrt(diff.var(ddof=1) / 6)
    assert abs(t) < abs(naive_t)   # the correction is more conservative than the naive test


def test_corrected_t_test_is_nan_without_variation():
    assert all(np.isnan(v) for v in corrected_resampled_t_test(np.array([0.01, 0.01, 0.01]), 0.25))


def test_paired_differences_add_the_corrected_test_only_when_asked():
    folds = pd.DataFrame({"model": ["a"] * 3 + ["b"] * 3, "fold": [0, 1, 2] * 2,
                          "roc_auc": [0.80, 0.82, 0.84, 0.81, 0.80, 0.83], "f1": [0.5] * 6})
    assert "corrected_p_value" not in paired_differences(folds, "a", "b", SCORING).columns
    table = paired_differences(folds, "a", "b", SCORING, test_train_ratio=0.5).set_index("metric")
    t, p = corrected_resampled_t_test(np.array([-0.01, 0.02, 0.01]), 0.5)
    assert table.loc["roc_auc", "corrected_t"] == pytest.approx(t)
    assert table.loc["roc_auc", "corrected_p_value"] == pytest.approx(p)


# --------------------------------------------------------------------------- real training split


@pytest.fixture(scope="module")
def train_data(config):
    if not (config.processed_data_dir / MANIFEST_FILE).exists():
        pytest.skip("split not prepared: run scripts/prepare_data.py")
    return load_split("train", config)


@pytest.fixture(scope="module")
def sample(train_data):
    """A stratified 1,500-row sample keeps the end-to-end tests fast."""
    X, y, ids = train_data
    index = (
        y.groupby(y, group_keys=False)
        .apply(lambda g: g.sample(frac=1500 / len(y), random_state=0))
        .index.sort_values()
    )
    return X.loc[index], y.loc[index], ids.loc[index]


@pytest.fixture(scope="module")
def small_config(config, tmp_path_factory):
    """The real config with a small grid and output dirs in a temp folder."""
    training = config.training
    lr = replace(training.model("logistic_regression"),
                 search=MappingProxyType({"C": (0.1, 1.0), "class_weight": (None, "balanced")}))
    rf = replace(training.model("random_forest"),
                 search=MappingProxyType({"n_estimators": (30,), "max_depth": (None, 6),
                                          "min_samples_leaf": (1,), "class_weight": (None, "balanced")}))
    out = tmp_path_factory.mktemp("training")
    return replace(
        config,
        reports_dir=out / "reports",
        models_dir=out / "models",
        training=replace(training, models=(lr, rf), search_cv=CVConfig(3, 1), comparison_cv=CVConfig(3, 2)),
    )


@pytest.fixture(scope="module")
def run(small_config, sample):
    return run_training(small_config, *sample)


class TestTrainingRun:
    def test_both_models_train_and_predict_probabilities(self, run, sample):
        X, _, _ = sample
        assert set(run.models) == {"logistic_regression", "random_forest"}
        for trained in run.models.values():
            proba = trained.pipeline.predict_proba(X)
            assert proba.shape == (len(X), 2)
            assert np.all((proba >= 0) & (proba <= 1))
            assert set(trained.pipeline.predict(X)) <= {0, 1}

    def test_selected_candidate_is_the_fitted_one(self, run):
        for trained in run.models.values():
            model = trained.pipeline.named_steps["model"]
            for key, value in trained.candidate.params.items():
                assert model.get_params()[key] == value
            assert ("engineer" in trained.pipeline.named_steps) == trained.candidate.engineer_features

    def test_models_share_preprocessing_and_are_fitted_on_training_rows_only(self, run, sample):
        X, _, _ = sample
        settings = []
        for trained in run.models.values():
            preprocess = trained.pipeline.named_steps["preprocess"]
            numerical = preprocess.named_transformers_["numerical"]
            categorical = preprocess.named_transformers_["categorical"]
            assert numerical.named_steps["scaler"].n_samples_seen_ == len(X)
            settings.append((numerical.named_steps["imputer"].strategy,
                             categorical.named_steps["imputer"].strategy,
                             categorical.named_steps["encoder"].handle_unknown))
        assert len(set(settings)) == 1

    def test_comparison_uses_identical_folds_for_every_model(self, run, small_config):
        folds = run.comparison_folds
        n_folds = small_config.training.comparison_cv.n_folds
        assert folds.groupby("model")["fold"].apply(list).map(tuple).nunique() == 1
        assert (folds.groupby("model").size() == n_folds).all()
        assert len(run.paired) == len(small_config.training.scoring)
        assert (run.paired["n_folds"] == n_folds).all()

    def test_search_covers_every_candidate_and_marks_one_selected(self, run, small_config):
        for name, trained in run.models.items():
            spec = small_config.training.model(name)
            assert len(trained.search_summary) == spec.n_candidates
            assert trained.search_summary["selected"].sum() == 1
            assert trained.search_summary["n_folds"].eq(small_config.training.search_cv.n_folds).all()

    def test_logistic_regression_converges(self, run):
        summary = run.models["logistic_regression"].search_summary
        assert summary["convergence_warnings"].sum() == 0

    def test_training_never_reads_the_test_split(self, small_config, sample, monkeypatch):
        calls = []

        def recording_load_split(name, *args, **kwargs):
            calls.append((name, kwargs))
            return sample

        monkeypatch.setattr(train_module, "load_split", recording_load_split)
        tiny = replace(small_config, training=replace(
            small_config.training,
            models=tuple(replace(s, search=MappingProxyType({k: v[:1] for k, v in s.search.items()}),
                                 engineer_features=s.engineer_features[:1])
                         for s in small_config.training.models),
        ))
        run_training(tiny)
        assert calls == [("train", {})]


def test_training_is_reproducible(small_config, sample, run):
    """Same seed, same data -> same folds, scores, selection and predictions."""
    again = run_training(small_config, *sample)
    columns = ["model", "fold", "repeat", *small_config.training.scoring]
    pd.testing.assert_frame_equal(run.comparison_folds[columns], again.comparison_folds[columns])
    X, _, _ = sample
    for name in run.models:
        assert run.models[name].candidate == again.models[name].candidate
        np.testing.assert_array_equal(
            run.models[name].pipeline.predict_proba(X), again.models[name].pipeline.predict_proba(X)
        )


def test_results_do_not_depend_on_parallelism(small_config, sample):
    X, y, _ = sample
    spec = small_config.training.model("random_forest")
    pipelines = {c.key: build_model_pipeline(spec, c, small_config) for c in candidate_grid(spec)[:2]}
    args = (X, y, CVConfig(3, 1), SCORING, small_config.random_seed)
    serial = cross_validate_pipelines(pipelines, *args, n_jobs=1)
    parallel = cross_validate_pipelines(pipelines, *args, n_jobs=2)
    pd.testing.assert_frame_equal(serial[["candidate", "fold", *SCORING]], parallel[["candidate", "fold", *SCORING]])


def test_logistic_regression_converges_for_every_c_on_the_full_training_split(config, train_data):
    X, y, _ = train_data
    spec = config.training.model("logistic_regression")
    for candidate in candidate_grid(spec):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            build_model_pipeline(spec, candidate, config).fit(X, y)


def test_outputs_are_saved_and_the_saved_pipelines_reload(run, sample, small_config):
    paths = save_training_outputs(run)
    X, _, _ = sample
    for name, trained in run.models.items():
        reloaded = joblib.load(paths[f"model_{name}"])
        np.testing.assert_array_equal(reloaded.predict_proba(X), trained.pipeline.predict_proba(X))
        assert pd.read_csv(paths[f"search_{name}"]).shape[0] == small_config.training.model(name).n_candidates

    record = json.loads(paths["training_run"].read_text(encoding="utf-8"))
    assert record["data"]["split"] == "train"
    assert record["data"]["test_split_used"] is False
    assert record["random_seed"] == small_config.random_seed
    for name, model in record["models"].items():
        assert model["selected_params"]["random_state"] == small_config.random_seed
        assert model["model_file"] == f"models/{name}.joblib"
        assert set(model["comparison_cv"]) == set(small_config.training.scoring)

    folds = pd.read_csv(paths["cv_fold_scores"])
    assert len(folds) == len(run.models) * small_config.training.comparison_cv.n_folds

    report = render_training_report(run, paths)
    assert "test split was not read" in report
    assert "p (corrected)" in report and "Nadeau and Bengio" in report
    assert "No model is declared better here" in report


class TestCommandLine:
    """``python scripts/train_models.py`` drives ``main()``: it saves, reports and prints the run."""

    def test_trains_saves_and_reports(self, run, small_config, monkeypatch, capsys):
        monkeypatch.setattr(train_module, "get_config", lambda: small_config)
        monkeypatch.setattr(train_module, "run_training", lambda config: run)
        assert train_module.main([]) == 0
        out = capsys.readouterr().out
        assert out.startswith("Training 2 models")
        for name in ("logistic_regression", "random_forest"):
            assert f"{name}: selected " in out
        assert "wrote reports/metrics/training_run.json" in out and "wrote reports/model_training_report.md" in out
        assert (small_config.reports_dir / "model_training_report.md").is_file()

    def test_package_flag_only_packages(self, monkeypatch):
        import src.models.persistence as persistence

        monkeypatch.setattr(persistence, "package_main", lambda: 7)
        monkeypatch.setattr(train_module, "run_training", lambda config: pytest.fail("must not train"))
        assert train_module.main(["--package"]) == 7
