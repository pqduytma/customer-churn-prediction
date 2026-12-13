"""Package the evaluated model into the deployable artifact (Milestone 6).

After the evaluation and the calibration, the recommended pipeline, exactly as
evaluated, is bundled with its decision threshold, the training feature schema,
the input policy, the calibrator and the risk bands (``build_model_bundle``) and
written by ``save_model`` to ``models/churn_model.joblib`` plus a JSON sidecar
with its metadata and SHA-256. ``src/models/predict.py`` loads and serves it.

This module owns writing the artifact; ``predict.py`` owns reading it, so the
two share only the bundle format constants and the input preparation.
"""
from __future__ import annotations

import json
import os
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from src.config import RECOMMENDED_MODEL, ProjectConfig, get_config
from src.data.clean_data import SENIOR_CITIZEN_LABELS
from src.data.load_data import file_sha256
from src.data.prepare_data import ids_fingerprint, load_split
from src.models.predict import (
    BUNDLE_FORMAT,
    BUNDLE_FORMAT_VERSION,
    load_model,
    metadata_path,
    predict_proba_prepared,
    prepare_input,
    validate_model,
)
from src.models.train import METRICS_DIRNAME, _jsonable

EVALUATION_RECORD = "evaluation_run.json"
CALIBRATION_RECORD = "calibration_run.json"


def known_categories(X: pd.DataFrame, categorical: Sequence[str]) -> dict[str, list[str]]:
    """Category levels seen in the training rows, per categorical feature (sorted)."""
    return {c: sorted(str(v) for v in X[c].dropna().unique()) for c in categorical}


def numerical_ranges(X: pd.DataFrame, numerical: Sequence[str]) -> dict[str, list[float]]:
    """[min, max] of each numerical feature in the training rows."""
    return {c: [float(X[c].min()), float(X[c].max())] for c in numerical}


class ProvenanceError(RuntimeError):
    """The pipeline on disk is not the one the evaluation record describes."""


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


def build_model_bundle(
    pipeline: Pipeline,
    *,
    model_name: str,
    threshold: float,
    X_train: pd.DataFrame,
    config: ProjectConfig | None = None,
    calibration: Mapping[str, Any],
    risk_bands: Sequence[Mapping[str, Any]],
    threshold_source: Mapping[str, Any] | None = None,
    train_ids: pd.Series | None = None,
    evaluation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bundle a fitted pipeline with everything inference needs.

    The bundle stores the **whole** pipeline (engineering, imputation,
    scaling, one-hot encoding, classifier), the decision threshold, the
    training feature schema, the calibrator (``method``, ``slope``,
    ``intercept``, plus where it was fitted) and the resolved ``risk_bands``
    (``name``, ``from_probability``, ``edge``), plus ``reference_rows`` training
    rows and the scores the pipeline gives them through the inference path.
    Loading re-scores those rows, so a model that no longer behaves the same is
    rejected. ``X_train`` must be the rows the pipeline was fitted on.
    """
    config = config or get_config()
    schema = config.schema
    fitted_columns = list(getattr(pipeline, "feature_names_in_", []))
    if fitted_columns != list(schema.feature_columns):
        raise ValueError(
            f"the pipeline was fitted on {fitted_columns}, not the configured features {list(schema.feature_columns)}"
        )
    bundle: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "format_version": BUNDLE_FORMAT_VERSION,
        "model_name": model_name,
        "estimator": f"{type(pipeline[-1]).__module__}.{type(pipeline[-1]).__name__}",
        "pipeline": pipeline,
        "threshold": float(threshold),
        "threshold_source": dict(threshold_source or {}),
        "identifier_column": schema.identifier_column,
        "target_column": schema.target_column,
        "positive_label": schema.target_positive_label,
        "negative_label": schema.target_negative_label,
        "feature_columns": list(schema.feature_columns),
        "numerical_features": list(schema.numerical_features),
        "categorical_features": list(schema.categorical_features),
        # The 0/1 -> No/Yes recoding applied in cleaning, so raw 0/1 input is accepted.
        "value_aliases": {"SeniorCitizen": dict(SENIOR_CITIZEN_LABELS)},
        "known_categories": known_categories(X_train, schema.categorical_features),
        "numerical_ranges": numerical_ranges(X_train, schema.numerical_features),
        "input_policy": {
            "max_missing_features": config.inference.max_missing_features,
            "numerical_limits": {c: list(b) for c, b in config.inference.numerical_limits.items()},
        },
        "calibration": dict(calibration),
        "risk_bands": [dict(band) for band in risk_bands],
        "training_data": {
            "split": "train",
            "rows": int(len(X_train)),
            "customer_ids_sha256": ids_fingerprint(train_ids) if train_ids is not None else None,
        },
        "evaluation": dict(evaluation or {}),
        "environment": _environment(),
    }
    reference = X_train.iloc[: config.inference.reference_rows].reset_index(drop=True)
    bundle["reference_input"] = reference
    bundle["reference_proba"] = predict_proba_prepared(bundle, prepare_input(reference, bundle).features).tolist()
    return bundle


def model_metadata(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """The bundle without the pickled objects, as JSON data: what the artifact is and how it was made."""
    pipeline: Pipeline = bundle["pipeline"]
    estimator = pipeline[-1]
    return _jsonable({
        "format": bundle["format"],
        "format_version": bundle["format_version"],
        "model_name": bundle["model_name"],
        "estimator": bundle.get("estimator"),
        "pipeline_steps": [f"{name}: {type(step).__module__}.{type(step).__name__}" for name, step in pipeline.steps],
        "estimator_params": {k: v for k, v in sorted(estimator.get_params().items())},
        "n_model_features": int(len(pipeline[:-1].get_feature_names_out())),
        "threshold": bundle["threshold"],
        "threshold_source": bundle["threshold_source"],
        "identifier_column": bundle["identifier_column"],
        "target_column": bundle["target_column"],
        "labels": {"1": bundle["positive_label"], "0": bundle["negative_label"]},
        "feature_columns": bundle["feature_columns"],
        "numerical_features": bundle["numerical_features"],
        "categorical_features": bundle["categorical_features"],
        "value_aliases": bundle["value_aliases"],
        "known_categories": bundle["known_categories"],
        "numerical_ranges": bundle["numerical_ranges"],
        "input_policy": bundle["input_policy"],
        "calibration": bundle["calibration"],
        "risk_bands": bundle["risk_bands"],
        "reference_rows": len(bundle["reference_proba"]),
        "reference_proba": bundle["reference_proba"],
        "training_data": bundle["training_data"],
        "evaluation": bundle.get("evaluation", {}),
        "environment": bundle["environment"],
    })


def _write_text_atomically(path: Path, text: str) -> None:
    """Write next to the target, then rename: a reader never sees a half-written file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def save_model(
    bundle: Mapping[str, Any],
    path: Path | str | None = None,
    config: ProjectConfig | None = None,
) -> dict[str, Path]:
    """Validate, write and re-load a model bundle; returns the artifact and sidecar paths.

    The bundle is validated before writing (an invalid model is never saved),
    written atomically, its SHA-256 recorded in the ``.json`` sidecar, and then
    loaded back through :func:`src.models.predict.load_model`, so a successful
    return means the file on disk loads and reproduces the reference predictions.
    """
    config = config or get_config()
    path = Path(path) if path is not None else config.models_dir / config.inference.artifact
    validate_model(bundle, config.schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The old sidecar goes first: until the new one is written the artifact cannot be loaded
    # (missing sidecar) instead of being checked against a stale hash.
    metadata_path(path).unlink(missing_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(dict(bundle), temporary)
    os.replace(temporary, path)

    metadata = {
        "artifact": path.name,
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
        "warning": "joblib/pickle file: only load it from a trusted source; load_model checks sha256 first",
        **model_metadata(bundle),
    }
    sidecar = metadata_path(path)
    _write_text_atomically(sidecar, json.dumps(metadata, indent=2) + "\n")
    load_model(path, config)  # round trip: raises if the saved file is not usable
    return {"model": path, "metadata": sidecar}


def read_evaluation_record(config: ProjectConfig) -> tuple[dict[str, Any], Path]:
    path = config.reports_dir / METRICS_DIRNAME / EVALUATION_RECORD
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/evaluate_models.py` first.")
    return json.loads(path.read_text(encoding="utf-8")), path


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()


@dataclass(frozen=True)
class EvaluatedModel:
    """The pipeline the evaluation scored, as ``inference.model`` / ``inference.threshold`` select it."""

    name: str
    setting: str                  # which stored threshold: selected, recall_target or default_0.5
    threshold: float
    model_file: Path
    pipeline_sha256: str          # verified: the file on disk is the one that was evaluated
    record: dict[str, Any]
    record_path: Path
    record_sha256: str


def resolve_evaluated_model(config: ProjectConfig | None = None) -> EvaluatedModel:
    """Find the configured model in the evaluation record and check the file on disk is the evaluated one.

    The evaluation record pins the SHA-256 of every pipeline it evaluated. A
    pipeline file that differs (e.g. training was re-run after the evaluation)
    raises :class:`ProvenanceError`, so a threshold, a calibrator or a
    recommendation is never attached to a model it was not measured on.
    """
    config = config or get_config()
    record, record_path = read_evaluation_record(config)
    name = record["decision"]["recommended"] if config.inference.model == RECOMMENDED_MODEL else config.inference.model
    if name not in record["models"]:
        raise KeyError(f"{name!r} has no entry in {record_path.name}")
    setting = config.inference.threshold
    threshold = float(record["models"][name]["thresholds"][setting])

    model_file = config.models_dir / f"{name}.joblib"
    if not model_file.is_file():
        raise FileNotFoundError(f"{model_file} not found. Run `python scripts/train_models.py` first.")
    expected_sha256 = record["models"][name].get("pipeline_sha256")
    actual_sha256 = file_sha256(model_file)
    if not expected_sha256:
        raise ProvenanceError(
            f"{record_path.name} does not record which {name} pipeline was evaluated (no pipeline_sha256). "
            "Re-run `python scripts/evaluate_models.py`, then package."
        )
    if actual_sha256 != expected_sha256:
        raise ProvenanceError(
            f"{model_file.name} (SHA-256 {actual_sha256[:12]}...) is not the pipeline that was evaluated "
            f"({expected_sha256[:12]}...). It was retrained after the evaluation: re-run "
            "`python scripts/evaluate_models.py` before packaging."
        )
    return EvaluatedModel(name, setting, threshold, model_file, actual_sha256, record, record_path,
                          file_sha256(record_path))


def read_calibration_record(config: ProjectConfig) -> tuple[dict[str, Any], Path]:
    path = config.reports_dir / METRICS_DIRNAME / CALIBRATION_RECORD
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/calibrate_model.py` first.")
    return json.loads(path.read_text(encoding="utf-8")), path


def check_calibration_record(record: Mapping[str, Any], evaluated: EvaluatedModel, record_name: str) -> None:
    """The calibration must have been fitted for this exact pipeline, threshold and evaluation run."""
    model = record.get("model", {})
    expected = {
        "name": evaluated.name,
        "pipeline_sha256": evaluated.pipeline_sha256,
        "threshold_setting": evaluated.setting,
        "threshold": evaluated.threshold,
        "evaluation_record_sha256": evaluated.record_sha256,
    }
    stale = [key for key, value in expected.items() if model.get(key) != value]
    if stale:
        raise ProvenanceError(
            f"{record_name} was made for a different model, threshold or evaluation run ({', '.join(stale)} differ). "
            "Re-run `python scripts/calibrate_model.py`, then package."
        )


def package_selected_model(
    config: ProjectConfig | None = None,
    X_train: pd.DataFrame | None = None,
    train_ids: pd.Series | None = None,
) -> dict[str, Path]:
    """Bundle the evaluated model chosen by ``inference.model`` with its threshold and calibration, and save it.

    Nothing is refitted and the test split is not read: the pipeline is the one
    saved by training and evaluated in Milestone 5, the threshold is the one
    fixed there on out-of-fold training predictions, and the calibrator and risk
    bands are the ones ``scripts/calibrate_model.py`` fixed on the same
    out-of-fold scores. Both records are checked against the pipeline file
    (:class:`ProvenanceError` on any mismatch).
    """
    config = config or get_config()
    evaluated = resolve_evaluated_model(config)
    calibration_record, calibration_path = read_calibration_record(config)
    check_calibration_record(calibration_record, evaluated, calibration_path.name)
    pipeline = joblib.load(evaluated.model_file)  # written by this project's own training run; hash checked above
    if X_train is None:
        X_train, _, train_ids = load_split("train", config)

    root = config.models_dir.parent
    name, setting, record = evaluated.name, evaluated.setting, evaluated.record
    bundle = build_model_bundle(
        pipeline,
        model_name=name,
        threshold=evaluated.threshold,
        X_train=X_train,
        config=config,
        train_ids=train_ids,
        calibration={
            **calibration_record["calibrator"],
            "calibration_record": _relative(calibration_path, root),
            "calibration_record_sha256": file_sha256(calibration_path),
        },
        risk_bands=calibration_record["risk_bands"],
        threshold_source={
            "setting": setting,
            "policy": record.get("threshold_policy") if setting == "selected" else setting,
            "chosen_on": "out-of-fold predictions on the training split (Milestone 5)",
            "evaluation_record": _relative(evaluated.record_path, root),
            "evaluation_record_sha256": evaluated.record_sha256,
        },
        evaluation={
            "selected_by": "inference.model = recommended (Milestone 5 decision rule)"
            if config.inference.model == RECOMMENDED_MODEL else "inference.model set explicitly",
            "decision_reason": record["decision"].get("reason"),
            "source_pipeline": _relative(evaluated.model_file, root),
            "source_pipeline_sha256": evaluated.pipeline_sha256,
            "test_metrics": record["models"][name].get("test_metrics", {}).get(setting),
        },
    )
    return save_model(bundle, config=config)


def package_main(argv: Sequence[str] | None = None) -> int:
    config = get_config()
    paths = package_selected_model(config)
    bundle = load_model(paths["model"], config)
    print(f"Packaged {bundle['model_name']} with threshold {bundle['threshold']:.2f} "
          f"({len(bundle['feature_columns'])} input features, steps: "
          f"{' -> '.join(name for name, _ in bundle['pipeline'].steps)}).")
    calibration = bundle["calibration"]
    bands = ", ".join(f"{b['name']} from {float(b['from_probability']):.3f}" for b in bundle["risk_bands"])
    print(f"Calibration: {calibration['method']} (slope {calibration['slope']:.4f}, "
          f"intercept {calibration['intercept']:+.4f}); risk bands: {bands}.")
    for path in paths.values():
        print(f"  wrote {path.relative_to(config.models_dir.parent).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(package_main())
