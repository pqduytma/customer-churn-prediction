"""Load the packaged churn model and score new customers (Milestone 6).

The deployable artifact (``models/churn_model.joblib``, written by
``src.models.train.save_model``) is a **bundle**: a plain dict holding

* ``pipeline``: the *complete* fitted scikit-learn ``Pipeline``:
  ``[engineer] -> preprocess (impute, scale, one-hot) -> model``. Raw feature
  columns go in, probabilities come out; nothing is fitted or transformed
  outside it;
* ``threshold``: the decision threshold fixed in Milestone 5 on out-of-fold
  *training* predictions, with where it came from;
* the training **feature schema**: column names and order, numerical vs
  categorical, the categories seen in training, and the identifier/target names;
* the **input policy**: the most missing features a row may have, hard sanity
  limits per numerical feature, and the numerical ranges seen in training;
* the **calibrator** (two numbers) and the **risk bands**, both fixed on
  out-of-fold training scores (see "Scores, probabilities and risk bands");
* a few **reference rows** and the scores the pipeline gave them when it was
  saved, re-scored on every load;
* the training data fingerprint and the package versions.

Next to it, ``churn_model.json`` holds the same metadata as text and the
artifact's SHA-256.

Security
--------
joblib files are pickles. **Unpickling runs code chosen by whoever wrote the
file**, so only load artifacts you built yourself or got from a trusted source.
:func:`load_model` checks the file's SHA-256 against the sidecar (or a hash you
pass) *before* unpickling, so a corrupted or swapped file is never opened. The
check does not protect against someone who can rewrite both files: keep
``models/`` writable only by the training job.

Input handling (:func:`prepare_input`)
--------------------------------------
New records get the same row-wise rules as training
(``src/data/clean_data.py``), then exactly the training feature columns, in
the training order:

* a missing **column** is an error. Extra columns, including ``Churn``, are
  dropped and reported. ``customerID`` is passed through, never used;
* blank / ``None`` / NaN **values** are allowed. A blank ``TotalCharges`` with
  ``tenure == 0`` becomes 0.0, as in cleaning; every other missing value is
  filled by the pipeline's imputers (learned on training rows) and listed in
  ``imputed_features``. A row with more than ``max_missing_features`` missing
  features is rejected: the imputers were fitted for occasional gaps, and a
  nearly empty record would otherwise get a confident score from medians and modes;
* **invalid** values (text in a numeric column, negative or infinite numbers,
  numbers outside the hard ``numerical_limits``, non-text categories) are
  errors. All of them are collected and raised together as
  :class:`InvalidInputError`;
* numbers that are possible but **outside the training range** are scored and
  listed in ``out_of_range_features`` and logged: the model never saw such
  values, so the score is an extrapolation;
* category labels that differ from a training label only in case, spacing or
  number format ("month-to-month", "Two  year", SeniorCitizen "1.0") are mapped
  to the training spelling;
* **unseen** categories (e.g. a new payment method) are allowed: the one-hot
  encoder maps them to an all-zero block. They are listed in
  ``unseen_categories`` and logged, because such predictions are less reliable.

Scores, probabilities and risk bands
------------------------------------
``churn_score`` is the model's score for "churn" (``predict_proba`` of class 1).
The models were trained with balanced class weights, so the score is **not a
probability**: on the held-out test set the mean score is about 0.40 while 26.5%
of customers churned. ``churn_prediction`` compares the score with the packaged
threshold, exactly as evaluated.

``churn_probability`` is the score passed through the bundle's **calibrator**
(``src/models/calibrate.py``): a sigmoid of the score's log-odds, fitted on
out-of-fold *training* scores. It is strictly increasing, so it never changes
the ranking or a prediction; it only puts the score on a scale where 0.3 means
"about 30 of 100 such customers churn". ``risk_band`` groups customers by that
probability (Low / Medium / High / Very high by default). The band that starts at
the decision threshold is decided on the score itself, so "High or above" is
exactly ``churn_prediction == 1`` at the packaged threshold.

Command line::

    python -m src.models.predict --input new_customers.csv --output predictions.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import numbers
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.config import DECISION_THRESHOLD_EDGE, ProjectConfig, SchemaConfig, get_config
from src.data.load_data import file_sha256

logger = logging.getLogger(__name__)

BUNDLE_FORMAT = "customer-churn-model"
# 3: calibrator and risk bands; 2: input policy and training ranges (Milestone 8). Older versions are not loaded.
BUNDLE_FORMAT_VERSION = 3
METADATA_SUFFIX = ".json"

REQUIRED_BUNDLE_KEYS = (
    "format", "format_version", "model_name", "pipeline", "threshold", "threshold_source",
    "identifier_column", "target_column", "positive_label", "negative_label",
    "feature_columns", "numerical_features", "categorical_features", "value_aliases",
    "known_categories", "numerical_ranges", "input_policy", "calibration", "risk_bands",
    "reference_input", "reference_proba", "training_data", "environment",
)

PREDICTION_COLUMNS = (
    "churn_score", "churn_probability", "risk_band", "churn_prediction", "churn_label", "threshold",
    "imputed_features", "unseen_categories", "out_of_range_features",
)

MAX_PROBLEMS_SHOWN = 20
REFERENCE_TOLERANCE = 1e-9
# Scores are clipped to [eps, 1 - eps] before taking log-odds, so 0 and 1 stay finite.
CALIBRATION_EPSILON = 1e-6
PACKAGED_CALIBRATION_METHODS = frozenset({"sigmoid"})


# --------------------------------------------------------------------------- errors


class ModelLoadError(RuntimeError):
    """The model artifact cannot be used."""


class ModelIntegrityError(ModelLoadError):
    """The file is not the one that was saved (checksum mismatch or missing sidecar). It was not unpickled."""


class ModelValidationError(ModelLoadError):
    """The unpickled object is not a usable churn model bundle."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("invalid model bundle: " + "; ".join(self.problems))


class InvalidInputError(ValueError):
    """The records to score are missing columns or contain invalid values."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        shown = self.problems[:MAX_PROBLEMS_SHOWN]
        more = len(self.problems) - len(shown)
        message = f"{len(self.problems)} input problem(s): " + "; ".join(shown)
        if more:
            message += f"; ... and {more} more"
        super().__init__(message)


# --------------------------------------------------------------------------- loading and validation


def default_model_path(config: ProjectConfig | None = None) -> Path:
    config = config or get_config()
    return config.models_dir / config.inference.artifact


def metadata_path(model_path: Path | str) -> Path:
    """``models/churn_model.joblib`` -> ``models/churn_model.json``."""
    return Path(model_path).with_suffix(METADATA_SUFFIX)


def read_metadata(model_path: Path | str) -> dict[str, Any]:
    path = metadata_path(model_path)
    if not path.is_file():
        raise ModelIntegrityError(
            f"{path} not found: without the recorded SHA-256 the artifact cannot be verified, so it is not loaded. "
            "Re-package it with `python scripts/package_model.py`, or pass expected_sha256 explicitly."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(
    path: Path | str | None = None,
    config: ProjectConfig | None = None,
    *,
    expected_sha256: str | None = None,
    allow_version_mismatch: bool = False,
) -> dict[str, Any]:
    """Verify, unpickle and validate a model bundle. **Only load trusted files.**

    1. The file's SHA-256 must equal ``expected_sha256`` or, by default, the
       one in the JSON sidecar. Otherwise :class:`ModelIntegrityError` is raised
       and the file is never unpickled.
    2. The object is unpickled with joblib.
    3. :func:`validate_model` checks it against the project schema.
    """
    config = config or get_config()
    path = Path(path) if path is not None else default_model_path(config)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Build it with `python scripts/package_model.py` "
            "(after scripts/train_models.py and scripts/evaluate_models.py)."
        )
    if expected_sha256 is None:
        expected_sha256 = read_metadata(path).get("sha256")
    actual = file_sha256(path)
    if not expected_sha256 or actual != expected_sha256:
        raise ModelIntegrityError(
            f"{path.name}: SHA-256 {actual} does not match the recorded {expected_sha256}; refusing to unpickle it"
        )
    bundle = joblib.load(path)
    validate_model(bundle, config.schema, allow_version_mismatch=allow_version_mismatch)
    return bundle


def _version_problems(environment: Mapping[str, Any], allow_mismatch: bool) -> list[str]:
    saved = environment.get("scikit-learn")
    if saved != sklearn.__version__ and not allow_mismatch:
        return [
            f"saved with scikit-learn {saved}, running {sklearn.__version__}: pickled estimators are only "
            "supported on the version that wrote them; re-package the model or pass allow_version_mismatch=True"
        ]
    return []


def _policy_problems(bundle: Mapping[str, Any], numerical: Sequence[str], n_features: int) -> list[str]:
    """The input policy and the training ranges must cover every numerical feature and be well formed."""
    problems = []
    ranges = bundle["numerical_ranges"]
    if not isinstance(ranges, Mapping) or set(ranges) != set(numerical) or any(
        len(r) != 2 or not float(r[0]) <= float(r[1]) for r in ranges.values()
    ):
        problems.append("numerical_ranges must give [min, max] for every numerical feature")
    policy = bundle["input_policy"]
    if not isinstance(policy, Mapping):
        return problems + ["input_policy must be a mapping"]
    max_missing = policy.get("max_missing_features")
    if isinstance(max_missing, bool) or not isinstance(max_missing, int) or not 0 <= max_missing < n_features:
        problems.append(f"input_policy.max_missing_features must be an integer from 0 to {n_features - 1}")
    limits = policy.get("numerical_limits")
    if not isinstance(limits, Mapping) or set(limits) != set(numerical) or any(
        len(b) != 2 or not 0.0 <= float(b[0]) < float(b[1]) for b in limits.values()
    ):
        problems.append("input_policy.numerical_limits must give [min, max] for every numerical feature")
    return problems


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(float(value))


def _calibration_problems(bundle: Mapping[str, Any]) -> list[str]:
    """The calibrator must be a packaged (strictly increasing) method; the bands must tile [0, 1]."""
    calibration = bundle["calibration"]
    if not isinstance(calibration, Mapping) or calibration.get("method") not in PACKAGED_CALIBRATION_METHODS:
        return [f"calibration.method must be one of {sorted(PACKAGED_CALIBRATION_METHODS)}"]
    slope, intercept = calibration.get("slope"), calibration.get("intercept")
    if not _is_finite_number(slope) or float(slope) <= 0 or not _is_finite_number(intercept):
        return ["calibration needs a finite slope > 0 (increasing) and a finite intercept"]
    epsilon = calibration.get("clip_epsilon", CALIBRATION_EPSILON)
    if not _is_finite_number(epsilon) or not 0.0 < float(epsilon) < 0.5:
        return ["calibration.clip_epsilon must be a number strictly between 0 and 0.5"]
    base_rate = calibration.get("base_churn_rate")
    if base_rate is not None and (not _is_finite_number(base_rate) or not 0.0 < float(base_rate) < 1.0):
        return ["calibration.base_churn_rate must be a churn rate strictly between 0 and 1"]

    bands = bundle["risk_bands"]
    if not isinstance(bands, list | tuple) or len(bands) < 2 or not all(isinstance(b, Mapping) for b in bands):
        return ["risk_bands must list at least two bands"]
    names = [b.get("name") for b in bands]
    starts = [b.get("from_probability") for b in bands]
    problems = []
    if not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
        problems.append("risk_bands need unique, non-empty names")
    if not all(_is_finite_number(s) for s in starts):
        return problems + ["every risk band needs a numeric from_probability"]
    if float(starts[0]) != 0.0 or any(not 0.0 < float(s) < 1.0 for s in starts[1:]) or any(
        float(a) >= float(b) for a, b in zip(starts, starts[1:])
    ):
        problems.append("risk band starts must be 0.0, then strictly increasing within (0, 1)")
    decision = [b for b in bands if b.get("edge") == DECISION_THRESHOLD_EDGE]
    if len(decision) > 1:
        problems.append(f"at most one risk band may start at the {DECISION_THRESHOLD_EDGE}")
    elif decision and _is_finite_number(bundle["threshold"]) and 0.0 < float(bundle["threshold"]) < 1.0:
        expected = float(apply_calibration(calibration, [float(bundle["threshold"])])[0])
        if abs(float(decision[0]["from_probability"]) - expected) > REFERENCE_TOLERANCE:
            problems.append(
                f"the '{decision[0].get('name')}' band starts at {float(decision[0]['from_probability']):.6f}, "
                f"but the threshold {float(bundle['threshold']):.2f} calibrates to {expected:.6f}"
            )
    return problems


def validate_model(
    bundle: Any,
    schema: SchemaConfig | None = None,
    *,
    allow_version_mismatch: bool = False,
) -> None:
    """Raise :class:`ModelValidationError` unless ``bundle`` is a complete, working churn model.

    Checks the structure, that the pipeline is fitted and contains its
    preprocessing (not just a classifier), that it predicts the two classes 0/1,
    that the threshold is a probability, that the feature schema matches the
    pipeline and ``schema`` (the project config), the scikit-learn version,
    and that the stored reference rows still get the probabilities recorded at
    save time.
    """
    if not isinstance(bundle, Mapping):
        raise ModelValidationError([f"expected a dict bundle, got {type(bundle).__name__}"])
    missing = [key for key in REQUIRED_BUNDLE_KEYS if key not in bundle]
    if missing:
        raise ModelValidationError([f"missing keys {missing}"])
    if bundle["format"] != BUNDLE_FORMAT or bundle["format_version"] != BUNDLE_FORMAT_VERSION:
        raise ModelValidationError([
            f"unsupported format {bundle['format']!r} v{bundle['format_version']}; "
            f"expected {BUNDLE_FORMAT!r} v{BUNDLE_FORMAT_VERSION}"
        ])

    problems: list[str] = []
    pipeline = bundle["pipeline"]
    if not isinstance(pipeline, Pipeline):
        raise ModelValidationError([f"pipeline is a {type(pipeline).__name__}, not a scikit-learn Pipeline"])
    try:
        check_is_fitted(pipeline)
    except NotFittedError:
        raise ModelValidationError(["the pipeline is not fitted"]) from None
    if not isinstance(pipeline.named_steps.get("preprocess"), ColumnTransformer):
        problems.append("the pipeline has no 'preprocess' ColumnTransformer: preprocessing was not persisted")
    if not hasattr(pipeline, "predict_proba"):
        problems.append("the final step has no predict_proba")
    classes = list(getattr(pipeline, "classes_", []))
    if classes != [0, 1]:
        problems.append(f"the model predicts classes {classes}, expected [0, 1]")

    threshold = bundle["threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real) or not 0.0 < float(threshold) < 1.0:
        problems.append(f"threshold must be a number strictly between 0 and 1, got {threshold!r}")

    columns = list(bundle["feature_columns"])
    fitted_columns = list(getattr(pipeline, "feature_names_in_", []))
    if columns != fitted_columns:
        problems.append(f"feature_columns {columns} differ from the columns the pipeline was fitted on {fitted_columns}")
    numerical, categorical = list(bundle["numerical_features"]), list(bundle["categorical_features"])
    if sorted(numerical + categorical) != sorted(columns) or set(numerical) & set(categorical):
        problems.append("numerical_features and categorical_features must partition feature_columns")
    if set(bundle["known_categories"]) != set(categorical):
        problems.append("known_categories must list every categorical feature")
    problems += _policy_problems(bundle, numerical, len(columns))
    problems += _calibration_problems(bundle)
    if schema is not None:
        if columns != list(schema.feature_columns):
            problems.append(f"feature_columns {columns} differ from the configured schema {list(schema.feature_columns)}")
        if numerical != list(schema.numerical_features) or categorical != list(schema.categorical_features):
            problems.append("numerical/categorical roles differ from the configured schema")
        if bundle["identifier_column"] != schema.identifier_column or bundle["target_column"] != schema.target_column:
            problems.append("identifier/target column names differ from the configured schema")

    problems += _version_problems(bundle["environment"], allow_version_mismatch)
    if problems:
        raise ModelValidationError(problems)

    # Behavioural check: the loaded pipeline must reproduce what it predicted when saved.
    try:
        proba = predict_proba_prepared(bundle, prepare_input(bundle["reference_input"], bundle).features)
    except Exception as error:  # noqa: BLE001 - any failure here means the model is unusable
        raise ModelValidationError([f"the reference rows could not be scored: {error}"]) from error
    expected = np.asarray(bundle["reference_proba"], dtype=float)
    if proba.shape != expected.shape or not np.allclose(proba, expected, rtol=0.0, atol=REFERENCE_TOLERANCE):
        raise ModelValidationError([
            f"reference predictions changed: saved {np.round(expected, 6).tolist()}, now {np.round(proba, 6).tolist()}"
        ])


# --------------------------------------------------------------------------- input preparation


@dataclass
class PreparedInput:
    """Model-ready features plus what had to be done to get them."""

    features: pd.DataFrame                    # exactly the training columns, in training order
    ids: pd.Series | None                     # identifier column, if the input had one
    imputed: list[list[str]] = field(default_factory=list)          # per row: columns left to the imputers
    unseen: list[dict[str, str]] = field(default_factory=list)      # per row: column -> unseen category
    out_of_range: list[dict[str, float]] = field(default_factory=list)  # per row: column -> value outside training range
    dropped_columns: list[str] = field(default_factory=list)        # input columns the model does not use


def _to_frame(records: Any, required: Sequence[str] = ()) -> pd.DataFrame:
    """One row per record. In a list of dicts, each record must hold every ``required`` column itself.

    Without that check a record missing a key would borrow the column from the other records in the
    batch and be scored with the value imputed, while the same record alone is rejected for a missing
    column. A missing column is rejected either way; a missing *value* is written as a blank or None.
    """
    if isinstance(records, pd.DataFrame):
        return records.copy()
    # dtype=object: no type inference. Every cell is converted one by one below, by this module's
    # rules; inference adds nothing and crashes on an integer beyond float range (OverflowError).
    if isinstance(records, Mapping):
        return pd.DataFrame([dict(records)], dtype=object)
    if isinstance(records, Iterable) and not isinstance(records, str | bytes):
        rows = list(records)
        bad = [i for i, row in enumerate(rows) if not isinstance(row, Mapping)]
        if bad:
            raise InvalidInputError([f"record {i} is not a mapping of column -> value" for i in bad])
        absent = [(i, [c for c in required if c not in row]) for i, row in enumerate(rows)]
        if len(rows) > 1 and any(columns for _, columns in absent):
            raise InvalidInputError([f"record {i}: missing required columns: {columns}"
                                     for i, columns in absent if columns])
        return pd.DataFrame([dict(row) for row in rows], dtype=object)
    raise InvalidInputError([
        f"expected a DataFrame, a dict or a list of dicts, got {type(records).__name__}"
    ])


MAX_VALUE_SHOWN = 80   # characters of an input value quoted in an error message


def _shown(value: Any) -> str:
    """The value as quoted in an error message: its repr, shortened; never itself an error.

    Python refuses to print an integer of more than 4,300 digits, and a pasted document as a cell
    value would swamp the message.
    """
    try:
        text = repr(value)
    except ValueError:
        digits = int(value.bit_length() * math.log10(2)) + 1 if isinstance(value, int) else 0
        return f"<an integer of about {digits:,} digits>" if digits else f"<unprintable {type(value).__name__}>"
    return text if len(text) <= MAX_VALUE_SHOWN else text[: MAX_VALUE_SHOWN - 3] + "..."


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip() == ""


def _as_number(value: Any) -> float | None:
    """A finite or infinite float, or None if the value is not a number."""
    if isinstance(value, bool | np.bool_):
        return None
    if isinstance(value, numbers.Real):
        try:
            return float(value)
        except OverflowError:      # an integer beyond float range: reported as not finite
            return math.inf if value > 0 else -math.inf
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _as_category(value: Any) -> str | None:
    """Text as stripped text; whole numbers (e.g. SeniorCitizen 0/1) as their digits; else None."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool | np.bool_):
        return None
    try:
        if isinstance(value, numbers.Integral):
            return str(int(value))
        if isinstance(value, numbers.Real) and float(value).is_integer():
            return str(int(value))
    except (OverflowError, ValueError):   # beyond float range, or too many digits to print
        return None
    return None


def _label_key(text: str) -> str:
    """Case- and spacing-insensitive form of a category label: "  month-to-MONTH " -> "month-to-month"."""
    return " ".join(text.split()).casefold()


def _whole_number_text(text: str) -> str:
    """ "1.0" -> "1", so a 0/1 flag written as a float string reaches its alias; other text unchanged."""
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if math.isfinite(number) and number.is_integer() else text


def canonical_category(text: str, aliases: Mapping[str, str], known: Sequence[str]) -> str:
    """Map a stripped label to the spelling seen in training when only case, spacing or number format differ.

    Exact training labels and aliases win; then a whole number written as a float ("1.0") is
    tried against the aliases; then a case/spacing-insensitive match against the known levels.
    Anything else is returned unchanged and reported as an unseen category.
    """
    if text in known:
        return text
    if text in aliases:
        return aliases[text]
    number_text = _whole_number_text(text)
    if number_text in aliases:
        return aliases[number_text]
    by_key = {_label_key(level): level for level in known}
    return by_key.get(_label_key(text), text)


def prepare_input(records: Any, bundle: Mapping[str, Any]) -> PreparedInput:
    """Turn raw customer records into the exact training feature frame, or raise :class:`InvalidInputError`.

    ``records`` may be a DataFrame, one dict, or a list of dicts. The output keeps
    the input's row labels (DataFrame index, or 0..n-1).
    """
    feature_columns = list(bundle["feature_columns"])
    frame = _to_frame(records, feature_columns)
    numerical = list(bundle["numerical_features"])
    identifier = bundle["identifier_column"]
    policy = bundle["input_policy"]
    limits = {c: (float(lo), float(hi)) for c, (lo, hi) in policy["numerical_limits"].items()}

    problems: list[str] = []
    if frame.columns.duplicated().any():
        problems.append(f"duplicated column names: {sorted(set(frame.columns[frame.columns.duplicated()]))}")
    if len(frame) == 0:
        problems.append("no records to score")
    absent = [c for c in feature_columns if c not in frame.columns]
    if absent:
        problems.append(f"missing required columns: {absent}")
    if problems:
        raise InvalidInputError(problems)

    dropped = [c for c in frame.columns if c not in feature_columns and c != identifier]
    if dropped:
        logger.info("ignoring columns the model does not use: %s", dropped)
    ids = None
    if identifier in frame.columns:
        try:
            ids = frame[identifier].astype(str)
        except ValueError:   # e.g. an integer with more digits than Python will print
            raise InvalidInputError([f"{identifier} must be text or a printable number"]) from None

    features = pd.DataFrame(index=frame.index)
    for column in feature_columns:
        raw = frame[column]
        if column in numerical:
            values = []
            for label, value in raw.items():
                if _is_missing(value):
                    values.append(np.nan)
                    continue
                number = _as_number(value)
                if number is None:
                    problems.append(f"row {label!r}: {column}={_shown(value)} is not a number")
                elif not math.isfinite(number):
                    problems.append(f"row {label!r}: {column}={_shown(value)} is not finite")
                elif number < 0:
                    problems.append(f"row {label!r}: {column}={_shown(value)} is negative")
                elif not limits[column][0] <= number <= limits[column][1]:
                    low, high = limits[column]
                    problems.append(f"row {label!r}: {column}={_shown(value)} is outside the accepted range [{low:g}, {high:g}]")
                values.append(number if number is not None and math.isfinite(number) else np.nan)
            features[column] = pd.Series(values, index=frame.index, dtype="float64")
        else:
            aliases = bundle["value_aliases"].get(column, {})
            levels = bundle["known_categories"].get(column, [])
            values = []
            for label, value in raw.items():
                if _is_missing(value):
                    values.append(np.nan)
                    continue
                text = _as_category(value)
                if text is None:
                    problems.append(f"row {label!r}: {column}={_shown(value)} is not a category label")
                    values.append(np.nan)
                else:
                    values.append(canonical_category(text, aliases, levels))
            features[column] = pd.Series(values, index=frame.index, dtype="object")

    # Same rule as cleaning (src/data/clean_data.py): not billed yet, so the total is truly 0.
    if "TotalCharges" in features and "tenure" in features:
        features.loc[features["TotalCharges"].isna() & (features["tenure"] == 0), "TotalCharges"] = 0.0

    missing = features.isna()
    max_missing = int(policy["max_missing_features"])
    for label, mask in zip(features.index, missing.to_numpy(), strict=True):
        count = int(mask.sum())
        if count == len(feature_columns):
            problems.append(f"row {label!r}: every feature is missing")
        elif count > max_missing:
            absent_values = ", ".join(features.columns[mask])
            problems.append(
                f"row {label!r}: {count} of {len(feature_columns)} features are missing ({absent_values}); "
                f"at most {max_missing} can be imputed"
            )
    if problems:
        raise InvalidInputError(problems)

    known = {column: set(levels) for column, levels in bundle["known_categories"].items()}
    unseen = [
        {c: row[c] for c in known if isinstance(row[c], str) and row[c] not in known[c]}
        for _, row in features.iterrows()
    ]
    ranges = {c: (float(lo), float(hi)) for c, (lo, hi) in bundle["numerical_ranges"].items()}
    out_of_range = [
        {c: float(row[c]) for c in numerical if pd.notna(row[c]) and not ranges[c][0] <= row[c] <= ranges[c][1]}
        for _, row in features.iterrows()
    ]
    imputed = [list(features.columns[mask]) for mask in missing.to_numpy()]
    for label, found in zip(features.index, unseen, strict=True):
        if found:
            logger.warning("row %r has categories not seen in training: %s", label, found)
    for label, found in zip(features.index, out_of_range, strict=True):
        if found:
            logger.warning("row %r has values outside the training range: %s", label, found)
    return PreparedInput(features=features, ids=ids, imputed=imputed, unseen=unseen,
                         out_of_range=out_of_range, dropped_columns=dropped)


# --------------------------------------------------------------------------- prediction


def predict_proba_prepared(bundle: Mapping[str, Any], features: pd.DataFrame) -> np.ndarray:
    """The model's churn score (``predict_proba`` of class 1, uncalibrated) for a prepared feature frame."""
    return bundle["pipeline"].predict_proba(features)[:, 1]


def score_log_odds(score: Sequence[float] | np.ndarray, epsilon: float = CALIBRATION_EPSILON) -> np.ndarray:
    """log(s / (1 - s)), with s clipped to [eps, 1 - eps] so that 0 and 1 stay finite."""
    s = np.clip(np.asarray(score, dtype=float), epsilon, 1.0 - epsilon)
    return np.log(s / (1.0 - s))


def apply_calibration(calibration: Mapping[str, Any], score: Sequence[float] | np.ndarray) -> np.ndarray:
    """Calibrated churn probability: sigmoid(slope * log-odds(score) + intercept).

    The clipping epsilon stored with the calibrator is used, so a bundle keeps
    scoring exactly as it was fitted even if the default changes.
    """
    if calibration.get("method") != "sigmoid":
        raise ValueError(f"unsupported calibration method {calibration.get('method')!r}")
    epsilon = float(calibration.get("clip_epsilon", CALIBRATION_EPSILON))
    z = float(calibration["slope"]) * score_log_odds(score, epsilon) + float(calibration["intercept"])
    # A very negative z overflows exp to inf, and 1 / (1 + inf) is exactly 0, the right limit: the
    # overflow is expected, so it must not warn. Found by tests/test_properties.py.
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-z))


def assign_risk_bands(
    score: Sequence[float] | np.ndarray,
    probability: Sequence[float] | np.ndarray,
    bands: Sequence[Mapping[str, Any]],
    threshold: float,
) -> np.ndarray:
    """Band name per customer, from the calibrated probability.

    A band whose start is the decision threshold is decided on the raw score
    (``score >= threshold``), so that band and everything above it are exactly
    the customers predicted to churn; floating-point rounding in the calibrator
    can never put a flagged customer below it, or an unflagged one above it.
    """
    starts = np.array([float(b["from_probability"]) for b in bands])
    names = np.array([b["name"] for b in bands], dtype=object)
    index = np.clip(np.searchsorted(starts, np.asarray(probability, dtype=float), side="right") - 1, 0, len(bands) - 1)
    edge = [i for i, b in enumerate(bands) if b.get("edge") == DECISION_THRESHOLD_EDGE]
    if edge:
        flagged = np.asarray(score, dtype=float) >= float(threshold)
        index = np.where(flagged, np.maximum(index, edge[0]), np.minimum(index, edge[0] - 1))
    return names[index]


def predict(
    records: Any,
    model: Mapping[str, Any] | None = None,
    *,
    threshold: float | None = None,
    config: ProjectConfig | None = None,
) -> pd.DataFrame:
    """Score new customers.

    Returns one row per input record, in input order, with the identifier (if
    given) and ``churn_score`` (uncalibrated, see the module docstring),
    ``churn_probability`` (calibrated), ``risk_band``, ``churn_prediction``
    (1 = churn), ``churn_label`` (``Yes``/``No``), the ``threshold`` used, and
    the ``imputed_features`` / ``unseen_categories`` / ``out_of_range_features``
    found in that row.

    ``model`` is a bundle from :func:`load_model` (loaded from the configured
    path when omitted). ``threshold`` overrides the stored one, e.g. to trade
    precision for recall. It changes ``churn_prediction`` only: the risk bands
    are a fixed definition and keep the packaged threshold, so with an override
    "High or above" no longer equals ``churn_prediction == 1``.
    """
    bundle = model if model is not None else load_model(config=config)
    cutoff = float(bundle["threshold"] if threshold is None else threshold)
    if not 0.0 < cutoff < 1.0:
        raise ValueError(f"threshold must be strictly between 0 and 1, got {cutoff}")

    prepared = prepare_input(records, bundle)
    proba = predict_proba_prepared(bundle, prepared.features)
    prediction = (proba >= cutoff).astype("int64")

    out = pd.DataFrame(index=prepared.features.index)
    if prepared.ids is not None:
        out[bundle["identifier_column"]] = prepared.ids
    out["churn_score"] = proba
    probability = apply_calibration(bundle["calibration"], proba)
    out["churn_probability"] = probability
    out["risk_band"] = assign_risk_bands(proba, probability, bundle["risk_bands"], float(bundle["threshold"]))
    out["churn_prediction"] = prediction
    out["churn_label"] = np.where(prediction == 1, bundle["positive_label"], bundle["negative_label"])
    out["threshold"] = cutoff
    out["imputed_features"] = [", ".join(columns) for columns in prepared.imputed]
    out["unseen_categories"] = [
        ", ".join(f"{c}={v}" for c, v in found.items()) for found in prepared.unseen
    ]
    ranges = bundle["numerical_ranges"]
    out["out_of_range_features"] = [
        ", ".join(f"{c}={v:g} (training {float(ranges[c][0]):g}-{float(ranges[c][1]):g})" for c, v in found.items())
        for found in prepared.out_of_range
    ]
    return out


def predict_one(record: Mapping[str, Any], model: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
    """Score one customer given as a dict; returns plain Python values."""
    row = predict(record, model, **kwargs).iloc[0]
    return {key: (value.item() if isinstance(value, np.generic) else value) for key, value in row.items()}


# --------------------------------------------------------------------------- command line


def read_records_csv(path: Path | str) -> pd.DataFrame:
    """Read a CSV of customers as text, so blanks stay blank and are handled by :func:`prepare_input`."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score new customers with the packaged churn model.")
    parser.add_argument("--input", required=True, type=Path, help="CSV with the raw customer columns")
    parser.add_argument("--output", type=Path, help="where to write predictions (default: print them)")
    parser.add_argument("--model", type=Path, help="model artifact (default: models/<inference.artifact>)")
    parser.add_argument("--threshold", type=float, help="override the stored decision threshold")
    args = parser.parse_args(argv)
    if args.threshold is not None and not 0.0 < args.threshold < 1.0:
        parser.error(f"--threshold must be strictly between 0 and 1, got {args.threshold}")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        bundle = load_model(args.model)
        predictions = predict(read_records_csv(args.input), bundle, threshold=args.threshold)
    except (InvalidInputError, ModelLoadError, FileNotFoundError, pd.errors.ParserError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output, index=False, float_format="%.6f")
        print(f"wrote {len(predictions)} predictions to {args.output}")
    else:
        print(predictions.to_string(index=False))
    flagged = int(predictions["churn_prediction"].sum())
    print(f"model {bundle['model_name']} at threshold {predictions['threshold'].iloc[0]:.2f}: "
          f"{flagged} of {len(predictions)} customers flagged as likely to churn", file=sys.stderr)
    counts = predictions["risk_band"].value_counts()
    print("risk bands: " + ", ".join(f"{band['name']} {int(counts.get(band['name'], 0))}"
                                     for band in bundle["risk_bands"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
