"""Load configs/config.yaml into typed, validated settings.

Modules receive a :class:`ProjectConfig` instead of reading YAML themselves, so
a typo in the config fails once, here, with a clear message.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class ConfigError(ValueError):
    """The configuration file is missing a key or contradicts itself."""


@dataclass(frozen=True)
class SchemaConfig:
    identifier_column: str
    target_column: str
    target_positive_label: str
    target_negative_label: str
    numerical_features: tuple[str, ...]
    categorical_features: tuple[str, ...]

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return self.numerical_features + self.categorical_features

    @property
    def expected_columns(self) -> tuple[str, ...]:
        return (self.identifier_column, *self.feature_columns, self.target_column)

    @property
    def target_labels(self) -> frozenset[str]:
        return frozenset({self.target_positive_label, self.target_negative_label})


VALID_NUMERICAL_IMPUTATION = frozenset({"mean", "median"})
VALID_CATEGORICAL_IMPUTATION = frozenset({"most_frequent", "constant"})


@dataclass(frozen=True)
class PreprocessingConfig:
    numerical_imputation: str
    categorical_imputation: str
    scale_numerical: bool


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    enabled: bool
    collapse_no_service_levels: bool
    features: tuple[str, ...]


@dataclass(frozen=True)
class CVConfig:
    n_splits: int
    n_repeats: int

    @property
    def n_folds(self) -> int:
        return self.n_splits * self.n_repeats


@dataclass(frozen=True)
class ModelSpec:
    """One model family: fixed params, the grid searched, and the feature-pipeline variants tried."""

    name: str
    estimator: str
    engineer_features: tuple[bool, ...]
    params: Mapping[str, Any]
    search: Mapping[str, tuple[Any, ...]]

    @property
    def n_candidates(self) -> int:
        count = len(self.engineer_features)
        for values in self.search.values():
            count *= len(values)
        return count


@dataclass(frozen=True)
class TrainingConfig:
    n_jobs: int
    search_cv: CVConfig
    comparison_cv: CVConfig
    scoring: tuple[str, ...]
    selection_metric: str
    tie_breaker: str
    models: tuple[ModelSpec, ...]

    def model(self, name: str) -> ModelSpec:
        for spec in self.models:
            if spec.name == name:
                return spec
        raise KeyError(f"no model named {name!r} in training.models")


VALID_THRESHOLD_POLICIES = frozenset({"max_f1", "recall_target"})
VALID_BASELINES = frozenset({"majority_class", "contract_only"})


@dataclass(frozen=True)
class EvaluationConfig:
    models: tuple[str, ...]
    oof_cv: CVConfig
    threshold_policy: str
    recall_target: float
    threshold_grid: tuple[float, ...]
    bootstrap_resamples: int
    bootstrap_confidence: float
    primary_metric: str
    prefer_when_no_clear_difference: str
    baselines: tuple[str, ...] = ()   # reference models, reported but never recommended


CALIBRATION_METHODS = frozenset({"sigmoid"})                       # can be packaged (strictly increasing)
CALIBRATION_COMPARISONS = frozenset({"uncalibrated", "isotonic"})  # reported only
DECISION_THRESHOLD_EDGE = "decision_threshold"                     # band edge = packaged threshold, calibrated


@dataclass(frozen=True)
class RiskBand:
    name: str
    start: float | str    # probability where the band starts, or DECISION_THRESHOLD_EDGE


@dataclass(frozen=True)
class CalibrationConfig:
    method: str
    compare_methods: tuple[str, ...]
    cv: CVConfig
    reliability_bins: int
    risk_bands: tuple[RiskBand, ...]
    max_mean_gap: float
    slope_range: tuple[float, float]
    min_customers: int
    min_churners: int


VALID_INFERENCE_THRESHOLDS = frozenset({"selected", "recall_target", "default_0.5"})
RECOMMENDED_MODEL = "recommended"


@dataclass(frozen=True)
class InferenceConfig:
    artifact: str           # file name inside models_dir
    model: str              # "recommended" or a name from evaluation.models
    threshold: str          # key of the stored thresholds in evaluation_run.json
    reference_rows: int
    max_missing_features: int                          # a row with more missing features is rejected
    numerical_limits: Mapping[str, tuple[float, float]]  # hard sanity limits per numerical feature


@dataclass(frozen=True)
class QualityGateConfig:
    min_test_roc_auc: float
    min_test_average_precision: float
    max_test_ece: float
    max_metric_drop: float


@dataclass(frozen=True)
class SubgroupConfig:
    columns: tuple[str, ...]              # categorical features whose levels are the groups
    tenure_band_edges: tuple[int, ...]    # inclusive upper month of each tenure band; the last band is open
    min_churners: int                     # a group is judged only with this many churners and non-churners


@dataclass(frozen=True)
class ProjectConfig:
    random_seed: int
    raw_data_path: Path
    processed_data_dir: Path
    data_source_url: str
    data_sha256: str
    reports_dir: Path
    figures_dir: Path
    models_dir: Path
    schema: SchemaConfig
    test_size: float
    preprocessing: PreprocessingConfig
    feature_engineering: FeatureEngineeringConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    inference: InferenceConfig
    calibration: CalibrationConfig
    quality_gate: QualityGateConfig
    subgroups: SubgroupConfig


def _require(section: dict[str, Any], key: str, where: str) -> Any:
    if key not in section or section[key] is None:
        raise ConfigError(f"missing required key '{where}.{key}'")
    return section[key]


def _check_schema(schema: SchemaConfig) -> None:
    """Reject a schema that would let the identifier or target become a feature."""
    features = schema.feature_columns
    duplicated = sorted({c for c in features if features.count(c) > 1})
    if duplicated:
        raise ConfigError(f"columns listed as features more than once: {duplicated}")
    for role, column in (("identifier", schema.identifier_column), ("target", schema.target_column)):
        if column in features:
            raise ConfigError(f"the {role} column '{column}' must not be listed as a feature")
    if schema.target_positive_label == schema.target_negative_label:
        raise ConfigError("target_positive_label and target_negative_label must differ")


def _parse_cv(section: dict[str, Any], where: str) -> CVConfig:
    cv = CVConfig(
        n_splits=int(_require(section, "n_splits", where)),
        n_repeats=int(_require(section, "n_repeats", where)),
    )
    if cv.n_splits < 2:
        raise ConfigError(f"{where}.n_splits must be at least 2, got {cv.n_splits}")
    if cv.n_repeats < 1:
        raise ConfigError(f"{where}.n_repeats must be at least 1, got {cv.n_repeats}")
    return cv


def _parse_model(name: str, section: dict[str, Any]) -> ModelSpec:
    where = f"training.models.{name}"
    if not isinstance(section, dict):
        raise ConfigError(f"{where} must be a mapping")
    params = dict(section.get("params") or {})
    search_raw = dict(section.get("search") or {})
    search: dict[str, tuple[Any, ...]] = {}
    for key, values in search_raw.items():
        if not isinstance(values, list) or not values:
            raise ConfigError(f"{where}.search.{key} must be a non-empty list")
        search[key] = tuple(values)
    clash = sorted(set(params) & set(search))
    if clash:
        raise ConfigError(f"{where}: {clash} listed in both params and search")
    if "random_state" in params or "random_state" in search:
        raise ConfigError(f"{where}: random_state comes from project.random_seed; do not set it per model")
    engineer = _require(section, "engineer_features", where)
    if not isinstance(engineer, list) or not engineer or not all(isinstance(v, bool) for v in engineer):
        raise ConfigError(f"{where}.engineer_features must be a non-empty list of true/false")
    return ModelSpec(
        name=name,
        estimator=str(_require(section, "estimator", where)),
        engineer_features=tuple(dict.fromkeys(engineer)),
        params=MappingProxyType(params),
        search=MappingProxyType(search),
    )


def _parse_training(section: dict[str, Any]) -> TrainingConfig:
    scoring = tuple(_require(section, "scoring", "training"))
    if not scoring:
        raise ConfigError("training.scoring must list at least one metric")
    selection = _require(section, "selection", "training")
    metric = _require(selection, "metric", "training.selection")
    tie_breaker = _require(selection, "tie_breaker", "training.selection")
    for key, value in (("metric", metric), ("tie_breaker", tie_breaker)):
        if value not in scoring:
            raise ConfigError(f"training.selection.{key} '{value}' must be one of training.scoring {list(scoring)}")
    models_raw = _require(section, "models", "training")
    if not isinstance(models_raw, dict) or not models_raw:
        raise ConfigError("training.models must define at least one model")
    return TrainingConfig(
        n_jobs=int(section.get("n_jobs", 1)),
        search_cv=_parse_cv(_require(section, "search_cv", "training"), "training.search_cv"),
        comparison_cv=_parse_cv(_require(section, "comparison_cv", "training"), "training.comparison_cv"),
        scoring=scoring,
        selection_metric=metric,
        tie_breaker=tie_breaker,
        models=tuple(_parse_model(name, spec) for name, spec in models_raw.items()),
    )


EVALUATION_METRICS = frozenset({"accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"})


def _parse_evaluation(section: dict[str, Any], training: TrainingConfig) -> EvaluationConfig:
    where = "evaluation"
    models = tuple(_require(section, "models", where))
    known = {spec.name for spec in training.models}
    unknown = sorted(set(models) - known)
    if not models or unknown:
        raise ConfigError(f"evaluation.models must name models from training.models {sorted(known)}; got {unknown or 'none'}")

    threshold = _require(section, "threshold", where)
    oof_cv = _parse_cv(_require(threshold, "oof_cv", "evaluation.threshold"), "evaluation.threshold.oof_cv")
    if oof_cv.n_repeats != 1:
        raise ConfigError("evaluation.threshold.oof_cv.n_repeats must be 1: out-of-fold predictions need one partition")
    policy = _require(threshold, "policy", "evaluation.threshold")
    if policy not in VALID_THRESHOLD_POLICIES:
        raise ConfigError(f"evaluation.threshold.policy must be one of {sorted(VALID_THRESHOLD_POLICIES)}")
    recall_target = float(_require(threshold, "recall_target", "evaluation.threshold"))
    if not 0.0 < recall_target < 1.0:
        raise ConfigError("evaluation.threshold.recall_target must be between 0 and 1")
    grid = _require(threshold, "grid", "evaluation.threshold")
    start, stop, step = (float(_require(grid, k, "evaluation.threshold.grid")) for k in ("start", "stop", "step"))
    if not (0.0 < start < stop < 1.0 and step > 0):
        raise ConfigError("evaluation.threshold.grid needs 0 < start < stop < 1 and step > 0")
    n_steps = int(round((stop - start) / step))
    thresholds = tuple(round(start + i * step, 6) for i in range(n_steps + 1))

    bootstrap = _require(section, "bootstrap", where)
    resamples = int(_require(bootstrap, "n_resamples", "evaluation.bootstrap"))
    confidence = float(_require(bootstrap, "confidence", "evaluation.bootstrap"))
    if resamples < 100 or not 0.5 < confidence < 1.0:
        raise ConfigError("evaluation.bootstrap needs n_resamples >= 100 and 0.5 < confidence < 1")

    decision = _require(section, "decision", where)
    primary = _require(decision, "primary_metric", "evaluation.decision")
    if primary not in EVALUATION_METRICS:
        raise ConfigError(f"evaluation.decision.primary_metric must be one of {sorted(EVALUATION_METRICS)}")
    preferred = _require(decision, "prefer_when_no_clear_difference", "evaluation.decision")
    if preferred not in models:
        raise ConfigError("evaluation.decision.prefer_when_no_clear_difference must be one of evaluation.models")

    baselines = tuple(section.get("baselines") or ())
    unknown_baselines = sorted(set(baselines) - VALID_BASELINES)
    if unknown_baselines or len(set(baselines)) != len(baselines):
        raise ConfigError(f"evaluation.baselines must be distinct names from {sorted(VALID_BASELINES)}")

    return EvaluationConfig(
        baselines=baselines,
        models=models,
        oof_cv=oof_cv,
        threshold_policy=policy,
        recall_target=recall_target,
        threshold_grid=thresholds,
        bootstrap_resamples=resamples,
        bootstrap_confidence=confidence,
        primary_metric=primary,
        prefer_when_no_clear_difference=preferred,
    )


def _parse_inference(section: dict[str, Any], evaluation: EvaluationConfig, schema: SchemaConfig) -> InferenceConfig:
    where = "inference"
    artifact = str(_require(section, "artifact", where))
    if Path(artifact).name != artifact or not artifact.endswith(".joblib"):
        raise ConfigError("inference.artifact must be a bare file name ending in .joblib, e.g. churn_model.joblib")
    model = str(_require(section, "model", where))
    if model != RECOMMENDED_MODEL and model not in evaluation.models:
        raise ConfigError(
            f"inference.model must be '{RECOMMENDED_MODEL}' or one of evaluation.models {list(evaluation.models)}"
        )
    threshold = str(_require(section, "threshold", where))
    if threshold not in VALID_INFERENCE_THRESHOLDS:
        raise ConfigError(f"inference.threshold must be one of {sorted(VALID_INFERENCE_THRESHOLDS)}")
    reference_rows = int(_require(section, "reference_rows", where))
    if not 1 <= reference_rows <= 100:
        raise ConfigError("inference.reference_rows must be between 1 and 100")

    max_missing = _require(section, "max_missing_features", where)
    n_features = len(schema.feature_columns)
    if isinstance(max_missing, bool) or not isinstance(max_missing, int) or not 0 <= max_missing < n_features:
        raise ConfigError(f"inference.max_missing_features must be an integer from 0 to {n_features - 1}")

    limits_raw = _require(section, "numerical_limits", where)
    if not isinstance(limits_raw, dict) or set(limits_raw) != set(schema.numerical_features):
        raise ConfigError(
            f"inference.numerical_limits must give [min, max] for every numerical feature {list(schema.numerical_features)}"
        )
    limits: dict[str, tuple[float, float]] = {}
    for column in schema.numerical_features:
        bounds = limits_raw[column]
        if not isinstance(bounds, list | tuple) or len(bounds) != 2:
            raise ConfigError(f"inference.numerical_limits.{column} must be [min, max]")
        low, high = float(bounds[0]), float(bounds[1])
        if not 0.0 <= low < high:
            raise ConfigError(f"inference.numerical_limits.{column} needs 0 <= min < max, got [{low}, {high}]")
        limits[column] = (low, high)

    return InferenceConfig(
        artifact=artifact, model=model, threshold=threshold, reference_rows=reference_rows,
        max_missing_features=int(max_missing), numerical_limits=MappingProxyType(limits),
    )


def _parse_risk_bands(raw: Any) -> tuple[RiskBand, ...]:
    """Lowest band first; the first starts at 0, the numeric starts increase, at most one decision edge."""
    where = "calibration.risk_bands"
    if not isinstance(raw, list) or len(raw) < 2:
        raise ConfigError(f"{where} must list at least two bands")
    bands: list[RiskBand] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or set(item) != {"name", "from"}:
            raise ConfigError(f"{where}[{i}] must be {{name: ..., from: ...}}")
        name = str(item["name"]).strip()
        if not name:
            raise ConfigError(f"{where}[{i}].name must not be empty")
        start = item["from"]
        if start == DECISION_THRESHOLD_EDGE:
            bands.append(RiskBand(name, DECISION_THRESHOLD_EDGE))
            continue
        if isinstance(start, bool) or not isinstance(start, int | float):
            raise ConfigError(f"{where}[{i}].from must be a probability or '{DECISION_THRESHOLD_EDGE}', got {start!r}")
        bands.append(RiskBand(name, float(start)))
    names = [band.name for band in bands]
    if len(set(names)) != len(names):
        raise ConfigError(f"{where}: band names must be unique, got {names}")
    if bands[0].start != 0.0:
        raise ConfigError(f"{where}: the first band must start at 0.0")
    if sum(band.start == DECISION_THRESHOLD_EDGE for band in bands) > 1:
        raise ConfigError(f"{where}: '{DECISION_THRESHOLD_EDGE}' may start at most one band")
    numeric = [band.start for band in bands[1:] if band.start != DECISION_THRESHOLD_EDGE]
    if any(not 0.0 < s < 1.0 for s in numeric) or any(a >= b for a, b in zip(numeric, numeric[1:])):
        raise ConfigError(f"{where}: band starts after the first must increase strictly within (0, 1), got {numeric}")
    return tuple(bands)


def _parse_calibration(section: dict[str, Any]) -> CalibrationConfig:
    where = "calibration"
    method = str(_require(section, "method", where))
    if method not in CALIBRATION_METHODS:
        raise ConfigError(f"calibration.method must be one of {sorted(CALIBRATION_METHODS)} "
                          "(a strictly increasing map, so the ranking and the decisions are unchanged)")
    compare = tuple(section.get("compare_methods") or ())
    if len(set(compare)) != len(compare) or set(compare) - CALIBRATION_COMPARISONS:
        raise ConfigError(f"calibration.compare_methods must be distinct names from {sorted(CALIBRATION_COMPARISONS)}")
    cv = _parse_cv(_require(section, "cv", where), "calibration.cv")
    if cv.n_repeats != 1:
        raise ConfigError("calibration.cv.n_repeats must be 1: cross-fitting needs one partition")
    bins = _require(section, "reliability_bins", where)
    if isinstance(bins, bool) or not isinstance(bins, int) or not 2 <= bins <= 50:
        raise ConfigError("calibration.reliability_bins must be an integer from 2 to 50")
    tolerance = _require(section, "tolerance", where)
    gap = tolerance.get("max_mean_gap") if isinstance(tolerance, dict) else None
    if isinstance(gap, bool) or not isinstance(gap, int | float) or not 0.0 < gap < 0.5:
        raise ConfigError("calibration.tolerance.max_mean_gap must be a number strictly between 0 and 0.5")
    slope = tolerance.get("slope_range")
    if (not isinstance(slope, list) or len(slope) != 2
            or any(isinstance(s, bool) or not isinstance(s, int | float) for s in slope)
            or not 0.0 < slope[0] < 1.0 < slope[1]):
        raise ConfigError("calibration.tolerance.slope_range must be [low, high] with 0 < low < 1 < high")
    recalibration = _require(section, "recalibration", where)
    sizes = [recalibration.get(k) if isinstance(recalibration, dict) else None
             for k in ("min_customers", "min_churners")]
    if any(isinstance(s, bool) or not isinstance(s, int) or s < 10 for s in sizes) or sizes[1] > sizes[0]:
        raise ConfigError("calibration.recalibration needs integers min_customers >= min_churners >= 10")
    return CalibrationConfig(method=method, compare_methods=compare, cv=cv, reliability_bins=bins,
                             risk_bands=_parse_risk_bands(_require(section, "risk_bands", where)),
                             max_mean_gap=float(gap), slope_range=(float(slope[0]), float(slope[1])),
                             min_customers=sizes[0], min_churners=sizes[1])


def _parse_quality_gate(section: dict[str, Any]) -> QualityGateConfig:
    values = {}
    for key in ("min_test_roc_auc", "min_test_average_precision", "max_test_ece", "max_metric_drop"):
        value = _require(section, key, "quality_gate")
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0.0 < value < 1.0:
            raise ConfigError(f"quality_gate.{key} must be a number strictly between 0 and 1")
        values[key] = float(value)
    return QualityGateConfig(**values)


def _parse_subgroups(section: dict[str, Any], schema: SchemaConfig) -> SubgroupConfig:
    where = "subgroups"
    columns = _require(section, "columns", where)
    if (not isinstance(columns, list) or len(set(columns)) != len(columns)
            or any(c not in schema.categorical_features for c in columns)):
        raise ConfigError("subgroups.columns must be distinct names from schema.categorical_features")
    edges = section.get("tenure_band_edges") or []
    if (not isinstance(edges, list)
            or any(isinstance(e, bool) or not isinstance(e, int) or e < 0 for e in edges)
            or any(a >= b for a, b in zip(edges, edges[1:]))):
        raise ConfigError("subgroups.tenure_band_edges must be strictly increasing whole months >= 0")
    if not columns and not edges:
        raise ConfigError("subgroups needs at least one column or tenure band edge")
    minimum = _require(section, "min_churners", where)
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 5:
        raise ConfigError("subgroups.min_churners must be an integer >= 5")
    return SubgroupConfig(columns=tuple(columns), tenure_band_edges=tuple(edges), min_churners=minimum)


def _parse_sha256(value: Any) -> str:
    """The pinned dataset hash is mandatory: without it a changed upstream file would go unnoticed."""
    text = str(value or "").strip().lower()
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise ConfigError("data.sha256 must be the 64-character hex SHA-256 of the raw dataset")
    return text


def load_config(path: Path | str = DEFAULT_CONFIG_PATH, root: Path = PROJECT_ROOT) -> ProjectConfig:
    """Read and validate a config file. Relative paths are resolved against ``root``."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    project = _require(raw, "project", "config")
    data = _require(raw, "data", "config")
    reports = _require(raw, "reports", "config")
    models = _require(raw, "models", "config")
    schema_raw = _require(raw, "schema", "config")

    labels = {
        key: _require(schema_raw, key, "schema")
        for key in ("target_positive_label", "target_negative_label")
    }
    for key, value in labels.items():
        if not isinstance(value, str):
            raise ConfigError(
                f"schema.{key} must be a string, got {value!r}; quote it, e.g. \"Yes\""
            )

    schema = SchemaConfig(
        identifier_column=_require(schema_raw, "identifier_column", "schema"),
        target_column=_require(schema_raw, "target_column", "schema"),
        numerical_features=tuple(_require(schema_raw, "numerical_features", "schema")),
        categorical_features=tuple(_require(schema_raw, "categorical_features", "schema")),
        **labels,
    )
    _check_schema(schema)

    split = _require(raw, "split", "config")
    test_size = float(_require(split, "test_size", "split"))
    if not 0.0 < test_size < 1.0:
        raise ConfigError(f"split.test_size must be between 0 and 1, got {test_size}")

    prep = _require(raw, "preprocessing", "config")
    preprocessing = PreprocessingConfig(
        numerical_imputation=_require(prep, "numerical_imputation", "preprocessing"),
        categorical_imputation=_require(prep, "categorical_imputation", "preprocessing"),
        scale_numerical=bool(_require(prep, "scale_numerical", "preprocessing")),
    )
    if preprocessing.numerical_imputation not in VALID_NUMERICAL_IMPUTATION:
        raise ConfigError(
            f"preprocessing.numerical_imputation must be one of {sorted(VALID_NUMERICAL_IMPUTATION)}"
        )
    if preprocessing.categorical_imputation not in VALID_CATEGORICAL_IMPUTATION:
        raise ConfigError(
            f"preprocessing.categorical_imputation must be one of {sorted(VALID_CATEGORICAL_IMPUTATION)}"
        )

    fe = _require(raw, "feature_engineering", "config")
    feature_engineering = FeatureEngineeringConfig(
        enabled=bool(_require(fe, "enabled", "feature_engineering")),
        collapse_no_service_levels=bool(_require(fe, "collapse_no_service_levels", "feature_engineering")),
        features=tuple(fe.get("features") or ()),
    )

    training = _parse_training(_require(raw, "training", "config"))
    evaluation = _parse_evaluation(_require(raw, "evaluation", "config"), training)
    return ProjectConfig(
        random_seed=int(_require(project, "random_seed", "project")),
        raw_data_path=root / _require(data, "raw_path", "data"),
        processed_data_dir=root / _require(data, "processed_dir", "data"),
        data_source_url=_require(data, "source_url", "data"),
        data_sha256=_parse_sha256(data.get("sha256")),
        reports_dir=root / _require(reports, "dir", "reports"),
        figures_dir=root / _require(reports, "figures_dir", "reports"),
        models_dir=root / _require(models, "dir", "models"),
        schema=schema,
        test_size=test_size,
        preprocessing=preprocessing,
        feature_engineering=feature_engineering,
        training=training,
        evaluation=evaluation,
        inference=_parse_inference(_require(raw, "inference", "config"), evaluation, schema),
        calibration=_parse_calibration(_require(raw, "calibration", "config")),
        quality_gate=_parse_quality_gate(_require(raw, "quality_gate", "config")),
        subgroups=_parse_subgroups(_require(raw, "subgroups", "config"), schema),
    )


@lru_cache(maxsize=1)
def get_config() -> ProjectConfig:
    """The project's default config, read once per process."""
    return load_config()
