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

    return ProjectConfig(
        random_seed=int(_require(project, "random_seed", "project")),
        raw_data_path=root / _require(data, "raw_path", "data"),
        processed_data_dir=root / _require(data, "processed_dir", "data"),
        data_source_url=_require(data, "source_url", "data"),
        data_sha256=str(data.get("sha256") or ""),
        reports_dir=root / _require(reports, "dir", "reports"),
        figures_dir=root / _require(reports, "figures_dir", "reports"),
        models_dir=root / _require(models, "dir", "models"),
        schema=schema,
        test_size=test_size,
        preprocessing=preprocessing,
        feature_engineering=feature_engineering,
        training=_parse_training(_require(raw, "training", "config")),
    )


@lru_cache(maxsize=1)
def get_config() -> ProjectConfig:
    """The project's default config, read once per process."""
    return load_config()
