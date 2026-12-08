"""Load configs/config.yaml into typed, validated settings.

Modules receive a :class:`ProjectConfig` instead of reading YAML themselves, so
a typo in the config fails once, here, with a clear message.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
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
    )


@lru_cache(maxsize=1)
def get_config() -> ProjectConfig:
    """The project's default config, read once per process."""
    return load_config()
