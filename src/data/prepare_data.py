"""Leakage-safe preparation of the training and test sets.

``prepare_train_test`` runs the whole chain: load, validate, clean (row-wise
only), separate X / y / IDs, then a stratified, seeded split. ``save_split``
freezes the result to ``data/processed/`` together with a manifest (sizes,
class balance and a fingerprint of each split's customer IDs). From then on,
every later milestone reads the *same* split through ``load_split``. The split
is decided once and is never re-drawn by a training script.

Integrity: the manifest also records each CSV's SHA-256, so ``load_split``
refuses a file whose content (features or labels) was edited after the split
was frozen, not only one with different rows.

Test-set isolation: ``load_split("test")`` refuses unless the caller passes
``final_evaluation=True``. Model selection, tuning and feature selection use
the training split (with cross-validation) only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from src.config import ProjectConfig, get_config
from src.data.clean_data import CleaningResult, clean_raw_data, split_features_target
from src.data.load_data import file_sha256, load_raw_data
from src.data.split_data import DataSplit, split_train_test
from src.data.validate_data import ValidationReport, validate_raw_data

SPLIT_FILES = {"train": "train.csv", "test": "test.csv"}
MANIFEST_FILE = "split_manifest.json"


class SplitIntegrityError(RuntimeError):
    """A saved split no longer matches its manifest."""


class HeldOutTestAccessError(PermissionError):
    """The test split was requested outside final evaluation."""


@dataclass
class PreparedData:
    split: DataSplit
    train_ids: pd.Series
    test_ids: pd.Series
    validation: ValidationReport
    cleaning: CleaningResult
    resplit_test_index: pd.Index  # from an independent second split, for the reproducibility check


def ids_fingerprint(ids: pd.Series) -> str:
    """Order-independent SHA-256 of a set of customer IDs."""
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode("utf-8")).hexdigest()


def prepare_train_test(config: ProjectConfig | None = None) -> PreparedData:
    config = config or get_config()
    schema = config.schema
    raw = load_raw_data(config=config)
    validation = validate_raw_data(raw, schema)
    cleaning = clean_raw_data(raw, schema)  # raises on validation errors

    X, y = split_features_target(cleaning.data, schema)
    ids = cleaning.data[schema.identifier_column]
    split = split_train_test(X, y, config.test_size, config.random_seed)
    resplit = split_train_test(X, y, config.test_size, config.random_seed)

    return PreparedData(
        split=split,
        train_ids=ids.loc[split.X_train.index],
        test_ids=ids.loc[split.X_test.index],
        validation=validation,
        cleaning=cleaning,
        resplit_test_index=resplit.X_test.index,
    )


def build_manifest(prepared: PreparedData, config: ProjectConfig,
                   file_hashes: dict[str, str] | None = None) -> dict:
    """Sizes, class balance and fingerprints of the split; ``file_hashes`` adds each CSV's SHA-256."""
    split = prepared.split
    file_hashes = file_hashes or {}
    manifest = {
        "raw_data_sha256": file_sha256(config.raw_data_path),
        "test_size": config.test_size,
        "random_seed": config.random_seed,
        "stratified_on": config.schema.target_column,
        "feature_columns": list(split.X_train.columns),
        "splits": {
            name: {
                "rows": len(X),
                "churned": int(y.sum()),
                "churn_rate": round(float(y.mean()), 6),
                "customer_ids_sha256": ids_fingerprint(ids),
                **({"file_sha256": file_hashes[name]} if name in file_hashes else {}),
            }
            for name, X, y, ids in (
                ("train", split.X_train, split.y_train, prepared.train_ids),
                ("test", split.X_test, split.y_test, prepared.test_ids),
            )
        },
    }
    return manifest


def save_split(prepared: PreparedData, config: ProjectConfig | None = None) -> dict[str, Path]:
    """Write train.csv, test.csv (ID + features + target) and the manifest."""
    config = config or get_config()
    schema = config.schema
    out_dir = config.processed_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, X, y, ids in (
        ("train", prepared.split.X_train, prepared.split.y_train, prepared.train_ids),
        ("test", prepared.split.X_test, prepared.split.y_test, prepared.test_ids),
    ):
        frame = pd.concat([ids, X, y], axis=1)
        paths[name] = out_dir / SPLIT_FILES[name]
        # "\n" on every platform, so the file hash in the manifest does not depend on the OS.
        frame.to_csv(paths[name], index=False, lineterminator="\n")
    file_hashes = {name: file_sha256(paths[name]) for name in SPLIT_FILES}
    paths["manifest"] = out_dir / MANIFEST_FILE
    manifest = build_manifest(prepared, config, file_hashes)
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return paths


def load_split(
    name: Literal["train", "test"],
    config: ProjectConfig | None = None,
    *,
    final_evaluation: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load a saved split as (X, y, customer_ids), verified against the manifest.

    The test split requires ``final_evaluation=True``: a deliberate, searchable
    marker that the held-out data is being used, and only for the final score.
    """
    if name not in SPLIT_FILES:
        raise ValueError(f"unknown split {name!r}; expected 'train' or 'test'")
    if name == "test" and not final_evaluation:
        raise HeldOutTestAccessError(
            "The test split is reserved for final evaluation. Use the training split "
            "(with cross-validation) for model selection, tuning and feature selection, "
            "or pass final_evaluation=True for the final score."
        )
    config = config or get_config()
    schema = config.schema
    directory = config.processed_data_dir
    manifest_path = directory / MANIFEST_FILE
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found. Run `python scripts/prepare_data.py` first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected = manifest["splits"][name]
    path = directory / SPLIT_FILES[name]
    if "file_sha256" not in expected:
        raise SplitIntegrityError(
            f"{manifest_path.name} has no file hash for the {name} split (written before Milestone 8). "
            "Run `python scripts/prepare_data.py` to re-freeze it; the split itself does not change."
        )
    actual_hash = file_sha256(path)
    if actual_hash != expected["file_sha256"]:
        raise SplitIntegrityError(
            f"{path.name} was modified after the split was frozen: SHA-256 {actual_hash[:12]}... vs "
            f"{expected['file_sha256'][:12]}... in {manifest_path.name}"
        )

    frame = pd.read_csv(path, keep_default_na=False, na_values=[""])
    ids = frame[schema.identifier_column].astype(str)
    X = frame[manifest["feature_columns"]]
    y = frame[schema.target_column].astype("int64")

    actual = {"rows": len(frame), "customer_ids_sha256": ids_fingerprint(ids)}
    if actual["rows"] != expected["rows"] or actual["customer_ids_sha256"] != expected["customer_ids_sha256"]:
        raise SplitIntegrityError(f"{name} split does not match {manifest_path.name}: {actual} vs {expected}")
    return X, y, ids
