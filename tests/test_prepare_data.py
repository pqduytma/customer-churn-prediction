"""Tests for src/data/prepare_data.py: the frozen, audited train/test split."""
from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from src.data.clean_data import clean_raw_data
from src.data.prepare_data import (
    MANIFEST_FILE,
    HeldOutTestAccessError,
    SplitIntegrityError,
    ids_fingerprint,
    load_split,
    prepare_train_test,
    save_split,
)
from src.data.validate_data import audit_split
from src.features.feature_engineering import ALL_ENGINEERED, ENGINEERED_FEATURES, ChurnFeatureEngineer
from src.features.preprocessing import build_feature_pipeline
from src.data.load_data import load_raw_data
from tests.conftest import build_raw_frame


@pytest.fixture(scope="module")
def real_config(config):
    if not config.raw_data_path.exists():
        pytest.skip("raw dataset not downloaded: run scripts/download_data.py")
    return config


@pytest.fixture(scope="module")
def prepared(real_config):
    return prepare_train_test(real_config)


@pytest.fixture
def tmp_config(real_config, tmp_path):
    return replace(real_config, processed_data_dir=tmp_path)


def test_ids_fingerprint_is_order_independent():
    assert ids_fingerprint(pd.Series(["b", "a"])) == ids_fingerprint(pd.Series(["a", "b"]))
    assert ids_fingerprint(pd.Series(["a"])) != ids_fingerprint(pd.Series(["b"]))


def test_cleaning_is_row_wise_so_cleaning_before_the_split_cannot_leak(schema):
    """Cleaning a subset gives exactly the rows that cleaning everything gives."""
    raw = build_raw_frame(schema, n_rows=30)
    raw["TotalCharges"] = raw["TotalCharges"].astype(str)
    raw.loc[0, ["tenure", "TotalCharges"]] = [0, " "]
    whole = clean_raw_data(raw, schema).data.set_index(schema.identifier_column)
    part = clean_raw_data(raw.iloc[[0, 5, 17]], schema).data.set_index(schema.identifier_column)
    pd.testing.assert_frame_equal(part, whole.loc[part.index])


class TestPrepareTrainTest:
    def test_split_matches_the_milestone_requirements(self, prepared, real_config):
        split = prepared.split
        assert real_config.test_size == 0.2 and real_config.random_seed == 42
        assert (len(split.X_train), len(split.X_test)) == (5634, 1409)
        assert split.y_train.mean() == pytest.approx(split.y_test.mean(), abs=0.001)

    def test_is_reproducible_across_runs(self, prepared, real_config):
        again = prepare_train_test(real_config)
        assert prepared.split.X_test.index.equals(again.split.X_test.index)
        assert prepared.split.X_test.index.equals(prepared.resplit_test_index)

    def test_features_exclude_identifier_and_target(self, prepared, schema):
        assert list(prepared.split.X_train.columns) == list(schema.feature_columns)

    def test_full_leakage_audit_passes_on_the_real_split(self, prepared, real_config):
        split = prepared.split
        pipeline = build_feature_pipeline(real_config).fit(split.X_train, split.y_train)
        report, scores = audit_split(
            X_train=split.X_train, X_test=split.X_test, y_train=split.y_train, y_test=split.y_test,
            train_ids=prepared.train_ids, test_ids=prepared.test_ids, schema=real_config.schema,
            test_size=real_config.test_size, resplit_test_index=prepared.resplit_test_index,
            engineered_definitions=ENGINEERED_FEATURES,
            engineered_X_train=ChurnFeatureEngineer(features=ALL_ENGINEERED).fit_transform(split.X_train),
            fitted_pipeline=pipeline,
        )
        assert report.passed, report.to_markdown()
        assert report.by_status("FAIL") == []
        assert scores.max() < 0.95


class TestSavedSplit:
    def test_round_trip_preserves_rows_types_and_ids(self, prepared, tmp_config):
        save_split(prepared, tmp_config)
        X, y, ids = load_split("train", tmp_config)
        pd.testing.assert_frame_equal(
            X.reset_index(drop=True), prepared.split.X_train.reset_index(drop=True), check_dtype=False
        )
        assert X["tenure"].dtype.kind == "i" and X["TotalCharges"].dtype.kind == "f"
        assert y.tolist() == prepared.split.y_train.tolist()
        assert ids.tolist() == prepared.train_ids.tolist()

    def test_manifest_records_sizes_balance_and_fingerprints(self, prepared, tmp_config):
        paths = save_split(prepared, tmp_config)
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        assert manifest["random_seed"] == 42 and manifest["test_size"] == 0.2
        assert manifest["splits"]["test"]["rows"] == 1409
        assert manifest["splits"]["test"]["customer_ids_sha256"] == ids_fingerprint(prepared.test_ids)
        assert "customerID" not in manifest["feature_columns"]

    def test_test_split_requires_explicit_final_evaluation(self, prepared, tmp_config):
        save_split(prepared, tmp_config)
        with pytest.raises(HeldOutTestAccessError, match="final evaluation"):
            load_split("test", tmp_config)
        X_test, y_test, _ = load_split("test", tmp_config, final_evaluation=True)
        assert len(X_test) == 1409 and y_test.sum() == prepared.split.y_test.sum()

    def test_tampered_split_is_rejected(self, prepared, tmp_config):
        paths = save_split(prepared, tmp_config)
        frame = pd.read_csv(paths["train"])
        frame.iloc[:-1].to_csv(paths["train"], index=False)  # a row went missing
        with pytest.raises(SplitIntegrityError):
            load_split("train", tmp_config)

    def test_edited_content_is_rejected(self, prepared, tmp_config):
        """Audit finding L8: same rows and IDs, one label flipped, is still detected."""
        paths = save_split(prepared, tmp_config)
        frame = pd.read_csv(paths["train"], keep_default_na=False)
        frame.loc[0, "Churn"] = 1 - frame.loc[0, "Churn"]
        frame.to_csv(paths["train"], index=False, lineterminator="\n")
        with pytest.raises(SplitIntegrityError, match="modified after the split was frozen"):
            load_split("train", tmp_config)

    def test_manifest_records_file_hashes(self, prepared, tmp_config):
        from src.data.load_data import file_sha256

        paths = save_split(prepared, tmp_config)
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        for name in ("train", "test"):
            assert manifest["splits"][name]["file_sha256"] == file_sha256(paths[name])
        assert b"\r\n" not in paths["train"].read_bytes()   # same bytes, so same hash, on every OS

    def test_manifest_without_file_hashes_asks_for_a_refreeze(self, prepared, tmp_config):
        paths = save_split(prepared, tmp_config)
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        del manifest["splits"]["train"]["file_sha256"]
        paths["manifest"].write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(SplitIntegrityError, match="prepare_data.py"):
            load_split("train", tmp_config)

    def test_missing_manifest_points_to_the_script(self, tmp_config):
        with pytest.raises(FileNotFoundError, match="prepare_data.py"):
            load_split("train", tmp_config)
        assert not (tmp_config.processed_data_dir / MANIFEST_FILE).exists()
