"""Tests for src/config.py and src/data/load_data.py."""
from __future__ import annotations

import textwrap

import pytest
import yaml

from src.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from src.data.load_data import file_sha256, load_raw_data


class TestConfig:
    def test_project_config_loads_and_resolves_paths(self, config):
        assert config.random_seed == 42
        assert config.raw_data_path.is_absolute()
        assert config.raw_data_path.name == "Telco-Customer-Churn.csv"

    def test_target_labels_are_strings_not_yaml_booleans(self, schema):
        assert schema.target_positive_label == "Yes"
        assert schema.target_negative_label == "No"

    def test_every_column_has_exactly_one_role(self, schema):
        columns = schema.expected_columns
        assert len(columns) == len(set(columns)) == 21

    @pytest.fixture
    def write_config(self, tmp_path):
        base = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))

        def write(mutate=None, text=None):
            path = tmp_path / "config.yaml"
            if text is None:
                data = base if mutate is None else mutate(base) or base
                text = yaml.safe_dump(data)
            path.write_text(text, encoding="utf-8")
            return path

        return write

    def test_identifier_listed_as_feature_is_rejected(self, write_config):
        def add_id(cfg):
            cfg["schema"]["categorical_features"].append("customerID")

        with pytest.raises(ConfigError, match="identifier column 'customerID'"):
            load_config(write_config(add_id))

    def test_target_listed_as_feature_is_rejected(self, write_config):
        def add_target(cfg):
            cfg["schema"]["categorical_features"].append("Churn")

        with pytest.raises(ConfigError, match="target column 'Churn'"):
            load_config(write_config(add_target))

    def test_unquoted_yes_no_labels_are_rejected(self, write_config):
        text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8").replace('"Yes"', "Yes").replace('"No"', "No")
        with pytest.raises(ConfigError, match="must be a string"):
            load_config(write_config(text=text))

    def test_missing_section_is_rejected(self, write_config):
        with pytest.raises(ConfigError, match="config.data"):
            load_config(write_config(text=textwrap.dedent("project: {random_seed: 1}\n")))

    @pytest.mark.parametrize("value", [None, "", "abc123", "Z" * 64])
    def test_dataset_hash_is_mandatory(self, tmp_path, value):
        """Audit finding L6: without a pinned hash a changed upstream file would go unnoticed."""
        import yaml

        from src.config import DEFAULT_CONFIG_PATH, ConfigError, load_config

        data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        data["data"]["sha256"] = value
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(ConfigError, match="data.sha256"):
            load_config(path)

    def test_missing_file_is_rejected(self, tmp_path):
        with pytest.raises(ConfigError, match="not found"):
            load_config(tmp_path / "absent.yaml")


class TestLoadRawData:
    def test_keeps_blanks_as_text_so_the_column_stays_object(self, tmp_path, raw_frame, config):
        raw_frame["TotalCharges"] = raw_frame["TotalCharges"].astype(str)
        raw_frame.loc[0, "TotalCharges"] = " "
        raw_frame.loc[1, "MultipleLines"] = "NA"
        path = tmp_path / "raw.csv"
        raw_frame.to_csv(path, index=False)

        df = load_raw_data(path, config=config)

        assert df["TotalCharges"].dtype == object
        assert df.loc[0, "TotalCharges"] == " "
        assert df.loc[1, "MultipleLines"] == "NA"
        assert not df.isna().any().any()

    def test_infers_numeric_dtypes_for_clean_numeric_columns(self, tmp_path, raw_frame, config):
        path = tmp_path / "raw.csv"
        raw_frame.to_csv(path, index=False)
        df = load_raw_data(path, config=config)
        assert df["tenure"].dtype.kind == "i"
        assert df["MonthlyCharges"].dtype.kind == "f"

    def test_missing_file_points_to_the_download_script(self, tmp_path, config):
        with pytest.raises(FileNotFoundError, match="download_data.py"):
            load_raw_data(tmp_path / "absent.csv", config=config)

    def test_real_file_matches_the_pinned_checksum(self, config):
        if not config.raw_data_path.exists():
            pytest.skip("raw dataset not downloaded: run scripts/download_data.py")
        assert file_sha256(config.raw_data_path) == config.data_sha256

    def test_real_file_loads_with_expected_shape(self, config):
        if not config.raw_data_path.exists():
            pytest.skip("raw dataset not downloaded: run scripts/download_data.py")
        df = load_raw_data(config=config)
        assert df.shape == (7043, 21)
        assert sorted(df.columns) == sorted(config.schema.expected_columns)
