# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for CLI utility functions, specifically the common_setup function."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from nemo_safe_synthesizer.cli.settings import CLISettings
from nemo_safe_synthesizer.cli.utils import (
    _apply_inference_cli_overrides,
    _propagate_runtime_settings_to_env,
    common_setup,
    merge_overrides,
)
from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.config.column_classification import ColumnClassificationParameters
from nemo_safe_synthesizer.data_processing.csv_source import CsvSource


@pytest.fixture
def registry_with_dataset(tmp_path: Path, dummy_csv: Path) -> Path:
    """Create a dataset registry YAML file that references a CSV."""
    registry_path = tmp_path / "registry.yaml"
    registry_path.write_text(f"""
datasets:
  - name: my-dataset
    url: {dummy_csv}
    overrides:
      training:
        batch_size: 16
        learning_rate: 0.01
      replace_pii: null
""")
    return registry_path


@pytest.fixture
def registry_with_base_url(tmp_path: Path) -> Path:
    """Create a dataset registry YAML with base_url and a data file."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_file = data_dir / "test_data.csv"
    csv_file.write_text("x,y,z\na,b,c\nd,e,f\n")

    registry_path = tmp_path / "registry.yaml"
    registry_path.write_text(f"""
base_url: {data_dir}
datasets:
  - name: test-data
    url: test_data.csv
    overrides:
      generation:
        num_records: 500
""")
    return registry_path


@pytest.fixture
def patched_common_setup_dependencies(mock_workdir: MagicMock, mock_logger: MagicMock):
    """Patch dependencies needed to test common_setup.

    This fixture patches:
    - _create_workdir: returns mock workdir
    - initialize_wandb_run: mocked to avoid wandb dependency
    - _initialize_logging_for_cli_from_settings: returns mock logger

    Yields a dict with all mocks for assertions.
    """
    with (
        patch("nemo_safe_synthesizer.cli.utils._create_workdir") as mock_create_workdir,
        patch("nemo_safe_synthesizer.cli.utils.initialize_wandb_run") as mock_init_wandb,
        patch("nemo_safe_synthesizer.cli.utils._initialize_logging_for_cli_from_settings") as mock_init_logging,
    ):
        mock_create_workdir.return_value = mock_workdir
        mock_init_logging.return_value = mock_logger

        yield {
            "create_workdir": mock_create_workdir,
            "init_wandb": mock_init_wandb,
            "init_logging": mock_init_logging,
            "workdir": mock_workdir,
            "logger": mock_logger,
        }


class TestCommonSetupDatasetRegistry:
    """Tests for dataset registry logic in common_setup (steps 3, 4, 5)."""

    def test_load_dataset_without_registry(
        self,
        dummy_csv: Path,
        patched_common_setup_dependencies: dict,
    ):
        """Test step 3: An empty DatasetRegistry is created when not specified."""
        settings = CLISettings.from_cli_kwargs(
            data_source=str(dummy_csv),
            dataset_registry=None,
        )

        _, _, df, _ = common_setup(settings)

        # Verify the common_setup completed successfully
        # A CSV is handed to the SDK as its bytes, which the SDK reads with every cell as text.
        assert isinstance(df, CsvSource)
        assert list(df.read_text().columns) == ["col1", "col2"]
        assert len(df.read_text()) == 2

    def test_load_other_url_with_registry(
        self,
        dummy_csv: Path,
        registry_with_base_url: Path,
        patched_common_setup_dependencies: dict,
    ):
        """Test step 3: DatasetRegistry is created from YAML file when specified."""
        settings = CLISettings.from_cli_kwargs(
            data_source=str(dummy_csv),
            dataset_registry=str(registry_with_base_url),
        )

        _, _, df, _ = common_setup(settings)

        # Verify the common_setup completed successfully
        # A CSV is handed to the SDK as its bytes, which the SDK reads with every cell as text.
        assert isinstance(df, CsvSource)
        assert list(df.read_text().columns) == ["col1", "col2"]
        assert len(df.read_text()) == 2

    def test_load_dataset_by_name_from_registry(
        self,
        registry_with_dataset: Path,
        patched_common_setup_dependencies: dict,
    ):
        """Test step 4: Dataset is loaded by name when it exists in registry."""
        settings = CLISettings.from_cli_kwargs(
            data_source="my-dataset",  # Name in registry, not a file path
            dataset_registry=str(registry_with_dataset),
        )

        _, _, df, _ = common_setup(settings)

        # Verify dataset was loaded from registry
        # A CSV is handed to the SDK as its bytes, which the SDK reads with every cell as text.
        assert isinstance(df, CsvSource)
        assert list(df.read_text().columns) == ["col1", "col2"]
        assert len(df.read_text()) == 2

    def test_load_dataset_with_base_url(
        self,
        registry_with_base_url: Path,
        patched_common_setup_dependencies: dict,
    ):
        """Test step 4: Dataset URL is resolved relative to base_url."""
        settings = CLISettings.from_cli_kwargs(
            data_source="test-data",  # Name in registry
            dataset_registry=str(registry_with_base_url),
        )

        _, _, df, _ = common_setup(settings)

        # Verify dataset was loaded with base_url resolution
        # A CSV is handed to the SDK as its bytes, which the SDK reads with every cell as text.
        assert isinstance(df, CsvSource)
        assert list(df.read_text().columns) == ["x", "y", "z"]
        assert len(df.read_text()) == 2

    def test_apply_dataset_overrides_to_config(
        self,
        registry_with_dataset: Path,
        patched_common_setup_dependencies: dict,
    ):
        """Test step 5: Dataset overrides from registry are applied to config."""
        settings = CLISettings.from_cli_kwargs(
            data_source="my-dataset",
            dataset_registry=str(registry_with_dataset),
        )

        _, config, _, _ = common_setup(settings)

        # Verify overrides from registry are applied to config
        assert config.training.batch_size == 16
        assert config.training.learning_rate == 0.01

    def test_cli_overrides_take_precedence(
        self,
        registry_with_dataset: Path,
        patched_common_setup_dependencies: dict,
    ):
        """Test step 5: CLI overrides take precedence over dataset overrides."""
        settings = CLISettings.from_cli_kwargs(
            data_source="my-dataset",
            dataset_registry=str(registry_with_dataset),
            synthesis_overrides={
                "training": {
                    "batch_size": 32,  # Should override registry's 16
                }
            },
        )

        _, config, _, _ = common_setup(settings)

        # CLI override should take precedence
        assert config.training.batch_size == 32
        # Dataset override should still be applied for learning_rate
        assert config.training.learning_rate == 0.01

    def test_merge_dataset_and_cli_overrides(
        self,
        registry_with_base_url: Path,
        patched_common_setup_dependencies: dict,
    ):
        """Test step 5: Dataset and CLI overrides are merged correctly."""
        settings = CLISettings.from_cli_kwargs(
            data_source="test-data",
            dataset_registry=str(registry_with_base_url),
            synthesis_overrides={
                "training": {
                    "batch_size": 8,
                },
                "data": {
                    "holdout": 0.1,
                },
            },
        )

        _, config, _, _ = common_setup(settings)

        # Dataset override from registry
        assert config.generation.num_records == 500
        # CLI overrides
        assert config.training.batch_size == 8
        assert config.data.holdout == 0.1

    def test_resume_uses_registry_data_without_registry_config_overrides(
        self,
        registry_with_base_url: Path,
        patched_common_setup_dependencies: dict,
    ):
        """Resume treats dataset registry overrides as default-like, not runtime overrides."""
        settings = CLISettings.from_cli_kwargs(
            data_source="test-data",
            dataset_registry=str(registry_with_base_url),
            synthesis_overrides={
                "generation": {
                    "temperature": 0.7,
                },
            },
        )

        _, config, df, _ = common_setup(settings, resume=True)

        # A CSV is handed to the SDK as its bytes, which the SDK reads with every cell as text.
        assert isinstance(df, CsvSource)
        assert list(df.read_text().columns) == ["x", "y", "z"]
        assert config.generation.num_records == 1000
        assert config.generation.temperature == 0.7

    def test_overrides_config_registry_and_cli(
        self,
        registry_with_dataset: Path,
        patched_common_setup_dependencies: dict,
        tmp_path: Path,
    ):
        """Test that dataset overrides from config file, registry and CLI are merged correctly."""
        # Precedence is (1) CLI, (2) registry, (3) config file

        # Config file with base values overriding SafeSynthesizerParameters defaults
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
training:
  num_input_records_to_sample: 150
  learning_rate: 0.05
  batch_size: 8
generation:
  structured_generation:
    enabled: true
""")

        # Overrides from registry for reference (see registry_with_dataset fixture)
        # training:
        #   batch_size: 16
        #   learning_rate: 0.01
        # replace_pii: null

        # CLI overrides in synthesis_overrides
        settings = CLISettings.from_cli_kwargs(
            data_source="my-dataset",
            dataset_registry=str(registry_with_dataset),
            synthesis_overrides={
                "training": {
                    "batch_size": 32,
                },
                "generation": {
                    "num_records": 496,
                },
            },
            config_path=str(config_file),
        )

        _, config, _, _ = common_setup(settings)

        # Only given in config file
        assert config.training.num_input_records_to_sample == 150
        assert config.generation.structured_generation.enabled
        # Only given in registry
        assert config.replace_pii is None
        # Only given in CLI
        assert config.generation.num_records == 496
        # Present in config file and registry, registry takes precedence
        assert config.training.learning_rate == 0.01
        # Present in config file, registry, and CLI, CLI takes precedence
        assert config.training.batch_size == 32


class TestCommonSetupWithoutRegistry:
    """Tests for common_setup when no dataset registry is used."""

    def test_load_csv_directly_from_url(
        self,
        dummy_csv: Path,
        patched_common_setup_dependencies: dict,
    ):
        """Test that CSV is loaded directly when no registry is specified."""
        settings = CLISettings.from_cli_kwargs(
            data_source=str(dummy_csv),
        )

        _, _, df, _ = common_setup(settings)

        assert isinstance(df, CsvSource)
        text = df.read_text()
        assert list(text.columns) == ["col1", "col2"]
        assert len(text) == 2

    def test_apply_cli_overrides_without_registry(
        self,
        dummy_csv: Path,
        patched_common_setup_dependencies: dict,
    ):
        """Test that CLI overrides are applied when no registry is used."""
        settings = CLISettings.from_cli_kwargs(
            data_source=str(dummy_csv),
            synthesis_overrides={
                "generation": {
                    "num_records": 100,
                    "temperature": 0.7,
                },
            },
        )

        _, config, _, _ = common_setup(settings)

        assert config.generation.num_records == 100
        assert config.generation.temperature == 0.7


class TestMergeOverrides:
    """Tests for config-file and CLI override merging."""

    def test_partial_config_keeps_validator_and_factory_defaults_implicit(self, tmp_path: Path):
        """Partial config files preserve only explicitly supplied nested fields."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
generation:
  num_records: 77
""")

        config = merge_overrides(config_file, {})

        assert config.generation.num_records == 77
        assert config.generation.structured_generation.enabled is False
        sparse = config.model_dump(exclude_unset=True)
        assert sparse["generation"] == {"num_records": 77}
        assert "data" not in sparse
        assert "replace_pii" not in sparse
        assert "evaluation" not in sparse

    @pytest.mark.parametrize(
        ("config_contents", "overrides", "expected"),
        [
            (None, {"unknown_fields": "ignore", "unknown": True}, {"unknown_fields": "ignore"}),
            (
                "unknown_fields: ignore\ngeneration:\n  num_records: 77\n",
                {"generation": {"unknown": True}},
                {"generation": {"num_records": 77}, "unknown_fields": "ignore"},
            ),
        ],
    )
    def test_unknown_override_is_ignored(
        self,
        tmp_path: Path,
        config_contents: str | None,
        overrides: dict[str, object],
        expected: dict[str, object],
    ):
        config_file = None
        if config_contents is not None:
            config_file = tmp_path / "config.yaml"
            config_file.write_text(config_contents)

        config = merge_overrides(config_file, overrides)

        assert config.model_dump(exclude_unset=True) == expected


class TestPropagateRuntimeSettingsToEnv:
    """Tests for materializing CLISettings runtime fields back to os.environ."""

    def test_propagates_nss_inference_settings(self, monkeypatch):
        """Endpoint and key propagate to NSS_INFERENCE_* env vars."""
        monkeypatch.delenv("NSS_INFERENCE_ENDPOINT", raising=False)
        monkeypatch.delenv("NSS_INFERENCE_KEY", raising=False)

        settings = CLISettings.from_cli_kwargs(
            inference_endpoint_url="https://cli.example/v1",
            inference_api_key="token-propagated-cli",  # pragma: allowlist secret
        )
        _propagate_runtime_settings_to_env(settings)

        assert os.environ["NSS_INFERENCE_ENDPOINT"] == "https://cli.example/v1"
        assert os.environ["NSS_INFERENCE_KEY"] == "token-propagated-cli"

    def test_propagates_local_inference_profile_and_timeout(self, monkeypatch):
        """The local profile and timeout propagate to their NSS_INFERENCE_* variables."""
        monkeypatch.delenv("NSS_INFERENCE_LOCAL_PROFILE", raising=False)
        monkeypatch.delenv("NSS_INFERENCE_TIMEOUT", raising=False)
        monkeypatch.delenv("NSS_INFERENCE_REQUEST_OPTIONS", raising=False)

        settings = CLISettings.from_cli_kwargs(
            inference_local_profile="/profiles/custom.yaml",
            inference_timeout_seconds=900,
            inference_request_options='{"temperature": 1.0}',
        )
        _propagate_runtime_settings_to_env(settings)

        assert os.environ["NSS_INFERENCE_LOCAL_PROFILE"] == "/profiles/custom.yaml"
        assert os.environ["NSS_INFERENCE_TIMEOUT"] == "900"
        assert os.environ["NSS_INFERENCE_REQUEST_OPTIONS"] == '{"temperature": 1.0}'

    def test_propagates_remaining_runtime_settings(self, monkeypatch):
        """Model ID and offline mode propagate to their runtime env vars."""
        monkeypatch.delenv("NSS_INFERENCE_MODEL", raising=False)
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

        settings = CLISettings.from_cli_kwargs(
            inference_model_id="custom/model",
            huggingface_remote=False,
        )
        _propagate_runtime_settings_to_env(settings)

        assert os.environ["NSS_INFERENCE_MODEL"] == "custom/model"
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"

    def test_explicit_cli_model_overrides_persisted_llm_config(self):
        config = SafeSynthesizerParameters(
            column_classification=ColumnClassificationParameters(model_id="config-model")
        )
        settings = CLISettings.from_cli_kwargs(inference_model_id="cli-model")

        result = _apply_inference_cli_overrides(config, settings)

        assert result.column_classification.model_id == "cli-model"

    def test_explicit_cli_model_applies_with_replacement_off(self):
        config = SafeSynthesizerParameters(replace_pii=None)
        settings = CLISettings.from_cli_kwargs(inference_model_id="cli-model")

        result = _apply_inference_cli_overrides(config, settings)

        assert result.column_classification.model_id == "cli-model"

    def test_environment_model_does_not_override_persisted_llm_config(self, monkeypatch):
        monkeypatch.setenv("NSS_INFERENCE_MODEL", "env-model")
        config = SafeSynthesizerParameters(
            column_classification=ColumnClassificationParameters(model_id="config-model")
        )
        settings = CLISettings()

        result = _apply_inference_cli_overrides(config, settings)

        assert result.column_classification.model_id == "config-model"

    def test_enabling_huggingface_remote_disables_offline_env(self, monkeypatch):
        """--enable-huggingface-remote sets the HF offline vars to 0, overriding inherited offline env."""
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

        settings = CLISettings.from_cli_kwargs(huggingface_remote=True)
        _propagate_runtime_settings_to_env(settings)

        assert os.environ["HF_HUB_OFFLINE"] == "0"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "0"

    def test_common_setup_propagates_before_workdir(self, monkeypatch, dummy_csv: Path):
        """common_setup writes resolved runtime settings before downstream imports."""
        monkeypatch.delenv("NSS_INFERENCE_KEY", raising=False)

        settings = CLISettings.from_cli_kwargs(
            data_source=str(dummy_csv),
            inference_api_key="token-propagated-setup",  # pragma: allowlist secret
        )

        with (
            patch("nemo_safe_synthesizer.cli.utils._create_workdir") as mock_create_workdir,
            patch("nemo_safe_synthesizer.cli.utils.initialize_wandb_run"),
            patch("nemo_safe_synthesizer.cli.utils._initialize_logging_for_cli_from_settings") as mock_init_logging,
        ):
            mock_workdir = MagicMock()
            mock_create_workdir.return_value = mock_workdir
            mock_init_logging.return_value = MagicMock()

            common_setup(settings)

        assert os.environ["NSS_INFERENCE_KEY"] == "token-propagated-setup"


class TestCommonSetupReturnValues:
    """Tests for common_setup return values."""

    def test_returns_correct_types(
        self,
        dummy_csv: Path,
        patched_common_setup_dependencies: dict,
    ):
        """Test that common_setup returns correct types."""
        from nemo_safe_synthesizer.config import SafeSynthesizerParameters

        settings = CLISettings.from_cli_kwargs(
            data_source=str(dummy_csv),
        )

        result = common_setup(settings)
        assert isinstance(result, tuple)
        assert len(result) == 4
        logger, config, df, workdir = result

        # Logger is mocked
        assert logger is patched_common_setup_dependencies["logger"]
        # Config should be SafeSynthesizerParameters
        assert isinstance(config, SafeSynthesizerParameters)
        # A CSV is kept as its bytes for the SDK to read as text
        assert isinstance(df, CsvSource)
        # Workdir is mocked
        assert workdir is patched_common_setup_dependencies["workdir"]
