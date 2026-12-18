# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the original-vs-PII-replaced training data split in process_data.

When PII replacement is enabled, ``process_data`` must preserve the original
training split in ``_original_training_df`` (used by evaluation) while storing
the PII-replaced version in ``_training_df`` (used by model training).  These
tests verify the separation, persistence, and round-trip through
``load_from_save_path``.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from pydantic import ValidationError

from nemo_safe_synthesizer.cli.artifact_structure import Workdir
from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.config.column_classification import ColumnClassificationParameters
from nemo_safe_synthesizer.config.columns import SETTING_FIELDS, ColumnSettings, ValueType
from nemo_safe_synthesizer.config.data import DataParameters
from nemo_safe_synthesizer.config.replace_pii import (
    EntityType,
    PiiSamplerBackend,
    PiiSamplerConfig,
    ReplacePiiConfig,
)
from nemo_safe_synthesizer.data_processing.dataset_profile import build_profile, read_saved_profile
from nemo_safe_synthesizer.data_processing.parquet_io import write_parquet
from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.generation.results import GenerateJobResults
from nemo_safe_synthesizer.generation.utils import GenerationStatus
from nemo_safe_synthesizer.preflight import (
    PreflightReport,
    PreflightStage,
    build_registry,
    get_registry,
)
from nemo_safe_synthesizer.preflight import (
    run_preflight as run_actual_preflight,
)
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer
from nemo_safe_synthesizer.telemetry import RunStageEnum

_EMPTY_PREFLIGHT = PreflightReport(checks=[])

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fixture_workdir(tmp_path: Path) -> Workdir:
    return Workdir(base_path=tmp_path, config_name="test", dataset_name="data")


@pytest.fixture
def fixture_process_data_setup_without_pii(
    fixture_sample_patient_dataframe: pd.DataFrame,
    fixture_workdir: Workdir,
) -> tuple[SafeSynthesizer, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, MagicMock]:
    """Build a SafeSynthesizer with mocked heavy dependencies (PII disabled).

    Returns the builder *before* calling ``process_data()`` so callers can
    inspect state at each stage.
    """
    return _create_process_data_setup(
        fixture_sample_patient_dataframe,
        fixture_workdir,
    )


def _create_process_data_setup(
    fixture_sample_patient_dataframe: pd.DataFrame,
    fixture_workdir: Workdir,
) -> tuple[SafeSynthesizer, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, MagicMock]:
    """Build a disabled-PII setup with deterministic train/test splits."""
    original_df = fixture_sample_patient_dataframe.copy()

    # Returns a deterministic train/test split
    train_split = original_df.head(100).copy()
    test_split = original_df.tail(100).copy()

    # Disable PII in the config the builder is built from: process_data rebuilds _nss_config from
    # the builder's settings, so clearing _nss_config.replace_pii afterwards would not stick. Rules-only
    # classification keeps the column resolution, which runs with replacement off too, from starting an LLM.
    config = SafeSynthesizerParameters(
        replace_pii=None, column_classification=ColumnClassificationParameters(use_llm=False)
    )

    builder = SafeSynthesizer(config=config, workdir=fixture_workdir)
    builder._data_source = original_df
    # Steps run directly, without process_data, read the profile made at load.
    builder._dataset_profile = build_profile(original_df)[1]
    assert builder._nss_config is not None
    assert builder._nss_config.replace_pii is None

    # Retained in the fixture tuple for tests that inspect transformed state.
    mock_replacer_instance = MagicMock()
    return builder, train_split, test_split, None, mock_replacer_instance


def _rules_only_config(columns: dict[str, dict[str, object]]) -> SafeSynthesizerParameters:
    """Replacement with the Faker sampler, ``columns`` as ``data.columns``, and no LLM classification."""
    return SafeSynthesizerParameters(
        data=DataParameters(columns={name: ColumnSettings.model_validate(values) for name, values in columns.items()}),
        column_classification=ColumnClassificationParameters(use_llm=False),
        replace_pii=ReplacePiiConfig(sampler=PiiSamplerConfig(backend=PiiSamplerBackend.FAKER)),
    )


def _wire_process_data_mocks(
    mock_holdout_cls: MagicMock,
    mock_resolver_cls: MagicMock,
    mock_metadata_cls: MagicMock,
    builder: SafeSynthesizer,
    train_split: pd.DataFrame,
    test_split: pd.DataFrame,
) -> None:
    """Configure the three mocks that ``process_data`` always invokes.

    These are separate from the fixture because they come from ``@patch``
    decorators on the test method, which pytest injects as positional args
    that fixtures cannot access.
    """
    mock_holdout_cls.return_value.train_test_split.return_value = (train_split, test_split)
    # Auto-config returns the configuration it is given, as resolved so far, column settings included.
    mock_resolver_cls.side_effect = lambda _training_df, config: lambda: config
    mock_metadata_cls.from_config.return_value = MagicMock()


# ---------------------------------------------------------------------------
# Tests: process_data
# ---------------------------------------------------------------------------


def test_process_data_preflight_does_not_route_or_mutate_timeseries_config(fixture_workdir):
    source = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B"],
            "timestamp": [0, 60, 120, 0, 60],
            "value": [1, 2, 3, 4, 5],
        }
    )
    training = pd.DataFrame(
        {
            "group": ["A", "A", "B", "B"],
            "timestamp": [0, 60, 0, 60],
            "value": [1, 2, 4, 5],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="timestamp",
        group_training_examples_by="group",
        rope_scaling_factor=1,
        replace_pii=None,
        use_llm=False,
    )
    time_series_before = (config.data.is_timeseries, config.data.timestamp_interval_seconds)
    order_before = (config.data.group_training_examples_by, config.data.order_training_examples_by)
    builder = SafeSynthesizer(config=config, workdir=fixture_workdir)
    builder._data_source = source
    preflight_issue_codes: list[list[str]] = []
    registry = get_registry()
    timeseries_registry = build_registry(
        tuple(
            registry[name]
            for name in (
                "columns.groupby",
                "columns.orderby",
                "columns.pseudo",
                "timeseries.timestamp",
                "timeseries.shape",
            )
        )
    )

    def capture_preflight(data, current_config, _metadata, *, dataset_profile, **_kwargs):
        report = run_actual_preflight(
            data,
            current_config,
            _metadata,
            dataset_profile=dataset_profile,
            stages=frozenset({PreflightStage.DATAFRAME}),
            registry=timeseries_registry,
            dataset_profile=dataset_profile,
        )
        preflight_issue_codes.append([issue.code for issue in report.issues])
        # Column resolution fills data.columns between the two passes; the time-series settings stay as configured.
        assert (current_config.data.is_timeseries, current_config.data.timestamp_interval_seconds) == time_series_before
        assert (current_config.data.group_training_examples_by, current_config.data.order_training_examples_by) == (
            order_before
        )
        return report

    with (
        patch("nemo_safe_synthesizer.preflight.run_preflight", side_effect=capture_preflight),
        patch("nemo_safe_synthesizer.holdout.holdout.Holdout") as holdout_cls,
        patch("nemo_safe_synthesizer.config.autoconfig.AutoConfigResolver") as resolver_cls,
        patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata") as metadata_cls,
    ):
        holdout_cls.return_value.train_test_split.return_value = (training, source.iloc[0:0].copy())
        resolver_cls.side_effect = lambda _training_df, config: lambda: config
        metadata_cls.from_config.return_value = MagicMock()
        builder.process_data()

    assert preflight_issue_codes == [[], []]
    assert builder._nss_config is not None
    # The numeric timestamp column is read as INTEGER, which training treats as elapsed seconds.
    assert builder._nss_config.data.columns["timestamp"].value_type == "integer"


def test_process_data_stops_on_a_text_timestamp_column_before_any_llm(fixture_workdir):
    # Months written with and without a leading zero: one format can't print every value back, so it is TEXT.
    source = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B"],
            "visit": ["2024-01-05", "2024-2-05", "2024-03-05", "2024-01-05", "2024-2-05", "2024-03-05"],
            "value": [1, 2, 3, 4, 5, 6],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True, order_training_examples_by="visit", group_training_examples_by="group", replace_pii=None
    )
    builder = SafeSynthesizer(config=config, workdir=fixture_workdir)
    builder._data_source = source
    registry = get_registry()
    shape_registry = build_registry(
        tuple(
            registry[name]
            for name in (
                "columns.groupby",
                "columns.orderby",
                "columns.pseudo",
                "timeseries.timestamp",
                "timeseries.shape",
            )
        )
    )

    def shape_preflight(data, current_config, metadata, **kwargs):
        # The first pass runs on the full input with the profile made at load.
        return run_actual_preflight(
            data,
            current_config,
            metadata,
            stages=frozenset({PreflightStage.DATAFRAME}),
            registry=shape_registry,
            dataset_profile=kwargs["dataset_profile"],
        )

    with (
        patch("nemo_safe_synthesizer.preflight.run_preflight", side_effect=shape_preflight),
        patch("nemo_safe_synthesizer.pii_replacer.planning.resolve_columns") as resolve_columns,
        pytest.raises(
            ParameterError, match="timestamp_format_mismatch: The time-series timestamp column 'visit' holds text"
        ),
    ):
        builder.process_data()

    resolve_columns.assert_not_called()


class TestProcessDataRunStage:
    """``process_data`` records the stage it is in, which telemetry reports when a run fails."""

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    @patch("nemo_safe_synthesizer.config.autoconfig.AutoConfigResolver")
    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_preflight_errors_leave_the_preflight_stage(
        self,
        mock_holdout_cls,
        mock_resolver_cls,
        mock_metadata_cls,
        fixture_process_data_setup_without_pii,
    ):
        builder, train_split, test_split, _, _ = fixture_process_data_setup_without_pii
        _wire_process_data_mocks(
            mock_holdout_cls, mock_resolver_cls, mock_metadata_cls, builder, train_split, test_split
        )
        failed = MagicMock(errors=[MagicMock(code="E1", message="bad column")])

        with (
            patch("nemo_safe_synthesizer.preflight.run_preflight", return_value=failed),
            pytest.raises(ParameterError, match="Pre-flight check failed"),
        ):
            builder.process_data()

        assert builder._stage == RunStageEnum.PREFLIGHT

    @patch("nemo_safe_synthesizer.preflight.run_preflight", return_value=_EMPTY_PREFLIGHT)
    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    @patch("nemo_safe_synthesizer.config.autoconfig.AutoConfigResolver")
    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_training_model_metadata_errors_leave_the_preflight_stage(
        self,
        mock_holdout_cls,
        mock_resolver_cls,
        mock_metadata_cls,
        mock_preflight,
        fixture_process_data_setup_without_pii,
    ):
        builder, train_split, test_split, _, _ = fixture_process_data_setup_without_pii
        _wire_process_data_mocks(
            mock_holdout_cls, mock_resolver_cls, mock_metadata_cls, builder, train_split, test_split
        )
        mock_metadata_cls.from_config.side_effect = OSError("model not found")

        with pytest.raises(OSError, match="model not found"):
            builder.process_data()

        assert builder._stage == RunStageEnum.PREFLIGHT

    def test_data_source_errors_leave_the_data_loading_stage(self, fixture_workdir):
        builder = SafeSynthesizer(config=SafeSynthesizerParameters(replace_pii=None), workdir=fixture_workdir)
        builder._data_source = str(fixture_workdir.base_path / "missing.csv")

        with pytest.raises(FileNotFoundError):
            builder.process_data()

        assert builder._stage == RunStageEnum.DATA_LOADING

    @patch("nemo_safe_synthesizer.preflight.run_preflight", return_value=_EMPTY_PREFLIGHT)
    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    @patch("nemo_safe_synthesizer.config.autoconfig.AutoConfigResolver")
    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_holdout_errors_leave_the_data_processing_stage(
        self,
        mock_holdout_cls,
        mock_resolver_cls,
        mock_metadata_cls,
        mock_preflight,
        fixture_process_data_setup_without_pii,
    ):
        builder, *_ = fixture_process_data_setup_without_pii
        mock_holdout_cls.return_value.train_test_split.side_effect = ValueError("split failed")

        with pytest.raises(ValueError, match="split failed"):
            builder.process_data()

        assert builder._stage == RunStageEnum.DATA_PROCESSING


class TestProcessDataPiiSeparation:
    """``process_data`` must keep original and PII-replaced DataFrames separate."""

    @patch("nemo_safe_synthesizer.preflight.run_preflight", return_value=_EMPTY_PREFLIGHT)
    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    @patch("nemo_safe_synthesizer.config.autoconfig.AutoConfigResolver")
    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_process_data_without_pii_replacement_sets_original_training_df(
        self,
        mock_holdout_cls,
        mock_resolver_cls,
        mock_metadata_cls,
        mock_preflight,
        fixture_process_data_setup_without_pii,
    ):
        """Without PII replacement, ``_original_training_df`` matches the training split."""
        builder, train_split, test_split, _, _ = fixture_process_data_setup_without_pii
        _wire_process_data_mocks(
            mock_holdout_cls, mock_resolver_cls, mock_metadata_cls, builder, train_split, test_split
        )

        builder.process_data()

        pd.testing.assert_frame_equal(builder._original_training_df, train_split)
        assert builder._training_df is not None
        pd.testing.assert_frame_equal(builder._training_df, train_split)

    @patch("nemo_safe_synthesizer.preflight.run_preflight", return_value=_EMPTY_PREFLIGHT)
    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    @patch("nemo_safe_synthesizer.config.autoconfig.AutoConfigResolver")
    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_process_data_without_pii_replacement_does_not_write_transformed_training(
        self,
        mock_holdout_cls,
        mock_resolver_cls,
        mock_metadata_cls,
        mock_preflight,
        fixture_process_data_setup_without_pii,
        fixture_workdir,
    ):
        """Without PII replacement, no ``transformed_training.parquet`` is written."""
        builder, train_split, test_split, _, _ = fixture_process_data_setup_without_pii
        _wire_process_data_mocks(
            mock_holdout_cls, mock_resolver_cls, mock_metadata_cls, builder, train_split, test_split
        )

        builder.process_data()

        training_path = fixture_workdir.dataset.training
        assert training_path.exists()
        saved_training = pd.read_parquet(training_path)
        pd.testing.assert_frame_equal(saved_training, train_split)
        assert read_saved_profile(training_path) is not None

        assert not fixture_workdir.dataset.transformed_training.exists()

    @patch("nemo_safe_synthesizer.preflight.run_preflight", return_value=_EMPTY_PREFLIGHT)
    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    @patch("nemo_safe_synthesizer.config.autoconfig.AutoConfigResolver")
    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_process_data_resolves_full_input_and_replaces_only_training_split(
        self,
        mock_holdout_cls,
        mock_resolver_cls,
        mock_metadata_cls,
        mock_preflight,
        fixture_sample_patient_dataframe: pd.DataFrame,
        fixture_workdir: Workdir,
    ) -> None:
        original_df = fixture_sample_patient_dataframe.copy()
        # "F" appears only in the test split, so its built-in gender mapping
        # reaches the plan only when planning reads the full input.
        original_df["sex"] = ["female"] * (len(original_df) - 1) + ["F"]
        builder = SafeSynthesizer(
            config=_rules_only_config(
                {
                    "patient_name": {"entity_type": "full_name", "depends_on": ["sex"], "pattern": "{First} {Last}"},
                    "sex": {"entity_type": "gender"},
                }
            ),
            workdir=fixture_workdir,
        ).with_data_source(original_df)
        splits: list[pd.DataFrame] = []

        def split(loaded: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
            # Split the input as it was stored at load, with dates as datetimes, as Holdout does.
            splits.extend([loaded.head(100).copy(), loaded.tail(100).copy()])
            return splits[0], splits[1]

        mock_holdout_cls.return_value.train_test_split.side_effect = split
        mock_resolver_cls.side_effect = lambda _training_df, config: lambda: config
        mock_metadata_cls.from_config.return_value = MagicMock()

        builder.process_data()
        train_split, test_split = splits

        assert builder._original_training_df is not None
        assert builder._training_df is not None
        assert builder._test_df is not None
        pd.testing.assert_frame_equal(builder._original_training_df, train_split)
        pd.testing.assert_frame_equal(builder._test_df, test_split)
        assert builder._training_df["patient_name"].tolist() != train_split["patient_name"].tolist()
        assert builder._training_df.drop(columns="patient_name").equals(train_split.drop(columns="patient_name"))
        assert builder._column_statistics is not None
        assert builder._column_statistics["patient_name"].detected_entity_counts == {"full_name": len(train_split)}
        assert builder._pii_replacer_time is not None
        pd.testing.assert_frame_equal(pd.read_parquet(fixture_workdir.dataset.training), train_split)
        pd.testing.assert_frame_equal(
            pd.read_parquet(fixture_workdir.dataset.transformed_training), builder._training_df
        )
        pd.testing.assert_frame_equal(pd.read_parquet(fixture_workdir.dataset.test), test_split.reset_index(drop=True))
        persisted = SafeSynthesizerParameters.from_yaml(fixture_workdir.run_dir / "safe-synthesizer-config.yaml")
        assert persisted.replace_pii is not None and persisted.replace_pii.seed is not None
        name = persisted.data.columns["patient_name"]
        assert (name.entity_type, name.replace, name.depends_on, name.pattern) == (
            EntityType.FULL_NAME,
            True,
            ["sex"],
            "{First} {Last}",
        )
        # The built-in mapping for "F" comes from the full input, and is saved on the conditioning column.
        assert persisted.data.columns["sex"].sampler_values == {"F": ["female"]}
        # A full pipeline run leaves the reviewable column settings file next to the configuration.
        settings_file = (fixture_workdir.run_dir / "column_settings.yaml").read_text()
        assert settings_file.startswith("# Column settings for this dataset")
        # Every field is measured after replacement, so none is left auto.
        assert all(column.user_set() == frozenset(SETTING_FIELDS) for column in persisted.data.columns.values())

    @patch("nemo_safe_synthesizer.preflight.run_preflight", return_value=_EMPTY_PREFLIGHT)
    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    @patch("nemo_safe_synthesizer.config.autoconfig.AutoConfigResolver")
    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_process_data_keeps_replaced_columns_value_types(
        self,
        mock_holdout_cls,
        mock_resolver_cls,
        mock_metadata_cls,
        mock_preflight,
        fixture_workdir: Workdir,
    ) -> None:
        """A replaced INTEGER ID without a mask stays INTEGER, and replaced dates keep the column's format.

        An INTEGER column's pattern is its number format, so the plan gives the ID no mask, and the
        fake IDs are whole numbers too.
        """
        rows = 12
        original_df = pd.DataFrame(
            {
                "patient_id": [str(10000 + i) for i in range(rows)],
                "dob": [f"{month:02d}/{month + 12:02d}/1980" for month in range(1, rows + 1)],
                "visits": [str(i % 3) for i in range(rows)],
            }
        )
        builder = SafeSynthesizer(
            config=_rules_only_config(
                {"patient_id": {"entity_type": "unique_identifier"}, "dob": {"entity_type": "date_of_birth"}}
            ),
            workdir=fixture_workdir,
        ).with_data_source(original_df)
        mock_holdout_cls.return_value.train_test_split.side_effect = lambda loaded: (loaded.copy(), None)
        mock_resolver_cls.side_effect = lambda _training_df, config: lambda: config
        mock_metadata_cls.from_config.return_value = MagicMock()

        builder.process_data()

        assert builder._dataset_profile is not None
        assert builder._training_df is not None
        assert builder._dataset_profile["patient_id"].value_type == ValueType.INTEGER
        assert builder._original_training_df is not None
        assert builder._original_training_df["patient_id"].tolist()[0] == 10000
        assert str(builder._training_df["patient_id"].dtype) == "Int64"
        # Each ID is replaced; a new ID may equal another row's original.
        replaced = builder._training_df["patient_id"].to_numpy()
        assert (replaced != builder._original_training_df["patient_id"].to_numpy()).all()
        # A DATETIME column's pattern is its own format, so replacement writes dates the same way.
        assert builder._dataset_profile["dob"].pattern == "%m/%d/%Y"
        assert pd.api.types.is_datetime64_any_dtype(builder._training_df["dob"])
        assert builder._training_df["dob"].notna().all()
        assert builder._nss_config is not None
        saved = read_saved_profile(fixture_workdir.dataset.training)
        assert saved is not None
        assert saved["patient_id"].value_type == ValueType.INTEGER

    @patch("nemo_safe_synthesizer.pii_replacer.TabularPiiReplacer")
    @patch("nemo_safe_synthesizer.preflight.run_preflight", return_value=_EMPTY_PREFLIGHT)
    def test_process_data_rejects_a_mask_an_integer_id_cant_hold_before_replacing(
        self, mock_preflight, mock_replacer_cls, fixture_workdir: Workdir
    ) -> None:
        original_df = pd.DataFrame({"patient_id": [str(10000 + i) for i in range(12)]})
        builder = SafeSynthesizer(
            config=_rules_only_config({"patient_id": {"entity_type": "unique_identifier", "pattern": "PT-######"}}),
            workdir=fixture_workdir,
        ).with_data_source(original_df)

        with pytest.raises(ParameterError, match="pattern 'PT-######' writes more than digits"):
            builder.process_data()
        mock_replacer_cls.assert_not_called()

    @patch("nemo_safe_synthesizer.preflight.run_preflight", return_value=_EMPTY_PREFLIGHT)
    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    @patch("nemo_safe_synthesizer.config.autoconfig.AutoConfigResolver")
    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_process_data_keeps_the_full_input_pattern_coverage_decision(
        self,
        mock_holdout_cls,
        mock_resolver_cls,
        mock_metadata_cls,
        mock_preflight,
        fixture_workdir: Workdir,
    ) -> None:
        # 990 of 1,000 phones match (99.0%); the 950-row training split keeps all 10 exceptions (98.9%).
        phones = [f"555-{row:04d}" for row in range(990)] + [f"(555) {row:03d}-0000" for row in range(10)]
        original_df = pd.DataFrame({"phone": phones})
        train_split = original_df.iloc[50:].copy()
        builder = SafeSynthesizer(
            config=_rules_only_config({"phone": {"entity_type": "phone_number", "pattern": "###-####"}}),
            workdir=fixture_workdir,
        ).with_data_source(original_df)
        mock_holdout_cls.return_value.train_test_split.return_value = (train_split, original_df.head(50).copy())
        mock_resolver_cls.side_effect = lambda _training_df, config: lambda: config
        mock_metadata_cls.from_config.return_value = MagicMock()

        builder.process_data()

        assert builder._training_df is not None
        assert len(builder._training_df) == 950


# ---------------------------------------------------------------------------
# Tests: metadata lifecycle in validate mode
# ---------------------------------------------------------------------------


class TestProcessDataMetadataLifecycle:
    """Validate-mode metadata fallback should not persist stub metadata."""

    @patch("nemo_safe_synthesizer.preflight.run_preflight", return_value=_EMPTY_PREFLIGHT)
    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    @patch("nemo_safe_synthesizer.config.autoconfig.AutoConfigResolver")
    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_check_only_stub_metadata_not_persisted_for_followup_run(
        self,
        mock_holdout_cls,
        mock_resolver_cls,
        mock_metadata_cls,
        mock_preflight,
        fixture_process_data_setup_without_pii,
    ):
        """A check-only stub does not block rebuilding metadata for later full runs."""
        builder, train_split, test_split, _, _ = fixture_process_data_setup_without_pii
        mock_holdout_cls.return_value.train_test_split.return_value = (train_split, test_split)
        mock_resolver_cls.side_effect = lambda _training_df, config: lambda: config

        stub_metadata = MagicMock(name="stub_metadata")
        rebuilt_metadata = MagicMock(name="rebuilt_metadata")
        mock_metadata_cls.stub.return_value = stub_metadata
        mock_metadata_cls.from_config.side_effect = [RuntimeError("offline"), rebuilt_metadata]

        builder.process_data(check_only=True)

        assert builder._llm_metadata is None
        full_preflight_calls = [call for call in mock_preflight.call_args_list if "stages" not in call.kwargs]
        assert len(full_preflight_calls) == 1
        assert full_preflight_calls[0].args[2] is stub_metadata

        builder.process_data(check_only=False)

        assert builder._llm_metadata is rebuilt_metadata
        full_preflight_calls = [call for call in mock_preflight.call_args_list if "stages" not in call.kwargs]
        assert len(full_preflight_calls) == 2
        assert full_preflight_calls[1].args[2] is rebuilt_metadata
        early_preflight_calls = [call for call in mock_preflight.call_args_list if "stages" in call.kwargs]
        assert len(early_preflight_calls) == 2
        assert all(
            call.kwargs["stages"] == frozenset({PreflightStage.CONFIG, PreflightStage.DATAFRAME})
            for call in early_preflight_calls
        )
        assert mock_metadata_cls.from_config.call_count == 2


# ---------------------------------------------------------------------------
# Tests: evaluate uses correct reference
# ---------------------------------------------------------------------------


class TestEvaluateUsesOriginalTrainingDf:
    """``evaluate()`` passes the original training data to ``Evaluator``."""

    @patch("nemo_safe_synthesizer.pii_replacer.TabularPiiReplacer")
    @patch("nemo_safe_synthesizer.results.make_nss_results")
    @patch("nemo_safe_synthesizer.evaluation.evaluator.Evaluator")
    def test_evaluate_uses_original_training_df(
        self,
        mock_evaluator_cls,
        mock_make_results,
        mock_replacer_cls,
        fixture_process_data_setup_without_pii,
    ):
        builder, train_split, test_split, _, _ = fixture_process_data_setup_without_pii
        builder._training_df = train_split
        builder._original_training_df = train_split
        builder._test_df = test_split
        builder._total_start = 0.0

        mock_gen = MagicMock()
        mock_gen.gen_results.elapsed_time = 1.0
        builder.generator = mock_gen

        mock_evaluator_cls.return_value.evaluation_time = 0.5
        mock_evaluator_cls.return_value.report = MagicMock()

        builder.evaluate()

        # Evaluation metrics must reflect real data, not PII-replaced tokens
        call_kwargs = mock_evaluator_cls.call_args[1]
        pd.testing.assert_frame_equal(call_kwargs["training_df"], train_split)

    @patch("nemo_safe_synthesizer.evaluation.evaluator.Evaluator")
    def test_evaluate_disabled_skips_evaluator_and_builds_results(
        self,
        mock_evaluator_cls,
        fixture_process_data_setup_without_pii,
    ):
        """When evaluation is disabled, ``evaluate()`` still prepares saveable results."""
        builder, train_split, test_split, _, _ = fixture_process_data_setup_without_pii
        assert builder._nss_config is not None
        builder._nss_config.evaluation.enabled = False
        builder._training_df = train_split
        builder._original_training_df = train_split
        builder._test_df = test_split
        builder._total_start = 0.0

        synthetic_df = pd.DataFrame({"patient_name": ["Synthetic Person"], "patient_age": [42]})
        mock_gen = MagicMock()
        mock_gen.gen_results = GenerateJobResults(
            df=synthetic_df,
            status=GenerationStatus.COMPLETE,
            num_valid_records=1,
            num_invalid_records=0,
            num_prompts=1,
            valid_record_fraction=1.0,
            batch_valid_record_fractions=[1.0],
            elapsed_time=1.0,
        )
        builder.generator = mock_gen

        builder.evaluate()

        mock_evaluator_cls.assert_not_called()
        assert builder.evaluator is None
        assert builder.results.evaluation_report_html is None
        assert builder.results.summary.timing.evaluation_time_sec is None
        pd.testing.assert_frame_equal(builder.results.synthetic_data, synthetic_df)


class TestEvaluateDetectsPiiForReplay:
    """With replacement off, ``evaluate()`` detects PII in the original training split for PII replay."""

    @staticmethod
    def _ready_for_evaluation(builder: SafeSynthesizer, train_split: pd.DataFrame, test_split: pd.DataFrame) -> None:
        # As process_data leaves them: every column's entity type and replace setting resolved.
        builder._set_column_settings(
            {
                "patient_name": ColumnSettings(entity_type=EntityType.FULL_NAME, replace=True),
                "timestamp": ColumnSettings(entity_type=EntityType.OTHER, replace=False),
                "patient_age": ColumnSettings(entity_type=EntityType.OTHER, replace=False),
            }
        )
        builder._training_df = train_split
        builder._original_training_df = train_split
        builder._test_df = test_split
        builder._total_start = 0.0
        builder.generator = MagicMock()

    @patch("nemo_safe_synthesizer.pii_replacer.TabularPiiReplacer")
    @patch("nemo_safe_synthesizer.results.make_nss_results")
    @patch("nemo_safe_synthesizer.evaluation.evaluator.Evaluator")
    def test_detection_statistics_reach_the_evaluator(
        self,
        mock_evaluator_cls,
        mock_make_results,
        mock_replacer_cls,
        fixture_process_data_setup_without_pii,
    ):
        builder, train_split, test_split, _, _ = fixture_process_data_setup_without_pii
        self._ready_for_evaluation(builder, train_split, test_split)
        statistics = {"patient_name": MagicMock()}
        mock_replacer_cls.return_value.detect.return_value.column_statistics = statistics

        builder.evaluate()

        detected_df = mock_replacer_cls.return_value.detect.call_args.args[0]
        pd.testing.assert_frame_equal(detected_df, train_split)
        # Detection reuses the resolved entity types, so it starts no LLM.
        plan = mock_replacer_cls.call_args.kwargs["plan"]
        assert [spec.column_name for spec in plan.columns_to_replace] == ["patient_name"]
        call_kwargs = mock_evaluator_cls.call_args.kwargs
        assert call_kwargs["column_statistics"] is statistics
        assert call_kwargs["pii_replay_skipped_reason"] is None

    @patch("nemo_safe_synthesizer.pii_replacer.TabularPiiReplacer")
    @patch("nemo_safe_synthesizer.results.make_nss_results")
    @patch("nemo_safe_synthesizer.evaluation.evaluator.Evaluator")
    def test_detection_failure_skips_replay_with_a_reason(
        self,
        mock_evaluator_cls,
        mock_make_results,
        mock_replacer_cls,
        fixture_process_data_setup_without_pii,
        caplog: pytest.LogCaptureFixture,
    ):
        builder, train_split, test_split, _, _ = fixture_process_data_setup_without_pii
        self._ready_for_evaluation(builder, train_split, test_split)
        mock_replacer_cls.return_value.detect.side_effect = ParameterError("no planning LLM is reachable")

        builder.evaluate()

        call_kwargs = mock_evaluator_cls.call_args.kwargs
        assert call_kwargs["column_statistics"] is None
        assert "no planning LLM is reachable" in call_kwargs["pii_replay_skipped_reason"]
        assert "Skipping PII replay" in caplog.text

    @patch("nemo_safe_synthesizer.pii_replacer.TabularPiiReplacer")
    @patch("nemo_safe_synthesizer.results.make_nss_results")
    @patch("nemo_safe_synthesizer.evaluation.evaluator.Evaluator")
    def test_unresolved_column_settings_skip_replay_with_a_reason(
        self,
        mock_evaluator_cls,
        mock_make_results,
        mock_replacer_cls,
        fixture_process_data_setup_without_pii,
    ):
        builder, train_split, test_split, _, _ = fixture_process_data_setup_without_pii
        self._ready_for_evaluation(builder, train_split, test_split)
        builder._set_column_settings({"patient_name": ColumnSettings()})

        builder.evaluate()

        mock_replacer_cls.assert_not_called()
        assert "were not resolved" in mock_evaluator_cls.call_args.kwargs["pii_replay_skipped_reason"]

    @patch("nemo_safe_synthesizer.pii_replacer.TabularPiiReplacer")
    @patch("nemo_safe_synthesizer.results.make_nss_results")
    @patch("nemo_safe_synthesizer.evaluation.evaluator.Evaluator")
    def test_replay_turned_off_detects_nothing(
        self,
        mock_evaluator_cls,
        mock_make_results,
        mock_replacer_cls,
        fixture_process_data_setup_without_pii,
    ):
        builder, train_split, test_split, _, _ = fixture_process_data_setup_without_pii
        assert builder._nss_config is not None
        builder._nss_config.evaluation.pii_replay_enabled = False
        self._ready_for_evaluation(builder, train_split, test_split)

        builder.evaluate()

        mock_replacer_cls.assert_not_called()
        assert mock_evaluator_cls.call_args.kwargs["column_statistics"] is None


# ---------------------------------------------------------------------------
# Tests: load_from_save_path round-trip
# ---------------------------------------------------------------------------


class TestLoadFromSavePath:
    """``load_from_save_path`` round-trip must restore the original training split."""

    def _prepare_workdir(
        self,
        tmp_path: Path,
        fixture_sample_patient_dataframe: pd.DataFrame,
        fixture_sample_patient_redacted_dataframe: pd.DataFrame,
    ) -> tuple[Workdir, pd.DataFrame, pd.DataFrame]:
        """Create a workdir with cached dataset files on disk.

        Writes the original training data to ``training.parquet``.
        """
        workdir = Workdir(base_path=tmp_path, config_name="test", dataset_name="data")
        workdir.ensure_directories()

        _, train_split, test_split, _, _ = _create_process_data_setup(
            fixture_sample_patient_dataframe,
            workdir,
        )

        train_split, profile = build_profile(train_split)
        write_parquet(train_split, workdir.dataset.training, metadata=profile.stored_form())
        test_split.to_parquet(workdir.dataset.test, index=False)

        # Write minimal config so load_from_save_path can parse it
        config = SafeSynthesizerParameters()
        config_path = workdir.config
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(config.model_dump_json())

        # Create the metadata file so load_from_save_path doesn't raise
        metadata_path = workdir.metadata_file
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text("{}")

        return workdir, train_split, test_split

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_restores_training_split(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """``training.parquet`` is loaded into ``_original_training_df`` in the resume flow."""
        workdir, train_split, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), workdir=workdir)
        builder.load_from_save_path()

        assert builder._training_df is None  # generation-evaluation resume path doesn't need the transformed df
        assert builder._original_training_df is not None
        pd.testing.assert_frame_equal(builder._original_training_df, train_split)

    @pytest.mark.parametrize("unknown_fields", ["reject", "ignore"])
    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_rejects_saved_removed_fields(
        self,
        mock_metadata_cls,
        unknown_fields,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """Saved configs that still contain removed fields fail to load, whatever the unknown-field policy."""
        workdir, _, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        saved_config = SafeSynthesizerParameters().model_dump(mode="json")
        saved_config["unknown_fields"] = unknown_fields
        saved_config["training"]["quantization_bits"] = 8
        workdir.config.write_text(json.dumps(saved_config))
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), workdir=workdir)

        with pytest.raises((ParameterError, ValidationError), match=r"quantization_bits.*removed"):
            builder.load_from_save_path()

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_rejects_unknown_legacy_saved_fields_by_default(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """Saved configs retain strict validation when no resume opt-out is set."""
        workdir, _, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        saved_config = SafeSynthesizerParameters().model_dump(mode="json")
        saved_config.pop("unknown_fields")
        saved_config["training"]["epoch"] = 1
        workdir.config.write_text(json.dumps(saved_config))
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), workdir=workdir)

        with pytest.raises(ValidationError, match="epoch"):
            builder.load_from_save_path()

    @pytest.mark.parametrize("policy_source", ["saved", "builder", "runtime"])
    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_can_ignore_unknown_legacy_saved_fields(
        self,
        mock_metadata_cls,
        policy_source,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """A persisted or overriding ignore policy applies during saved-config validation."""
        workdir, _, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        saved_config = SafeSynthesizerParameters().model_dump(mode="json")
        if policy_source == "saved":
            saved_config["unknown_fields"] = "ignore"
        else:
            saved_config.pop("unknown_fields")
        saved_config["training"]["epoch"] = 1
        workdir.config.write_text(json.dumps(saved_config))
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        runtime_config = (
            SafeSynthesizerParameters.model_validate({"unknown_fields": "ignore"})
            if policy_source == "runtime"
            else None
        )
        builder = SafeSynthesizer(
            config=runtime_config,
            workdir=workdir,
            unknown_fields="ignore" if policy_source == "builder" else None,
        )

        builder.load_from_save_path(runtime_config=runtime_config)

        assert builder._nss_config is not None
        assert builder._nss_config.unknown_fields == "ignore"
        assert not hasattr(builder._nss_config.training, "epoch")

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_applies_runtime_generation_and_evaluation_config(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """Resume keeps train config from disk while honoring generation overrides."""
        workdir, _, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        saved_config = SafeSynthesizerParameters()
        saved_config.training.batch_size = 8
        saved_config.generation.num_records = 3000
        saved_config.generation.structured_generation.enabled = True
        saved_config.generation.structured_generation.schema_method = "auto"
        workdir.config.write_text(saved_config.model_dump_json())

        runtime_config = SafeSynthesizerParameters()
        runtime_config.training.batch_size = 32
        runtime_config.generation.num_records = 100
        runtime_config.generation.structured_generation.schema_method = "auto"
        runtime_config.evaluation.enabled = False
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=runtime_config, workdir=workdir)
        builder.load_from_save_path(runtime_config=runtime_config)

        assert builder._nss_config is not None
        assert builder._nss_config.training.batch_size == 8
        assert builder._nss_config.generation.num_records == 100
        # Saved value not re-specified at runtime is preserved (field-level merge).
        assert builder._nss_config.generation.structured_generation.enabled is True
        assert builder._nss_config.generation.structured_generation.schema_method == "auto"
        assert builder._nss_config.evaluation.enabled is False

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_preserves_saved_generation_when_runtime_config_has_no_overrides(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """Default runtime config must not reset saved generation settings."""
        workdir, _, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        saved_config = SafeSynthesizerParameters()
        saved_config.generation.num_records = 3000
        saved_config.generation.structured_generation.enabled = True
        saved_config.generation.structured_generation.schema_method = "auto"
        saved_config.evaluation.enabled = True
        workdir.config.write_text(saved_config.model_dump_json())

        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), workdir=workdir)
        builder.load_from_save_path(runtime_config=SafeSynthesizerParameters())

        assert builder._nss_config is not None
        assert builder._nss_config.generation.num_records == 3000
        assert builder._nss_config.generation.structured_generation.enabled is True
        assert builder._nss_config.generation.structured_generation.schema_method == "auto"
        assert builder._nss_config.evaluation.enabled is True

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_deep_merges_nested_validation_overrides(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """Resume merges nested generation.validation fields without dropping saved siblings."""
        workdir, _, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        saved_config = SafeSynthesizerParameters()
        saved_config.generation.num_records = 3000
        saved_config.generation.validation.group_by_ignore_invalid_records = True
        workdir.config.write_text(saved_config.model_dump_json())

        runtime_config = SafeSynthesizerParameters()
        runtime_config.generation.validation.group_by_fix_unordered_records = True
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=runtime_config, workdir=workdir)
        builder.load_from_save_path(runtime_config=runtime_config)

        assert builder._nss_config is not None
        # Nested override applied.
        assert builder._nss_config.generation.validation.group_by_fix_unordered_records is True
        # Saved sibling in the same nested group preserved.
        assert builder._nss_config.generation.validation.group_by_ignore_invalid_records is True
        # Unrelated saved generation field preserved.
        assert builder._nss_config.generation.num_records == 3000

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_full_runtime_config_replaces_supported_runtime_sections(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """A fully materialized generate-time config replaces generation/evaluation sections."""
        workdir, _, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        saved_config = SafeSynthesizerParameters()
        saved_config.training.batch_size = 8
        saved_config.generation.num_records = 3000
        saved_config.generation.structured_generation.enabled = True
        saved_config.generation.structured_generation.schema_method = "auto"
        saved_config.evaluation.enabled = True
        workdir.config.write_text(saved_config.model_dump_json())

        # model_validate(model_dump(...)) marks every field as explicitly set, so
        # the whole generation/evaluation sections override the saved values.
        runtime_config = SafeSynthesizerParameters.model_validate(SafeSynthesizerParameters().model_dump(mode="json"))
        runtime_config.generation.num_records = 100
        runtime_config.evaluation.enabled = False
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=runtime_config, workdir=workdir)
        builder.load_from_save_path(runtime_config=runtime_config)

        assert builder._nss_config is not None
        assert builder._nss_config.training.batch_size == 8
        assert builder._nss_config.generation.num_records == 100
        assert builder._nss_config.generation.structured_generation.enabled is False
        assert builder._nss_config.generation.structured_generation.schema_method == "auto"
        assert builder._nss_config.evaluation.enabled is False

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_warns_when_saved_values_differ_from_current_defaults(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """Default drift warnings fire because saved configs carry no provenance metadata."""
        workdir, _, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        saved_config = SafeSynthesizerParameters()
        saved_config.generation.num_records = 3000
        workdir.config.write_text(saved_config.model_dump_json())
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), workdir=workdir)
        with patch("nemo_safe_synthesizer.sdk.library_builder.logger") as mock_logger:
            builder.load_from_save_path()

        warning_messages = [call.args[0] for call in mock_logger.user.warning.call_args_list]
        assert any("generation.num_records" in message for message in warning_messages)
        assert builder._nss_config is not None
        assert builder._nss_config.generation.num_records == 3000

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_resumes_saved_holdout_row_count_from_cached_split(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """A row-count ``data.holdout`` from earlier releases resumes with the fraction the cached split holds out."""
        workdir, train_split, test_split = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        saved_config = SafeSynthesizerParameters().model_dump(mode="json")
        saved_config["data"]["holdout"] = 500.0
        workdir.config.write_text(json.dumps(saved_config))
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), workdir=workdir)
        with patch("nemo_safe_synthesizer.sdk.library_builder.logger") as mock_logger:
            builder.load_from_save_path()

        warning_messages = [call.args[0] for call in mock_logger.user.warning.call_args_list]
        assert any("row count 500" in message for message in warning_messages)
        assert builder._nss_config is not None
        assert builder._nss_config.data.holdout == pytest.approx(len(test_split) / (len(train_split) + len(test_split)))
        assert builder._original_training_df is not None
        pd.testing.assert_frame_equal(builder._original_training_df, train_split)

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_rejects_saved_holdout_row_count_without_cached_split(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """Without the cached split, a row-count ``data.holdout`` would need a new split, so the load fails."""
        workdir, _, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        workdir.dataset.training.unlink()
        saved_config = SafeSynthesizerParameters().model_dump(mode="json")
        saved_config["data"]["holdout"] = 500.0
        workdir.config.write_text(json.dumps(saved_config))
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), workdir=workdir)
        builder._data_source = fixture_sample_patient_dataframe

        with pytest.raises(ParameterError, match="row count 500.*cached train/test split is missing"):
            builder.load_from_save_path()

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_process_data_skips_when_cached_splits_loaded(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """After loading cached splits, ``process_data()`` is a no-op."""
        workdir, train_split, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), workdir=workdir)
        builder.load_from_save_path()
        builder.process_data()

        assert builder._training_df is None  # generation-evaluation resume path doesn't need the transformed df
        assert builder._original_training_df is not None
        pd.testing.assert_frame_equal(builder._original_training_df, train_split)

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_train_after_load_from_save_path_raises(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """``train()`` is not valid in the resume path -- it should fail immediately."""
        workdir, _, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), workdir=workdir)
        builder.load_from_save_path()

        with pytest.raises(RuntimeError, match="train.*cannot be called after load_from_save_path"):
            builder.train()

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_run_after_load_from_save_path_raises(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
        fixture_sample_patient_redacted_dataframe,
    ):
        """``run()`` includes ``train()`` and is not valid in the resume path."""
        workdir, _, _ = self._prepare_workdir(
            tmp_path,
            fixture_sample_patient_dataframe,
            fixture_sample_patient_redacted_dataframe,
        )
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), workdir=workdir)
        builder.load_from_save_path()

        with pytest.raises(RuntimeError, match="run.*cannot be called after load_from_save_path"):
            builder.run()


# ---------------------------------------------------------------------------
# Tests: load_from_save_path with holdout=0
# ---------------------------------------------------------------------------


class TestLoadFromSavePathHoldoutZero:
    """``load_from_save_path`` and ``process_data`` must handle holdout=0 gracefully.

    When ``holdout=0``, the train/test split returns ``test_df=None`` and no
    test set is produced.

    These tests verify:

    * ``process_data`` does not write ``test.parquet`` when the holdout split
      produces no test set.
    * ``load_from_save_path`` succeeds when ``test.parquet`` is absent.
    """

    def _prepare_workdir_no_holdout(
        self,
        tmp_path: Path,
        fixture_sample_patient_dataframe: pd.DataFrame,
    ) -> tuple[Workdir, pd.DataFrame]:
        """Create a workdir with only a training split (no test split), simulating holdout=0."""
        workdir = Workdir(base_path=tmp_path, config_name="test", dataset_name="data")
        workdir.ensure_directories()

        train_split, profile = build_profile(fixture_sample_patient_dataframe.copy())
        write_parquet(train_split, workdir.dataset.training, metadata=profile.stored_form())

        config = SafeSynthesizerParameters()
        config_path = workdir.config
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(config.model_dump_json())

        metadata_path = workdir.metadata_file
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text("{}")

        return workdir, train_split

    @patch("nemo_safe_synthesizer.preflight.run_preflight", return_value=_EMPTY_PREFLIGHT)
    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    @patch("nemo_safe_synthesizer.config.autoconfig.AutoConfigResolver")
    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_process_data_no_test_split_when_holdout_zero(
        self,
        mock_holdout_cls,
        mock_resolver_cls,
        mock_metadata_cls,
        mock_preflight,
        fixture_workdir,
        fixture_sample_patient_dataframe,
    ):
        """No ``test.parquet`` is written when the holdout split yields no test set.

        Mocks ``Holdout.train_test_split`` to return ``(train_df, None)`` --
        the same value it returns for ``holdout=0`` -- and asserts that
        ``process_data`` leaves the dataset directory without a ``test.parquet``
        file and keeps ``_test_df`` as ``None``.
        """
        train_split = fixture_sample_patient_dataframe.copy()
        builder = SafeSynthesizer(
            config=SafeSynthesizerParameters(
                replace_pii=None, column_classification=ColumnClassificationParameters(use_llm=False)
            ),
            workdir=fixture_workdir,
        )
        builder._data_source = fixture_sample_patient_dataframe

        mock_holdout_cls.return_value.train_test_split.return_value = (train_split, None)
        mock_resolver_cls.side_effect = lambda _training_df, config: lambda: config
        mock_metadata_cls.from_config.return_value = MagicMock()

        builder.process_data()

        assert not fixture_workdir.dataset.test.exists()
        assert builder._test_df is None

    @patch("nemo_safe_synthesizer.llm.metadata.ModelMetadata")
    def test_load_succeeds_without_test_split(
        self,
        mock_metadata_cls,
        tmp_path,
        fixture_sample_patient_dataframe,
    ):
        """Resume succeeds when ``test.parquet`` does not exist on disk.

        Prepares a workdir that only contains ``training.parquet`` (no
        ``test.parquet``), simulating a run with ``holdout=0``.  Verifies
        that ``load_from_save_path`` loads the training split, sets
        ``_test_df`` to ``None``, and marks the load as complete.
        """
        workdir, train_split = self._prepare_workdir_no_holdout(tmp_path, fixture_sample_patient_dataframe)
        mock_metadata_cls.from_metadata_json.return_value = MagicMock()

        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), workdir=workdir)
        builder.load_from_save_path()

        assert builder._original_training_df is not None
        pd.testing.assert_frame_equal(builder._original_training_df, train_split)
        assert builder._test_df is None
        assert builder._loaded_from_save_path is True


# ---------------------------------------------------------------------------
# Tests: config validation at process_data entry
# ---------------------------------------------------------------------------


class TestProcessDataConfigValidation:
    """``process_data`` must validate configuration before doing any I/O.

    Incompatible settings that are supplied via the builder's ``with_*``
    methods after construction are not visible to the Pydantic validator
    until ``_resolve_nss_config()`` is called.  ``process_data`` must
    call it at the top of the method so invalid configs are caught
    immediately. It also validates configured group/order columns against
    the input dataset before holdout split, autoconfig resolution, PII
    replacement, or any disk I/O.
    """

    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_invalid_groupby_raises_before_holdout(
        self,
        mock_holdout_cls,
        fixture_workdir: Workdir,
        fixture_sample_patient_dataframe: pd.DataFrame,
    ) -> None:
        """Missing group-by column raises immediately during ``process_data``.

        This catches invalid ``group_training_examples_by`` before holdout split
        or autoconfig runs, ensuring a clear ``ParameterError`` instead of a
        downstream ``KeyError``.
        """
        ss = SafeSynthesizer(
            config=SafeSynthesizerParameters.from_params(group_training_examples_by="non_existent_group"),
            workdir=fixture_workdir,
        ).with_data_source(fixture_sample_patient_dataframe)

        with pytest.raises(ParameterError, match="Group by column 'non_existent_group' not found"):
            ss.process_data()

        assert ss.preflight_report is not None
        assert any(
            issue.check == "columns.groupby" and issue.code == "column_not_found"
            for issue in ss.preflight_report.errors
        )
        mock_holdout_cls.assert_not_called()

    @patch("nemo_safe_synthesizer.holdout.holdout.Holdout")
    def test_invalid_orderby_raises_before_holdout(
        self,
        mock_holdout_cls,
        fixture_workdir: Workdir,
        fixture_sample_patient_dataframe: pd.DataFrame,
    ) -> None:
        """Missing order-by column raises immediately during ``process_data``.

        This catches invalid ``order_training_examples_by`` before holdout split
        or autoconfig runs, ensuring a clear ``ParameterError`` instead of a
        downstream pandas error.
        """
        ss = SafeSynthesizer(
            config=SafeSynthesizerParameters.from_params(
                group_training_examples_by="patient_name",
                order_training_examples_by="non_existent_order",
            ),
            workdir=fixture_workdir,
        ).with_data_source(fixture_sample_patient_dataframe)

        with pytest.raises(ParameterError, match="Order by column 'non_existent_order' not found"):
            ss.process_data()

        assert ss.preflight_report is not None
        assert any(
            issue.check == "columns.orderby" and issue.code == "column_not_found"
            for issue in ss.preflight_report.errors
        )
        mock_holdout_cls.assert_not_called()
