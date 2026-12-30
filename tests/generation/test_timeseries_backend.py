# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the TimeseriesBackend class private methods."""

import json
from types import MappingProxyType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from transformers import PretrainedConfig
from vllm.sampling_params import SamplingParams

from nemo_safe_synthesizer.cli.artifact_structure import Workdir
from nemo_safe_synthesizer.config import (
    DataParameters,
    GenerateParameters,
    SafeSynthesizerParameters,
    TimeSeriesParameters,
    TrainingHyperparams,
)
from nemo_safe_synthesizer.data_processing.actions.utils import MetadataColumns
from nemo_safe_synthesizer.data_processing.assembler import Example
from nemo_safe_synthesizer.data_processing.record_utils import ParsedRecord, ParsedResponse
from nemo_safe_synthesizer.defaults import DEFAULT_MAX_SEQ_LENGTH, PSEUDO_GROUP_COLUMN
from nemo_safe_synthesizer.errors import GenerationError
from nemo_safe_synthesizer.generation.batch import Batch
from nemo_safe_synthesizer.generation.conditional import (
    ConditionalGenerationError,
    ConditionalMode,
    ConditionalPlan,
    ConditionalRow,
    ConditionValue,
)
from nemo_safe_synthesizer.generation.processors import TimeSeriesDataProcessor
from nemo_safe_synthesizer.generation.results import GenerationBatches, GenerationStatus
from nemo_safe_synthesizer.generation.timeseries_backend import (
    GroupProcessingResult,
    GroupState,
    RecordPromptState,
    TimeseriesBackend,
    _ResolvedTimeseriesSettings,
    _ResponseOutcome,
)
from nemo_safe_synthesizer.llm.metadata import (
    GENERATION_MAX_TOKENS_SAFETY_MULTIPLIER,
    FlexibleTimeseriesMetadata,
    LLMPromptConfig,
    ModelMetadata,
    TimeseriesMetadata,
)
from nemo_safe_synthesizer.observability import heartbeat

PROMPT_TEMPLATE = "[INST] {instruction} {schema} [/INST]{prefill}"


@pytest.fixture(scope="session")
def fixture_autoconfig() -> PretrainedConfig:
    """Create a PretrainedConfig for testing."""
    config = PretrainedConfig()
    config.max_position_embeddings = DEFAULT_MAX_SEQ_LENGTH
    return config


@pytest.fixture
def timeseries_model_metadata(fixture_session_cache_dir, fixture_tokenizer, fixture_autoconfig, mock_workdir):
    """Create a real ModelMetadata object for timeseries backend testing."""
    metadata = ModelMetadata(
        base_max_seq_length=2048,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
        model_name_or_path=fixture_tokenizer.name_or_path,
        autoconfig=fixture_autoconfig,
        workdir=mock_workdir,
    )
    metadata.timeseries_group_values = ["group_A", "group_B"]
    return metadata


@pytest.fixture
def timeseries_base_params():
    """Create basic SafeSynthesizerParameters for timeseries testing."""
    return SafeSynthesizerParameters(
        data=DataParameters(
            group_training_examples_by="group_id",
            order_training_examples_by="timestamp",
        ),
        training=TrainingHyperparams(
            num_input_records_to_sample=100,
            batch_size=2,
            gradient_accumulation_steps=4,
            validation_ratio=0.0,
            pretrained_model="test-model",
            quantize_model=False,
            lora_r=16,
            lora_alpha_over_r=1.0,
            lora_target_modules=["q_proj", "v_proj"],
        ),
        generation=GenerateParameters(
            num_records=100,
        ),
        time_series=TimeSeriesParameters(
            is_timeseries=True,
            timestamp_column="timestamp",
            timestamp_format="%Y-%m-%d %H:%M:%S",
            timestamp_interval_seconds=3600,
            start_timestamp="2024-01-01 00:00:00",
            stop_timestamp="2024-01-01 03:00:00",
        ),
    )


@pytest.fixture
def timeseries_elapsed_params():
    """Create params for elapsed time format testing."""
    return SafeSynthesizerParameters(
        data=DataParameters(
            group_training_examples_by="group_id",
            order_training_examples_by="elapsed_seconds",
        ),
        training=TrainingHyperparams(
            num_input_records_to_sample=100,
            batch_size=2,
            gradient_accumulation_steps=4,
            validation_ratio=0.0,
            pretrained_model="test-model",
            quantize_model=False,
            lora_r=16,
            lora_alpha_over_r=1.0,
            lora_target_modules=["q_proj", "v_proj"],
        ),
        generation=GenerateParameters(
            num_records=100,
        ),
        time_series=TimeSeriesParameters(
            is_timeseries=True,
            timestamp_column="elapsed_seconds",
            timestamp_format="elapsed_seconds",
            timestamp_interval_seconds=3600,
            start_timestamp="0",
            stop_timestamp="10800",
        ),
    )


@pytest.fixture
def mock_workdir(fixture_session_cache_dir):
    """Create a real Workdir with actual directories for testing."""
    workdir = Workdir(
        base_path=fixture_session_cache_dir,
        dataset_name="test-dataset",
        config_name="test-config",
        run_name="2026-01-15T12:00:00",
        _current_phase="train",
    )

    # Create all directories
    workdir.ensure_directories()

    return workdir


def create_timeseries_backend(config: SafeSynthesizerParameters, model_metadata, workdir, schema=None, **kwargs):
    """Helper to create a TimeseriesBackend instance with patched file dependencies; ``kwargs`` go to the backend."""
    if schema is None:
        timestamp_column = config.time_series.timestamp_column
        assert timestamp_column is not None
        timestamp_type = "integer" if config.time_series.timestamp_format == "elapsed_seconds" else "string"
        schema = {
            "properties": {
                "group_id": {"type": "string"},
                timestamp_column: {"type": timestamp_type},
                "value": {"type": "integer"},
            }
        }

    # Create the real processor
    processor = TimeSeriesDataProcessor(
        schema=schema,
        config=config.generation.validation,
        time_column=config.time_series.timestamp_column,
        interval_seconds=config.time_series.timestamp_interval_seconds,
        time_format=config.time_series.timestamp_format,
    )

    with (
        patch(
            "nemo_safe_synthesizer.generation.vllm_backend.load_json",
            return_value=schema,
        ),
        patch(
            "nemo_safe_synthesizer.generation.vllm_backend.utils.create_schema_prompt",
            return_value="test prompt",
        ),
        patch(
            "nemo_safe_synthesizer.generation.vllm_backend.create_processor",
            return_value=processor,
        ),
    ):
        return TimeseriesBackend(config=config, model_metadata=model_metadata, workdir=workdir, **kwargs)


class TestParseTimestampSeconds:
    """Tests for the _parse_timestamp_seconds method."""

    def test_parses_datetime_format(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Test parsing datetime string to seconds."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        result = backend._parse_timestamp_seconds("2024-01-01 00:00:00")

        assert result is not None
        assert isinstance(result, int)

    def test_parses_elapsed_time_format(self, timeseries_elapsed_params, timeseries_model_metadata, mock_workdir):
        """Test parsing elapsed time values (int, str, float)."""
        backend = create_timeseries_backend(timeseries_elapsed_params, timeseries_model_metadata, mock_workdir)

        # Test integer input
        assert backend._parse_timestamp_seconds(3600) == 3600
        # Test string input
        assert backend._parse_timestamp_seconds("3600") == 3600
        # Test float input (truncated)
        assert backend._parse_timestamp_seconds(3600.5) == 3600

    def test_returns_none_for_invalid_values(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Test that invalid values return None."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        assert backend._parse_timestamp_seconds(None) is None
        assert backend._parse_timestamp_seconds("invalid") is None


class TestAdvanceExpectedTime:
    """Tests for _advance_expected_time method."""

    def test_advance_expected_time(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Test advancing timestamp by interval."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        assert backend._advance_expected_time(0) == 3600
        assert backend._advance_expected_time(3600) == 7200


class TestComputeExpectedRecordsPerGroup:
    """Tests for the _compute_expected_records_per_group method."""

    def test_computes_expected_records(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Test expected records calculation: (stop - start) / interval + 1."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        # 3 hours = 3 intervals + 1 = 4 records
        result = backend._compute_expected_records_per_group()
        assert result == 4

    def test_with_elapsed_time(self, timeseries_elapsed_params, timeseries_model_metadata, mock_workdir):
        """Test calculation with elapsed time format."""
        backend = create_timeseries_backend(timeseries_elapsed_params, timeseries_model_metadata, mock_workdir)

        # 10800 seconds / 3600 interval + 1 = 4 records
        result = backend._compute_expected_records_per_group()
        assert result == 4

    def test_single_timestamp_without_interval_has_one_expected_record(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        """One-record groups remain bounded when no interval can be inferred."""
        timeseries_base_params.time_series.timestamp_interval_seconds = None
        timeseries_base_params.time_series.stop_timestamp = timeseries_base_params.time_series.start_timestamp
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        assert backend._compute_expected_records_per_group() == 1


class TestSortDataframe:
    """Tests for the _sort_dataframe method."""

    def test_sorts_by_group_and_timestamp(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Test sorting by group then timestamp."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        df = pd.DataFrame(
            {
                "group_id": ["B", "A", "B", "A"],
                "timestamp": [
                    "2024-01-01 02:00:00",
                    "2024-01-01 01:00:00",
                    "2024-01-01 01:00:00",
                    "2024-01-01 02:00:00",
                ],
                "value": [1, 2, 3, 4],
            }
        )

        df_sorted = backend._sort_dataframe(df)

        assert list(df_sorted["group_id"]) == ["A", "A", "B", "B"]
        assert list(df_sorted["timestamp"]) == [
            "2024-01-01 01:00:00",
            "2024-01-01 02:00:00",
            "2024-01-01 01:00:00",
            "2024-01-01 02:00:00",
        ]

    def test_removes_pseudo_group_column(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Test that PSEUDO_GROUP_COLUMN is removed from output."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        df = pd.DataFrame(
            {
                "group_id": ["A", "A"],
                "timestamp": ["2024-01-01 01:00:00", "2024-01-01 02:00:00"],
                PSEUDO_GROUP_COLUMN: [0, 0],
            }
        )

        df_sorted = backend._sort_dataframe(df)

        assert PSEUDO_GROUP_COLUMN not in df_sorted.columns

    def test_handles_empty_dataframe(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Test that empty DataFrame is handled correctly."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        df_empty = pd.DataFrame()
        df_result = backend._sort_dataframe(df_empty)

        assert df_result.empty

    def test_restores_source_column_order(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Generated output should match the user's input column order."""
        timeseries_model_metadata.timeseries_metadata = TimeseriesMetadata(
            source_columns=("value", "group_id", "timestamp")
        )
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        df = pd.DataFrame(
            {
                "group_id": ["A"],
                "timestamp": ["2024-01-01 00:00:00"],
                "value": [1],
            }
        )

        result = backend._sort_dataframe(df)

        assert list(result.columns) == ["value", "group_id", "timestamp"]


class TestBuildProgressSnapshots:
    """Tests for the _build_progress_snapshots method."""

    def test_creates_snapshots_at_percentages(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Test that snapshots are created at 25%, 50%, 75%."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        snapshots = backend._build_progress_snapshots(total=100)

        assert len(snapshots) == 3
        assert snapshots[0].threshold == 25
        assert snapshots[1].threshold == 50
        assert snapshots[2].threshold == 75

    def test_returns_empty_for_zero_total(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Test that empty list is returned for total <= 0."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        assert backend._build_progress_snapshots(total=0) == []
        assert backend._build_progress_snapshots(total=-1) == []

    def test_deduplicates_thresholds(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Test that duplicate thresholds are deduplicated for small totals."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        # For total=2: 25%=1, 50%=1, 75%=2 -> deduped to 1, 2
        snapshots = backend._build_progress_snapshots(total=2)

        thresholds = [c.threshold for c in snapshots]
        assert len(thresholds) == len(set(thresholds))


class TestInitGroupState:
    """Tests for partial-record group initialization."""

    @pytest.mark.parametrize(
        ("attribute", "expected_name"),
        [
            pytest.param("timestamp_column", "timestamp column", id="timestamp-column"),
            pytest.param("start_timestamp", "start timestamp", id="start-timestamp"),
            pytest.param("group_training_examples_by", "group column", id="group-column"),
        ],
    )
    def test_requires_resolved_timeseries_settings(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        attribute,
        expected_name,
    ):
        """Generation rejects configs that skipped time-series preprocessing."""
        target = (
            timeseries_base_params.data
            if attribute == "group_training_examples_by"
            else timeseries_base_params.time_series
        )
        setattr(target, attribute, None)

        with pytest.raises(GenerationError, match=expected_name):
            _ResolvedTimeseriesSettings.from_config(timeseries_base_params, timeseries_model_metadata)

    def test_requires_group_registry(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Artifacts without typed group values must be retrained."""
        timeseries_model_metadata.timeseries_group_values = None

        with pytest.raises(GenerationError, match="no time-series group registry"):
            create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

    def test_initializes_with_partial_record_prefix(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        state = backend._init_group_state("group_A")

        expected = '{"group_id":"group_A","timestamp":"2024-01-01 00:00:00","'
        assert state.prompt_state.prefix == expected
        assert state.prompt_state.prompt_segments == expected
        assert state.prompt_state.completion_prefix == expected
        assert state.group_ordinal == 1
        assert state.last_timestamp_seconds is None
        assert backend._groups == ["group_A", "group_B"]
        assert backend._history_window_size == 3

    def test_missing_prefix_error_uses_group_ordinal(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        sensitive_group = "ACCT-SENSITIVE-1234"
        timeseries_model_metadata.timeseries_group_values = [sensitive_group]
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        del backend._group_prefixes[sensitive_group]

        with pytest.raises(GenerationError) as exc_info:
            backend._init_group_state(sensitive_group)

        assert sensitive_group not in str(exc_info.value)
        assert "group 1" in str(exc_info.value)

    def test_prompt_tokens_match_training_example_prefix(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        fixture_tokenizer,
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = fixture_tokenizer
        partial_prefix = backend._init_group_state("group_A").prompt_state.prefix
        complete_record = f'{partial_prefix}value":3}}\n'
        example = Example(
            prompt=backend.prompt,
            tokenizer=fixture_tokenizer,
            metadata=timeseries_model_metadata,
        )
        record_ids = fixture_tokenizer.encode(complete_record, add_special_tokens=False)
        example.add_sequence(
            {"input_ids": record_ids, "attention_mask": [1] * len(record_ids)},
            add_special_tokens=True,
        )

        prompt_only_ids = backend._build_prompt_token_ids("")
        partial_prefix_ids = fixture_tokenizer.encode(partial_prefix, add_special_tokens=False)
        generation_ids = backend._build_prompt_token_ids(partial_prefix)

        assert generation_ids == [*prompt_only_ids, *partial_prefix_ids]
        assert example.input_ids[: len(generation_ids)] == generation_ids

    def test_history_prompt_tokens_match_open_training_sequence(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        fixture_tokenizer,
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = fixture_tokenizer
        records = [
            '{"group_id":"group_A","timestamp":"2024-01-01 00:00:00","value":1}\n',
            '{"group_id":"group_A","timestamp":"2024-01-02 00:00:00","value":2}\n',
        ]
        record_ids: list[int] = []
        for record in records:
            record_ids.extend(fixture_tokenizer.encode(record, add_special_tokens=False))
        example = Example(
            prompt=backend.prompt,
            tokenizer=fixture_tokenizer,
            metadata=timeseries_model_metadata,
        )
        example.add_sequence(
            {"input_ids": record_ids, "attention_mask": [1] * len(record_ids)},
            add_special_tokens=True,
        )

        generation_ids = backend._build_prompt_token_ids(records)

        assert generation_ids == example.input_ids[:-1]


class TestUpdateGroupState:
    """Tests for the _update_group_state method."""

    def test_appends_records_and_updates_history(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """Test that records are appended and history is regenerated."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        state = GroupState(
            group_id="test",
            group_ordinal=1,
            prompt_state=RecordPromptState(prefix='{"group_id":"test","timestamp":"2024-01-01 00:00:00","'),
            expected_records=10,
        )

        records = [
            ParsedRecord(
                text='{"timestamp":"2024-01-01 00:00:00","value":1}',
                parsed={"timestamp": "2024-01-01 00:00:00", "value": 1},
            ),
            ParsedRecord(
                text='{"timestamp":"2024-01-01 01:00:00","value":2}',
                parsed={"timestamp": "2024-01-01 01:00:00", "value": 2},
            ),
        ]

        backend._update_group_state(state, records)

        assert len(state.prompt_state.history) == 2
        # The rebuilt history must reuse the records' emitted text verbatim
        # (training dialect): no leading whitespace, newline-terminated records,
        # and single newlines between them.
        assert state.prompt_state.history_text == (
            '{"timestamp":"2024-01-01 00:00:00","value":1}\n{"timestamp":"2024-01-01 01:00:00","value":2}\n'
        )
        assert state.last_timestamp_seconds is not None
        assert state.prompt_state.completion_prefix == ""

    def test_keeps_prefix_when_no_records_are_accepted(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        state = backend._init_group_state("group_A")

        backend._update_group_state(state, [])

        assert state.prompt_state.using_prefix is True
        assert state.prompt_state.completion_prefix == state.prompt_state.prefix

    def test_truncates_context_without_reserializing_records(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        backend._history_window_size = 1
        state = backend._init_group_state("group_A")
        records = [
            ParsedRecord(
                text='{"group_id":"group_A","timestamp":"2024-01-01 00:00:00","value":1}',
                parsed={"group_id": "group_A", "timestamp": "2024-01-01 00:00:00", "value": 1},
            ),
            ParsedRecord(
                text='{"group_id":"group_A","timestamp":"2024-01-01 01:00:00","value":2}',
                parsed={"group_id": "group_A", "timestamp": "2024-01-01 01:00:00", "value": 2},
            ),
        ]

        backend._update_group_state(state, records)

        assert state.prompt_state.history == [records[-1]]
        assert state.prompt_state.history_text == f"{records[-1].text}\n"

    def test_updates_timestamp_for_empty_string_column_name(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        """Test that an empty-string timestamp column name remains valid."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        backend._time_column = ""
        state = GroupState(
            group_id="test",
            group_ordinal=1,
            prompt_state=RecordPromptState(prefix=""),
            expected_records=10,
            last_timestamp_seconds=0,
        )
        timestamp = "2024-01-01 01:00:00"
        records = [ParsedRecord(text='{"":"2024-01-01 01:00:00"}', parsed={"": timestamp})]

        backend._update_group_state(state, records)

        assert state.last_timestamp_seconds == backend._parse_timestamp_seconds(timestamp)


class TestProcessGroupResult:
    """Tests for post-processed group progress and retry accounting."""

    @staticmethod
    def _batch(*, valid_records: int = 1, invalid_records: int = 0) -> Batch:
        batch = MagicMock(spec=Batch)
        batch.num_valid_records = valid_records
        batch.num_invalid_records = invalid_records
        total_records = valid_records + invalid_records
        batch.valid_record_fraction = valid_records / total_records if total_records else 0
        return batch

    @staticmethod
    def _record(timestamp: str) -> ParsedRecord:
        return ParsedRecord(
            text=f'{{"timestamp":"{timestamp}","value":1}}',
            parsed={"timestamp": timestamp, "value": 1},
        )

    def test_timestamp_progress_resets_no_progress_count(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        state = backend._init_group_state("group_A")
        state.no_progress_count = 1
        records = [self._record("2024-01-01 01:00:00")]

        result = backend._process_group_result(
            state,
            self._batch(),
            records,
            invalid_fraction_threshold=0.8,
        )

        assert result == GroupProcessingResult.IN_PROGRESS
        assert state.no_progress_count == 0
        assert state.total_valid_records == 1

    def test_fails_after_consecutive_batches_without_timestamp_progress(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        timeseries_base_params.generation.patience = 2
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        state = backend._init_group_state("group_A")
        state.last_timestamp_seconds = backend._parse_timestamp_seconds("2024-01-01 00:00:00")
        records = [self._record("2024-01-01 00:00:00")]

        first_result = backend._process_group_result(
            state,
            self._batch(),
            records,
            invalid_fraction_threshold=0.8,
        )
        second_result = backend._process_group_result(
            state,
            self._batch(),
            records,
            invalid_fraction_threshold=0.8,
        )

        assert first_result == GroupProcessingResult.IN_PROGRESS
        assert second_result == GroupProcessingResult.FAILED
        assert state.no_progress_count == 2
        assert state.failed is True


class TestBuildModifiedSamplingParamsStopPropagation:
    """Tests that _build_modified_sampling_params propagates ignore_eos and other stop fields."""

    def test_propagates_ignore_eos_false(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """ignore_eos=False from the upstream VllmBackend must survive the rebuild."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        original = SamplingParams(
            temperature=0.8,
            top_p=0.95,
            top_k=50,
            min_p=0.0,
            max_tokens=2048,
            repetition_penalty=1.0,
            skip_special_tokens=False,
            include_stop_str_in_output=True,
            ignore_eos=False,
        )

        modified, _ = backend._build_modified_sampling_params(original, num_active=2)

        assert modified.ignore_eos is False
        assert modified.stop == []
        assert modified.stop_token_ids == []

    def test_propagates_none_stop_values(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        """When original has no stop values, the rebuilt params should also have none."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        original = SamplingParams(
            temperature=0.8,
            top_p=0.95,
            top_k=50,
            min_p=0.0,
            max_tokens=2048,
            repetition_penalty=1.0,
            skip_special_tokens=True,
            include_stop_str_in_output=False,
            ignore_eos=False,
        )

        modified, _ = backend._build_modified_sampling_params(original, num_active=2)

        assert modified.ignore_eos is False
        assert modified.stop == []
        assert modified.stop_token_ids == []

    def test_propagates_sampling_seed(self, timeseries_base_params, timeseries_model_metadata, mock_workdir):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        modified, _ = backend._build_modified_sampling_params(
            SamplingParams(max_tokens=10, seed=23),
            num_active=1,
        )

        assert modified.seed == 23

    def test_clamps_max_tokens_to_current_rolling_prompt(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        modified, _ = backend._build_modified_sampling_params(
            SamplingParams(max_tokens=1000),
            num_active=2,
            max_prompt_tokens=1800,
        )

        assert modified.max_tokens == 248

    def test_rejects_rolling_prompt_that_fills_context(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        with pytest.raises(GenerationError, match="leaves no room"):
            backend._build_modified_sampling_params(
                SamplingParams(max_tokens=1000),
                num_active=2,
                max_prompt_tokens=timeseries_model_metadata.max_seq_length,
            )


def _completions(*texts: str) -> list[SimpleNamespace]:
    """One vLLM prompt output with one completion per text."""
    return [
        SimpleNamespace(
            outputs=[SimpleNamespace(finish_reason="stop", text=text, token_ids=[1, 2, 3]) for text in texts]
        )
    ]


def _row(hour: int, value: int | str, group: str = "group_A") -> str:
    """One complete JSONL row for ``group`` at ``2024-01-01 {hour}:00:00``."""
    record = {"group_id": group, "timestamp": f"2024-01-01 {hour:02d}:00:00", "value": value}
    return json.dumps(record, separators=(",", ":")) + "\n"


def _logged_tables(mock_logger: MagicMock, title: str, *, level: str = "info") -> list[dict]:
    """Return every ``render_table`` payload logged through ``logger.user.<level>`` with ``title``."""
    return [
        call.kwargs["extra"]["ctx"]["tabular_data"]
        for call in getattr(mock_logger.user, level).call_args_list
        if call.kwargs.get("extra", {}).get("ctx", {}).get("title") == title
    ]


def _logged_table(mock_logger: MagicMock, title: str, *, level: str = "info") -> dict:
    """Return the most recent ``render_table`` payload logged through ``logger.user.<level>`` with ``title``."""
    return _logged_tables(mock_logger, title, level=level)[-1]


def _reject_value(rejected_value: int):
    """Data action that rejects rows whose ``value`` equals ``rejected_value``."""

    def data_actions(batch: pd.DataFrame, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        rejected = batch[batch["value"] == rejected_value].copy()
        rejected[MetadataColumns.REJECT_REASON.value] = "test rejection"
        return batch[batch["value"] != rejected_value].copy(), rejected

    return data_actions


class TestGenerateParallelGroups:
    """Tests for processing vLLM completions during parallel time-series generation."""

    def test_data_action_rejection_prevents_completion_and_redacts_diagnostics(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        fixture_tokenizer,
    ):
        sensitive_group = "ACCT-SENSITIVE-1234"
        timeseries_base_params.generation.patience = 2
        timeseries_base_params.time_series.stop_timestamp = timeseries_base_params.time_series.start_timestamp
        timeseries_model_metadata.timeseries_group_values = [sensitive_group]
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = fixture_tokenizer
        backend.llm.generate.return_value = [
            SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        finish_reason="stop",
                        text='value":3}\n',
                        token_ids=[1, 2, 3],
                    )
                ]
            )
        ]

        def reject_all_records(batch: pd.DataFrame, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
            assert df.empty
            rejected_df = batch.copy()
            rejected_df[MetadataColumns.REJECT_REASON.value] = "test rejection"
            return batch.iloc[0:0].copy(), rejected_df

        batches = GenerationBatches(target_num_records=100, data_actions_fn=reject_all_records)
        with patch("nemo_safe_synthesizer.generation.timeseries_backend.logger") as mock_logger:
            all_groups_succeeded = backend._generate_parallel_groups(
                batches=batches,
                sampling_params=SamplingParams(max_tokens=10),
                progress_snapshots=[],
            )

        assert all_groups_succeeded is False
        assert backend.llm.generate.call_count == 2
        assert batches.num_valid_records == 0
        assert batches.status == GenerationStatus.IN_PROGRESS
        assert sensitive_group not in repr(mock_logger.method_calls)
        mock_logger.warning.assert_not_called()
        debug_extras = [call.kwargs.get("extra", {}) for call in mock_logger.runtime.debug.call_args_list]
        assert any(extra.get("group_ordinal") == 1 and extra.get("retry_count") == 2 for extra in debug_extras)
        group_progress = _logged_table(mock_logger, "Group Progress", level="debug")
        assert group_progress["status"] == {"group 1": "Failed"}
        assert group_progress["retries"] == {"group 1": "2/2"}

    def test_completion_log_uses_group_ordinal(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        fixture_tokenizer,
    ):
        sensitive_group = "ACCT-SENSITIVE-1234"
        timeseries_base_params.time_series.stop_timestamp = timeseries_base_params.time_series.start_timestamp
        timeseries_model_metadata.timeseries_group_values = [sensitive_group]
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = fixture_tokenizer
        backend.llm.generate.return_value = [
            SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        finish_reason="stop",
                        text='value":3}\n',
                        token_ids=[1, 2, 3],
                    )
                ]
            )
        ]
        batches = GenerationBatches(target_num_records=1)

        with patch("nemo_safe_synthesizer.generation.timeseries_backend.logger") as mock_logger:
            all_groups_succeeded = backend._generate_parallel_groups(
                batches=batches,
                sampling_params=SamplingParams(max_tokens=10),
                progress_snapshots=[],
            )

        assert all_groups_succeeded is True
        assert batches.num_valid_records == 1
        assert sensitive_group not in repr(mock_logger.method_calls)
        mock_logger.runtime.debug.assert_any_call(
            "Time-series group completed.",
            extra={"group_ordinal": 1, "total_groups": 1},
        )
        group_progress = _logged_table(mock_logger, "Group Progress", level="debug")
        assert group_progress["status"] == {"group 1": "Completed"}

    def test_uses_per_group_retries_instead_of_global_zero_record_stop(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        fixture_tokenizer,
    ):
        timeseries_base_params.generation.patience = 2
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = fixture_tokenizer
        backend.llm.generate.return_value = [
            SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        finish_reason="stop",
                        text="not-json",
                        token_ids=[1, 2, 3],
                    )
                ]
            )
        ]
        backend._groups = ["group_A"]
        batches = GenerationBatches(target_num_records=100)

        all_groups_succeeded = backend._generate_parallel_groups(
            batches=batches,
            sampling_params=SamplingParams(max_tokens=10),
            progress_snapshots=[],
        )

        assert all_groups_succeeded is False
        assert backend.llm.generate.call_count == 2
        assert batches.status == GenerationStatus.IN_PROGRESS

    def test_records_completion_finish_reasons(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        fixture_tokenizer,
    ):
        """The generated batch should preserve vLLM finish reasons for stopping logic."""
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = fixture_tokenizer
        backend.llm.generate.return_value = [
            SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        finish_reason="length",
                        text='value":3}\n',
                        token_ids=[1, 2, 3],
                    )
                ]
            )
        ]
        backend._groups = ["group_A"]

        captured = {}

        def _capture_result(state, batch, accepted_records, invalid_fraction_threshold, **kwargs):  # noqa: ARG001
            captured["state"] = state
            captured["batch"] = batch
            captured["accepted_records"] = accepted_records
            return GroupProcessingResult.COMPLETED

        backend._process_group_result = _capture_result

        batches = GenerationBatches(target_num_records=100)
        sampling_params = SamplingParams(max_tokens=10)

        backend._generate_parallel_groups(
            batches=batches,
            sampling_params=sampling_params,
            progress_snapshots=[],
        )

        assert captured["batch"].finish_reasons["length"] == 1
        assert captured["batch"]._responses[0].valid_records == [
            {
                "group_id": "group_A",
                "timestamp": "2024-01-01 00:00:00",
                "value": 3,
            }
        ]
        assert captured["state"].prompt_state.completion_prefix.startswith('{"group_id":"group_A"')
        prompts = backend.llm.generate.call_args.kwargs["prompts"]
        assert prompts == [
            {"prompt_token_ids": backend._build_prompt_token_ids(captured["state"].prompt_state.prompt_segments)}
        ]
        assert isinstance(backend.llm.generate.call_args.kwargs["sampling_params"], SamplingParams)
        assert batches.num_length_truncated_completions == 1


_BAD_PREFIX_COMPLETION = 'value":"bad"}\n'
# The processor stops a sample at its first invalid row, so data actions reject the later rows instead.
_MOSTLY_REJECTED_COMPLETION = 'value":1}\n' + "".join(_row(hour, 99) for hour in range(1, 5))


def _single_group_backend(params, metadata, workdir, tokenizer=None, *, stop_timestamp: str, patience: int = 3):
    """Deterministic backend for ``group_A``; passing ``tokenizer`` also attaches a mocked LLM."""
    params.time_series.stop_timestamp = stop_timestamp
    params.generation.patience = patience
    metadata.timeseries_group_values = ["group_A"]
    backend = create_timeseries_backend(params, metadata, workdir)
    if tokenizer is not None:
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = tokenizer
    return backend


class TestKeptSampleStatistics:
    """Statistics, strikes, and output use only the kept sample; rows past the stop are discarded."""

    def test_timeseries_backend_retained_batch_counts_only_kept_sample(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        kept_error = ("kept error", "test")
        batch = Batch(processor=MagicMock())
        batch._responses = [
            ParsedResponse(
                records=[
                    ParsedRecord(text="row0", parsed={"value": 0}),
                    ParsedRecord(text="row1", parsed={"value": 1}),
                    ParsedRecord(text="bad", error=kept_error),
                ]
            ),
            ParsedResponse(records=[ParsedRecord(text="bad", error=("discarded error", "test")) for _ in range(3)]),
        ]

        backend._retain_single_valid_response(batch, 0, _ResponseOutcome(batch._responses[0].records[:2], None))

        assert batch.num_prompts == 2
        assert batch._responses[1].records == []
        assert (batch.num_valid_records, batch.num_invalid_records) == (2, 1)
        assert batch.valid_record_fraction == pytest.approx(2 / 3)
        assert batch.errors == [kept_error]

    @pytest.mark.parametrize(
        ("timestamps", "expected_kept", "expected_reached_stop"),
        [
            pytest.param(
                ["2024-01-01 00:00:00", "not a time", "2024-01-01 01:00:00", "2024-01-01 02:00:00"],
                3,
                True,
                id="unparseable-row-before-stop-is-kept",
            ),
            pytest.param(["2024-01-01 00:00:00", "not a time"], 2, False, id="stop-not-reached"),
            pytest.param(["2024-01-01 02:00:00", "2024-01-01 03:00:00"], 0, True, id="first-row-past-stop"),
        ],
    )
    def test_timeseries_backend_split_at_stop_keeps_rows_through_stop(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        timestamps,
        expected_kept,
        expected_reached_stop,
    ):
        backend = _single_group_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, stop_timestamp="2024-01-01 01:00:00"
        )
        records = [ParsedRecord(text=f"row{index}", parsed={"timestamp": ts}) for index, ts in enumerate(timestamps)]

        kept, reached_stop = backend._split_at_stop_timestamp(records)

        assert kept == records[:expected_kept]
        assert reached_stop is expected_reached_stop

    @pytest.mark.parametrize(
        ("samples", "expected_result", "expected_invalid_records"),
        [
            pytest.param(
                (f'value":1}}\n{_row(1, 2)}', *[_BAD_PREFIX_COMPLETION] * 4),
                GroupProcessingResult.IN_PROGRESS,
                0,
                id="one-good-sample-four-bad",
            ),
            pytest.param(('value":1}\n',) * 5, GroupProcessingResult.IN_PROGRESS, 0, id="short-clean-samples"),
            pytest.param(
                (_MOSTLY_REJECTED_COMPLETION, *[_BAD_PREFIX_COMPLETION] * 4),
                GroupProcessingResult.FAILED,
                4,
                id="mostly-junk-kept-sample",
            ),
        ],
    )
    def test_timeseries_backend_strike_rule_uses_kept_sample(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        samples,
        expected_result,
        expected_invalid_records,
    ):
        backend = _single_group_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            stop_timestamp="2024-01-02 00:00:00",
            patience=1,
        )
        state = backend._init_group_state("group_A")
        batch = Batch(processor=backend.processor)
        for index, text in enumerate(samples):
            batch.process(index, f"{state.prompt_state.completion_prefix}{text}")

        batches = GenerationBatches(data_actions_fn=_reject_value(99))

        result = backend._process_group_batch(state, batch, batches, invalid_fraction_threshold=0.8)

        assert result == expected_result
        assert batch.num_prompts == 5
        assert batch.num_invalid_records == expected_invalid_records
        if expected_result == GroupProcessingResult.FAILED:
            assert backend._group_status(state) == "Failed"

    @pytest.mark.parametrize(
        ("completion", "stop_timestamp", "expected_counts", "expected_result"),
        [
            pytest.param(
                f'value":1}}\n{_row(1, 2)}{_row(2, "bad")}',
                "2024-01-01 01:00:00",
                (2, 0),
                GroupProcessingResult.COMPLETED,
                id="invalid-row-after-stop-is-discarded",
            ),
            pytest.param(
                f'value":1}}\n{_row(1, 2)}{_row(2, 99)}',
                "2024-01-01 01:00:00",
                (2, 0),
                GroupProcessingResult.COMPLETED,
                id="rejected-row-after-stop-is-discarded",
            ),
            pytest.param(
                f'value":1}}\n{_row(1, "bad")}',
                "2024-01-02 00:00:00",
                (1, 1),
                GroupProcessingResult.IN_PROGRESS,
                id="invalid-row-before-end-still-counts",
            ),
            pytest.param(
                f'value":1}}\n{_row(1, 99)}{_row(2, 3)}',
                "2024-01-01 01:00:00",
                (1, 1),
                GroupProcessingResult.IN_PROGRESS,
                id="rejected-row-at-stop-still-counts-and-blocks-completion",
            ),
            pytest.param(
                f'value":99}}\n{_row(1, 99)}{_row(2, 3)}',
                "2024-01-01 01:30:00",
                (0, 2),
                GroupProcessingResult.IN_PROGRESS,
                id="jump-past-stop-without-in-range-rows-does-not-complete",
            ),
            pytest.param(
                f'value":1}}\n{_row(1, 2)}{_row(2, 99)}{_row(3, 4)}',
                "2024-01-01 01:30:00",
                (2, 0),
                GroupProcessingResult.COMPLETED,
                id="rejected-row-past-stop-is-discarded",
            ),
        ],
    )
    def test_timeseries_backend_only_rows_after_series_end_are_discarded(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        completion,
        stop_timestamp,
        expected_counts,
        expected_result,
    ):
        backend = _single_group_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, stop_timestamp=stop_timestamp
        )
        state = backend._init_group_state("group_A")
        batch = Batch(processor=backend.processor)
        batch.process(0, f"{state.prompt_state.completion_prefix}{completion}")

        result = backend._process_group_batch(
            state, batch, GenerationBatches(data_actions_fn=_reject_value(99)), invalid_fraction_threshold=0.8
        )

        assert (batch.num_valid_records, batch.num_invalid_records) == expected_counts
        assert result == expected_result
        assert state.completed is (expected_result == GroupProcessingResult.COMPLETED)

    @pytest.mark.parametrize(
        ("completion", "stop_timestamp", "expected_invalid_records"),
        [
            pytest.param(_BAD_PREFIX_COMPLETION, "2024-01-02 00:00:00", 2, id="no-valid-row"),
            pytest.param(
                f'value":99}}\n{_row(1, 99)}{_row(2, 3)}', "2024-01-01 01:30:00", 4, id="only-a-row-past-the-stop"
            ),
        ],
    )
    def test_timeseries_backend_samples_that_cannot_continue_keep_every_sample_error(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        completion,
        stop_timestamp,
        expected_invalid_records,
    ):
        backend = _single_group_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, stop_timestamp=stop_timestamp
        )
        state = backend._init_group_state("group_A")
        batch = Batch(processor=backend.processor)
        for index in range(2):
            batch.process(index, f"{state.prompt_state.completion_prefix}{completion}")

        result = backend._process_group_batch(
            state, batch, GenerationBatches(data_actions_fn=_reject_value(99)), invalid_fraction_threshold=0.8
        )

        assert result == GroupProcessingResult.IN_PROGRESS
        assert (batch.num_prompts, batch.num_valid_records, batch.num_invalid_records) == (
            2,
            0,
            expected_invalid_records,
        )

    @pytest.mark.parametrize(
        "rows",
        [
            pytest.param([], id="jumped-past-stop-without-rows"),
            pytest.param([ParsedRecord(text="row0", parsed={"value": 0})], id="tie-on-accepted-rows"),
        ],
    )
    def test_timeseries_backend_deterministic_selection_prefers_reaching_stop(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, rows
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        outcomes = [_ResponseOutcome(rows, None), _ResponseOutcome(list(rows), None, reached_stop=True)]

        assert backend._select_response(outcomes) == 1

    @pytest.mark.parametrize(
        "stop_timestamp",
        [
            pytest.param("2024-01-01 01:00:00", id="exact-stop"),
            pytest.param("2024-01-01 01:30:00", id="skips-over-stop"),
        ],
    )
    def test_timeseries_backend_rows_past_stop_are_discarded(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, stop_timestamp
    ):
        backend = _single_group_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            fixture_tokenizer,
            stop_timestamp=stop_timestamp,
        )
        backend.llm.generate.return_value = _completions(f'value":1}}\n{_row(1, 2)}{_row(2, 3)}')

        with patch("nemo_safe_synthesizer.generation.timeseries_backend.logger") as mock_logger:
            results = backend.generate()

        state = backend._sequence_group_states["group_A"]
        assert results.status == GenerationStatus.COMPLETE
        assert (results.num_valid_records, results.num_invalid_records) == (2, 0)
        assert results.df["timestamp"].tolist() == ["2024-01-01 00:00:00", "2024-01-01 01:00:00"]
        assert state.total_valid_records == 2
        group_progress = _logged_table(mock_logger, "Group Progress", level="debug")
        assert group_progress["status"] == {"group 1": "Completed"}
        assert group_progress["valid_record_fraction"] == {"group 1": "100.00%"}
        assert group_progress["progress"] == {"group 1": "2/2"}

    def test_timeseries_backend_progress_tables_include_finished_groups_without_group_values(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer
    ):
        timeseries_base_params.time_series.stop_timestamp = "2024-01-01 01:00:00"
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = fixture_tokenizer
        backend.llm.generate.side_effect = [
            [*_completions('value":1}\n'), *_completions(f'value":1}}\n{_row(1, 2, group="group_B")}')],
            _completions(_row(1, 2)),
        ]

        with patch("nemo_safe_synthesizer.generation.timeseries_backend.logger") as mock_logger:
            backend._generate_parallel_groups(
                batches=GenerationBatches(target_num_records=4),
                sampling_params=SamplingParams(max_tokens=10),
                progress_snapshots=[],
            )

        first_groups, second_groups = _logged_tables(mock_logger, "Group Progress", level="debug")
        assert first_groups["status"] == {"group 1": "Active", "group 2": "Completed"}
        assert second_groups["status"] == {"group 1": "Completed"}
        assert _logged_tables(mock_logger, "Group Progress") == []
        first_batch, _ = _logged_tables(mock_logger, "Batch Progress")
        assert (first_batch["groups_finished_this_batch"], first_batch["groups_unfinished_this_batch"]) == (1, 1)
        first_overall, second_overall = _logged_tables(mock_logger, "Overall Progress")
        assert (first_overall["completed_groups"], first_overall["remaining_groups"]) == (1, 1)
        assert (second_overall["completed_groups"], second_overall["total_groups"]) == (2, 2)
        assert "group_A" not in repr(mock_logger.method_calls)
        assert "group_B" not in repr(mock_logger.method_calls)

    def test_timeseries_backend_batch_tables_follow_tabular_order_and_keys(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer
    ):
        backend = _single_group_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            fixture_tokenizer,
            stop_timestamp="2024-01-01 01:00:00",
        )
        backend.llm.generate.return_value = _completions(f'value":1}}\n{_row(1, 2)}')
        shared_logger = MagicMock()

        with (
            patch("nemo_safe_synthesizer.generation.batch.logger", shared_logger),
            patch("nemo_safe_synthesizer.generation.timeseries_backend.logger", shared_logger),
        ):
            backend._generate_parallel_groups(
                batches=GenerationBatches(target_num_records=2),
                sampling_params=SamplingParams(max_tokens=10),
                progress_snapshots=[],
            )

        titles = [call.kwargs["extra"]["ctx"]["title"] for call in shared_logger.user.info.call_args_list]
        assert titles == ["Generation Summary", "Batch Progress", "Overall Progress"]
        assert list(_logged_table(shared_logger, "Batch Progress")) == [
            "records_per_second",
            "duration_seconds",
            "samples_per_prompt",
            "groups_finished_this_batch",
            "groups_unfinished_this_batch",
            "tokens_per_second",
            "valid_tokens_per_second",
        ]
        assert list(_logged_table(shared_logger, "Overall Progress")) == [
            "valid_records_generated",
            "completed_groups",
            "failed_groups",
            "remaining_groups",
            "total_groups",
            "expected_records",
        ]
        assert list(_logged_table(shared_logger, "Group Progress", level="debug")) == [
            "status",
            "num_valid_records",
            "valid_record_fraction",
            "progress",
            "retries",
        ]

    def test_timeseries_backend_error_statistics_logged_only_after_a_group_finishes(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer
    ):
        backend = _single_group_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            fixture_tokenizer,
            stop_timestamp="2024-01-01 01:00:00",
        )
        backend.llm.generate.side_effect = [
            _completions('value":1}\n', _BAD_PREFIX_COMPLETION),
            _completions(_row(1, 2), _row(1, "bad")),
        ]

        with patch("nemo_safe_synthesizer.generation.batch.logger") as mock_batch_logger:
            backend._generate_parallel_groups(
                batches=GenerationBatches(target_num_records=2),
                sampling_params=SamplingParams(max_tokens=10),
                progress_snapshots=[],
            )

        assert backend.llm.generate.call_count == 2
        summaries = _logged_tables(mock_batch_logger, "Generation Summary")
        assert len(summaries) == 1
        assert summaries[0]["num_valid_records"] == 2
        assert summaries[0]["num_invalid_records"] == 0
        assert _logged_tables(mock_batch_logger, "Error Statistics") == []

    @pytest.mark.parametrize("detailed_errors", [False, True])
    def test_timeseries_backend_error_statistics_count_kept_sample_errors_when_group_fails(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, detailed_errors
    ):
        backend = _single_group_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            fixture_tokenizer,
            stop_timestamp="2024-01-02 00:00:00",
            patience=1,
        )
        backend.use_detailed_logs = detailed_errors
        backend.llm.generate.return_value = _completions(_MOSTLY_REJECTED_COMPLETION, _BAD_PREFIX_COMPLETION)
        batches = GenerationBatches(target_num_records=2, data_actions_fn=_reject_value(99))

        with patch("nemo_safe_synthesizer.generation.batch.logger") as mock_batch_logger:
            backend._generate_parallel_groups(
                batches=batches,
                sampling_params=SamplingParams(max_tokens=10),
                progress_snapshots=[],
            )

        summary = _logged_table(mock_batch_logger, "Generation Summary")
        assert (summary["num_prompts"], summary["num_valid_records"], summary["num_invalid_records"]) == (2, 1, 4)
        error_table = _logged_table(mock_batch_logger, "Error Statistics")
        assert error_table == {
            str(message): round(row["Percentage"], 2)
            for message, row in batches.error_statistics(detailed_errors=detailed_errors).iterrows()
        }
        assert sum(error_table.values()) == pytest.approx(1.0)


class TestTimeseriesGenerationObservability:
    """``generate`` uses the tabular heartbeat and generation-complete observability wrappers."""

    def test_timeseries_backend_generate_emits_observability_and_heartbeat(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer
    ):
        backend = _single_group_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            fixture_tokenizer,
            stop_timestamp="2024-01-01 00:00:00",
        )
        backend.llm.generate.return_value = _completions('value":1}\n')

        with (
            patch.object(backend, "_emit_generation_observability") as mock_emit,
            patch("nemo_safe_synthesizer.generation.timeseries_backend.heartbeat", wraps=heartbeat) as mock_heartbeat,
        ):
            results = backend.generate()

        assert results.status == GenerationStatus.COMPLETE
        mock_emit.assert_called_once()
        assert mock_heartbeat.call_args.args == ("Generation",)
        assert mock_heartbeat.call_args.kwargs["total_groups"] == 1

    def test_timeseries_backend_generate_emits_observability_even_when_generation_fails(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer
    ):
        backend = _single_group_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            fixture_tokenizer,
            stop_timestamp="2024-01-01 00:00:00",
        )

        with (
            patch.object(backend, "_generate_parallel_groups", side_effect=GenerationError("generation failed")),
            patch.object(backend, "_emit_generation_observability") as mock_emit,
            pytest.raises(GenerationError, match="generation failed"),
        ):
            backend.generate()

        mock_emit.assert_called_once()


class TestTimeseriesStatusLog:
    """The final status line counts groups, or records for one ungrouped sequence, never ``num_records``."""

    @staticmethod
    def _state(group_id: str, *, completed: bool, failed: bool = False, rows: int = 0) -> GroupState:
        return GroupState(
            group_id=group_id,
            group_ordinal=1,
            prompt_state=RecordPromptState(prefix=""),
            expected_records=94,
            completed=completed,
            failed=failed,
            total_valid_records=rows,
        )

    def test_timeseries_backend_complete_status_logs_success(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        with patch("nemo_safe_synthesizer.generation.timeseries_backend.logger") as mock_logger:
            backend._log_timeseries_status(GenerationStatus.COMPLETE)

        mock_logger.info.assert_called_once_with("🎉 Generation complete 🎉")
        mock_logger.warning.assert_not_called()

    def test_timeseries_backend_incomplete_grouped_status_counts_groups(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        backend._sequence_group_states = {
            "group_A": self._state("group_A", completed=True),
            "group_B": self._state("group_B", completed=True, failed=True),
        }

        with patch("nemo_safe_synthesizer.generation.timeseries_backend.logger") as mock_logger:
            backend._log_timeseries_status(GenerationStatus.INCOMPLETE)

        mock_logger.warning.assert_called_once_with("😬 Generation incomplete -> 1 out of 2 groups were generated.")

    def test_timeseries_backend_incomplete_single_sequence_status_says_no_records_were_kept(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        timeseries_base_params.data.group_training_examples_by = PSEUDO_GROUP_COLUMN
        timeseries_model_metadata.timeseries_group_values = [0]
        schema = {"properties": {"timestamp": {"type": "string"}, "value": {"type": "integer"}}}
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir, schema)
        backend._sequence_group_states = {0: self._state("0", completed=True, failed=True, rows=40)}

        with patch("nemo_safe_synthesizer.generation.timeseries_backend.logger") as mock_logger:
            backend._log_timeseries_status(GenerationStatus.INCOMPLETE)

        mock_logger.warning.assert_called_once_with(
            "😬 Generation incomplete -> the sequence failed after 40 out of 94 records, so no records were kept."
        )


def _enable_flexible_timeseries(
    params,
    metadata,
    max_records: int = 4,
    *,
    source_timestamp_column: str | None = None,
    source_interval_seconds: int | None = None,
) -> None:
    source_columns = ("value", "group_id")
    if source_timestamp_column is not None:
        source_columns = (*source_columns, source_timestamp_column)
    metadata.timeseries_metadata = TimeseriesMetadata(
        source_columns=source_columns,
        flexible=FlexibleTimeseriesMetadata(
            max_records=max_records,
            source_timestamp_column=source_timestamp_column,
            source_timestamp_format="elapsed_seconds" if source_timestamp_column is not None else None,
            source_interval_seconds=source_interval_seconds,
        ),
    )
    params.time_series.timestamp_column = "_time_idx"
    params.time_series.timestamp_format = "elapsed_seconds"
    params.time_series.timestamp_interval_seconds = 1
    params.time_series.start_timestamp = 0
    params.time_series.stop_timestamp = max_records - 1
    params.data.order_training_examples_by = "_time_idx"


class TestFlexibleTimeseries:
    """Focused generation tests for flexible time-series marker and cap behavior."""

    @staticmethod
    def _schema() -> dict:
        properties = {
            "group_id": {"type": "string"},
            "_time_idx": {"type": "integer"},
            "value": {"type": "integer"},
            "_is_last_row": {"type": "boolean"},
        }
        return {"type": "object", "properties": properties, "required": list(properties)}

    def test_attempted_tokens_count_prompt_once_and_all_candidates(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        fixture_tokenizer,
        tmp_path,
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        timeseries_model_metadata.timeseries_group_values = ["group_A"]
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        backend._raw_generations_path = tmp_path / "raw_generations.jsonl"
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = fixture_tokenizer
        backend.llm.generate.return_value = [
            SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        finish_reason="stop",
                        text='value":1,"_is_last_row":true}\n',
                        token_ids=[1, 2, 3],
                    ),
                    SimpleNamespace(
                        finish_reason="stop",
                        text='value":2,"_is_last_row":true}\n',
                        token_ids=[4, 5, 6, 7, 8],
                    ),
                ]
            )
        ]
        batches = GenerationBatches(target_num_records=100)

        assert backend._generate_parallel_groups(
            batches=batches,
            sampling_params=SamplingParams(max_tokens=10, seed=17),
            progress_snapshots=[],
        )

        backend._finalize_flexible_timeseries_artifacts()
        state = backend._sequence_group_states["group_A"]
        expected_prompt_tokens = len(backend._build_prompt_token_ids(state.prompt_state.prefix))
        raw_entries = [
            json.loads(line) for line in backend._raw_generations_path.read_text(encoding="utf-8").splitlines()
        ]
        assert state.total_prompts == 1
        assert state.total_prompt_tokens == expected_prompt_tokens
        assert state.total_completion_tokens == 8
        assert batches.total_completion_tokens == 8
        assert [entry["prompt_tokens"] for entry in raw_entries] == [expected_prompt_tokens, 0]
        assert [entry["completion_tokens"] for entry in raw_entries] == [3, 5]

    def test_wrong_group_ordinary_row_ends_valid_prefix(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        state = backend._init_group_state("group_A")
        records = [
            ParsedRecord(
                text="wrong",
                parsed={"group_id": "group_B", "_time_idx": 0, "value": 1, "_is_last_row": False},
            ),
            ParsedRecord(
                text="later",
                parsed={"group_id": "group_A", "_time_idx": 1, "value": 2, "_is_last_row": True},
            ),
        ]

        retained, accepted_row_stop = backend._trim_flexible_timeseries_records(state, records)

        assert retained == []
        assert accepted_row_stop is None
        assert all(not record.is_valid for record in records)

    @pytest.mark.parametrize("invalid_index", [0, 2], ids=["duplicate", "gap"])
    def test_noncontiguous_index_ends_valid_prefix(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        invalid_index,
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        state = backend._init_group_state("group_A")
        records = [
            ParsedRecord(
                text="row0",
                parsed={"group_id": "group_A", "_time_idx": 0, "value": 1, "_is_last_row": False},
            ),
            ParsedRecord(
                text="invalid",
                parsed={
                    "group_id": "group_A",
                    "_time_idx": invalid_index,
                    "value": 2,
                    "_is_last_row": False,
                },
            ),
            ParsedRecord(
                text="later",
                parsed={"group_id": "group_A", "_time_idx": 2, "value": 3, "_is_last_row": True},
            ),
        ]

        retained, accepted_row_stop = backend._trim_flexible_timeseries_records(state, records)

        assert [record.parsed["_time_idx"] for record in retained] == [0]
        assert accepted_row_stop is None
        assert records[1].is_valid is False
        assert records[2].is_valid is False

    def test_postprocessing_rejection_invalidates_later_sequence_rows(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        state = backend._init_group_state("group_A")
        records = [
            ParsedRecord(
                text="row0",
                parsed={"group_id": "group_A", "_time_idx": 0, "value": 1, "_is_last_row": False},
            ),
            ParsedRecord(
                text="row1",
                parsed={"group_id": "group_A", "_time_idx": 1, "value": 2, "_is_last_row": True},
            ),
        ]
        records[0].invalidate(("test rejection", "data_config"))

        backend._validate_postprocessed_sequence_indices(state, records)

        assert records[1].is_valid is False

    def test_timeseries_backend_last_marker_retains_terminal_and_leaves_later_rows_valid(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        records = [
            ParsedRecord(
                text="row0",
                parsed={"group_id": "group_A", "_time_idx": 0, "value": 1, "_is_last_row": False},
            ),
            ParsedRecord(
                text="row1",
                parsed={"group_id": "group_A", "_time_idx": 1, "value": 2, "_is_last_row": True},
            ),
            ParsedRecord(
                text="row2",
                parsed={"group_id": "group_A", "_time_idx": 2, "value": 3, "_is_last_row": False},
            ),
        ]

        state = backend._init_group_state("group_A")
        retained, accepted_row_stop = backend._trim_flexible_timeseries_records(state, records)
        reason = backend._resolve_postprocessed_termination(accepted_row_stop)

        assert reason == "terminal"
        assert [record.parsed["_time_idx"] for record in retained] == [0, 1]
        assert retained[-1].parsed["_is_last_row"] is True
        assert records[-1].is_valid is True

    def test_cap_retains_only_through_dataset_maximum(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata, max_records=2)
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        records = [
            ParsedRecord(
                text=f"row{index}",
                parsed={
                    "group_id": "group_A",
                    "_time_idx": index,
                    "value": index,
                    "_is_last_row": False,
                },
            )
            for index in range(3)
        ]

        state = backend._init_group_state("group_A")
        retained, accepted_row_stop = backend._trim_flexible_timeseries_records(state, records)
        reason = backend._resolve_postprocessed_termination(accepted_row_stop)

        assert reason == "cap"
        assert [record.parsed["_time_idx"] for record in retained] == [0, 1]
        assert records[-1].is_valid is True

    @pytest.mark.parametrize(
        ("max_records", "is_last_row", "candidate_reason"),
        [
            pytest.param(4, True, "terminal", id="marker"),
            pytest.param(1, False, "cap", id="cap"),
        ],
    )
    def test_rejected_marker_or_cap_row_does_not_complete(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        max_records,
        is_last_row,
        candidate_reason,
    ):
        timeseries_base_params.generation.patience = 2
        _enable_flexible_timeseries(
            timeseries_base_params,
            timeseries_model_metadata,
            max_records=max_records,
        )
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        state = backend._init_group_state("group_A")
        candidate = ParsedRecord(
            text="candidate",
            parsed={
                "group_id": "group_A",
                "_time_idx": 0,
                "value": 1,
                "_is_last_row": is_last_row,
            },
        )
        retained, accepted_row_stop = backend._trim_flexible_timeseries_records(state, [candidate])
        assert accepted_row_stop is not None
        assert accepted_row_stop[0] == candidate_reason
        candidate.invalidate(("test rejection", "data_config"))
        termination_reason = backend._resolve_postprocessed_termination(accepted_row_stop)
        batch = MagicMock(spec=Batch)
        batch.num_valid_records = 0
        batch.num_invalid_records = 1
        batch.valid_record_fraction = 0.0

        result = backend._process_group_result(
            state,
            batch,
            [record for record in retained if record.is_valid],
            invalid_fraction_threshold=0.8,
            termination_reason=termination_reason,
        )

        assert result == GroupProcessingResult.IN_PROGRESS
        assert state.completed is False
        assert state.termination_reason is None
        assert state.total_valid_records == 0
        assert state.no_progress_count == 1

    def test_output_drops_controls_and_restores_exact_source_order(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, tmp_path
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        internal = pd.DataFrame(
            {
                "group_id": ["group_A"],
                "_time_idx": [0],
                "value": [3],
                "_is_last_row": [True],
            }
        )

        backend._internal_output_path = tmp_path / "synthetic_data_internal.csv"
        persisted = backend._write_internal_output(internal)
        backend._finalize_flexible_timeseries_artifacts()
        result = backend._sort_dataframe(persisted)

        assert backend._internal_output_path.exists()
        assert list(pd.read_csv(backend._internal_output_path).columns) == [
            "group_id",
            "_time_idx",
            "value",
            "_is_last_row",
        ]
        assert list(result.columns) == ["value", "group_id"]
        assert result.to_dict("records") == [{"value": 3, "group_id": "group_A"}]

    def test_output_keeps_preprocessing_added_columns(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        internal = pd.DataFrame(
            {
                "group_id": ["group_A"],
                "_time_idx": [0],
                "value": [3],
                "_is_last_row": [True],
                "row_uid": ["uid-1"],
            }
        )

        result = backend._sort_dataframe(internal)

        assert list(result.columns) == ["value", "group_id", "row_uid"]

    def test_standard_pipeline_does_not_write_internal_output(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, tmp_path
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        backend._internal_output_path = tmp_path / "synthetic_data_internal.csv"

        backend._write_internal_output(pd.DataFrame({"group_id": ["A"], "timestamp": ["2024-01-01"], "value": [1]}))

        assert not backend._internal_output_path.exists()

    def test_starting_a_run_keeps_previous_artifacts_and_resets_stale_log(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, tmp_path
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        backend._raw_generations_path = tmp_path / "raw.jsonl"
        backend._flexible_metrics_path = tmp_path / "metrics.json"
        backend._internal_output_path = tmp_path / "internal.csv"
        backend._raw_generations_path.write_text("previous", encoding="utf-8")
        backend._flexible_metrics_path.write_text('{"status":"complete"}', encoding="utf-8")
        backend._internal_output_path.write_text("previous", encoding="utf-8")
        backend._raw_generations_tmp_path.write_text("stale partial log", encoding="utf-8")

        backend._prepare_flexible_timeseries_artifacts()

        assert backend._raw_generations_path.read_text(encoding="utf-8") == "previous"
        assert backend._flexible_metrics_path.read_text(encoding="utf-8") == '{"status":"complete"}'
        assert backend._internal_output_path.read_text(encoding="utf-8") == "previous"
        assert backend._raw_generations_tmp_path.read_text(encoding="utf-8") == ""

    def test_regeneration_in_same_workdir_overwrites_previous_run(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        fixture_tokenizer,
        tmp_path,
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        timeseries_model_metadata.timeseries_group_values = ["group_A"]
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        backend._raw_generations_path = tmp_path / "raw.jsonl"
        backend._flexible_metrics_path = tmp_path / "metrics.json"
        backend._internal_output_path = tmp_path / "internal.csv"
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = fixture_tokenizer

        def run_generation(value: int) -> None:
            backend.llm.generate.return_value = [
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            finish_reason="stop",
                            text=f'value":{value},"_is_last_row":true}}\n',
                            token_ids=[1, 2, 3],
                        )
                    ]
                )
            ]
            results = backend.generate()
            assert results.status == GenerationStatus.COMPLETE
            assert results.df.to_dict("records") == [{"value": value, "group_id": "group_A"}]

        run_generation(1)
        run_generation(2)

        raw_entries = [
            json.loads(line) for line in backend._raw_generations_path.read_text(encoding="utf-8").splitlines()
        ]
        assert len(raw_entries) == 1
        assert raw_entries[0]["completion"].startswith('value":2,')
        assert pd.read_csv(backend._internal_output_path)["value"].tolist() == [2]
        assert json.loads(backend._flexible_metrics_path.read_text(encoding="utf-8"))["status"] == "complete"
        assert not backend._raw_generations_tmp_path.exists()

    def test_failed_run_leaves_previous_artifacts_intact(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        fixture_tokenizer,
        tmp_path,
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        timeseries_model_metadata.timeseries_group_values = ["group_A"]
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        backend._raw_generations_path = tmp_path / "raw.jsonl"
        backend._flexible_metrics_path = tmp_path / "metrics.json"
        backend._internal_output_path = tmp_path / "internal.csv"
        for path in backend._flexible_artifact_paths:
            path.write_text("previous", encoding="utf-8")
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = fixture_tokenizer
        backend.llm.generate.return_value = [
            SimpleNamespace(
                outputs=[SimpleNamespace(finish_reason="stop", text='value":1,"_is_last_row":true}\n', token_ids=[1])]
            )
        ]

        with patch.object(backend, "_write_flexible_timeseries_metrics", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                backend.generate()

        for path in backend._flexible_artifact_paths:
            assert path.read_text(encoding="utf-8") == "previous"

    @staticmethod
    def _sample_batch(*samples: list[tuple[int, bool]] | None) -> Batch:
        """Build a batch with one response per sample of ``(_time_idx, _is_last_row)`` rows; ``None`` is invalid."""
        batch = Batch(processor=MagicMock())
        for sample in samples:
            if sample is None:
                records = [ParsedRecord(text="bad", error=("invalid", "test"))]
            else:
                records = [
                    ParsedRecord(
                        text=f"row{index}",
                        parsed={"group_id": "group_A", "_time_idx": index, "value": index, "_is_last_row": is_last},
                    )
                    for index, is_last in sample
                ]
            batch._responses.append(ParsedResponse(records=records))
        return batch

    @staticmethod
    def _select(backend, state, batch, batches=None) -> int | None:
        outcomes = backend._evaluate_responses(state, batch, batches or GenerationBatches())
        return backend._select_response(outcomes)

    @pytest.mark.parametrize(
        ("samples", "expected_index"),
        [
            pytest.param(
                ([(0, False), (1, False), (2, False)], [(0, True)]),
                1,
                id="marker-over-longer",
            ),
            pytest.param((None, [(0, False), (1, True)], [(0, True)]), 1, id="first-marker"),
            pytest.param(([(0, False)], [(0, False), (1, False), (2, False)]), 0, id="first-valid-not-longest"),
            pytest.param(([(1, True)], [(0, False)]), 1, id="marker-after-index-gap-ignored"),
            pytest.param((None, None), None, id="no-valid-response"),
        ],
    )
    def test_flexible_response_selection_prefers_marker_then_first_valid(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, samples, expected_index
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata, max_records=10)
        backend = create_timeseries_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, self._schema()
        )
        state = backend._init_group_state("group_A")

        assert self._select(backend, state, self._sample_batch(*samples)) == expected_index

    def test_flexible_selection_falls_back_when_data_actions_reject_marker_sample(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata, max_records=10)
        backend = create_timeseries_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, self._schema()
        )
        state = backend._init_group_state("group_A")
        batch = self._sample_batch([(0, True)], [(0, False), (1, True)])
        marker_row = batch._responses[0].records[0].parsed
        assert marker_row is not None
        marker_row["value"] = 99
        batches = GenerationBatches(data_actions_fn=_reject_value(99))

        outcomes = backend._evaluate_responses(state, batch, batches)

        assert outcomes[0].accepted == []
        assert backend._select_response(outcomes) == 1
        assert outcomes[1].termination_reason == "terminal"

    def test_timeseries_backend_selected_flexible_response_is_retained_and_others_emptied(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata, max_records=10)
        backend = create_timeseries_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, self._schema()
        )
        state = backend._init_group_state("group_A")
        batch = self._sample_batch([(0, False), (1, False), (2, False)], [(0, True)])
        discarded = list(batch._responses[0].records)

        outcomes = backend._evaluate_responses(state, batch, GenerationBatches())
        selected_index = backend._select_response(outcomes)
        backend._retain_single_valid_response(batch, selected_index, outcomes[selected_index])

        assert [record["_is_last_row"] for record in batch._responses[1].valid_records] == [True]
        assert batch._responses[0].records == []
        assert all(not record.is_valid for record in discarded)

    def test_timeseries_backend_rows_after_rejected_marker_are_invalidated(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata, max_records=10)
        backend = create_timeseries_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, self._schema()
        )
        state = backend._init_group_state("group_A")
        batch = self._sample_batch([(0, False), (1, True), (2, False)])
        records = batch._responses[0].records
        marker_row = records[1].parsed
        assert marker_row is not None
        marker_row["value"] = 99

        outcomes = backend._evaluate_responses(state, batch, GenerationBatches(data_actions_fn=_reject_value(99)))

        assert [record.parsed["_time_idx"] for record in outcomes[0].accepted if record.parsed is not None] == [0]
        assert outcomes[0].termination_reason is None
        assert records[2].error == ("Generated row follows an invalid sequence row", "TimeSeries")

    def test_timeseries_backend_rows_after_structural_failure_are_invalidated(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata, max_records=10)
        backend = create_timeseries_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, self._schema()
        )
        state = backend._init_group_state("group_A")
        records = self._sample_batch([(0, False), (5, False), (6, True)])._responses[0].records

        retained, accepted_row_stop = backend._trim_flexible_timeseries_records(state, records)

        assert retained == records[:1]
        assert accepted_row_stop is None
        assert records[2].error == ("Generated row follows an invalid sequence row", "TimeSeries")

    @classmethod
    def _generating_backend(cls, params, metadata, workdir, tokenizer, tmp_path, groups: list[str]):
        """Flexible backend for ``groups`` with a mocked LLM and artifacts under ``tmp_path``."""
        _enable_flexible_timeseries(params, metadata)
        metadata.timeseries_group_values = groups
        backend = create_timeseries_backend(params, metadata, workdir, cls._schema())
        backend._raw_generations_path = tmp_path / "raw.jsonl"
        backend._flexible_metrics_path = tmp_path / "metrics.json"
        backend._internal_output_path = tmp_path / "internal.csv"
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = tokenizer
        return backend

    @pytest.mark.parametrize(
        "after_marker",
        [
            pytest.param('{"group_id":"group_A","_time_idx":1,"value":2,"_is_last_row":false}\n', id="valid-row"),
            pytest.param('{"group_id":"group_A","_time_idx":1,"value":"bad","_is_last_row":false}\n', id="invalid-row"),
        ],
    )
    def test_timeseries_backend_generate_discards_rows_after_end_marker(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, tmp_path, after_marker
    ):
        backend = self._generating_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, tmp_path, ["group_A"]
        )
        backend.llm.generate.return_value = _completions(f'value":1,"_is_last_row":true}}\n{after_marker}')

        with patch("nemo_safe_synthesizer.generation.timeseries_backend.logger") as mock_logger:
            results = backend.generate()

        assert results.status == GenerationStatus.COMPLETE
        assert (results.num_valid_records, results.num_invalid_records) == (1, 0)
        assert results.df.to_dict("records") == [{"value": 1, "group_id": "group_A"}]
        assert pd.read_csv(backend._internal_output_path)["_time_idx"].tolist() == [0]
        group_progress = _logged_table(mock_logger, "Group Progress", level="debug")
        assert group_progress["status"] == {"group 1": "Completed"}
        assert group_progress["progress"] == {"group 1": 1}

    @pytest.mark.parametrize(
        "row_after_marker",
        [
            pytest.param({"group_id": "group_A", "_time_idx": 0}, id="restarts-the-sequence"),
            pytest.param({"group_id": "group_B", "_time_idx": 1}, id="continues-another-group"),
        ],
    )
    def test_timeseries_backend_rows_after_end_marker_never_join_another_sequence(
        self,
        timeseries_base_params,
        timeseries_model_metadata,
        mock_workdir,
        fixture_tokenizer,
        tmp_path,
        row_after_marker,
    ):
        backend = self._generating_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            fixture_tokenizer,
            tmp_path,
            ["group_A", "group_B"],
        )
        after_marker = json.dumps({**row_after_marker, "value": 77, "_is_last_row": False}, separators=(",", ":"))
        group_b_end = '{"group_id":"group_B","_time_idx":1,"value":3,"_is_last_row":true}\n'
        backend.llm.generate.return_value = [
            *_completions(f'value":1,"_is_last_row":true}}\n{after_marker}\n'),
            *_completions(f'value":2,"_is_last_row":false}}\n{group_b_end}'),
        ]

        results = backend.generate()

        assert results.status == GenerationStatus.COMPLETE
        assert results.df.to_dict("records") == [
            {"value": 1, "group_id": "group_A"},
            {"value": 2, "group_id": "group_B"},
            {"value": 3, "group_id": "group_B"},
        ]

    def test_deterministic_selection_keeps_response_with_most_accepted_rows(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        state = backend._init_group_state("group_A")
        batch = self._sample_batch([(0, False), (1, False), (2, False)], [(0, False), (1, False)])
        for record in batch._responses[0].records[1:]:
            assert record.parsed is not None
            record.parsed["value"] = 99
        batches = GenerationBatches(data_actions_fn=_reject_value(99))

        assert self._select(backend, state, batch, batches) == 1

    def test_flexible_generation_requests_multiple_samples(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        backend = create_timeseries_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, self._schema()
        )

        params, samples_per_prompt = backend._build_modified_sampling_params(SamplingParams(max_tokens=10), 100)

        assert samples_per_prompt == 5
        assert params.n == 5

    @staticmethod
    def _timestamped_schema() -> dict:
        properties = {
            "group_id": {"type": "string"},
            "_time_idx": {"type": "integer"},
            "value": {"type": "integer"},
            "ts": {"type": "integer"},
            "_is_last_row": {"type": "boolean"},
        }
        return {"type": "object", "properties": properties, "required": list(properties)}

    @staticmethod
    def _timestamped_records(timestamps: list[int]) -> list[ParsedRecord]:
        return [
            ParsedRecord(
                text=f"row{index}",
                parsed={"group_id": "group_A", "_time_idx": index, "value": index, "ts": ts, "_is_last_row": False},
            )
            for index, ts in enumerate(timestamps)
        ]

    def _timestamped_backend(self, params, metadata, workdir, **source_options):
        _enable_flexible_timeseries(params, metadata, max_records=10, source_timestamp_column="ts", **source_options)
        return create_timeseries_backend(params, metadata, workdir, self._timestamped_schema())

    def test_decreasing_source_timestamp_ends_postprocessed_prefix(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = self._timestamped_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        state = backend._init_group_state("group_A")
        records = self._timestamped_records([10, 10, 5, 20])

        backend._validate_postprocessed_sequence_indices(state, records)

        assert [record.is_valid for record in records] == [True, True, False, False]
        assert records[2].error == ("Generated source timestamp decreases within the group", "TimeSeries")

    def test_asserted_interval_mismatch_ends_postprocessed_prefix(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = self._timestamped_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, source_interval_seconds=60
        )
        state = backend._init_group_state("group_A")
        records = self._timestamped_records([0, 60, 90])

        backend._validate_postprocessed_sequence_indices(state, records)

        assert [record.is_valid for record in records] == [True, True, False]
        assert records[2].error == (
            "Generated source timestamp does not follow timestamp_interval_seconds",
            "TimeSeries",
        )

    def test_unparseable_source_timestamp_ends_postprocessed_prefix(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = self._timestamped_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        state = backend._init_group_state("group_A")
        records = self._timestamped_records([0, 60])
        assert records[1].parsed is not None
        records[1].parsed["ts"] = "not-a-time"

        backend._validate_postprocessed_sequence_indices(state, records)

        assert [record.is_valid for record in records] == [True, False]

    def test_pre_postprocessing_trim_does_not_check_source_timestamps(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        """Timestamps are checked after data actions restore the source representation."""
        backend = self._timestamped_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        state = backend._init_group_state("group_A")
        records = self._timestamped_records([60, 0])

        retained, _ = backend._trim_flexible_timeseries_records(state, records)

        assert len(retained) == 2

    def test_postprocessed_datetime_values_are_checked(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata, max_records=10)
        timeseries_model_metadata.timeseries_metadata = TimeseriesMetadata(
            source_columns=("value", "group_id", "ts"),
            flexible=FlexibleTimeseriesMetadata(
                max_records=10,
                source_timestamp_column="ts",
                source_timestamp_format="%Y-%m-%d",
            ),
        )
        backend = create_timeseries_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, self._timestamped_schema()
        )
        state = backend._init_group_state("group_A")
        records = self._timestamped_records([0, 0])
        assert records[0].parsed is not None and records[1].parsed is not None
        records[0].parsed["ts"] = pd.Timestamp("2024-01-02")
        records[1].parsed["ts"] = "2024-01-01"

        backend._validate_postprocessed_sequence_indices(state, records)

        assert [record.is_valid for record in records] == [True, False]

    def test_source_timestamp_cursor_advances_from_accepted_rows(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = self._timestamped_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        state = backend._init_group_state("group_A")
        records = self._timestamped_records([0, 30])

        backend._validate_postprocessed_sequence_indices(state, records)
        backend._update_group_state(state, records)

        assert state.last_source_timestamp_seconds == 30
        follow_up = self._timestamped_records([0, 0, 20])[2:]
        assert follow_up[0].parsed is not None
        state.last_timestamp_seconds = 1
        backend._validate_postprocessed_sequence_indices(state, follow_up)
        assert follow_up[0].is_valid is False

    @pytest.mark.parametrize("flexible", [True, False], ids=["flexible", "deterministic"])
    def test_ungrouped_records_without_pseudo_group_match_the_stream(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, flexible
    ):
        timeseries_base_params.data.group_training_examples_by = PSEUDO_GROUP_COLUMN
        timeseries_model_metadata.timeseries_group_values = [0]
        if flexible:
            _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
            properties = {
                "_time_idx": {"type": "integer"},
                "value": {"type": "integer"},
                "_is_last_row": {"type": "boolean"},
            }
        else:
            properties = {"timestamp": {"type": "string"}, "value": {"type": "integer"}}
        schema = {"type": "object", "properties": properties, "required": list(properties)}
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir, schema)
        state = backend._init_group_state(0)
        parsed = {"_time_idx": 0, "value": 1, "_is_last_row": True} if flexible else {"value": 1}
        record = ParsedRecord(text="row", parsed=parsed)

        if flexible:
            retained, _ = backend._trim_flexible_timeseries_records(state, [record])
            assert retained == [record]
        backend._validate_postprocessed_group_identity(state, [record])

        assert record.is_valid

    def test_status_is_incomplete_and_failed_group_rows_are_discarded(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, tmp_path
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        backend._flexible_metrics_path = tmp_path / "metrics.json"
        completed = backend._init_group_state("group_A")
        completed.completed = True
        completed.termination_reason = "terminal"
        failed = backend._init_group_state("group_B")
        failed.failed = True
        failed.termination_reason = "failure"
        failed.total_valid_records = 1
        backend._sequence_group_states = {"group_A": completed, "group_B": failed}

        kept = ParsedRecord(text="a", parsed={"group_id": "group_A", "_time_idx": 0, "value": 1, "_is_last_row": True})
        dropped = ParsedRecord(
            text="b", parsed={"group_id": "group_B", "_time_idx": 0, "value": 2, "_is_last_row": False}
        )
        for state, record in ((completed, kept), (failed, dropped)):
            batch = Batch(processor=MagicMock())
            batch._responses.append(ParsedResponse(records=[record]))
            state.batches.append(batch)

        assert backend._resolve_timeseries_status() == GenerationStatus.INCOMPLETE
        backend._discard_failed_group_records()
        backend._write_flexible_timeseries_metrics()
        backend._finalize_flexible_timeseries_artifacts()

        assert kept.is_valid is True
        assert dropped.is_valid is False
        metrics = json.loads(backend._flexible_metrics_path.read_text(encoding="utf-8"))
        assert metrics["status"] == "incomplete"
        assert metrics["aggregate"]["rows"] == 0
        assert metrics["aggregate"]["reason_counts"]["failure"] == 1

    def test_status_is_complete_only_when_all_groups_finish(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)
        states = {group_id: backend._init_group_state(group_id) for group_id in ("group_A", "group_B")}
        backend._sequence_group_states = states
        states["group_A"].completed = True

        assert backend._resolve_timeseries_status() == GenerationStatus.INCOMPLETE

        states["group_B"].completed = True

        assert backend._resolve_timeseries_status() == GenerationStatus.COMPLETE

    def test_raw_completions_and_token_metrics_are_auditable(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, tmp_path
    ):
        _enable_flexible_timeseries(timeseries_base_params, timeseries_model_metadata)
        backend = create_timeseries_backend(
            timeseries_base_params,
            timeseries_model_metadata,
            mock_workdir,
            self._schema(),
        )
        backend._raw_generations_path = tmp_path / "raw.jsonl"
        backend._flexible_metrics_path = tmp_path / "metrics.json"
        backend._internal_output_path = tmp_path / "internal.csv"
        backend._prepare_flexible_timeseries_artifacts()
        state = backend._init_group_state("group_A")
        candidate = ParsedRecord(
            text="candidate",
            parsed={"group_id": "group_A", "_time_idx": 0, "value": 1, "_is_last_row": True},
        )
        retained, accepted_row_stop = backend._trim_flexible_timeseries_records(state, [candidate])
        termination_reason = backend._resolve_postprocessed_termination(accepted_row_stop)
        batch = MagicMock(spec=Batch)
        batch.num_valid_records = 1
        batch.num_invalid_records = 0
        batch.valid_record_fraction = 1.0
        assert (
            backend._process_group_result(
                state,
                batch,
                retained,
                invalid_fraction_threshold=0.8,
                termination_reason=termination_reason,
            )
            == GroupProcessingResult.COMPLETED
        )
        state.total_prompts = 2
        state.total_prompt_tokens = 13
        state.total_completion_tokens = 11
        backend._sequence_group_states = {"group_A": state}

        backend._write_raw_completion(
            state,
            completion_text='value":1,"_is_last_row":true}\ntrailing',
            prompt_tokens=5,
            completion_tokens=7,
            finish_reason="stop",
        )
        backend._write_flexible_timeseries_metrics()
        backend._finalize_flexible_timeseries_artifacts()

        raw = backend._raw_generations_path.read_text(encoding="utf-8")
        metrics = pd.read_json(backend._flexible_metrics_path, typ="series")
        assert "trailing" in raw
        assert '"prompt_tokens": 5' in raw
        assert '"completion_tokens": 7' in raw
        assert '"total_tokens": 12' in raw
        assert metrics["aggregate"]["prompt_tokens"] == 13
        assert metrics["aggregate"]["completion_tokens"] == 11
        assert metrics["aggregate"]["total_tokens"] == 24
        assert metrics["aggregate"]["rows"] == 1
        assert metrics["aggregate"]["reason_counts"]["terminal"] == 1
        assert metrics["groups"][0]["reason"] == "terminal"


class TestGenerationMaxTokensPlumbing:
    """``SamplingParams.max_tokens`` is sourced from ``metadata.generation_max_tokens_for``."""

    class _RecordingTokenizer:
        """Record encoded text and make copied wide rows overflow the context."""

        def __init__(self, forbidden_text: str, overflow_token_count: int):
            self.forbidden_text = forbidden_text
            self.overflow_token_count = overflow_token_count
            self.encoded_text: list[str] = []

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            self.encoded_text.append(text)
            token_count = self.overflow_token_count if self.forbidden_text in text else max(1, len(text.split()))
            return list(range(token_count))

    @staticmethod
    def _capture_sampling_params(
        backend,
        *,
        prompt_token_count: int | None = None,
    ) -> SamplingParams:
        """Invoke ``generate`` with ``_generate_parallel_groups`` stubbed out.

        Returns the ``SamplingParams`` the backend constructed.
        ``prompt_token_count`` overrides the backend's prompt-token helper to
        drive the prompt-length clamp deterministically without standing up a
        real vLLM engine.
        """
        captured: dict[str, SamplingParams] = {}

        def _capture(*, batches, sampling_params, progress_snapshots):  # noqa: ARG001
            captured["sp"] = sampling_params
            raise StopIteration("short-circuit")

        backend._generate_parallel_groups = _capture
        backend._groups = []
        if prompt_token_count is not None:
            backend._get_prompt_token_count = MagicMock(return_value=prompt_token_count)

        with pytest.raises(StopIteration):
            backend.generate()

        return captured["sp"]

    def test_uses_helper_when_stat_set_and_prompt_short(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        """When the prompt is short, the scaled stat drives ``max_tokens``."""
        timeseries_model_metadata.max_tokens_per_example = 1000
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        sp = self._capture_sampling_params(backend)

        expected = timeseries_model_metadata.generation_max_tokens_for(0)
        assert sp.max_tokens == expected
        assert sp.max_tokens == int(1000 * GENERATION_MAX_TOKENS_SAFETY_MULTIPLIER)
        assert sp.seed is None

    def test_falls_back_to_remaining_context_when_stat_unset(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        """Without the stat, SamplingParams.max_tokens == ``max_seq_length - prompt_len``."""
        assert timeseries_model_metadata.max_tokens_per_example is None
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        sp = self._capture_sampling_params(backend)

        # No engine -> prompt-token count is 0 -> clamp gives full window back.
        assert sp.max_tokens == timeseries_model_metadata.max_seq_length

    def test_prompt_length_clamps_below_scaled_stat(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        """Long prompts trigger the ``max_seq_length - prompt_len`` clamp instead of the stat."""
        # Stat * 1.2 = 1800; clamp = 2048 - 1500 = 548 wins.
        timeseries_model_metadata.max_tokens_per_example = 1500
        backend = create_timeseries_backend(timeseries_base_params, timeseries_model_metadata, mock_workdir)

        sp = self._capture_sampling_params(backend, prompt_token_count=1500)

        assert sp.max_tokens is not None
        assert sp.max_tokens == timeseries_model_metadata.max_seq_length - 1500
        assert sp.max_tokens < int(1500 * GENERATION_MAX_TOKENS_SAFETY_MULTIPLIER)

    def test_partial_prefix_does_not_copy_wide_training_rows_into_prompt(
        self, fixture_pems_sf_sample_dataset, timeseries_elapsed_params, timeseries_model_metadata, mock_workdir
    ):
        """A partial prefix leaves generation room even when saved training rows are wide."""
        pems_df = fixture_pems_sf_sample_dataset.to_pandas()
        timeseries_elapsed_params.data.group_training_examples_by = "e_id"
        timeseries_elapsed_params.data.order_training_examples_by = "s_index"
        timeseries_elapsed_params.time_series.timestamp_column = "s_index"
        timeseries_elapsed_params.time_series.stop_timestamp = "4"
        timeseries_model_metadata.max_tokens_per_example = None
        saved_prefill = " " + pems_df.head(3).to_json(orient="records", lines=True)
        timeseries_model_metadata.timeseries_group_values = [0]
        ordered_columns = [
            "e_id",
            "s_index",
            *(column for column in pems_df.columns if column not in {"e_id", "s_index"}),
        ]
        schema = {"properties": {column: {"type": "number"} for column in ordered_columns}}
        backend = create_timeseries_backend(timeseries_elapsed_params, timeseries_model_metadata, mock_workdir, schema)
        backend.llm = MagicMock()
        tokenizer = self._RecordingTokenizer(
            forbidden_text=saved_prefill,
            overflow_token_count=timeseries_model_metadata.max_seq_length + 1,
        )
        backend.llm.get_tokenizer.return_value = tokenizer

        prompt_len = backend._get_prompt_token_count()

        assert backend._group_prefixes == {0: '{"e_id":0.0,"s_index":0.0,"'}
        assert prompt_len < timeseries_model_metadata.max_seq_length
        assert timeseries_model_metadata.generation_max_tokens_for(prompt_len) > 0
        assert tokenizer.encoded_text
        assert all(saved_prefill not in encoded_text for encoded_text in tokenizer.encoded_text)


_SENSOR_SCHEMA = {
    "type": "object",
    "properties": {
        "group_id": {"type": "string"},
        "timestamp": {"type": "string"},
        "kind": {"type": "string"},
        "note": {"type": ["string", "null"]},
        "value": {"type": "integer"},
    },
    "required": ["group_id", "timestamp", "kind", "note", "value"],
}


def _static_plan(
    *rows: tuple[str | None, dict[str, ConditionValue], int],
    group_column: str | None = "group_id",
    position_column: str | None = None,
) -> ConditionalPlan:
    """A static plan with one ``(group, values, step)`` sequence per row; preflight is not run."""
    supplied = {column for _, values, _ in rows for column in values}
    return ConditionalPlan(
        mode=ConditionalMode.STATIC,
        mode_reason="test",
        condition_columns=tuple(sorted(supplied)),
        generated_columns=("value",),
        group_column=group_column,
        position_column=position_column,
        rows=tuple(
            ConditionalRow(row=index, group=group, values=MappingProxyType(values), step=step)
            for index, (group, values, step) in enumerate(rows, start=1)
        ),
    )


def _respond(*texts: str):
    """``llm.generate`` side effect giving every prompt one completion per text, each stopped before its newline."""

    def generate(prompts, sampling_params, lora_request):  # noqa: ARG001
        return [
            SimpleNamespace(
                outputs=[SimpleNamespace(finish_reason="stop", text=text, token_ids=[1, 2, 3]) for text in texts]
            )
            for _ in prompts
        ]

    return generate


def _change_kind_when_value_is(value: int):
    """Data action that rewrites ``kind`` on rows whose ``value`` is ``value``, without rejecting any row."""

    def data_actions(batch: pd.DataFrame, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        changed = batch.copy()
        changed.loc[changed["value"] == value, "kind"] = "other"
        return changed, changed.iloc[0:0].copy()

    return data_actions


class TestStaticConditionalGeneration:
    """Static requests hold their values on every row of each requested sequence, or fail without data."""

    @staticmethod
    def _backend(params, metadata, workdir, tokenizer, plan: ConditionalPlan, *, patience: int = 2):
        params.generation.patience = patience
        metadata.timeseries_metadata = TimeseriesMetadata(
            source_columns=("group_id", "timestamp", "kind", "note", "value")
        )
        backend = create_timeseries_backend(params, metadata, workdir, _SENSOR_SCHEMA, conditional_plan=plan)
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = tokenizer
        return backend

    def test_values_hold_on_every_row_while_timestamps_advance_from_the_requested_start(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer
    ):
        plan = _static_plan(
            ("group_B", {"group_id": "group_B", "timestamp": "2024-01-01 01:00:00", "kind": "sensor", "note": None}, 1),
            position_column="timestamp",
        )
        backend = self._backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, plan
        )
        backend.llm.generate.side_effect = _respond('value":7}')

        results = backend.generate()

        assert results.status == GenerationStatus.COMPLETE
        assert results.df["timestamp"].tolist() == ["2024-01-01 01:00:00", "2024-01-01 02:00:00", "2024-01-01 03:00:00"]
        assert results.df["kind"].tolist() == ["sensor"] * 3
        assert results.df["note"].isna().all()
        assert backend._group_prefixes["group_B"] == (
            '{"group_id":"group_B","timestamp":"2024-01-01 01:00:00","kind":"sensor","note":null,"'
        )
        assert backend._sequence_group_states["group_B"].expected_records == 3
        assert backend.llm.generate.call_args.kwargs["sampling_params"].stop == ["\n"]

    def test_each_step_prompt_ends_with_the_next_row_holding_the_values(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer
    ):
        plan = _static_plan(("group_A", {"group_id": "group_A", "kind": "sensor", "note": "ok"}, 0))
        backend = self._backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, plan
        )
        backend.llm.generate.side_effect = _respond('value":7}')

        backend.generate()

        prompt_state = backend._sequence_group_states["group_A"].prompt_state
        assert [record.parsed["value"] for record in prompt_state.history if record.parsed] == [7, 7, 7]
        assert prompt_state.history[-1].text == (
            '{"group_id":"group_A","timestamp":"2024-01-01 03:00:00","kind":"sensor","note":"ok","value":7}'
        )
        assert prompt_state.prompt_segments[-1] == prompt_state.next_prefix
        assert prompt_state.next_prefix.startswith('{"group_id":"group_A","timestamp":"2024-01-01 04:00:00",')

    def test_data_action_that_changes_a_held_value_rejects_that_candidate(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer
    ):
        plan = _static_plan(("group_A", {"group_id": "group_A", "kind": "sensor", "note": "ok"}, 0))
        backend = self._backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, plan
        )
        backend.llm.generate.side_effect = _respond('value":99}', 'value":1}')

        results = backend.generate(data_actions_fn=_change_kind_when_value_is(99))

        assert results.df["value"].tolist() == [1, 1, 1, 1]
        assert results.df["kind"].tolist() == ["sensor"] * 4
        assert backend._sequence_group_states["group_A"].sequence.last_mismatch == ("kind",)

    def test_only_requested_groups_are_generated(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer
    ):
        plan = _static_plan(("group_B", {"group_id": "group_B", "kind": "sensor", "note": "ok"}, 0))
        backend = self._backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, plan
        )
        backend.llm.generate.side_effect = _respond('value":1}')

        results = backend.generate()

        assert backend._groups == ["group_B"]
        assert backend._group_ordinals == {"group_A": 1, "group_B": 2}
        assert set(results.df["group_id"]) == {"group_B"}
        assert all(len(call.kwargs["prompts"]) == 1 for call in backend.llm.generate.call_args_list)
        assert backend._compute_total_expected_records() == 4

    def test_single_series_request_generates_the_pseudo_group(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        timeseries_base_params.data.group_training_examples_by = PSEUDO_GROUP_COLUMN
        timeseries_model_metadata.timeseries_group_values = [0]
        plan = _static_plan((None, {"kind": "sensor", "note": "ok"}, 0), group_column=None)
        timeseries_model_metadata.timeseries_metadata = TimeseriesMetadata(
            source_columns=("timestamp", "kind", "note", "value")
        )
        properties = {
            "timestamp": {"type": "string"},
            "kind": {"type": "string"},
            "note": {"type": ["string", "null"]},
            "value": {"type": "integer"},
        }
        schema = {"type": "object", "properties": properties, "required": list(properties)}

        backend = create_timeseries_backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, schema, conditional_plan=plan
        )

        assert backend._groups == [0]
        assert backend._group_prefixes[0] == '{"timestamp":"2024-01-01 00:00:00","kind":"sensor","note":"ok","'

    def test_request_for_an_unknown_group_is_rejected(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir
    ):
        timeseries_model_metadata.timeseries_metadata = TimeseriesMetadata(source_columns=("group_id", "timestamp"))
        plan = _static_plan(("group_Z", {"group_id": "group_Z", "kind": "sensor"}, 0))

        with pytest.raises(GenerationError, match="does not name one of the model's time-series groups"):
            create_timeseries_backend(
                timeseries_base_params, timeseries_model_metadata, mock_workdir, _SENSOR_SCHEMA, conditional_plan=plan
            )

    def test_shortfall_raises_and_returns_no_results(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer
    ):
        plan = _static_plan(
            ("group_A", {"group_id": "group_A", "kind": "sensor", "note": "ok"}, 0),
            ("group_B", {"group_id": "group_B", "kind": "sensor", "note": "ok"}, 0),
        )
        backend = self._backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, plan, patience=1
        )
        # The model writes ``kind`` a second time; parsing keeps the later value.
        backend.llm.generate.side_effect = _respond('value":1,"kind":"other"}')
        with (
            patch.object(backend, "_build_progress_snapshots") as build_snapshots,
            pytest.raises(ConditionalGenerationError) as error,
        ):
            backend.generate()

        assert error.value.outcome.requested == 2
        assert [(item.row, item.group) for item in error.value.outcome.unfulfilled] == [(1, "group_A"), (2, "group_B")]
        assert "changed 'kind'" in str(error.value)
        assert not hasattr(backend, "gen_results")
        build_snapshots.assert_not_called()

    def test_value_changed_by_writing_the_output_fails_the_job(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer
    ):
        plan = _static_plan(("group_A", {"group_id": "group_A", "kind": "007", "note": "ok"}, 0))
        backend = self._backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, plan
        )
        backend.llm.generate.side_effect = _respond('value":1}')

        with pytest.raises(
            ConditionalGenerationError, match="Writing the generated rows changed the requested values in 'kind'"
        ):
            backend.generate()

        assert not hasattr(backend, "gen_results")


class TestStaticConditionalFlexibleGeneration:
    """Static requests on flexible models end at the generated end marker, never at an early ending sample."""

    @staticmethod
    def _backend(params, metadata, workdir, tokenizer, tmp_path, *, patience: int = 2):
        _enable_flexible_timeseries(params, metadata, max_records=5)
        params.generation.patience = patience
        metadata.timeseries_group_values = ["group_A"]
        metadata.timeseries_metadata = TimeseriesMetadata(
            source_columns=("group_id", "kind", "value"),
            flexible=FlexibleTimeseriesMetadata(max_records=5),
        )
        properties = {
            "group_id": {"type": "string"},
            "_time_idx": {"type": "integer"},
            "kind": {"type": "string"},
            "value": {"type": "integer"},
            "_is_last_row": {"type": "boolean"},
        }
        schema = {"type": "object", "properties": properties, "required": list(properties)}
        plan = _static_plan(("group_A", {"group_id": "group_A", "kind": "sensor"}, 0))
        backend = create_timeseries_backend(params, metadata, workdir, schema, conditional_plan=plan)
        backend._raw_generations_path = tmp_path / "raw.jsonl"
        backend._flexible_metrics_path = tmp_path / "metrics.json"
        backend._internal_output_path = tmp_path / "internal.csv"
        backend.llm = MagicMock()
        backend.llm.get_tokenizer.return_value = tokenizer
        return backend

    def test_first_valid_candidate_is_kept_even_when_a_later_one_ends_the_sequence(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, tmp_path
    ):
        backend = self._backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, tmp_path
        )
        continuing = _respond('value":1,"_is_last_row":false}', 'value":2,"_is_last_row":true}')
        ending = _respond('value":3,"_is_last_row":true}', 'value":4,"_is_last_row":false}')
        backend.llm.generate.side_effect = [
            continuing([None], None, None),
            continuing([None], None, None),
            ending([None], None, None),
        ]

        results = backend.generate()

        assert results.status == GenerationStatus.COMPLETE
        assert results.df.to_dict("records") == [
            {"group_id": "group_A", "kind": "sensor", "value": 1},
            {"group_id": "group_A", "kind": "sensor", "value": 1},
            {"group_id": "group_A", "kind": "sensor", "value": 3},
        ]
        assert backend._group_prefixes["group_A"] == '{"group_id":"group_A","_time_idx":0,"kind":"sensor","'
        assert backend._sequence_group_states["group_A"].termination_reason == "terminal"

    def test_shortfall_leaves_no_flexible_artifacts(
        self, timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, tmp_path
    ):
        backend = self._backend(
            timeseries_base_params, timeseries_model_metadata, mock_workdir, fixture_tokenizer, tmp_path, patience=1
        )
        backend.llm.generate.side_effect = _respond('value":1,"kind":"other","_is_last_row":false}')

        with pytest.raises(ConditionalGenerationError, match="Row 1, group 'group_A'"):
            backend.generate()

        assert not any(tmp_path.iterdir())
