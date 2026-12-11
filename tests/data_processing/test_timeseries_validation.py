# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for shared time-series validation helpers."""

import pandas as pd
import pytest

from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.data_processing.timeseries_utils import timestamps_as_text
from nemo_safe_synthesizer.data_processing.timeseries_validation import (
    TimeSeriesDataValidationError,
    TimeSeriesGroupTimestampStats,
    TimeSeriesParameterValidationError,
    TimeSeriesValidationReason,
    _inspect_timeseries_constraints,
    resolve_timeseries_routing,
    validate_start_stop_consistency,
    validate_timeseries_data,
    validate_timeseries_source_data,
)
from nemo_safe_synthesizer.defaults import PSEUDO_GROUP_COLUMN
from nemo_safe_synthesizer.errors import DataError


def _elapsed_seconds(column: str = "ts") -> dict[str, dict[str, str]]:
    """Return ``data.columns`` settings that make ``column`` a numeric, elapsed-seconds timestamp."""
    return {column: {"value_type": "decimal"}}


def _routing_config() -> SafeSynthesizerParameters:
    return SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        columns=_elapsed_seconds(),
        group_training_examples_by="group",
        rope_scaling_factor=1,
    )


def test_routing_keeps_deterministic_pipeline_when_all_constraints_match():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B"],
            "ts": [0, 60, 120, 0, 60, 120],
            "value": [1, 2, 3, 4, 5, 6],
        }
    )
    config = _routing_config()

    decision = resolve_timeseries_routing(data, config)

    assert decision is not None
    assert decision.use_flexible_timeseries is False
    assert decision.failed_constraints == ()
    assert decision.timeseries_metadata is not None
    assert decision.timeseries_metadata.use_flexible_timeseries is False


def test_routing_treats_order_column_with_interval_as_timestamp():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "B", "B"],
            "event": [60, 0, 60, 0],
            "value": [2, 1, 4, 3],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        timestamp_interval_seconds=60,
        group_training_examples_by="group",
        order_training_examples_by="event",
        columns={"event": {"value_type": "integer"}},
        rope_scaling_factor=1,
    )

    decision = resolve_timeseries_routing(data, config)

    assert decision is not None
    assert decision.use_flexible_timeseries is False
    assert config.data.timestamp_column == "event"


def test_routing_uses_flexible_timeseries_and_reports_all_shape_mismatches():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B"],
            "ts": [0, 60, 120, 30, 60],
            "value": [1, 2, 3, 4, 5],
        }
    )
    config = _routing_config()

    decision = resolve_timeseries_routing(data, config)

    assert decision is not None
    assert decision.use_flexible_timeseries is True
    assert decision.failed_constraints == (
        "equal group lengths",
        "common start timestamps",
        "common stop timestamps",
        "consistent timestamp intervals",
    )
    assert decision.sequence_max_records == 3
    assert decision.timeseries_metadata is not None
    metadata = decision.timeseries_metadata.flexible
    assert metadata is not None
    assert metadata.max_records == 3
    assert metadata.source_timestamp_column == "ts"
    assert metadata.source_timestamp_format == "elapsed_seconds"
    assert metadata.source_interval_seconds is None


def test_routing_detects_interval_only_mismatch_without_mutating_config():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B"],
            "ts": [0, 60, 120, 0, 30, 120],
            "value": [1, 2, 3, 4, 5, 6],
        }
    )
    config = _routing_config()
    before = config.model_dump()

    decision = _inspect_timeseries_constraints(data, config)

    assert decision.failed_constraints == ("consistent timestamp intervals",)
    assert config.model_dump() == before


def test_routing_rejects_asserted_interval_mismatch():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B"],
            "ts": [0, 60, 120, 0, 60, 120],
            "value": [1, 2, 3, 4, 5, 6],
        }
    )
    config = _routing_config()
    config.data.timestamp_interval_seconds = 30

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        resolve_timeseries_routing(data, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH
    assert "Unset timestamp_interval_seconds in the config to remove the check" in str(exc_info.value)


def test_routing_with_asserted_interval_still_routes_differing_lengths_to_flexible():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B"],
            "ts": [0, 60, 120, 60, 120],
            "value": [1, 2, 3, 4, 5],
        }
    )
    config = _routing_config()
    config.data.timestamp_interval_seconds = 60

    decision = resolve_timeseries_routing(data, config)

    assert decision is not None
    assert decision.failed_constraints == ("equal group lengths", "common start timestamps")
    assert decision.timeseries_metadata is not None
    assert decision.timeseries_metadata.flexible is not None
    assert decision.timeseries_metadata.flexible.source_interval_seconds == 60


def test_validate_source_data_names_the_group_with_unsupported_spacing():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B"],
            "ts": [0, 60, 120, 0, 60, 60],
            "value": [1, 2, 3, 4, 5, 6],
        }
    )
    config = _routing_config()
    config.data.timestamp_interval_seconds = 60

    with pytest.raises(TimeSeriesDataValidationError, match="in group 'B'"):
        validate_timeseries_source_data(data, config)


def test_validate_source_data_reports_asserted_interval_without_routing():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "B"],
            "ts": [0, 90, 0],
            "value": [1, 2, 3],
        }
    )
    config = _routing_config()
    config.data.timestamp_interval_seconds = 60
    before = config.model_dump()

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        validate_timeseries_source_data(data, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH
    assert config.model_dump() == before


def test_validate_source_data_accepts_differently_shaped_groups():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B"],
            "ts": [0, 60, 150, 30],
            "value": [1, 2, 3, 4],
        }
    )
    config = _routing_config()

    validate_timeseries_source_data(data, config)


def test_routing_does_not_fallback_for_null_timestamps():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "B", "B"],
            "ts": [0.0, None, 0.0, 60.0],
            "value": [1, 2, 3, 4],
        }
    )
    config = _routing_config()

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        resolve_timeseries_routing(data, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESTAMP_NULLS


def test_flexible_metadata_reports_duplicate_source_columns_as_data_error():
    data = pd.DataFrame(
        [
            ["A", 0, 1, 2],
            ["A", 60, 3, 4],
            ["B", 0, 5, 6],
        ],
        columns=["group", "ts", "value", "value"],
    )
    config = _routing_config()

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        resolve_timeseries_routing(data, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.DUPLICATE_COLUMNS
    assert "Rename or remove duplicate columns" in str(exc_info.value)


def test_validate_start_stop_consistency_valid():
    """Validation passes when all groups have the same start/stop."""
    stats = [
        TimeSeriesGroupTimestampStats("A", "2024-01-01", "2024-01-03", 3600),
        TimeSeriesGroupTimestampStats("B", "2024-01-01", "2024-01-03", 3600),
    ]

    start, stop = validate_start_stop_consistency(stats)

    assert start == "2024-01-01"
    assert stop == "2024-01-03"


def test_validate_start_stop_consistency_different_starts_raises():
    """A start timestamp mismatch raises a data error."""
    stats = [
        TimeSeriesGroupTimestampStats("A", "2024-01-01", "2024-01-03", 3600),
        TimeSeriesGroupTimestampStats("B", "2024-01-02", "2024-01-03", 3600),
    ]

    with pytest.raises(DataError, match="Start timestamps differ across groups"):
        validate_start_stop_consistency(stats)


def test_validate_start_stop_consistency_different_stops_raises():
    """A stop timestamp mismatch raises a data error."""
    stats = [
        TimeSeriesGroupTimestampStats("A", "2024-01-01", "2024-01-03", 3600),
        TimeSeriesGroupTimestampStats("B", "2024-01-01", "2024-01-04", 3600),
    ]

    with pytest.raises(DataError, match="Stop timestamps differ across groups"):
        validate_start_stop_consistency(stats)


@pytest.mark.parametrize(
    "values,config_overrides,expected_error,expected_reason",
    [
        pytest.param(
            ["not_a_date", "also_not"],
            {"columns": {"ts": {"value_type": "text"}}},
            TimeSeriesParameterValidationError,
            TimeSeriesValidationReason.TIMESTAMP_FORMAT_MISMATCH,
            id="text_timestamp_column",
        ),
        pytest.param(
            ["2024-01-01", "2024-01-02"],
            {"columns": {"ts": {"value_type": "datetime", "pattern": None}}},
            TimeSeriesParameterValidationError,
            TimeSeriesValidationReason.TIMESTAMP_FORMAT_MISMATCH,
            id="datetime_column_without_a_pattern",
        ),
        pytest.param(
            ["2024-01-01", "2024-01-02"],
            {"columns": {"ts": {"value_type": "datetime", "pattern": "%m/%d/%Y"}}},
            TimeSeriesDataValidationError,
            TimeSeriesValidationReason.TIMESTAMP_PARSE_FAILED,
            id="pattern_mismatch",
        ),
        pytest.param(
            ["01/01/2024", "01/2024"],
            {"columns": {"ts": {"value_type": "datetime", "pattern": "%m/%d/%Y"}}},
            TimeSeriesDataValidationError,
            TimeSeriesValidationReason.TIMESTAMP_PARSE_FAILED,
            id="mixed_formats",
        ),
    ],
)
def test_validate_timeseries_data_reports_timestamp_format_errors(
    values, config_overrides, expected_error, expected_reason
):
    """Timestamp format failures are exposed through the public validator."""
    df = pd.DataFrame({"ts": values, "value": [1, 2]})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        rope_scaling_factor=1,
        **config_overrides,
    )

    with pytest.raises(expected_error) as exc_info:
        validate_timeseries_data(df, config)

    assert exc_info.value.reason is expected_reason


def test_validate_timeseries_data_reads_timestamps_with_the_column_pattern():
    """The timestamp column's pattern in data.columns reads day-first dates, without changing the caller's config."""
    df = pd.DataFrame({"ts": ["03/04/2024", "04/04/2024"], "value": [1, 2]})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        columns={"ts": {"value_type": "datetime", "pattern": "%d/%m/%Y"}},
        rope_scaling_factor=1,
    )

    result = validate_timeseries_data(df, config)

    assert result.timestamp_format == "%d/%m/%Y"
    assert result.start_timestamp == str(pd.Timestamp("2024-04-03"))
    assert result.timestamp_interval_seconds == 86400
    assert config.data.timestamp_format is None


def test_validate_timeseries_data_rejects_empty_generated_timestamps():
    """Empty time-series data must raise a typed validation error, not crash."""
    df = pd.DataFrame({"value": []})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        timestamp_interval_seconds=60,
        rope_scaling_factor=1,
    )

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        validate_timeseries_data(df, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESERIES_EMPTY


def test_validate_timeseries_data_rejects_empty_explicit_timestamps():
    """Empty time-series data uses the same issue code with explicit timestamps."""
    df = pd.DataFrame({"ts": [], "value": []})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        rope_scaling_factor=1,
    )

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        validate_timeseries_data(df, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESERIES_EMPTY


def test_validate_timeseries_data_requires_a_non_identity_column():
    """Group and timestamp columns alone cannot provide values to synthesize."""
    df = pd.DataFrame(
        {
            "grp": ["A", "A"],
            "ts": ["2024-01-01", "2024-01-02"],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        group_training_examples_by="grp",
        columns={"ts": {"value_type": "datetime", "pattern": "%Y-%m-%d"}},
        rope_scaling_factor=1,
    )

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        validate_timeseries_data(df, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESERIES_NO_VALUE_COLUMNS


def test_validate_timeseries_data_requires_distinct_group_and_timestamp_columns():
    """The same column cannot identify both a group and its chronological position."""
    df = pd.DataFrame({"identity": [1, 2], "value": [10, 20]})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="identity",
        columns=_elapsed_seconds("identity"),
        group_training_examples_by="identity",
        rope_scaling_factor=1,
    )

    with pytest.raises(TimeSeriesParameterValidationError) as exc_info:
        validate_timeseries_data(df, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESERIES_IDENTITY_COLUMNS_SAME


def test_validate_timeseries_data_does_not_mutate_inputs():
    """Preflight calls the validator, so it must leave caller-owned objects unchanged."""
    df = pd.DataFrame(
        {
            "grp": ["A", "A", "B", "B"],
            "ts": ["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-02"],
            "value": [1, 2, 3, 4],
        }
    )
    original_df = df.copy(deep=True)
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        group_training_examples_by="grp",
        columns={"ts": {"value_type": "datetime", "pattern": "%Y-%m-%d"}},
        rope_scaling_factor=1,
    )
    original_config = config.model_copy(deep=True)

    result = validate_timeseries_data(df, config)

    pd.testing.assert_frame_equal(df, original_df)
    assert config == original_config
    assert result.timestamp_format == "%Y-%m-%d"


def test_validate_timeseries_data_generated_timestamp_uses_copy():
    """Generated timestamps and pseudo groups are returned without mutating inputs."""
    df = pd.DataFrame({"value": [1, 2, 3]})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        timestamp_interval_seconds=60,
        rope_scaling_factor=1,
    )

    result = validate_timeseries_data(df, config)

    assert PSEUDO_GROUP_COLUMN not in df.columns
    assert config.data.group_training_examples_by is None
    assert result.group_by_column == PSEUDO_GROUP_COLUMN
    assert result.timestamp_column == "elapsed_seconds"
    assert list(result.data["elapsed_seconds"]) == [0, 60, 120]


def test_validate_timeseries_data_generated_timestamp_uses_unique_column_name():
    """Generated timestamps do not overwrite existing elapsed-seconds columns."""
    df = pd.DataFrame(
        {
            "elapsed_seconds": [100, 100, 100],
            "_elapsed_seconds": [200, 200, 200],
            "value": [1, 2, 3],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        timestamp_interval_seconds=60,
        rope_scaling_factor=1,
    )

    result = validate_timeseries_data(df, config)

    assert result.timestamp_column not in {"elapsed_seconds", "_elapsed_seconds"}
    assert result.timestamp_column in result.data.columns
    assert list(result.data[result.timestamp_column]) == [0, 60, 120]
    assert list(result.data["elapsed_seconds"]) == [100, 100, 100]
    assert list(result.data["_elapsed_seconds"]) == [200, 200, 200]


@pytest.mark.parametrize(
    "values,expected_reason",
    [
        pytest.param([True, False, True], TimeSeriesValidationReason.TIMESTAMP_ELAPSED_INVALID, id="boolean"),
        pytest.param([0.0, float("nan"), 60.0], TimeSeriesValidationReason.TIMESTAMP_NULLS, id="nan"),
        pytest.param([0.0, float("inf"), 60.0], TimeSeriesValidationReason.TIMESTAMP_ELAPSED_INVALID, id="pos_inf"),
        pytest.param([0.0, float("-inf"), 60.0], TimeSeriesValidationReason.TIMESTAMP_ELAPSED_INVALID, id="neg_inf"),
    ],
)
def test_validate_timeseries_data_rejects_invalid_elapsed_second_values(values, expected_reason):
    """Elapsed-seconds timestamps reject boolean, null, and infinite values before interval work."""
    df = pd.DataFrame({"group": ["A", "A", "A"], "ts": values, "value": [1, 2, 3]})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        columns=_elapsed_seconds(),
        group_training_examples_by="group",
        rope_scaling_factor=1,
    )

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        validate_timeseries_data(df, config)

    assert exc_info.value.reason is expected_reason


def test_validate_timeseries_data_rejects_interval_mismatch():
    """Interval mismatches are owned by the shared validator."""
    df = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B"],
            "ts": [0, 60, 120, 0, 30, 120],
            "value": [1, 2, 3, 4, 5, 6],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        columns=_elapsed_seconds(),
        group_training_examples_by="group",
        rope_scaling_factor=1,
    )

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        validate_timeseries_data(df, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH


def test_validate_timeseries_data_checks_every_delta_against_configured_interval():
    """Every group delta must be within tolerance of the configured interval."""
    df = pd.DataFrame({"group": ["A", "A", "A"], "ts": [0.0, 10.09, 20.27], "value": [1, 2, 3]})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        columns=_elapsed_seconds(),
        timestamp_interval_seconds=10,
        group_training_examples_by="group",
        rope_scaling_factor=1,
    )

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        validate_timeseries_data(df, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH


@pytest.mark.parametrize(
    "values,columns",
    [
        pytest.param([0.0, 0.5, 1.0], _elapsed_seconds(), id="elapsed_seconds"),
        pytest.param(
            [
                "2024-01-01 00:00:00.000000",
                "2024-01-01 00:00:00.500000",
                "2024-01-01 00:00:01.000000",
            ],
            {"ts": {"value_type": "datetime", "pattern": "%Y-%m-%d %H:%M:%S.%f"}},
            id="datetime",
        ),
    ],
)
def test_validate_timeseries_data_rejects_fractional_intervals(values, columns):
    """Inferred intervals must fit the integer-second generation contract."""
    df = pd.DataFrame({"group": ["A", "A", "A"], "ts": values, "value": [1, 2, 3]})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        columns=columns,
        group_training_examples_by="group",
        rope_scaling_factor=1,
    )

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        validate_timeseries_data(df, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH


def test_validate_timeseries_data_rejects_group_length_mismatch():
    """Unequal group lengths are owned by the shared validator."""
    df = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B"],
            "ts": [0, 60, 120, 0, 60],
            "value": [1, 2, 3, 4, 5],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        columns=_elapsed_seconds(),
        group_training_examples_by="group",
        rope_scaling_factor=1,
    )

    with pytest.raises(TimeSeriesDataValidationError) as exc_info:
        validate_timeseries_data(df, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESERIES_GROUP_LENGTH_MISMATCH


def test_validate_timeseries_data_uses_datetime_timestamps_as_they_are():
    """A job keeps the timestamp column as datetimes, so validation reads them without parsing text."""
    timestamps = pd.to_datetime(["2024-01-01 08:30", "2024-01-02 08:30", "2024-01-01 08:30", "2024-01-02 08:30"])
    df = pd.DataFrame({"grp": ["A", "A", "B", "B"], "ts": timestamps, "value": [1, 2, 3, 4]})
    # The pattern only says how training writes the timestamps; it isn't used to read them.
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        columns={"ts": {"value_type": "datetime", "pattern": "%Y-%m-%d %H:%M"}},
        group_training_examples_by="grp",
        rope_scaling_factor=1,
    )

    result = validate_timeseries_data(df, config)

    assert result.timestamp_format == "%Y-%m-%d %H:%M"
    assert result.timestamp_interval_seconds == 86400
    assert sorted(result.data["ts"].unique()) == sorted(timestamps.unique())


def test_validate_timeseries_data_needs_a_pattern_to_write_datetime_timestamps():
    df = pd.DataFrame({"ts": pd.to_datetime(["2024-01-01", "2024-01-02"]), "value": [1, 2]})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="ts",
        columns={"ts": {"value_type": "datetime", "pattern": None}},
        rope_scaling_factor=1,
    )

    with pytest.raises(TimeSeriesParameterValidationError) as exc_info:
        validate_timeseries_data(df, config)

    assert exc_info.value.reason is TimeSeriesValidationReason.TIMESTAMP_FORMAT_MISMATCH


def test_timestamps_as_text_writes_the_timestamp_column_with_its_format():
    df = pd.DataFrame({"ts": pd.to_datetime(["2024-01-15", "2024-02-01"]), "when": pd.to_datetime(["2024-03-01"] * 2)})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True, order_training_examples_by="ts", rope_scaling_factor=1
    )
    # Preprocessing resolves the format from the timestamp column's pattern.
    config.data.timestamp_format = "%m/%d/%Y"

    text = timestamps_as_text(df, config.data)

    assert text["ts"].tolist() == ["01/15/2024", "02/01/2024"]
    # Only the timestamp column; the input is left as it was.
    assert pd.api.types.is_datetime64_any_dtype(text["when"])
    assert pd.api.types.is_datetime64_any_dtype(df["ts"])
    assert timestamps_as_text(df, SafeSynthesizerParameters().data) is df
