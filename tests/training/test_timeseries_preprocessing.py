# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for timeseries_preprocessing module."""

import pandas as pd
import pytest

from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.data_processing.dataset_profile import DatasetProfile, finalize_profile, read_columns
from nemo_safe_synthesizer.defaults import PSEUDO_GROUP_COLUMN
from nemo_safe_synthesizer.errors import DataError, ParameterError
from nemo_safe_synthesizer.training.timeseries_preprocessing import control_column_schemas, process_timeseries_data


def _profile(data: pd.DataFrame, config: SafeSynthesizerParameters) -> DatasetProfile:
    """Profile ``data`` as a job does at load, with the column settings in ``config``."""
    settings = config.data.columns
    return finalize_profile(read_columns(data, from_text=False, settings=settings)[1], settings=settings)


def test_process_timeseries_data_adds_pseudo_group_and_elapsed_timestamp():
    """Ungrouped time-series data is normalized through the shared validator."""
    df = pd.DataFrame({"value": [1, 2, 3]})
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by=None,
        is_timeseries=True,
        timestamp_interval_seconds=60,
        rope_scaling_factor=1,
    )

    df_result, result_config, metadata = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

    assert metadata is not None

    assert PSEUDO_GROUP_COLUMN in df_result.columns
    assert result_config.data.group_training_examples_by == PSEUDO_GROUP_COLUMN
    assert result_config.data.order_training_examples_by == "elapsed_seconds"
    assert result_config.data.timestamp_column == "elapsed_seconds"
    assert metadata.timestamp_format == "elapsed_seconds"
    assert result_config.data.timestamp_interval_seconds == 60
    assert metadata.start_timestamp == "0"
    assert metadata.stop_timestamp == "120"
    assert list(df_result["elapsed_seconds"]) == [0, 60, 120]
    assert df_result[PSEUDO_GROUP_COLUMN].nunique() == 1
    assert list(df_result.columns) == [PSEUDO_GROUP_COLUMN, "elapsed_seconds", "value"]
    profile = _profile(df, config)
    assert control_column_schemas(result_config, metadata, profile) == {
        "elapsed_seconds": {"type": "integer", "minimum": 0, "maximum": 120}
    }


def test_process_timeseries_data_reads_the_timestamp_format_from_the_column_pattern():
    """The timestamp column's pattern in data.columns is the resolved format, so day-first dates aren't guessed."""
    df = pd.DataFrame(
        {
            "group_id": ["A", "A", "B", "B"],
            "ts": ["03/04/2024", "04/04/2024", "03/04/2024", "04/04/2024"],
            "value": [1, 2, 3, 4],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="group_id",
        is_timeseries=True,
        order_training_examples_by="ts",
        columns={"ts": {"value_type": "datetime", "pattern": "%d/%m/%Y"}},
        rope_scaling_factor=1,
    )

    df["ts"] = pd.to_datetime(df["ts"], format="%d/%m/%Y")  # A job holds a DATETIME column as datetimes.
    _, result_config, metadata = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

    assert metadata is not None

    assert metadata.timestamp_format == "%d/%m/%Y"
    assert metadata.start_timestamp == "03/04/2024"
    assert metadata.stop_timestamp == "04/04/2024"


def test_process_timeseries_data_keeps_an_unpadded_pattern():
    """A timestamp column whose pattern has no leading zeros keeps that pattern; its values stay datetimes."""
    df = pd.DataFrame({"group_id": ["A", "A"], "ts": ["1/2/2024", "1/3/2024"], "value": [1, 2]})
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="group_id",
        is_timeseries=True,
        order_training_examples_by="ts",
        columns={"ts": {"value_type": "datetime", "pattern": "%-m/%-d/%Y"}},
        rope_scaling_factor=1,
    )

    df["ts"] = pd.to_datetime(df["ts"], format="%m/%d/%Y")  # A job holds a DATETIME column as datetimes.
    result, result_config, metadata = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

    assert metadata is not None

    assert metadata.timestamp_format == "%-m/%-d/%Y"
    assert metadata.start_timestamp == "1/2/2024"
    assert result["ts"].tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]


def test_process_timeseries_data_takes_range_bounds_the_user_moved():
    """A max_value that widens the range sets where generation stops; a bound equal to the data's is kept as read."""
    df = pd.DataFrame({"group_id": ["A", "A", "B", "B"], "ts": [0, 60, 0, 60], "value": [1, 2, 3, 4]})
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="group_id",
        is_timeseries=True,
        order_training_examples_by="ts",
        columns={"ts": {"value_type": "integer", "min_value": 0, "max_value": 300}},
        rope_scaling_factor=1,
    )

    _, result_config, metadata = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

    assert metadata is not None

    assert metadata.start_timestamp == "0"
    assert metadata.stop_timestamp == "300"


def test_process_timeseries_data_writes_a_moved_date_bound_in_the_pattern():
    """Generation reads the start and stop with the column's pattern, so an ISO bound is written in it."""
    df = pd.DataFrame({"group_id": ["A", "A", "B", "B"], "ts": ["03/04/2024", "04/04/2024"] * 2, "value": [1, 2, 3, 4]})
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="group_id",
        is_timeseries=True,
        order_training_examples_by="ts",
        columns={"ts": {"value_type": "datetime", "pattern": "%d/%m/%Y", "max_value": "2024-04-30"}},
        rope_scaling_factor=1,
    )

    df["ts"] = pd.to_datetime(df["ts"], format="%d/%m/%Y")  # A job holds a DATETIME column as datetimes.
    _, result_config, metadata = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

    assert metadata is not None

    assert metadata.stop_timestamp == "30/04/2024"


def test_process_timeseries_data_preserves_existing_group_column():
    """Grouped time-series data keeps its configured group column."""
    df = pd.DataFrame({"group_id": ["A", "A", "B", "B"], "value": [1, 2, 3, 4]})
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="group_id",
        is_timeseries=True,
        timestamp_interval_seconds=60,
        rope_scaling_factor=1,
    )

    df_result, result_config, _ = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

    assert PSEUDO_GROUP_COLUMN not in df_result.columns
    assert result_config.data.group_training_examples_by == "group_id"
    assert list(df_result["elapsed_seconds"]) == [0, 60, 0, 60]
    assert list(df_result.columns) == ["group_id", "elapsed_seconds", "value"]


def test_process_timeseries_data_sorts_by_group_and_timestamp():
    """Processed data is sorted by group and timestamp."""
    df = pd.DataFrame(
        {
            "value": [1, 2, 3, 4],
            "timestamp": [2, 1, 1, 2],
            "group_id": ["B", "A", "B", "A"],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="group_id",
        is_timeseries=True,
        order_training_examples_by="timestamp",
        rope_scaling_factor=1,
    )

    df_result, _, _ = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

    # Should be sorted: A-1, A-2, B-1, B-2
    assert list(df_result.columns) == ["group_id", "timestamp", "value"]
    assert list(df_result["group_id"]) == ["A", "A", "B", "B"]
    assert list(df_result["timestamp"]) == [1, 2, 1, 2]


def test_process_timeseries_data_sorts_ungrouped_timestamp_data():
    """Ungrouped explicit timestamp data is sorted by timestamp."""
    df = pd.DataFrame(
        {
            "timestamp": [3, 1, 2],
            "value": ["c", "a", "b"],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by=None,
        is_timeseries=True,
        order_training_examples_by="timestamp",
        rope_scaling_factor=1,
    )

    df_result, _, _ = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

    assert list(df_result["timestamp"]) == [1, 2, 3]
    assert list(df_result["value"]) == ["a", "b", "c"]


class TestProcessTimeseriesElapsedSecondsDetection:
    """Tests for numeric elapsed-seconds detection in process_timeseries_data."""

    @staticmethod
    def _make_config(**overrides):
        defaults = dict(
            is_timeseries=True,
            rope_scaling_factor=1,
        )
        defaults.update(overrides)
        return SafeSynthesizerParameters.from_params(**defaults)

    @pytest.mark.parametrize(
        "ts_values,expected_values",
        [
            pytest.param([0, 60, 120], [0, 60, 120], id="int"),
            pytest.param([0.0, 60.0, 120.0], [0.0, 60.0, 120.0], id="float"),
        ],
    )
    def test_explicit_elapsed_seconds_accepts_numeric_dtype(self, ts_values, expected_values):
        """A numeric timestamp column is read as elapsed seconds, whatever its numeric dtype.

        Float is allowed when the column's value type says so, even though downstream
        interval handling currently operates at integer-second resolution.
        """
        df = pd.DataFrame({"group": ["A", "A", "A"], "ts": ts_values, "value": [1, 2, 3]})
        config = self._make_config(
            order_training_examples_by="ts",
            group_training_examples_by="group",
        )

        result_df, result_config, metadata = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

        assert metadata is not None

        assert metadata.timestamp_format == "elapsed_seconds"
        assert list(result_df["ts"]) == expected_values

    def test_text_timestamp_column_is_rejected(self):
        """A timestamp column the profile reads as text is neither dates nor numbers, so it is rejected."""
        df = pd.DataFrame({"group": ["A", "A", "A"], "ts": ["soon", "later", "never"], "value": [1, 2, 3]})
        config = self._make_config(order_training_examples_by="ts", group_training_examples_by="group")

        with pytest.raises(ParameterError, match="holds text, not dates or numbers"):
            process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

    @pytest.mark.parametrize(
        "ts_values,columns,expected_format_is_elapsed",
        [
            pytest.param([0, 30, 60], {}, True, id="integer_is_elapsed"),
            pytest.param(
                ["2024-01-01 00:00:00", "2024-01-01 01:00:00", "2024-01-01 02:00:00"],
                {"ts": {"value_type": "datetime", "pattern": "%Y-%m-%d %H:%M:%S"}},
                False,
                id="datetime_uses_its_pattern",
            ),
        ],
    )
    def test_format_comes_from_the_profile(self, ts_values, columns, expected_format_is_elapsed):
        """The timestamp column's value type and pattern in the profile decide the format."""
        df = pd.DataFrame({"group": ["A", "A", "A"], "ts": ts_values, "value": [1, 2, 3]})
        config = self._make_config(order_training_examples_by="ts", columns=columns, group_training_examples_by="group")

        if columns:
            # A job holds a DATETIME column as datetimes.
            df["ts"] = pd.to_datetime(df["ts"], format=columns["ts"]["pattern"])
        _, result_config, metadata = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

        assert metadata is not None

        is_elapsed = metadata.timestamp_format == "elapsed_seconds"
        assert is_elapsed is expected_format_is_elapsed

    def test_integer_timestamp_is_elapsed_without_group(self):
        """An integer timestamp column holds elapsed seconds when no group_by column is set (pseudo-group path)."""
        df = pd.DataFrame({"ts": [0, 10, 20], "value": [1, 2, 3]})
        config = self._make_config(order_training_examples_by="ts")

        _, result_config, metadata = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

        assert metadata is not None

        assert metadata.timestamp_format == "elapsed_seconds"

    def test_missing_timestamp_column_raises_parameter_error(self):
        """A timestamp_column that doesn't exist in the DataFrame raises ParameterError.

        Previously, accessing the missing column during numeric dtype detection would
        surface a pandas KeyError before the friendlier validation error could run.
        """
        df = pd.DataFrame(
            {
                "group": ["A", "A", "A"],
                "value": [1, 2, 3],
            }
        )
        config = self._make_config(
            order_training_examples_by="not_present",
            group_training_examples_by="group",
        )

        with pytest.raises(ParameterError, match="Timestamp column 'not_present' not found"):
            process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

    def test_explicit_elapsed_seconds_infers_interval(self):
        """Elapsed seconds with consistent intervals correctly infers timestamp_interval_seconds."""
        df = pd.DataFrame(
            {
                "group": ["A", "A", "A"],
                "ts": [0, 60, 120],
                "value": [1, 2, 3],
            }
        )
        config = self._make_config(
            order_training_examples_by="ts",
            group_training_examples_by="group",
        )

        _, result_config, _ = process_timeseries_data(df.copy(), config, _profile(df.copy(), config))

        assert result_config.data.timestamp_interval_seconds == 60


@pytest.fixture
def fixture_variable_length_sequences():
    """Provide unsorted source groups with lengths one, two, and four."""
    return pd.DataFrame(
        {
            "group": ["C", "B", "C", "A", "C", "B", "C"],
            "timestamp": [4, 2, 1, 1, 3, 1, 2],
            "value": [40, 20, 10, 1, 30, 10, 20],
        }
    )


def _sequence_config() -> SafeSynthesizerParameters:
    return SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        group_training_examples_by="group",
        order_training_examples_by="timestamp",
        rope_scaling_factor=1,
    )


def test_process_flexible_timeseries_marks_only_final_real_row(fixture_variable_length_sequences):
    config = _sequence_config()

    result, _, metadata = process_timeseries_data(
        fixture_variable_length_sequences, config, _profile(fixture_variable_length_sequences, config)
    )

    assert metadata is not None
    flexible = metadata.flexible
    assert flexible is not None
    assert flexible.max_records == 4
    assert flexible.source_timestamp_column == "timestamp"
    assert flexible.source_timestamp_format == "elapsed_seconds"
    assert flexible.source_interval_seconds is None
    assert list(result.columns) == ["group", "_time_idx", "timestamp", "value", "_is_last_row"]
    assert result.groupby("group", sort=False).size().to_dict() == {"A": 1, "B": 2, "C": 4}
    for _, group in result.groupby("group", sort=False):
        assert group["_is_last_row"].tolist() == [False] * (len(group) - 1) + [True]


def test_process_flexible_timeseries_normalizes_timestamp_sort_key():
    data = pd.DataFrame(
        {
            "value": ["only", "new", "old"],
            "group": ["B", "A", "A"],
            "timestamp": ["06/30/2024", "01/01/2024", "12/31/2023"],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        group_training_examples_by="group",
        order_training_examples_by="timestamp",
        columns={"timestamp": {"value_type": "datetime", "pattern": "%m/%d/%Y"}},
        rope_scaling_factor=1,
    )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], format="%m/%d/%Y"
    )  # A job holds DATETIME columns as datetimes.
    result, _, metadata = process_timeseries_data(data, config, _profile(data, config))

    assert metadata is not None
    assert metadata.flexible is not None
    assert metadata.source_columns == ("value", "group", "timestamp")
    assert metadata.flexible.source_timestamp_format == "%m/%d/%Y"
    assert list(result.columns) == ["group", "_time_idx", "value", "timestamp", "_is_last_row"]
    group_a = result[result["group"] == "A"]
    assert group_a["_time_idx"].tolist() == [0, 1]
    assert group_a["timestamp"].tolist() == [pd.Timestamp("2023-12-31"), pd.Timestamp("2024-01-01")]
    assert group_a["value"].tolist() == ["old", "new"]


def test_process_fills_order_column_from_timestamp_column():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "B", "B"],
            "timestamp": [2, 1, 1, 2],
            "value": [2, 1, 3, 4],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="timestamp",
        group_training_examples_by="group",
        rope_scaling_factor=1,
    )

    result, resolved, metadata = process_timeseries_data(data, config, _profile(data, config))

    assert metadata is not None
    assert metadata.use_flexible_timeseries is False
    assert resolved.data.order_training_examples_by == resolved.data.timestamp_column == "timestamp"
    assert result["value"].tolist() == [1, 2, 3, 4]


def test_process_order_column_with_interval_is_treated_as_timestamp():
    data = pd.DataFrame(
        {
            "group": ["B", "A", "B", "A"],
            "event": [60, 60, 0, 0],
            "value": [4, 2, 3, 1],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        timestamp_interval_seconds=60,
        group_training_examples_by="group",
        order_training_examples_by="event",
        rope_scaling_factor=1,
    )

    result, resolved, metadata = process_timeseries_data(data, config, _profile(data, config))

    assert metadata is not None
    assert metadata.use_flexible_timeseries is False
    assert resolved.data.timestamp_column == "event"
    assert resolved.data.order_training_examples_by == "event"
    assert "elapsed_seconds" not in result.columns
    assert result["group"].tolist() == ["A", "A", "B", "B"]
    assert result["value"].tolist() == [1, 2, 3, 4]


def test_process_order_column_with_mismatched_interval_raises():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "A"],
            "event": [1, 2, 3],
            "value": [1, 2, 3],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        timestamp_interval_seconds=60,
        group_training_examples_by="group",
        order_training_examples_by="event",
        rope_scaling_factor=1,
    )

    with pytest.raises(DataError, match="does not match the spacing of timestamp column 'event'"):
        process_timeseries_data(data, config, _profile(data, config))


def test_process_explicit_interval_mismatch_raises_instead_of_flexible_routing():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B"],
            "timestamp": [0, 60, 120, 0, 60],
            "value": [1, 2, 3, 4, 5],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="timestamp",
        timestamp_interval_seconds=30,
        group_training_examples_by="group",
        rope_scaling_factor=1,
    )

    with pytest.raises(DataError, match="Unset timestamp_interval_seconds in the config to remove the check"):
        process_timeseries_data(data, config, _profile(data, config))


def test_process_matching_interval_with_different_lengths_routes_flexible():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B"],
            "timestamp": [0, 60, 120, 60, 120],
            "value": [1, 2, 3, 4, 5],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="timestamp",
        timestamp_interval_seconds=60,
        group_training_examples_by="group",
        rope_scaling_factor=1,
    )

    result, resolved, metadata = process_timeseries_data(data, config, _profile(data, config))

    assert metadata is not None
    flexible = metadata.flexible
    assert flexible is not None
    assert flexible.source_timestamp_column == "timestamp"
    assert flexible.source_interval_seconds == 60
    assert resolved.data.timestamp_column == flexible.index_column
    assert "_is_last_row" in result.columns


def test_process_timestamp_less_timeseries_rejects_missing_order_column():
    data = pd.DataFrame(
        {
            "group": ["A", "A"],
            "value": [1, 2],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        timestamp_interval_seconds=60,
        group_training_examples_by="group",
        order_training_examples_by="missing",
        rope_scaling_factor=1,
    )

    with pytest.raises(ParameterError, match="Timestamp column 'missing' not found"):
        process_timeseries_data(data, config, _profile(data, config))


def test_process_fixed_shape_uses_standard_pipeline():
    data = pd.DataFrame(
        {
            "group": ["A", "A", "B", "B"],
            "timestamp": [1, 2, 1, 2],
            "value": [1, 2, 3, 4],
        }
    )
    config = _sequence_config()

    result, _, metadata = process_timeseries_data(data, config, _profile(data, config))

    assert metadata is not None
    assert metadata.use_flexible_timeseries is False
    assert metadata.source_columns == ("group", "timestamp", "value")
    assert "_time_idx" not in result.columns
    assert "_is_last_row" not in result.columns
    assert list(result.columns) == ["group", "timestamp", "value"]


def test_process_sequence_resolves_control_column_collisions():
    data = pd.DataFrame(
        {
            "group": ["A", "B", "B"],
            "timestamp": [1, 1, 2],
            "_time_idx": [99, 99, 100],
            "value": [1, 2, 3],
        }
    )
    config = _sequence_config()

    result, _, metadata = process_timeseries_data(data, config, _profile(data, config))

    assert metadata is not None
    assert metadata.flexible is not None
    assert metadata.flexible.index_column == "_time_idx_1"
    assert metadata.source_columns == ("group", "timestamp", "_time_idx", "value")
    assert list(result.columns) == [
        "group",
        "_time_idx_1",
        "timestamp",
        "_time_idx",
        "value",
        "_is_last_row",
    ]


@pytest.mark.parametrize(
    "groups",
    [
        pytest.param(["A", "A", "B", "B"], id="deterministic"),
        pytest.param(["A", "A", "A", "B"], id="flexible"),
    ],
)
def test_process_keeps_datetime_timestamps_so_records_sort_by_date(groups):
    """The timestamp column stays datetimes, so sorting by it orders by date, not by its text.

    Written as %m/%d/%Y, 12/30/2023 sorts after 01/02/2024 as text. The assembler sorts each group by
    the order column, then writes each date with the column's pattern.
    """
    data = pd.DataFrame(
        {
            "group": groups,
            "timestamp": pd.to_datetime(["2024-01-02", "2023-12-30", "2023-12-30", "2024-01-02"]),
            "value": [2, 1, 3, 4],
        }
    )
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True,
        order_training_examples_by="timestamp",
        columns={"timestamp": {"value_type": "datetime", "pattern": "%m/%d/%Y"}},
        group_training_examples_by="group",
        rope_scaling_factor=1,
    )

    result, _, _ = process_timeseries_data(data, config, _profile(data, config))

    assert pd.api.types.is_datetime64_any_dtype(result["timestamp"])
    group_a = result[result["group"] == "A"].sort_values("timestamp")["value"].tolist()
    assert group_a[-1] == 2  # 01/02/2024, the latest date


def test_flexible_control_columns_get_fixed_schemas():
    """The sequence index and the final-row marker get their schemas from the metadata, even on a tiny frame."""
    data = pd.DataFrame({"group": ["A", "A", "B"], "ts": [0, 60, 0], "value": [1, 2, 3]})
    config = SafeSynthesizerParameters.from_params(
        is_timeseries=True, order_training_examples_by="ts", group_training_examples_by="group", rope_scaling_factor=1
    )
    profile = _profile(data, config)

    _, result_config, metadata = process_timeseries_data(data, config, profile)

    assert control_column_schemas(result_config, metadata, profile) == {
        "_time_idx": {"type": "integer", "minimum": 0, "maximum": 1},
        "_is_last_row": {"enum": [False, True]},
    }
