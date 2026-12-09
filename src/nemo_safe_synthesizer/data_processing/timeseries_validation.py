# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared time-series validation for preflight and training preprocessing."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum, auto
from typing import Any

import pandas as pd

from ..config.columns import ValueType
from ..config.parameters import SafeSynthesizerParameters
from ..config.time_series import TimeSeriesParameters
from ..config.types import AUTO_STR
from ..defaults import PSEUDO_GROUP_COLUMN
from ..errors import DataError, ParameterError
from ..llm.metadata import TimeseriesMetadata
from .actions.utils import guess_datetime_format
from .dataset_profile import strptime_pattern
from .flexible_timeseries import resolve_flexible_timeseries_metadata
from .timeseries_utils import stable_sort_within_groups
from .validation import (
    check_column_has_no_nulls,
    check_column_present,
    check_groupby_column,
    check_no_pseudo_column_collision,
    check_timestamp_column,
)

__all__ = [
    "TimeSeriesDataValidationError",
    "TimeSeriesGroupTimestampStats",
    "TimeSeriesInspection",
    "TimeSeriesParameterValidationError",
    "TimeSeriesRoutingDecision",
    "TimeSeriesValidationReason",
    "TimeSeriesValidationResult",
    "resolve_elapsed_time_column_name",
    "resolve_timeseries_routing",
    "validate_deterministic_inspection",
    "validate_start_stop_consistency",
    "validate_timeseries_data",
    "validate_timeseries_source_data",
]


class TimeSeriesValidationReason(Enum):
    """Domain-specific reason for a time-series validation failure."""

    COLUMN_NOT_FOUND = auto()
    COLUMN_NULLS = auto()
    DUPLICATE_COLUMNS = auto()
    PSEUDO_COLUMN_COLLISION = auto()
    TIMESTAMP_NOT_FOUND = auto()
    TIMESTAMP_NULLS = auto()
    TIMESTAMP_FORMAT_MISMATCH = auto()
    TIMESTAMP_PARSE_FAILED = auto()
    TIMESTAMP_ELAPSED_NON_NUMERIC = auto()
    TIMESTAMP_ELAPSED_INVALID = auto()
    TIMESTAMP_INTERVAL_MISMATCH = auto()
    TIMESERIES_EMPTY = auto()
    TIMESERIES_GROUP_LENGTH_MISMATCH = auto()
    TIMESERIES_START_MISMATCH = auto()
    TIMESERIES_STOP_MISMATCH = auto()
    TIMESERIES_NO_VALUE_COLUMNS = auto()
    TIMESERIES_IDENTITY_COLUMNS_SAME = auto()


class _TimeSeriesValidationError:
    """Mixin for time-series validation errors that carry a domain reason."""

    reason: TimeSeriesValidationReason


class TimeSeriesDataValidationError(_TimeSeriesValidationError, DataError):
    """Data-side time-series validation failure."""

    def __init__(self, reason: TimeSeriesValidationReason, message: str) -> None:
        self.reason = reason
        super().__init__(message)


class TimeSeriesParameterValidationError(_TimeSeriesValidationError, ParameterError):
    """Parameter-side time-series validation failure."""

    def __init__(self, reason: TimeSeriesValidationReason, message: str) -> None:
        self.reason = reason
        super().__init__(message)


@dataclass(frozen=True)
class TimeSeriesGroupTimestampStats:
    """Statistics collected from a single group's timestamps."""

    group_name: Any
    """Identifier for the time-series group."""

    start_timestamp: Any
    """First timestamp in the sorted group."""

    stop_timestamp: Any
    """Last timestamp in the sorted group."""

    interval_seconds: int | None
    """Seconds between consecutive timestamps, or ``None`` when no consistent interval exists."""

    record_count: int = 0
    """Number of records in the group."""


@dataclass(frozen=True)
class TimeSeriesValidationResult:
    """Validated time-series data and inferred timestamp metadata."""

    data: pd.DataFrame
    """Validated and timestamp-sorted DataFrame copy."""

    group_by_column: str
    """Column used to group time-series records."""

    timestamp_column: str
    """Column used as the timestamp after generated-column resolution."""

    timestamp_format: str
    """Resolved timestamp format, either ``"elapsed_seconds"`` or a strftime format."""

    is_elapsed_time: bool
    """Whether timestamps are numeric elapsed seconds."""

    timestamp_interval_seconds: int | None
    """Validated or inferred interval between timestamps, if available."""

    start_timestamp: str
    """Common start timestamp shared by all groups."""

    stop_timestamp: str
    """Common stop timestamp shared by all groups."""

    group_stats: tuple[TimeSeriesGroupTimestampStats, ...]
    """Per-group timestamp statistics used to derive the result."""


@dataclass(frozen=True)
class TimeSeriesInspection:
    """Normalized source data and statistics shared by routing and validation."""

    data: pd.DataFrame
    """Timestamp-sorted source data."""

    group_column: str
    """Resolved group column in ``data``.

    The configured ``group_training_examples_by``, or the internal pseudo-group
    column ``PSEUDO_GROUP_COLUMN`` added for an ungrouped series.
    """

    timestamp_column: str
    """Resolved timestamp column in ``data``.

    The configured ``timestamp_column``; the order column when it is used as the
    timestamp together with ``timestamp_interval_seconds``; or a generated
    elapsed-seconds column when only ``timestamp_interval_seconds`` is set.
    """

    timestamp_format: str
    """Validated or inferred source timestamp format."""

    is_elapsed_time: bool
    """Whether timestamps are numeric elapsed seconds."""

    group_stats: tuple[TimeSeriesGroupTimestampStats, ...]
    """Per-group timestamp statistics."""


@dataclass(frozen=True)
class TimeSeriesRoutingDecision:
    """Automatic selection between deterministic and flexible time-series processing."""

    use_flexible_timeseries: bool
    """Whether source shape requires marker-based flexible processing."""

    failed_constraints: tuple[str, ...]
    """Deterministic shape constraints not satisfied by the source data."""

    sequence_max_records: int
    """Largest source-group length used as the flexible generation cap."""

    timestamp_format: str
    """Validated or inferred format used to order source timestamps."""

    inspection: TimeSeriesInspection
    """Normalized source inspection reused by deterministic preprocessing."""

    timeseries_metadata: TimeseriesMetadata | None = None
    """Resolved representation and source schema; flexible controls are set only for flexible routing."""


def _resolve_group_column(data: pd.DataFrame, config: SafeSynthesizerParameters) -> tuple[pd.DataFrame, str]:
    """Return a grouped DataFrame copy and the effective group column."""
    group_by_col = config.data.group_training_examples_by
    working_df = data.copy()

    if group_by_col is None:
        try:
            check_no_pseudo_column_collision(working_df)
        except ParameterError as exc:
            raise TimeSeriesParameterValidationError(
                TimeSeriesValidationReason.PSEUDO_COLUMN_COLLISION, str(exc)
            ) from exc
        except DataError as exc:
            raise TimeSeriesDataValidationError(TimeSeriesValidationReason.PSEUDO_COLUMN_COLLISION, str(exc)) from exc
        working_df[PSEUDO_GROUP_COLUMN] = 0
        return working_df, PSEUDO_GROUP_COLUMN

    try:
        check_groupby_column(working_df, group_by_col)
    except ParameterError as exc:
        raise TimeSeriesParameterValidationError(TimeSeriesValidationReason.COLUMN_NOT_FOUND, str(exc)) from exc
    except DataError as exc:
        raise TimeSeriesDataValidationError(TimeSeriesValidationReason.COLUMN_NULLS, str(exc)) from exc
    return working_df, group_by_col


def resolve_elapsed_time_column_name(columns: Iterable[str]) -> str:
    """Return an unused generated timestamp column name."""
    existing = set(columns)
    if "elapsed_seconds" not in existing:
        return "elapsed_seconds"
    if "_elapsed_seconds" not in existing:
        return "_elapsed_seconds"

    suffix = 1
    while True:
        candidate = f"_elapsed_seconds_{suffix}"
        if candidate not in existing:
            return candidate
        suffix += 1


def _add_elapsed_time_column(
    data: pd.DataFrame,
    ts_config: TimeSeriesParameters,
    group_by_col: str,
    order_by_col: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Return a copy with a generated elapsed-seconds timestamp column."""
    if ts_config.timestamp_interval_seconds is None:
        raise TimeSeriesParameterValidationError(
            TimeSeriesValidationReason.TIMESTAMP_NOT_FOUND,
            "Time-series mode requires either timestamp_column or timestamp_interval_seconds.",
        )

    if order_by_col is not None:
        try:
            check_column_present(data, order_by_col, role="Order by")
            check_column_has_no_nulls(data, order_by_col, role="Order by")
        except ParameterError as exc:
            raise TimeSeriesParameterValidationError(TimeSeriesValidationReason.COLUMN_NOT_FOUND, str(exc)) from exc
        except DataError as exc:
            raise TimeSeriesDataValidationError(TimeSeriesValidationReason.COLUMN_NULLS, str(exc)) from exc
        if order_by_col != group_by_col:
            data = stable_sort_within_groups(data, group_by_col, order_by_col)

    timestamp_col = resolve_elapsed_time_column_name(data.columns)

    data[timestamp_col] = data.groupby(group_by_col).cumcount() * ts_config.timestamp_interval_seconds
    cols = [timestamp_col] + [c for c in data.columns if c != timestamp_col]
    return data.loc[:, cols], timestamp_col


def _detect_elapsed_seconds_format(data: pd.DataFrame, ts_config: TimeSeriesParameters, timestamp_col: str) -> bool:
    """Return whether the timestamp column should be interpreted as elapsed seconds."""
    column = data[timestamp_col]

    if ts_config.timestamp_format == "elapsed_seconds":
        _validate_elapsed_seconds_column(column, timestamp_col)
        if not pd.api.types.is_numeric_dtype(column):
            raise TimeSeriesParameterValidationError(
                TimeSeriesValidationReason.TIMESTAMP_ELAPSED_NON_NUMERIC,
                f"timestamp_format='elapsed_seconds' requires timestamp column "
                f"'{timestamp_col}' to be numeric, but got dtype '{column.dtype}'.",
            )
        return True

    if ts_config.timestamp_format is None and pd.api.types.is_integer_dtype(column):
        _validate_elapsed_seconds_column(column, timestamp_col)
        return True

    return False


def _validate_elapsed_seconds_column(column: pd.Series, timestamp_col: str) -> None:
    """Raise when elapsed-seconds data cannot safely feed interval inference."""
    if pd.api.types.is_bool_dtype(column):
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESTAMP_ELAPSED_INVALID,
            f"timestamp_format='elapsed_seconds' requires timestamp column '{timestamp_col}' "
            "to contain numeric elapsed seconds, not boolean values.",
        )

    invalid_mask = column.isna()
    if pd.api.types.is_numeric_dtype(column):
        invalid_mask = invalid_mask | column.isin([float("inf"), float("-inf")])

    if bool(invalid_mask.any()):
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESTAMP_ELAPSED_INVALID,
            f"timestamp_format='elapsed_seconds' requires timestamp column '{timestamp_col}' "
            "to contain finite elapsed-second values.",
        )


def _convert_timestamps(
    df: pd.DataFrame,
    ts_config: TimeSeriesParameters,
) -> tuple[pd.DataFrame, str]:
    """Return the data with the timestamp column as datetimes, and the format training writes it with.

    A job keeps a DATETIME timestamp column as datetimes, so they are used as they are. Only a
    timestamp column of text, which value type detection didn't read as dates, is parsed, with
    the ``timestamp_format`` the user set.
    """
    if len(df) == 0:
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESTAMP_PARSE_FAILED, "Cannot read timestamps from an empty DataFrame"
        )

    timestamp_col = ts_config.timestamp_column
    if timestamp_col is None:
        raise TimeSeriesParameterValidationError(
            TimeSeriesValidationReason.TIMESTAMP_NOT_FOUND,
            "timestamp_column must be set before inferring timestamp format.",
        )

    first_timestamp = df[timestamp_col].iloc[0]
    timestamp_format = ts_config.timestamp_format

    if pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
        if timestamp_format is None:
            raise TimeSeriesParameterValidationError(
                TimeSeriesValidationReason.TIMESTAMP_FORMAT_MISMATCH,
                f"Timestamp column '{timestamp_col}' holds datetimes but has no timestamp_format to write them "
                f"with. Set timestamp_format (e.g. '%Y-%m-%d %H:%M:%S').",
            )
        return df, timestamp_format

    if timestamp_format is None:
        # A job sets the format from the dataset profile (``SafeSynthesizer._use_profile_timestamp_format``)
        # when value type detection read the column as dates, so no format here means it didn't.
        raise TimeSeriesParameterValidationError(
            TimeSeriesValidationReason.TIMESTAMP_FORMAT_MISMATCH,
            f"Timestamp column '{timestamp_col}' was not read as dates or times "
            f"(first value: '{first_timestamp}'). "
            f"If the column contains numeric elapsed time values, set timestamp_format='elapsed_seconds'. "
            f"Otherwise, set timestamp_format to the column's format (e.g. '%Y-%m-%d %H:%M:%S').",
        )
    try:
        datetime.strptime(str(first_timestamp), timestamp_format)
    except ValueError as exc:
        inferred_format = guess_datetime_format(str(first_timestamp))
        suggestion = f" Did you mean: '{inferred_format}'?" if inferred_format is not None else ""
        raise TimeSeriesParameterValidationError(
            TimeSeriesValidationReason.TIMESTAMP_FORMAT_MISMATCH,
            f"Provided timestamp_format '{timestamp_format}' does not match the data. "
            f"First timestamp value: '{first_timestamp}'.{suggestion}",
        ) from exc

    df[timestamp_col] = pd.to_datetime(df[timestamp_col], format=timestamp_format, errors="coerce")

    nat_count = int(df[timestamp_col].isna().sum())
    if nat_count > 0:
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESTAMP_PARSE_FAILED,
            f"Failed to parse {nat_count} timestamp values using format "
            f"'{timestamp_format}'. Please check your data or provide a valid timestamp_format.",
        )

    return df, timestamp_format


def _sort_by_group_and_timestamp(df: pd.DataFrame, group_by_col: str, timestamp_col: str) -> pd.DataFrame:
    """Sort by group and timestamp while returning a fresh indexed DataFrame."""
    return df.sort_values([group_by_col, timestamp_col]).reset_index(drop=True)


def _interval_seconds(timestamps: pd.Series, is_elapsed_time: bool) -> pd.Series:
    """Return timestamp deltas in seconds for one sorted group."""
    time_diffs = timestamps.diff().dropna()
    if time_diffs.empty:
        return time_diffs
    if is_elapsed_time:
        return time_diffs
    return time_diffs.dt.total_seconds()


def _validate_equal_group_lengths(group_stats: tuple[TimeSeriesGroupTimestampStats, ...]) -> None:
    """Raise when time-series groups do not contain equal record counts."""
    counts = {stats.record_count for stats in group_stats}
    if len(counts) <= 1:
        return

    examples = ", ".join(f"{stats.group_name}={stats.record_count}" for stats in group_stats[:5])
    suffix = "..." if len(group_stats) > 5 else ""
    raise TimeSeriesDataValidationError(
        TimeSeriesValidationReason.TIMESERIES_GROUP_LENGTH_MISMATCH,
        f"Time-series groups must contain the same number of records. Found group sizes: {examples}{suffix}.",
    )


def _collect_group_timestamp_stats(
    df: pd.DataFrame,
    timestamp_col: str,
    group_by_col: str,
    is_elapsed_time: bool,
) -> tuple[TimeSeriesGroupTimestampStats, ...]:
    """Collect per-group start, stop, interval, and record-count statistics."""
    stats_list = []

    for group_name, group_df in df.groupby(group_by_col, sort=False):
        timestamps = group_df[timestamp_col]
        intervals = _interval_seconds(timestamps, is_elapsed_time)
        interval = None
        if not intervals.empty:
            coerced_intervals = {_coerce_whole_second_interval(value, group_name=group_name) for value in intervals}
            if len(coerced_intervals) == 1:
                interval = coerced_intervals.pop()

        stats_list.append(
            TimeSeriesGroupTimestampStats(
                group_name=group_name,
                start_timestamp=timestamps.iloc[0],
                stop_timestamp=timestamps.iloc[-1],
                interval_seconds=interval,
                record_count=len(group_df),
            )
        )

    return tuple(stats_list)


def _collect_tolerant_group_timestamp_stats(
    group_df: pd.DataFrame,
    group_name: Any,
    timestamp_col: str,
    group_by_col: str,
    is_elapsed_time: bool,
) -> TimeSeriesGroupTimestampStats:
    """Collect one group's statistics, recording an unsupported interval as ``None`` instead of raising.

    Collecting per group keeps the valid intervals of other groups, so a later
    interval check reports the group that actually has unsupported spacing.
    """
    try:
        (stats,) = _collect_group_timestamp_stats(group_df, timestamp_col, group_by_col, is_elapsed_time)
    except TimeSeriesDataValidationError as exc:
        if exc.reason is not TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH:
            raise
        return TimeSeriesGroupTimestampStats(
            group_name=group_name,
            start_timestamp=group_df[timestamp_col].iloc[0],
            stop_timestamp=group_df[timestamp_col].iloc[-1],
            interval_seconds=None,
            record_count=len(group_df),
        )
    return stats


def _coerce_whole_second_interval(value: Any, *, group_name: Any) -> int:
    """Convert an interval to integer seconds or raise for unsupported precision."""
    interval = float(value)
    rounded = round(interval)
    if rounded <= 0 or abs(interval - rounded) > 0.1:
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH,
            f"Timestamp interval in group '{group_name}' must be a positive whole number of seconds; got {interval:g}.",
        )
    return rounded


def _validate_interval_consistency(
    expected_interval_seconds: int | None,
    group_stats: tuple[TimeSeriesGroupTimestampStats, ...],
) -> int | None:
    """Return the configured or inferred interval, or ``None`` for single-record groups."""
    tolerance = 0.1

    if expected_interval_seconds is not None:
        for stats in group_stats:
            if stats.record_count > 1 and (
                stats.interval_seconds is None or abs(stats.interval_seconds - expected_interval_seconds) > tolerance
            ):
                raise TimeSeriesDataValidationError(
                    TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH,
                    f"Provided timestamp_interval_seconds ({expected_interval_seconds}s) does not match "
                    f"actual intervals in group '{stats.group_name}'.",
                )
        return expected_interval_seconds

    invalid_groups = [s.group_name for s in group_stats if s.record_count > 1 and s.interval_seconds is None]
    if invalid_groups:
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH,
            f"Timestamp intervals are inconsistent within group '{invalid_groups[0]}'.",
        )

    valid_intervals = [s.interval_seconds for s in group_stats if s.interval_seconds is not None]
    unique_intervals = set(valid_intervals)
    if len(unique_intervals) > 1:
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH,
            f"Timestamp intervals differ across groups. Found intervals: {sorted(unique_intervals)}.",
        )
    if valid_intervals:
        return valid_intervals[0]
    return None


def validate_start_stop_consistency(
    group_stats: tuple[TimeSeriesGroupTimestampStats, ...] | list[TimeSeriesGroupTimestampStats],
) -> tuple[str, str]:
    """Validate all groups have the same start/stop timestamps."""
    if not group_stats:
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESERIES_EMPTY,
            "Time-series data must contain at least one record.",
        )

    unique_starts = set(s.start_timestamp for s in group_stats)
    unique_stops = set(s.stop_timestamp for s in group_stats)

    if len(unique_starts) > 1:
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESERIES_START_MISMATCH,
            f"Start timestamps differ across groups. Found {len(unique_starts)} different start timestamps: "
            f"{sorted([str(t) for t in list(unique_starts)[:5]])}{'...' if len(unique_starts) > 5 else ''}. "
            f"All groups must have the same start timestamp.",
        )

    if len(unique_stops) > 1:
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESERIES_STOP_MISMATCH,
            f"Stop timestamps differ across groups. Found {len(unique_stops)} different stop timestamps: "
            f"{sorted([str(t) for t in list(unique_stops)[:5]])}{'...' if len(unique_stops) > 5 else ''}. "
            f"All groups must have the same stop timestamp.",
        )

    return str(group_stats[0].start_timestamp), str(group_stats[0].stop_timestamp)


def _inspect_time_series_data(
    data: pd.DataFrame,
    config: SafeSynthesizerParameters,
    *,
    tolerate_interval_mismatch: bool = False,
) -> TimeSeriesInspection:
    """Normalize time-series source data for routing and validation.

    The inspection operates on copies, resolves pseudo-group and generated
    timestamp columns when needed, sorts records, and collects per-group
    timestamp statistics.

    Args:
        data: Source time-series data.
        config: Parameters defining grouping and timestamp behavior.
        tolerate_interval_mismatch: Whether inconsistent intervals should be
            represented as missing group intervals instead of raising.

    Returns:
        Normalized data and the group statistics used by later decisions.
    """
    working_df, group_by_col = _resolve_group_column(data, config)
    ts_config = _with_column_timestamp_format(config)
    timestamp_col = ts_config.timestamp_column
    if timestamp_col is None:
        working_df, timestamp_col = _add_elapsed_time_column(
            working_df,
            ts_config,
            group_by_col,
            config.data.order_training_examples_by,
        )
        timestamp_format = "elapsed_seconds"
        is_elapsed_time = True
    else:
        try:
            check_timestamp_column(working_df, timestamp_col)
        except ParameterError as exc:
            raise TimeSeriesParameterValidationError(TimeSeriesValidationReason.TIMESTAMP_NOT_FOUND, str(exc)) from exc
        except DataError as exc:
            raise TimeSeriesDataValidationError(TimeSeriesValidationReason.TIMESTAMP_NULLS, str(exc)) from exc
        is_elapsed_time = _detect_elapsed_seconds_format(working_df, ts_config, timestamp_col)
        timestamp_format = "elapsed_seconds" if is_elapsed_time else ""

    if group_by_col == timestamp_col:
        raise TimeSeriesParameterValidationError(
            TimeSeriesValidationReason.TIMESERIES_IDENTITY_COLUMNS_SAME,
            "The time-series group and timestamp columns must be different columns.",
        )

    identity_columns = {group_by_col, timestamp_col}
    if not any(column not in identity_columns for column in working_df.columns):
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESERIES_NO_VALUE_COLUMNS,
            "Time-series data must contain at least one value column besides the group and timestamp columns.",
        )

    if not is_elapsed_time:
        ts_config_copy = ts_config.model_copy(update={"timestamp_column": timestamp_col})
        working_df, timestamp_format = _convert_timestamps(working_df, ts_config_copy)

    working_df = _sort_by_group_and_timestamp(working_df, group_by_col, timestamp_col)
    if tolerate_interval_mismatch:
        group_stats = tuple(
            _collect_tolerant_group_timestamp_stats(group, group_name, timestamp_col, group_by_col, is_elapsed_time)
            for group_name, group in working_df.groupby(group_by_col, sort=False)
        )
    else:
        group_stats = _collect_group_timestamp_stats(working_df, timestamp_col, group_by_col, is_elapsed_time)
    return TimeSeriesInspection(
        data=working_df,
        group_column=group_by_col,
        timestamp_column=timestamp_col,
        timestamp_format=timestamp_format,
        is_elapsed_time=is_elapsed_time,
        group_stats=group_stats,
    )


def validate_deterministic_inspection(
    inspection: TimeSeriesInspection,
    expected_interval_seconds: int | None,
) -> TimeSeriesValidationResult:
    """Validate deterministic shape constraints and return the resolved data."""
    _validate_equal_group_lengths(inspection.group_stats)
    start_timestamp, stop_timestamp = validate_start_stop_consistency(inspection.group_stats)
    interval_seconds = _validate_interval_consistency(expected_interval_seconds, inspection.group_stats)
    return TimeSeriesValidationResult(
        data=inspection.data,
        group_by_column=inspection.group_column,
        timestamp_column=inspection.timestamp_column,
        timestamp_format=inspection.timestamp_format,
        is_elapsed_time=inspection.is_elapsed_time,
        timestamp_interval_seconds=interval_seconds,
        start_timestamp=start_timestamp,
        stop_timestamp=stop_timestamp,
        group_stats=inspection.group_stats,
    )


def _resolve_timestamp_order_columns(config: SafeSynthesizerParameters) -> None:
    """Make the source timestamp and within-group order columns name the same column.

    Contradicting values are rejected during configuration validation. When
    only ``timestamp_column`` is set it also orders records. When only
    ``order_training_examples_by`` is set together with
    ``timestamp_interval_seconds``, that column is treated as the timestamp so
    the asserted interval is checked against its values.

    Args:
        config: Parameters updated in place.
    """
    ts_config = config.data.time_series
    if not ts_config.is_timeseries:
        return
    if ts_config.timestamp_column is None:
        if config.data.order_training_examples_by is not None and ts_config.timestamp_interval_seconds is not None:
            ts_config.timestamp_column = config.data.order_training_examples_by
        return
    if config.data.order_training_examples_by is None:
        config.data.order_training_examples_by = ts_config.timestamp_column


def _column_timestamp_format(config: SafeSynthesizerParameters, column: str | None) -> str | None:
    """Return the timestamp format the timestamp column's settings in ``data.columns`` give, or None.

    A DATETIME column's ``pattern`` is its strftime format, found by value type detection or set by
    the user, so the format is never guessed from the first timestamp. An INTEGER or DECIMAL column
    holds elapsed seconds. A column without settings, as when no profile was made, is left to inference.
    """
    if column is None or column not in config.data.columns:
        return None
    settings = config.data.columns[column]
    if settings.value_type == ValueType.DATETIME and isinstance(settings.pattern, str) and settings.pattern != AUTO_STR:
        return strptime_pattern(settings.pattern)
    if settings.value_type in (ValueType.INTEGER, ValueType.DECIMAL):
        return "elapsed_seconds"
    return None


def _with_column_timestamp_format(config: SafeSynthesizerParameters) -> TimeSeriesParameters:
    """Return ``config.data.time_series``, or a copy whose format comes from the timestamp column's settings.

    A format already resolved on the time-series settings wins; the caller's settings are never changed.
    """
    ts_config = config.data.time_series
    if ts_config.timestamp_format is not None:
        return ts_config
    column_format = _column_timestamp_format(config, ts_config.timestamp_column)
    if column_format is None:
        return ts_config
    resolved = ts_config.model_copy()
    resolved.timestamp_format = column_format
    return resolved


def _validate_asserted_interval(inspection: TimeSeriesInspection, expected_interval_seconds: int) -> None:
    """Raise when source timestamps do not follow a user-asserted interval.

    Groups may still differ in length, start, or stop; only the spacing between
    consecutive records within each group is checked.
    """
    for stats in inspection.group_stats:
        if stats.record_count > 1 and stats.interval_seconds != expected_interval_seconds:
            raise TimeSeriesDataValidationError(
                TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH,
                f"timestamp_interval_seconds={expected_interval_seconds} does not match the spacing of "
                f"timestamp column '{inspection.timestamp_column}' in group '{stats.group_name}'. "
                "Unset timestamp_interval_seconds in the config to remove the check, or correct the input "
                "data to have regular intervals by fixing inconsistent timestamp values or removing the "
                "offending groups.",
            )


def _inspect_timeseries_constraints(
    data: pd.DataFrame,
    config: SafeSynthesizerParameters,
) -> TimeSeriesRoutingDecision:
    """Inspect the four deterministic shape constraints without mutating inputs.

    Raises:
        TimeSeriesDataValidationError: If data is malformed or source
            timestamps do not follow an asserted ``timestamp_interval_seconds``.
        TimeSeriesParameterValidationError: If configured columns or formats
            are incompatible with the data.
    """
    if data.empty:
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESERIES_EMPTY,
            "Time-series data must contain at least one record.",
        )

    config_copy = config.model_copy(deep=True)
    _resolve_timestamp_order_columns(config_copy)
    inspection = _inspect_time_series_data(
        data,
        config_copy,
        tolerate_interval_mismatch=True,
    )
    group_stats = inspection.group_stats
    expected_interval = config_copy.data.time_series.timestamp_interval_seconds
    if expected_interval is not None and config_copy.data.time_series.timestamp_column is not None:
        _validate_asserted_interval(inspection, expected_interval)

    failed: list[str] = []
    if len({stats.record_count for stats in group_stats}) > 1:
        failed.append("equal group lengths")
    if len({stats.start_timestamp for stats in group_stats}) > 1:
        failed.append("common start timestamps")
    if len({stats.stop_timestamp for stats in group_stats}) > 1:
        failed.append("common stop timestamps")
    try:
        _validate_interval_consistency(expected_interval, group_stats)
    except TimeSeriesDataValidationError as exc:
        if exc.reason is not TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH:
            raise
        failed.append("consistent timestamp intervals")

    maximum = max(stats.record_count for stats in group_stats)
    return TimeSeriesRoutingDecision(
        use_flexible_timeseries=bool(failed),
        failed_constraints=tuple(failed),
        sequence_max_records=maximum,
        timestamp_format=inspection.timestamp_format,
        inspection=inspection,
    )


def _check_duplicate_columns(data: pd.DataFrame) -> None:
    """Raise when the source data contains duplicate column names."""
    if data.columns.has_duplicates:
        duplicates = data.columns[data.columns.duplicated()].unique().tolist()
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.DUPLICATE_COLUMNS,
            f"Input dataset contains duplicate column names {duplicates!r}. "
            "Rename or remove duplicate columns before running the pipeline.",
        )


def validate_timeseries_source_data(data: pd.DataFrame, config: SafeSynthesizerParameters) -> None:
    """Validate time-series source data without selecting a representation.

    Reports malformed data and asserted-interval mismatches. Differences in
    group length, start, stop, or unasserted interval are not errors; they
    select flexible processing during training preprocessing.

    Args:
        data: Source data to validate.
        config: Parameters defining grouping and timestamp behavior. Not mutated.

    Raises:
        TimeSeriesDataValidationError: If data is malformed or does not follow
            an asserted ``timestamp_interval_seconds``.
        TimeSeriesParameterValidationError: If configured columns or formats
            are incompatible with the data.
    """
    if not config.data.time_series.is_timeseries:
        return
    _check_duplicate_columns(data)
    _inspect_timeseries_constraints(data, config)


def resolve_timeseries_routing(
    data: pd.DataFrame,
    config: SafeSynthesizerParameters,
) -> TimeSeriesRoutingDecision | None:
    """Select the deterministic or flexible time-series representation.

    Resolves the effective timestamp and order columns and persists an inferred
    timestamp format on ``config``. The decision carries the time-series
    metadata for either route; its flexible controls are set only when
    deterministic shape constraints are not satisfied.

    Args:
        data: Source data to inspect.
        config: Parameters updated with the resolved timestamp columns and format.

    Returns:
        The routing decision, or ``None`` when time-series mode is disabled.
    """
    if not config.data.time_series.is_timeseries:
        return None
    _check_duplicate_columns(data)

    _resolve_timestamp_order_columns(config)
    ts_config = config.data.time_series
    decision = _inspect_timeseries_constraints(data, config)
    if ts_config.timestamp_format is None:
        ts_config.timestamp_format = decision.timestamp_format
    flexible = None
    if decision.use_flexible_timeseries:
        flexible = resolve_flexible_timeseries_metadata(
            data,
            config,
            decision.sequence_max_records,
            decision.timestamp_format,
        )
    metadata = TimeseriesMetadata(source_columns=tuple(data.columns), flexible=flexible)
    return replace(decision, timeseries_metadata=metadata)


def validate_timeseries_data(data: pd.DataFrame, config: SafeSynthesizerParameters) -> TimeSeriesValidationResult:
    """Validate deterministic time-series data shape and infer timestamp metadata.

    The validator performs the same timestamp normalization checks needed by
    training preprocessing, but operates on copies so preflight can run it
    without mutating the caller's DataFrame or config.

    Args:
        data: Training DataFrame to validate.
        config: Safe Synthesizer parameters containing time-series settings.

    Returns:
        A validation result with a sorted DataFrame copy and resolved timestamp
        metadata suitable for updating the runtime config.

    Raises:
        TimeSeriesParameterValidationError: If configuration references missing
            columns or incompatible timestamp formats.
        TimeSeriesDataValidationError: If the data violates time-series shape
            invariants.
    """
    if data.empty:
        raise TimeSeriesDataValidationError(
            TimeSeriesValidationReason.TIMESERIES_EMPTY,
            "Time-series data must contain at least one record.",
        )

    inspection = _inspect_time_series_data(data, config)
    return validate_deterministic_inspection(
        inspection,
        config.data.time_series.timestamp_interval_seconds,
    )
