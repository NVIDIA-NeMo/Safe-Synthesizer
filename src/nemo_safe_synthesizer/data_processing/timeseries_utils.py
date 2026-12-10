# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for deterministic time-series row ordering and timestamp text."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from .actions.dates import strftime_extra, strptime_pattern

if TYPE_CHECKING:
    from ..config.time_series import TimeSeriesParameters

__all__ = ["stable_sort_within_groups", "timestamps_as_text", "unused_column_name", "write_timestamps"]


def timestamps_as_text(df: pd.DataFrame, time_series: TimeSeriesParameters) -> pd.DataFrame:
    """Return ``df`` with a datetime time-series timestamp column written with ``timestamp_format``.

    A job keeps the timestamp column of a time series as datetimes, so time-series validation
    reads it without parsing; every other DATETIME column is text. Training writes the
    timestamps as text with this format, so steps that measure the training text, such as
    autoconfig's token estimate and preflight's token budget, measure this view.

    Args:
        df: Records whose timestamp column may hold datetimes.
        time_series: The time-series settings, which name the timestamp column and its format.

    Returns:
        ``df`` itself when there is nothing to write, otherwise a copy with the timestamp column
        as text.
    """
    column = time_series.timestamp_column
    timestamp_format = time_series.timestamp_format
    if (
        not time_series.is_timeseries
        or column is None
        or column not in df.columns
        or timestamp_format in (None, "elapsed_seconds")
        or not pd.api.types.is_datetime64_any_dtype(df[column])
    ):
        return df
    result = df.copy(deep=False)
    result[column] = write_timestamps(df[column], timestamp_format)
    return result


def write_timestamps(values: pd.Series, timestamp_format: str) -> pd.Series:
    """Return datetimes written as text with the timestamp column's pattern; missing values stay missing.

    The pattern is the column's own, as ``data.columns`` has it, so a month written without a
    leading zero (``%-m``) or an ISO 8601 offset (``%!z``) is written the way the input wrote it;
    only ``strftime_extra`` writes those.
    """
    if strptime_pattern(timestamp_format) == timestamp_format:
        return values.dt.strftime(timestamp_format)
    present = values.notna()
    text = pd.Series(None, index=values.index, dtype=object)
    text[present] = [strftime_extra(value.to_pydatetime(), timestamp_format) for value in values[present]]
    return text


def unused_column_name(preferred: str, columns: list[str]) -> str:
    """Return the preferred column name or a deterministic suffixed variant."""
    if preferred not in columns:
        return preferred
    suffix = 1
    while f"{preferred}_{suffix}" in columns:
        suffix += 1
    return f"{preferred}_{suffix}"


def stable_sort_within_groups(
    data: pd.DataFrame,
    group_column: str,
    order_column: str | None,
    *,
    normalized_order: pd.Series | None = None,
) -> pd.DataFrame:
    """Sort groups deterministically while retaining source position as the final tie-breaker."""
    working = data.copy()
    temporary_columns: list[str] = []

    # pandas ignores ``kind`` when sorting by multiple columns and does not
    # document that multi-column sorts are stable. The positional tie-breaker
    # guarantees rows with equal group and order values keep source row order.
    source_position_column = unused_column_name("__nss_source_position", list(working.columns))
    working[source_position_column] = range(len(working))
    temporary_columns.append(source_position_column)

    sort_order_column = order_column
    if normalized_order is not None:
        sort_order_column = unused_column_name("__nss_source_order", list(working.columns))
        working[sort_order_column] = normalized_order
        temporary_columns.append(sort_order_column)

    sort_columns = [group_column]
    if sort_order_column is not None and sort_order_column != group_column:
        sort_columns.append(sort_order_column)
    sort_columns.append(source_position_column)
    return working.sort_values(sort_columns, kind="mergesort").drop(columns=temporary_columns).reset_index(drop=True)
