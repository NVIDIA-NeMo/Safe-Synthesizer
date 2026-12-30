# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check where time-series request rows sit in the saved sequences.

Deterministic models were trained on sequences that all share one start, stop,
and interval, so their training timestamps form a single grid and a requested
timestamp must be on it. Flexible models have no shared grid; their source
timestamps only need to parse, increase, and follow an asserted interval.
Timestamp-free requests start at the saved sequence start in input row order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise
from typing import TYPE_CHECKING

import pandas as pd

from ...data_processing.record_utils import _parse_timestamp_to_seconds
from ...errors import GenerationError
from .issues import ConditionalRequestIssue
from .plan import ConditionalMode, ConditionValue

if TYPE_CHECKING:
    from ...config.parameters import SafeSynthesizerParameters
    from ...llm.metadata import TimeSeriesGroupValue, TimeseriesMetadata

__all__ = ["SequenceShape", "check_group_positions"]

_ELAPSED_SECONDS = "elapsed_seconds"
_MAX_LISTED_STEPS = 5


@dataclass(frozen=True)
class SequenceShape:
    """The order, spacing, and maximum length of the sequences the model was trained on.

    A sequence is one group's rows in a grouped time series, or every row of a
    single series. The trained run saves how those rows were ordered and
    spaced, and a time-series request must fit the same shape:

    - ``order_column`` and ``timestamp_format`` name the source column that
      orders rows and how its values are written.
    - In a deterministic model, every training sequence starts at
      ``start_seconds`` and steps by ``interval_seconds``, so a requested
      timestamp must be one of those training timestamps.
    - ``capacity`` is the most rows one sequence can have. In a deterministic
      model it is the number of timestamps from start to stop. In a flexible
      model it is the length of the longest training sequence.

    The time-series backend resolves the same settings separately, in
    ``_ResolvedTimeseriesSettings``, ``_compute_expected_records_per_group``,
    and ``_parse_timestamp_seconds``. The data profile work stores the
    timestamp format, start, and stop in ``TimeseriesMetadata``. When
    conditional generation moves onto it, this class should be built from that
    metadata and become the one description that preflight and the backend
    share, and ``_saved_seconds`` can be removed.
    """

    order_column: str | None
    """Source column that orders rows within a sequence, such as a date or a turn number, or ``None`` when the source had none."""

    timestamp_format: str | None
    """strftime format of ``order_column``, or ``"elapsed_seconds"`` for numbers."""

    start_seconds: int | None
    """First training timestamp for deterministic models, otherwise ``None``."""

    interval_seconds: int | None
    """Spacing between consecutive rows when the model has one, otherwise ``None``."""

    capacity: int
    """Most rows one sequence can have.

    Deterministic models count the training timestamps from start to stop.
    Flexible models use the length of the longest training sequence.
    """

    on_training_grid: bool
    """Whether requested timestamps must be ones the model saw in training."""

    @classmethod
    def from_artifact(cls, config: SafeSynthesizerParameters, metadata: TimeseriesMetadata) -> SequenceShape:
        """Resolve the sequence shape from the saved configuration and time-series metadata."""
        flexible = metadata.flexible
        if flexible is not None:
            return cls(
                order_column=flexible.source_timestamp_column,
                timestamp_format=flexible.source_timestamp_format,
                start_seconds=None,
                interval_seconds=flexible.source_interval_seconds,
                capacity=flexible.max_records,
                on_training_grid=False,
            )
        ts_config = config.time_series
        timestamp_format = ts_config.timestamp_format or _ELAPSED_SECONDS
        start = _saved_seconds(ts_config.start_timestamp, timestamp_format)
        stop = _saved_seconds(ts_config.stop_timestamp, timestamp_format)
        interval = ts_config.timestamp_interval_seconds
        capacity = (stop - start) // interval + 1 if interval else 1
        order_column = ts_config.timestamp_column if ts_config.timestamp_column in metadata.source_columns else None
        return cls(
            order_column=order_column,
            timestamp_format=timestamp_format,
            start_seconds=start,
            interval_seconds=interval,
            capacity=capacity,
            on_training_grid=True,
        )

    def format(self, seconds: int) -> str:
        """Write ``seconds`` the way the source column writes timestamps."""
        if self.timestamp_format in (None, _ELAPSED_SECONDS):
            return str(seconds)
        return (datetime(1970, 1, 1) + timedelta(seconds=seconds)).strftime(self.timestamp_format)

    def parse(self, value: ConditionValue) -> int:
        """Return ``value`` in seconds, raising ``ValueError`` or ``TypeError`` when it does not parse."""
        if value is None or isinstance(value, bool):
            raise TypeError(f"not a timestamp: {value!r}")
        return _parse_timestamp_to_seconds(value, self.timestamp_format or _ELAPSED_SECONDS)

    @property
    def stop_seconds(self) -> int | None:
        """Last training timestamp for deterministic models, otherwise ``None``."""
        if self.start_seconds is None:
            return None
        return self.start_seconds + (self.capacity - 1) * (self.interval_seconds or 0)


def _saved_seconds(value: str | int | None, timestamp_format: str) -> int:
    """Parse a saved start or stop timestamp, which preprocessing may have written in pandas' default form."""
    if value is None:
        raise GenerationError("The saved time-series configuration has no start or stop timestamp. Retrain the model.")
    try:
        return _parse_timestamp_to_seconds(value, timestamp_format)
    except ValueError:
        if timestamp_format == _ELAPSED_SECONDS:
            raise
        return _parse_timestamp_to_seconds(pd.Timestamp(value).strftime(timestamp_format), timestamp_format)


def check_group_positions(
    rows: Sequence[tuple[int, ConditionValue]],
    *,
    shape: SequenceShape,
    mode: ConditionalMode,
    group: TimeSeriesGroupValue | None,
    order_supplied: bool,
) -> tuple[list[int], list[ConditionalRequestIssue]]:
    """Check one sequence's request rows and place them within the saved sequences.

    Args:
        rows: Request row numbers and order-column values, in input order. The
            values are ignored when ``order_supplied`` is false.
        shape: The saved sequence shape.
        mode: The request's mode.
        group: The sequence's original group value, or ``None``.
        order_supplied: Whether the request has the order column.

    Returns:
        Each row's zero-based step from the saved sequence start, and any
        issues. Steps are empty when there are issues. Without a training
        grid, the first row is the sequence start and later rows follow in
        input order.
    """
    if order_supplied:
        parsed, issues = _parse_positions(rows, shape, group)
        if not issues:
            issues = _sequence_issues(parsed, shape, group)
        if issues:
            return [], issues
        if shape.on_training_grid:
            steps = [_grid_step(seconds, shape) for _, _, seconds in parsed]
            return steps, _capacity_issues(rows, steps, shape, mode, group)
    steps = list(range(len(rows)))
    return steps, _capacity_issues(rows, steps, shape, mode, group)


def _grid_step(seconds: int, shape: SequenceShape) -> int:
    if shape.start_seconds is None or not shape.interval_seconds:
        return 0
    return (seconds - shape.start_seconds) // shape.interval_seconds


def _parse_positions(
    rows: Sequence[tuple[int, ConditionValue]],
    shape: SequenceShape,
    group: TimeSeriesGroupValue | None,
) -> tuple[list[tuple[int, ConditionValue, int]], list[ConditionalRequestIssue]]:
    """Parse each position and check it against the training grid when the model has one."""
    column = shape.order_column
    parsed: list[tuple[int, ConditionValue, int]] = []
    issues: list[ConditionalRequestIssue] = []
    for row, value in rows:
        if value is None:
            issues.append(
                ConditionalRequestIssue(
                    code="missing_position",
                    message="The row has no position.",
                    remedy=f"Fill in {column!r} on every row.",
                    row=row,
                    column=column,
                    group=group,
                )
            )
            continue
        try:
            seconds = shape.parse(value)
        except (TypeError, ValueError):
            issues.append(
                ConditionalRequestIssue(
                    code="invalid_position",
                    message=f"{value!r} does not match the training format {shape.timestamp_format!r}.",
                    remedy="Write positions the way the training data did.",
                    row=row,
                    column=column,
                    group=group,
                )
            )
            continue
        if shape.on_training_grid and not _on_grid(value, seconds, shape):
            issues.append(_off_grid_issue(row, value, shape, group))
            continue
        parsed.append((row, value, seconds))
    return parsed, issues


def _on_grid(value: ConditionValue, seconds: int, shape: SequenceShape) -> bool:
    start, stop = shape.start_seconds, shape.stop_seconds
    if start is None or stop is None or not start <= seconds <= stop:
        return False
    # The shared elapsed-seconds parser truncates, so 1.5 would otherwise land on step 1.
    if shape.timestamp_format == _ELAPSED_SECONDS and float(str(value)) != seconds:
        return False
    return not shape.interval_seconds or (seconds - start) % shape.interval_seconds == 0


def _off_grid_issue(
    row: int, value: ConditionValue, shape: SequenceShape, group: TimeSeriesGroupValue | None
) -> ConditionalRequestIssue:
    start, stop = shape.start_seconds or 0, shape.stop_seconds or 0
    if shape.interval_seconds and shape.capacity > 1:
        grid = f"from {shape.format(start)} to {shape.format(stop)}, every {shape.interval_seconds} seconds"
    else:
        grid = f"only {shape.format(start)}"
    return ConditionalRequestIssue(
        code="position_not_in_training",
        message=f"{value!r} is not a timestamp the model was trained on.",
        remedy=f"Use a training timestamp: {grid}.",
        row=row,
        column=shape.order_column,
        group=group,
    )


def _sequence_issues(
    parsed: Sequence[tuple[int, ConditionValue, int]],
    shape: SequenceShape,
    group: TimeSeriesGroupValue | None,
) -> list[ConditionalRequestIssue]:
    """Check that consecutive positions in one sequence increase by the saved interval."""
    column = shape.order_column
    interval = shape.interval_seconds
    issues: list[ConditionalRequestIssue] = []
    for (previous_row, previous_value, previous), (row, value, seconds) in pairwise(parsed):
        if seconds == previous:
            issues.append(
                ConditionalRequestIssue(
                    code="duplicate_position",
                    message=f"{value!r} repeats the position of row {previous_row}.",
                    remedy="Give each row in a sequence its own position.",
                    row=row,
                    column=column,
                    group=group,
                )
            )
        elif seconds < previous:
            issues.append(
                ConditionalRequestIssue(
                    code="position_out_of_order",
                    message=f"{value!r} comes before {previous_value!r} in row {previous_row}.",
                    remedy="List each sequence's rows in time order.",
                    row=row,
                    column=column,
                    group=group,
                )
            )
        elif interval and seconds - previous != interval:
            issues.append(_gap_issue(row, (previous_value, value), (previous, seconds), interval, shape, group))
    return issues


def _gap_issue(
    row: int,
    values: tuple[ConditionValue, ConditionValue],
    seconds: tuple[int, int],
    interval: int,
    shape: SequenceShape,
    group: TimeSeriesGroupValue | None,
) -> ConditionalRequestIssue:
    previous_value, value = values
    previous, current = seconds
    missing = range(previous + interval, current, interval)
    if 0 < len(missing) <= _MAX_LISTED_STEPS:
        listed = ", ".join(shape.format(step) for step in missing)
        remedy = f"Add rows for {listed}. NSS generates one row for each request row and does not fill gaps."
    else:
        remedy = (
            f"Space the rows {interval} seconds apart, the training interval. "
            "NSS generates one row for each request row and does not fill gaps."
        )
    return ConditionalRequestIssue(
        code="position_gap",
        message=f"The sequence skips from {previous_value!r} to {value!r}.",
        remedy=remedy,
        row=row,
        column=shape.order_column,
        group=group,
    )


def _capacity_issues(
    rows: Sequence[tuple[int, ConditionValue]],
    steps: Sequence[int],
    shape: SequenceShape,
    mode: ConditionalMode,
    group: TimeSeriesGroupValue | None,
) -> list[ConditionalRequestIssue]:
    """Check that the rows fit in one saved sequence and, for history, leave room to continue."""
    if not steps:
        return []
    last_step = steps[-1]
    last_row = rows[-1][0]
    if mode is ConditionalMode.TRAJECTORY and last_step >= shape.capacity:
        return [
            ConditionalRequestIssue(
                code="sequence_too_long",
                message=f"The sequence has {len(rows)} steps; the model's sequences hold at most {shape.capacity}.",
                remedy=f"Request at most {shape.capacity} steps per sequence.",
                row=last_row,
                group=group,
            )
        ]
    if mode is ConditionalMode.CONTINUATION and last_step >= shape.capacity - 1:
        return [
            ConditionalRequestIssue(
                code="sequence_full",
                message="The history already reaches the end of the sequences the model was trained on.",
                remedy="Remove rows from the end of the history to leave room to continue.",
                row=last_row,
                group=group,
            )
        ]
    return []
