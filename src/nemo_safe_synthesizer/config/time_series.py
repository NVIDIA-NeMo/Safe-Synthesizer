# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, ClassVar, Self

from pydantic import Field, PrivateAttr, model_validator

from ..configurator.parameters import (
    Parameters,
)

__all__ = [
    "TimeSeriesParameters",
]


class TimeSeriesParameters(Parameters):
    """The ``data.time_series`` section: whether and how a dataset is treated as time series.

    The timestamp column's format is its ``pattern`` in ``data.columns``, which value type
    detection finds when it is left ``auto``. The time range generation covers is the timestamp
    column's ``min_value`` and ``max_value``: its earliest and latest training values unless set
    in ``data.columns``. The time-series pipeline is currently experimental.
    """

    moved_legacy_fields: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "timestamp_format": (
                "time_series.timestamp_format moved to the timestamp column's pattern in data.columns, such as "
                "data.columns.<timestamp_column>.pattern: '%Y-%m-%d'; numeric timestamps are elapsed seconds "
                "without a pattern"
            ),
            "start_timestamp": (
                "time_series.start_timestamp moved to the timestamp column's min_value in data.columns"
            ),
            "stop_timestamp": "time_series.stop_timestamp moved to the timestamp column's max_value in data.columns",
        }
    )

    is_timeseries: Annotated[
        bool,
        Field(
            description=(
                "Whether to treat the dataset as time series. When enabled, either ``timestamp_column`` or "
                "``timestamp_interval_seconds`` is required. "
                "For grouped time series, ``group_training_examples_by`` needs to be set."
            ),
        ),
    ] = False

    timestamp_column: Annotated[
        str | None,
        Field(
            description=(
                "Name of the column containing timestamps used to order records when ``is_timeseries`` is ``True``. "
                "Required only when ``is_timeseries`` is ``True`` and ``timestamp_interval_seconds`` is not provided."
            ),
        ),
    ] = None

    timestamp_interval_seconds: Annotated[
        int | None,
        Field(
            description=(
                "Positive whole-number interval in seconds between timestamps. "
                "If not provided, the timestamp column will be used to infer the interval."
            ),
        ),
    ] = None

    # Resolved by time-series preprocessing during training, never configured or saved: the timestamp
    # column's strftime format (or "elapsed_seconds" for numeric timestamps) and the range generation
    # covers. Training saves them with the model's time-series metadata, which generation reads on resume.
    _timestamp_format: str | None = PrivateAttr(default=None)
    _start_timestamp: str | int | None = PrivateAttr(default=None)
    _stop_timestamp: str | int | None = PrivateAttr(default=None)

    @property
    def timestamp_format(self) -> str | None:
        """The timestamp column's resolved strftime format, ``"elapsed_seconds"``, or None before preprocessing."""
        return self._timestamp_format

    @timestamp_format.setter
    def timestamp_format(self, value: str | None) -> None:
        self._timestamp_format = value

    @property
    def start_timestamp(self) -> str | int | None:
        """Where generation starts, resolved from the timestamp column's ``min_value``; None before preprocessing."""
        return self._start_timestamp

    @start_timestamp.setter
    def start_timestamp(self, value: str | int | None) -> None:
        self._start_timestamp = value

    @property
    def stop_timestamp(self) -> str | int | None:
        """Where generation stops, resolved from the timestamp column's ``max_value``; None before preprocessing."""
        return self._stop_timestamp

    @stop_timestamp.setter
    def stop_timestamp(self, value: str | int | None) -> None:
        self._stop_timestamp = value

    @model_validator(mode="after")
    def check_timestamp_column_or_interval_when_timeseries(self) -> Self:
        """Validate that time-series mode has a timestamp source and non-timeseries mode has no `timestamp_column`."""
        if self.is_timeseries:
            if self.timestamp_column is None and self.timestamp_interval_seconds is None:
                raise ValueError(
                    "At least one of timestamp_column or timestamp_interval_seconds must be provided when is_timeseries is True."
                )
        else:
            if self.timestamp_column is not None:
                raise ValueError("timestamp_column can only be set when is_timeseries is True.")
            if self.timestamp_interval_seconds is not None:
                raise ValueError("timestamp_interval_seconds can only be set when is_timeseries is True.")
        if self.timestamp_interval_seconds is not None and self.timestamp_interval_seconds <= 0:
            raise ValueError("timestamp_interval_seconds must be a positive integer.")
        return self
