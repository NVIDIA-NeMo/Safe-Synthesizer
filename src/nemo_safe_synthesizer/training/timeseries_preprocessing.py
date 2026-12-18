# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time series preprocessing utilities for Safe Synthesizer training."""

from __future__ import annotations

import pandas as pd

from ..config import SafeSynthesizerParameters
from ..config.types import AUTO_STR
from ..data_processing.dataset_profile import DatasetProfile
from ..data_processing.date_patterns import strftime_extra
from ..data_processing.flexible_timeseries import prepare_flexible_timeseries_data
from ..data_processing.record_utils import parse_date_bound
from ..data_processing.timeseries_validation import (
    resolve_timeseries_routing,
    validate_deterministic_inspection,
)
from ..errors import InternalError
from ..llm.metadata import TimeseriesMetadata
from ..observability import get_logger

logger = get_logger(__name__)


def _reorder_timeseries_columns(
    dataframe: pd.DataFrame,
    group_by_column: str,
    timestamp_column: str,
) -> pd.DataFrame:
    """Put time-series identity columns first in the persisted schema order.

    The resulting order is shared by the prompt schema, training JSONL, and
    partial-record generation prefix. The pseudo-group remains internal and is
    excluded later when the persisted schema is built.

    Args:
        dataframe: Validated and chronologically sorted training data.
        group_by_column: Real or pseudo group column.
        timestamp_column: Resolved timestamp column.

    Returns:
        A view with group and timestamp columns first, followed by all remaining
        columns in their original relative order.
    """
    leading_columns = [group_by_column, timestamp_column]
    remaining_columns = [column for column in dataframe.columns if column not in leading_columns]
    return dataframe.loc[:, [*leading_columns, *remaining_columns]]


def process_timeseries_data(
    training_df: pd.DataFrame,
    config: SafeSynthesizerParameters,
    profile: DatasetProfile,
) -> tuple[pd.DataFrame, SafeSynthesizerParameters, TimeseriesMetadata | None]:
    """Resolve and prepare deterministic or flexible time-series training data.

    Normalizes grouped and ungrouped time series into the same training path.
    When no group column is configured, a reserved pseudo-group column
    (``PSEUDO_GROUP_COLUMN``) is added so the whole dataset is treated as one
    sequence. Fixed-shape groups retain deterministic time-range processing.
    Groups with different lengths, ranges, or unasserted intervals are
    automatically transformed to use a generated sequence index and final-row
    marker. The passed configuration is updated with the selected
    representation; the resolved timestamp format, start and stop go in the
    returned metadata.

    Args:
        training_df: The training DataFrame.
        config: Configuration containing time-series and data settings.
        profile: The dataset profile, which gives the timestamp column's value type and pattern.

    Returns:
        Processed training data, the resolved configuration, and the
        time-series metadata to persist with the model, or ``None`` for
        non-time-series data.

    Raises:
        ParameterError: If a configured timestamp or ordering column is missing,
            or if the timestamp format is incompatible with the source data.
        DataError: If required source values are null, timestamps cannot be
            parsed, or timestamps do not follow an asserted interval.
    """
    routing = resolve_timeseries_routing(training_df, config, profile)
    if routing is None:
        return training_df, config, None

    data_config = config.data
    metadata = routing.timeseries_metadata
    if metadata is None:
        raise InternalError("time-series routing returned no metadata")
    if metadata.flexible is not None:
        training_df, group_column = prepare_flexible_timeseries_data(
            training_df,
            config,
            metadata.flexible,
        )
        logger.info(
            "Time-series groups differ in shape; using flexible time-series processing.",
            extra={
                "group_column": group_column,
                "failed_constraints": list(routing.failed_constraints),
                "sequence_max_records": metadata.flexible.max_records,
            },
        )
        # Flexible records are ordered by a sequence index, so the range is elapsed record numbers.
        metadata = metadata.model_copy(
            update={
                "timestamp_format": "elapsed_seconds",
                "start_timestamp": 0,
                "stop_timestamp": metadata.flexible.max_records - 1,
            }
        )
        return training_df, config, metadata

    logger.info("Time-series groups share one shape; using deterministic time-range processing.")

    original_group_column = config.data.group_training_examples_by
    original_timestamp_column = data_config.timestamp_column
    validation = validate_deterministic_inspection(
        routing.inspection,
        data_config.timestamp_interval_seconds,
    )
    training_df = validation.data
    if original_group_column is None:
        logger.info("No group column specified, treating entire dataset as a single sequence")
    if original_timestamp_column is None:
        logger.info(f"Added timestamp column '{validation.timestamp_column}' with elapsed seconds")
    config.data.group_training_examples_by = validation.group_by_column
    config.data.order_training_examples_by = validation.timestamp_column
    data_config.timestamp_interval_seconds = validation.timestamp_interval_seconds
    metadata = metadata.model_copy(
        update={
            "timestamp_format": validation.timestamp_format,
            "start_timestamp": _bound_or(config, "min_value", validation.start_timestamp, validation.timestamp_format),
            "stop_timestamp": _bound_or(config, "max_value", validation.stop_timestamp, validation.timestamp_format),
        }
    )
    logger.info(f"Resolved time-series timestamp format: {validation.timestamp_format}")
    if validation.timestamp_interval_seconds is not None:
        logger.info(f"Resolved timestamp_interval_seconds: {validation.timestamp_interval_seconds}s")
    logger.info(
        f"Time series range (consistent across {len(validation.group_stats)} groups): "
        f"{validation.start_timestamp} to {validation.stop_timestamp}",
    )

    training_df = _reorder_timeseries_columns(
        training_df,
        validation.group_by_column,
        validation.timestamp_column,
    )
    return training_df, config, metadata


def _bound_or(config: SafeSynthesizerParameters, field: str, computed: str, timestamp_format: str) -> str:
    """Return the timestamp column's ``min_value`` or ``max_value`` from ``data.columns``, or ``computed`` when unset.

    ``computed`` is the moment every group shares, written in the column's pattern, or elapsed
    seconds as a number (``validate_start_stop_consistency``). ``fill_allowed_values`` measured the
    bound on the same training split, so it is the same moment unless the user moved it. A date
    bound is written in the column's pattern, since generation parses start and stop with it; the
    user may have written it as ISO 8601. A column of times of day takes a time, such as ``07:45:00``.
    """
    column = config.data.timestamp_column
    settings = config.data.columns.get(column) if column is not None else None
    value = getattr(settings, field, None) if settings is not None else None
    if value is None or value == AUTO_STR:
        return computed
    if timestamp_format == "elapsed_seconds":
        bound = float(value)
        return str(int(bound) if bound.is_integer() else bound)
    # _check_date_bounds rejected a bound that neither the pattern nor ISO 8601 reads.
    moment = parse_date_bound(str(value), timestamp_format, keep_offset=True)
    if moment is None:
        raise InternalError(f"data.columns.{column}.{field} {value!r} is not a date in {timestamp_format!r}")
    return strftime_extra(moment, timestamp_format)


def control_column_schemas(
    config: SafeSynthesizerParameters, metadata: TimeseriesMetadata | None, profile: DatasetProfile
) -> dict[str, dict]:
    """Return the generation schema of each column ``process_timeseries_data`` adds, which the profile lacks.

    Flexible processing adds the sequence index, from 0 to ``max_records - 1``, and the final-row
    marker, ``false`` or ``true``. Deterministic processing of a series with no timestamp column
    adds elapsed seconds, from 0 to the common stop. None of them has blanks.

    Args:
        config: The configuration ``process_timeseries_data`` updated, which names the added timestamp column.
        metadata: The time-series metadata ``process_timeseries_data`` returned.
        profile: The dataset profile, which has every input column.
    """
    if metadata is None:
        return {}
    if (flexible := metadata.flexible) is not None:
        return {
            flexible.index_column: {"type": "integer", "minimum": 0, "maximum": flexible.max_records - 1},
            flexible.marker_column: {"enum": [False, True]},
        }
    column = config.data.timestamp_column
    if column is None or column in profile:
        return {}
    return {column: {"type": "integer", "minimum": 0, "maximum": int(float(str(metadata.stop_timestamp)))}}
