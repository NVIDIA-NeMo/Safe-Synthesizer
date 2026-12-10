# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DataFrame-stage checks that inspect the training split's columns."""

from __future__ import annotations

from pandas.api.types import is_numeric_dtype
from typing_extensions import override

from ...config.evaluate import TimeSeriesMetricParameters
from ...config.replace_pii import ENTITY_BY_TYPE, EntityAction, EntityType
from ...config.types import AUTO_STR
from ...data_processing.column_classification import classify_columns
from ...data_processing.dataset_profile import build_profile
from ...data_processing.timeseries_validation import (
    TimeSeriesDataValidationError,
    TimeSeriesParameterValidationError,
    TimeSeriesValidationReason,
    validate_timeseries_source_data,
)
from ...data_processing.validation import (
    check_column_has_no_nulls,
    check_column_present,
    check_no_pseudo_column_collision,
)
from ...defaults import PSEUDO_GROUP_COLUMN
from ...errors import DataError, ParameterError
from ..base import DataFrameCheck, IssueCollector
from ..helpers import emit_on_raise
from ..types import DataFrameView, PreflightContext

__all__ = [
    "ConstantColumnCheck",
    "DatasetSizeCheck",
    "GroupbyColumnCheck",
    "MiaExcludedColumnsCheck",
    "OrderbyColumnCheck",
    "PseudoColumnCheck",
    "TimeSeriesDataShapeCheck",
    "TimeSeriesValueColumnCheck",
    "TimestampColumnCheck",
    "UndeclaredPiiCheck",
]


class DatasetSizeCheck(DataFrameCheck):
    """Block training when the training split is unusably small.

    An empty / near-empty split would produce cascading failures in
    downstream token-budget and metadata checks; emitting the error here
    lets the orchestrator gate them cleanly via ``requires``.
    """

    name = "dataset.size"
    label = "Dataset size"
    category = "data quality"
    min_rows: int = 200

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        n_rows = len(ctx.data)
        if n_rows < self.min_rows:
            collector.error(
                "dataset_too_small",
                f"Training split has {n_rows} rows; at least {self.min_rows} are needed for meaningful training.",
            )


class GroupbyColumnCheck(DataFrameCheck):
    """Validate group-by column existence and integrity."""

    name = "columns.groupby"
    label = "Group-by column"

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        column = ctx.config.data.group_training_examples_by
        if column is None:
            return
        present = emit_on_raise(
            collector,
            lambda: check_column_present(ctx.data, column, role="Group by"),
            expect=ParameterError,
            code="column_not_found",
        )
        if not present:
            return
        emit_on_raise(
            collector,
            lambda: check_column_has_no_nulls(ctx.data, column, role="Group by"),
            expect=DataError,
            code="column_nulls",
        )


class MiaExcludedColumnsCheck(DataFrameCheck):
    """Validate that every column in ``evaluation.mia_excluded_columns`` exists."""

    name = "columns.mia_excluded"
    label = "MIA excluded columns"

    @override
    def enabled(self, ctx: PreflightContext) -> bool:
        if not super().enabled(ctx):
            return False
        evaluation = ctx.config.evaluation
        return evaluation.enabled and evaluation.mia_enabled

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        columns = ctx.config.evaluation.mia_excluded_columns
        if not columns:
            return
        for column in columns:
            emit_on_raise(
                collector,
                lambda column=column: check_column_present(
                    ctx.data,
                    column,
                    role="MIA excluded",
                    hint="Remove it from evaluation.mia_excluded_columns or fix the column name.",
                ),
                expect=ParameterError,
                code="column_not_found",
            )


class OrderbyColumnCheck(DataFrameCheck):
    """Validate order-by column existence and integrity.

    In time-series mode the order column is the timestamp column, which ``timeseries.timestamp`` checks.
    """

    name = "columns.orderby"
    label = "Order-by column"

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        config = ctx.config
        column = config.data.order_training_examples_by
        if column is None or config.data.is_timeseries:
            return
        present = emit_on_raise(
            collector,
            lambda: check_column_present(ctx.data, column, role="Order by"),
            expect=ParameterError,
            code="column_not_found",
        )
        if not present:
            return
        emit_on_raise(
            collector,
            lambda: check_column_has_no_nulls(ctx.data, column, role="Order by"),
            expect=DataError,
            code="column_nulls",
        )


class PseudoColumnCheck(DataFrameCheck):
    """Detect collision with the reserved pseudo group column."""

    name = "columns.pseudo"
    label = "Pseudo column"

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        emit_on_raise(
            collector,
            lambda: check_no_pseudo_column_collision(ctx.data),
            expect=(DataError, ParameterError),
            code="pseudo_column_collision",
        )


class ConstantColumnCheck(DataFrameCheck):
    """Warn about columns with a single unique value.

    Reads each column's distinct-value count from the dataset profile, which counts the full
    input at load. Columns the profile lacks, or every column outside a job, are profiled from
    the data.
    """

    name = "columns.constant"
    label = "Constant columns"

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        for column in build_profile(ctx.data, ctx.dataset_profile).columns:
            if column.stats is not None and column.stats.unique_count == 1:
                collector.warning(
                    "constant_column",
                    f"Column '{column.name}' has only 1 unique value — consider dropping it or verifying the data.",
                )


class UndeclaredPiiCheck(DataFrameCheck):
    """Warn when rule-based classification finds PII in a column ``data.columns`` gives a kept entity type.

    For example, a column of email addresses listed as ``other`` keeps its real values in
    training. Runs the rules, which need no LLM, on each column whose ``entity_type`` is set in
    ``data.columns``: as the user wrote it before classification, and every column once the
    settings are resolved. Only types PII replacement replaces whole count as PII here; a column
    the free-text rule matches is not reported, since long names and labels also match it.
    """

    name = "columns.undeclared_pii"
    label = "PII in columns listed as kept"

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        declared = {
            name: EntityType(column.entity_type)
            for name, column in ctx.config.data.columns.items()
            if column.entity_type != AUTO_STR
            and ENTITY_BY_TYPE[EntityType(column.entity_type)].action is EntityAction.IDENTIFY_ONLY
            and name in ctx.data.columns
        }
        if not declared:
            return
        found = classify_columns(
            ctx.data,
            build_profile(ctx.data[list(declared)], ctx.dataset_profile),
            group_column=ctx.config.data.group_training_examples_by,
        )
        for name, declared_type in declared.items():
            entity_type = found[name].entity_type
            if entity_type is None or ENTITY_BY_TYPE[entity_type].action is not EntityAction.REPLACE:
                continue
            collector.warning(
                "undeclared_pii",
                f"{name} looks like {entity_type.value} but data.columns lists it as {declared_type.value}, so it "
                f"is kept, not replaced: its real values are used for training. Set data.columns.{name}.entity_type "
                f"to {entity_type.value} or auto to replace it.",
            )


class TimestampColumnCheck(DataFrameCheck):
    """Validate time-series timestamp column presence and integrity."""

    name = "timeseries.timestamp"
    label = "Timestamp column"

    @override
    def enabled(self, ctx: PreflightContext) -> bool:
        if not super().enabled(ctx):
            return False
        return bool(ctx.config.data.is_timeseries)

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        timestamp_column = ctx.config.data.timestamp_column
        if timestamp_column is None:
            return
        present = emit_on_raise(
            collector,
            lambda: check_column_present(ctx.data, timestamp_column, role="Timestamp"),
            expect=ParameterError,
            code="timestamp_not_found",
        )
        if not present:
            return
        emit_on_raise(
            collector,
            lambda: check_column_has_no_nulls(ctx.data, timestamp_column, role="Timestamp"),
            expect=DataError,
            code="timestamp_nulls",
        )


class TimeSeriesValueColumnCheck(DataFrameCheck):
    """Validate explicitly configured value columns for every time-series metric."""

    name = "timeseries.evaluation_columns"
    label = "Time-series evaluation columns"

    @override
    def enabled(self, ctx: PreflightContext) -> bool:
        if not super().enabled(ctx):
            return False
        return ctx.config.time_series_evaluation_enabled

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        time_series = ctx.config.evaluation.time_series
        reserved = {
            ctx.config.data.timestamp_column,
            ctx.config.data.group_training_examples_by,
            PSEUDO_GROUP_COLUMN,
        }
        for field_name in type(time_series).model_fields:
            metric = getattr(time_series, field_name)
            if not isinstance(metric, TimeSeriesMetricParameters) or metric.value_columns is None:
                continue
            for column in metric.value_columns:
                if column in reserved:
                    collector.error(
                        "evaluation_column_reserved",
                        f"{metric.metric_label} value column {column!r} is used for timestamp or sequence grouping.",
                    )
                    continue
                if column not in ctx.data:
                    collector.error(
                        "evaluation_column_not_found",
                        f"{metric.metric_label} value column {column!r} is missing from the training data.",
                    )
                    continue
                if not is_numeric_dtype(ctx.data[column]):
                    collector.error(
                        "evaluation_column_not_numeric",
                        f"{metric.metric_label} value column {column!r} must contain numeric training data.",
                    )


class TimeSeriesDataShapeCheck(DataFrameCheck):
    """Validate time-series timestamp data and any asserted ``timestamp_interval_seconds``.

    Differences in group length, start, stop, or unasserted interval are not
    reported here; training preprocessing uses them to select flexible
    processing.
    """

    name = "timeseries.shape"
    label = "Time-series data shape"
    requires = ("columns.groupby", "columns.orderby", "columns.pseudo")
    issue_codes = {
        TimeSeriesValidationReason.COLUMN_NOT_FOUND: "column_not_found",
        TimeSeriesValidationReason.COLUMN_NULLS: "column_nulls",
        TimeSeriesValidationReason.DUPLICATE_COLUMNS: "duplicate_columns",
        TimeSeriesValidationReason.PSEUDO_COLUMN_COLLISION: "pseudo_column_collision",
        TimeSeriesValidationReason.TIMESTAMP_NOT_FOUND: "timestamp_not_found",
        TimeSeriesValidationReason.TIMESTAMP_NULLS: "timestamp_nulls",
        TimeSeriesValidationReason.TIMESTAMP_FORMAT_MISMATCH: "timestamp_format_mismatch",
        TimeSeriesValidationReason.TIMESTAMP_PARSE_FAILED: "timestamp_parse_failed",
        TimeSeriesValidationReason.TIMESTAMP_ELAPSED_NON_NUMERIC: "timestamp_elapsed_non_numeric",
        TimeSeriesValidationReason.TIMESTAMP_ELAPSED_INVALID: "timestamp_elapsed_invalid",
        TimeSeriesValidationReason.TIMESTAMP_INTERVAL_MISMATCH: "timestamp_interval_mismatch",
        TimeSeriesValidationReason.TIMESERIES_EMPTY: "timeseries_empty",
        TimeSeriesValidationReason.TIMESERIES_NO_VALUE_COLUMNS: "timeseries_no_value_columns",
        TimeSeriesValidationReason.TIMESERIES_IDENTITY_COLUMNS_SAME: "timeseries_identity_columns_same",
    }

    @override
    def enabled(self, ctx: PreflightContext) -> bool:
        if not super().enabled(ctx):
            return False
        if not ctx.config.data.is_timeseries:
            return False
        timestamp_column = ctx.config.data.timestamp_column
        if timestamp_column is None:
            return True
        try:
            check_column_present(ctx.data, timestamp_column, role="Timestamp")
            check_column_has_no_nulls(ctx.data, timestamp_column, role="Timestamp")
        except (DataError, ParameterError):
            return False
        # The timestamp format comes from the column's resolved settings, so the pass before column
        # resolution skips this check; the full preflight on the training split runs it.
        settings = ctx.config.data.columns.get(timestamp_column)
        return settings is not None and settings.value_type != AUTO_STR

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        try:
            validate_timeseries_source_data(ctx.data, ctx.config)
        except (TimeSeriesDataValidationError, TimeSeriesParameterValidationError) as exc:
            collector.error(self.issue_codes[exc.reason], str(exc))
