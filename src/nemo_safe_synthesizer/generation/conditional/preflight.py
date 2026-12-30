# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check a conditional request against the saved model and turn it into a plan.

Checks run in stages, and each stage reports every problem it finds before the
request is rejected:

1. The saved model: trained with shuffled column order, and not a grouped
   model without time series.
2. The header: known, unique, user-facing columns, plus the group column for
   grouped time series.
3. The mode, chosen once for the whole request, and the rules for that mode.
4. Every cell against the saved schema, every group against the trained
   groups, and every time-series position against the saved sequence shape.

Cells are checked against the training data the saved schema describes: its
types, category lists, numeric ranges, string lengths, and missing values.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import jsonschema
import pandas as pd

from ...data_processing.csv_source import CsvSource
from ...defaults import PSEUDO_GROUP_COLUMN
from .issues import ConditionalRequestError, ConditionalRequestIssue
from .plan import ConditionalMode, ConditionalPlan, ConditionalRow, ConditionValue
from .positions import SequenceShape, check_group_positions
from .request import RequestTable, condition_value, read_request

if TYPE_CHECKING:
    from ...config.parameters import SafeSynthesizerParameters
    from ...llm.metadata import ModelMetadata, TimeSeriesGroupValue

__all__ = ["build_conditional_plan"]

_MAX_LISTED_VALUES = 10


@dataclass(frozen=True)
class _ModelLayout:
    """What the saved model lets a request supply."""

    columns: tuple[str, ...]
    """User-facing model columns in model order."""

    internal_columns: frozenset[str]
    """Columns NSS added during training, which users must not supply."""

    column_schemas: Mapping[str, Mapping[str, object]]
    """Saved JSON schema per column, describing the training data."""

    group_column: str | None
    """Original group column, or ``None`` for tabular and single-series models."""

    group_values: tuple[TimeSeriesGroupValue, ...]
    """Groups the model was trained on."""

    shape: SequenceShape | None
    """Saved sequence shape, or ``None`` for tabular models."""

    @property
    def order_column(self) -> str | None:
        return self.shape.order_column if self.shape is not None else None

    @property
    def identity_columns(self) -> frozenset[str]:
        """Group and order columns, which place rows rather than describe them."""
        return frozenset(column for column in (self.group_column, self.order_column) if column is not None)

    @property
    def value_columns(self) -> tuple[str, ...]:
        return tuple(column for column in self.columns if column not in self.identity_columns)


def build_conditional_plan(
    source: pd.DataFrame | CsvSource,
    config: SafeSynthesizerParameters,
    metadata: ModelMetadata,
    dataset_schema: Mapping[str, object],
) -> ConditionalPlan:
    """Check a conditional request and return the plan generation executes.

    Args:
        source: Request rows as a dataframe, or a CSV read with the training
            data's CSV options so missing values read the same way.
        config: The trained run's resolved configuration.
        metadata: The trained model's saved metadata.
        dataset_schema: The trained model's saved ``dataset_schema.json``.

    Returns:
        The validated plan.

    Raises:
        ConditionalRequestError: With every problem from the first stage that
            found any. No partial plan is returned.
    """
    layout = _model_layout(config, metadata, dataset_schema)
    request, issues = read_request(source)
    _raise_if(issues or _header_issues(request, layout))

    supplied = frozenset(request.header)
    group_keys = _group_keys(request.data, layout)
    mode, reason = _route(supplied, group_keys, layout)
    _raise_if(_mode_issues(mode, supplied, layout))

    rows, issues = _typed_rows(request, group_keys, layout, mode)
    _raise_if(issues)
    return ConditionalPlan(
        mode=mode,
        mode_reason=reason,
        condition_columns=tuple(column for column in layout.columns if column in supplied),
        group_column=layout.group_column,
        order_column=layout.order_column if layout.order_column in supplied else None,
        rows=tuple(rows),
    )


def _raise_if(issues: Sequence[ConditionalRequestIssue]) -> None:
    if issues:
        raise ConditionalRequestError(issues)


def _model_layout(
    config: SafeSynthesizerParameters,
    metadata: ModelMetadata,
    dataset_schema: Mapping[str, object],
) -> _ModelLayout:
    """Describe the saved model's columns, raising when it cannot serve conditional requests."""
    is_timeseries = bool(config.time_series.is_timeseries)
    timeseries_metadata = metadata.timeseries_metadata
    issues: list[ConditionalRequestIssue] = []
    if not metadata.trained_with_shuffled_order:
        issues.append(
            ConditionalRequestIssue(
                code="model_not_trained_with_shuffled_order",
                message="The model was trained with a fixed column order.",
                remedy=(
                    "Upgrade NeMo Safe Synthesizer to a release after 0.2.2, retrain with "
                    "training.use_shuffled_order: true, and generate from the new model."
                ),
            )
        )
    if not is_timeseries and config.data.group_training_examples_by is not None:
        issues.append(
            ConditionalRequestIssue(
                code="grouped_model_without_time_series",
                message=("The model was trained on whole groups without time series."),
                remedy=(
                    "Retrain as a time series (time_series.is_timeseries: true), "
                    "or without data.group_training_examples_by."
                ),
            )
        )
    if is_timeseries and timeseries_metadata is None:
        issues.append(
            ConditionalRequestIssue(
                code="missing_timeseries_metadata",
                message="The model artifact does not record its time-series layout.",
                remedy="Retrain the model with the current version of NeMo Safe Synthesizer.",
            )
        )
    _raise_if(issues)

    properties = _schema_properties(dataset_schema)

    if not is_timeseries or timeseries_metadata is None:
        return _ModelLayout(
            columns=tuple(properties),
            internal_columns=frozenset(),
            column_schemas=properties,
            group_column=None,
            group_values=(),
            shape=None,
        )
    columns = tuple(column for column in timeseries_metadata.source_columns if column in properties)
    group_column = config.data.group_training_examples_by
    return _ModelLayout(
        columns=columns,
        internal_columns=frozenset({*properties, PSEUDO_GROUP_COLUMN}) - frozenset(columns),
        column_schemas=properties,
        group_column=None if group_column == PSEUDO_GROUP_COLUMN else group_column,
        group_values=tuple(metadata.timeseries_group_values or ()),
        shape=SequenceShape.from_artifact(config, timeseries_metadata),
    )


def _schema_properties(dataset_schema: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    """Return the saved schema's JSON schema per column, skipping entries that are not mappings."""
    properties = dataset_schema.get("properties")
    if not isinstance(properties, Mapping):
        return {}
    return {
        str(column): {str(key): value for key, value in spec.items()}
        for column, spec in properties.items()
        if isinstance(spec, Mapping)
    }


def _header_issues(request: RequestTable, layout: _ModelLayout) -> list[ConditionalRequestIssue]:
    """Check that the request supplies only known user-facing columns, including any group column."""
    issues: list[ConditionalRequestIssue] = []
    known = frozenset(layout.columns)
    for column in dict.fromkeys(request.header):
        if column in known:
            continue
        if column in layout.internal_columns:
            issues.append(
                ConditionalRequestIssue(
                    code="internal_column",
                    message="NSS added this column during training. Requests use only the original columns.",
                    remedy=f"Remove {column!r} from the request.",
                    column=column,
                )
            )
        else:
            issues.append(
                ConditionalRequestIssue(
                    code="unknown_column",
                    message="The model was not trained on this column.",
                    remedy=f"Use only model columns: {_preview(layout.columns)}.",
                    column=column,
                )
            )
    if layout.group_column is not None and layout.group_column not in request.header:
        issues.append(
            ConditionalRequestIssue(
                code="missing_group_column",
                message="The model is grouped, but the request has no group column.",
                remedy=f"Add the {layout.group_column!r} column, with a group from the training data on every row.",
                column=layout.group_column,
            )
        )
    return issues


def _group_keys(data: pd.DataFrame, layout: _ModelLayout) -> list[ConditionValue]:
    """Return each row's group value, with ``None`` for every row of an ungrouped request."""
    if layout.group_column is None:
        return [None] * len(data)
    return [condition_value(value) for value in data[layout.group_column]]


def _route(
    supplied: frozenset[str], group_keys: Sequence[ConditionValue], layout: _ModelLayout
) -> tuple[ConditionalMode, str]:
    """Choose the one mode for the whole request, and explain the choice for the run log."""
    if layout.shape is None:
        return ConditionalMode.TABULAR, (
            "The model was trained without time series, so NSS generates one record for each request row."
        )
    if supplied >= frozenset(layout.columns):
        return ConditionalMode.CONTINUATION, (
            "The request has every training column, so NSS treats its rows as history and continues each "
            "sequence after its last row. This holds even for a single row."
        )
    sizes = Counter(group_keys)
    group, size = sizes.most_common(1)[0]
    if size == 1:
        return ConditionalMode.STATIC, (
            "The request has some of the training columns and one row for each sequence, so NSS keeps "
            "those values on every row it generates."
        )
    where = f"group {group!r}" if layout.group_column is not None else "the sequence"
    return ConditionalMode.TRAJECTORY, (
        f"The request has some of the training columns, and {where} has {size} rows. NSS generates one row "
        "for each request row and keeps that row's values."
    )


def _mode_issues(
    mode: ConditionalMode, supplied: frozenset[str], layout: _ModelLayout
) -> list[ConditionalRequestIssue]:
    """Check that the request has values to keep and leaves columns for the model to generate.

    Continuation requests always pass, because their rows are history. A
    trajectory on a model with an order column also needs that column, so
    each row lands on its own step.
    """
    if mode is ConditionalMode.TABULAR:
        if supplied >= frozenset(layout.columns):
            return [
                ConditionalRequestIssue(
                    code="nothing_to_generate",
                    message="The request has every column the model was trained on, so there is nothing to generate.",
                    remedy="Leave out at least one column for the model to generate.",
                )
            ]
        return []
    if mode is ConditionalMode.CONTINUATION:
        return []

    issues: list[ConditionalRequestIssue] = []
    held = [column for column in layout.value_columns if column in supplied]
    generated = [column for column in layout.value_columns if column not in supplied]
    order_column = layout.order_column
    if not held:
        issues.append(
            ConditionalRequestIssue(
                code="no_condition",
                message="The request has only group or order columns, so it gives no values to keep.",
                remedy=f"Add at least one column with values to keep, such as {_preview(layout.value_columns)}.",
            )
        )
    if not generated:
        issues.append(
            ConditionalRequestIssue(
                code="nothing_to_generate",
                message="The request has a value for every column, so there is nothing to generate.",
                remedy=(
                    f"Leave out at least one column for the model to generate. To continue from these rows "
                    f"as history, add the {order_column!r} column."
                    if order_column is not None
                    else "Leave out at least one column for the model to generate."
                ),
            )
        )
    if mode is ConditionalMode.TRAJECTORY and order_column is not None and order_column not in supplied:
        issues.append(
            ConditionalRequestIssue(
                code="missing_order_column",
                message=f"A request with several rows per sequence needs {order_column!r} to place each row.",
                remedy=f"Add the {order_column!r} column, with a value on every row.",
                column=order_column,
            )
        )
    return issues


def _typed_rows(
    request: RequestTable,
    group_keys: Sequence[ConditionValue],
    layout: _ModelLayout,
    mode: ConditionalMode,
) -> tuple[list[ConditionalRow], list[ConditionalRequestIssue]]:
    """Type every cell, then check cells, groups, and positions."""
    held_columns = [column for column in layout.columns if column in request.header]
    records = [
        {column: condition_value(value) for column, value in zip(held_columns, values, strict=True)}
        for values in request.data[held_columns].itertuples(index=False, name=None)
    ]
    issues = _cell_issues(records, group_keys, layout)
    issues.extend(_group_issues(group_keys, layout))
    steps, position_issues = _positions(records, group_keys, layout, mode)
    issues.extend(position_issues)
    rows = [
        ConditionalRow(row=index + 1, group=group, values=MappingProxyType(record), step=step)
        for index, (record, group, step) in enumerate(zip(records, group_keys, steps, strict=True))
    ]
    return rows, issues


def _cell_issues(
    records: Sequence[Mapping[str, ConditionValue]],
    group_keys: Sequence[ConditionValue],
    layout: _ModelLayout,
) -> list[ConditionalRequestIssue]:
    """Validate each value cell against its saved column schema."""
    issues: list[ConditionalRequestIssue] = []
    validators = {
        column: jsonschema.validators.validator_for(dict(schema))(dict(schema))
        for column, schema in layout.column_schemas.items()
        if column in layout.value_columns
    }
    for index, (record, group) in enumerate(zip(records, group_keys, strict=True)):
        for column, value in record.items():
            validator = validators.get(column)
            if validator is None:
                continue
            error = jsonschema.exceptions.best_match(validator.iter_errors(value))
            if error is not None:
                issues.append(_cell_issue(index + 1, column, value, group, error, layout.column_schemas[column]))
    return issues


def _cell_issue(
    row: int,
    column: str,
    value: ConditionValue,
    group: ConditionValue,
    error: jsonschema.exceptions.ValidationError,
    schema: Mapping[str, object],
) -> ConditionalRequestIssue:
    if value is None:
        return ConditionalRequestIssue(
            code="unsupported_missing_value",
            message="The cell is empty, but the column had no missing values in training.",
            remedy="Fill in a value, or leave the column out to generate it.",
            row=row,
            column=column,
            group=group,
        )
    match error.validator:
        case "enum":
            message = f"{value!r} is not a value the model saw in training."
            enum = schema.get("enum")
            remedy = f"Use one of: {_preview(enum if isinstance(enum, list) else [])}."
        case "minimum" | "maximum":
            message = f"{value!r} is outside the training range."
            remedy = f"Use a value from {schema.get('minimum')} to {schema.get('maximum')}."
        case "minLength" | "maxLength":
            message = f"{value!r} is shorter or longer than the training text in this column."
            remedy = f"Use text {schema.get('minLength')} to {schema.get('maxLength')} characters long."
        case _:
            message = f"{value!r} does not have the type the column had in training ({error.message})."
            remedy = "Write the value the way the training data did."
    return ConditionalRequestIssue(
        code="unsupported_value",
        message=message,
        remedy=remedy,
        row=row,
        column=column,
        group=group,
    )


def _group_issues(group_keys: Sequence[ConditionValue], layout: _ModelLayout) -> list[ConditionalRequestIssue]:
    """Check that every row names a group the model was trained on, reporting each unknown group once."""
    if layout.group_column is None:
        return []
    issues: list[ConditionalRequestIssue] = []
    known = set(layout.group_values)
    reported: set[ConditionValue] = set()
    for index, group in enumerate(group_keys):
        if group is None:
            issues.append(
                ConditionalRequestIssue(
                    code="missing_group",
                    message="The row has no group.",
                    remedy="Fill in the group on every row.",
                    row=index + 1,
                    column=layout.group_column,
                )
            )
        elif group not in known and group not in reported:
            reported.add(group)
            issues.append(
                ConditionalRequestIssue(
                    code="unknown_group",
                    message="The model was not trained on this group.",
                    remedy="Use a group from the training data; new groups are not supported.",
                    row=index + 1,
                    column=layout.group_column,
                    group=group,
                )
            )
    return issues


def _positions(
    records: Sequence[Mapping[str, ConditionValue]],
    group_keys: Sequence[ConditionValue],
    layout: _ModelLayout,
    mode: ConditionalMode,
) -> tuple[list[int | None], list[ConditionalRequestIssue]]:
    """Place each sequence's rows within the saved sequences. Tabular rows have no step."""
    shape = layout.shape
    if shape is None:
        return [None] * len(records), []
    order_column = shape.order_column
    supplied = order_column is not None and bool(records) and order_column in records[0]
    members: dict[ConditionValue, list[int]] = {}
    for index, group in enumerate(group_keys):
        members.setdefault(group, []).append(index)

    steps: list[int | None] = [None] * len(records)
    issues: list[ConditionalRequestIssue] = []
    for group, indices in members.items():
        group_rows = [(index + 1, records[index].get(order_column) if order_column else None) for index in indices]
        group_steps, group_issues = check_group_positions(
            group_rows, shape=shape, mode=mode, group=group, order_supplied=supplied
        )
        issues.extend(group_issues)
        for index, step in zip(indices, group_steps, strict=False):
            steps[index] = step
    return steps, issues


def _preview(values: Sequence[object]) -> str:
    """List up to ``_MAX_LISTED_VALUES`` values for an error message."""
    shown = ", ".join(repr(value) for value in list(values)[:_MAX_LISTED_VALUES])
    extra = len(values) - _MAX_LISTED_VALUES
    return f"{shown}, and {extra} more" if extra > 0 else shown
