# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt construction helpers for conditional generation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

from ..data_processing.record_utils import records_to_jsonl
from ..errors import ParameterError
from .timeseries_prompting import _coerce_prefix_value

__all__ = ["build_condition_prefix"]


def _check_enum_membership(schema: Mapping[str, object], column: str, value: object) -> None:
    """Reject a condition value that the saved enum for ``column`` never contained.

    Raises:
        ParameterError: If ``column`` is an enum column and ``value`` is not one
            of its training values.
    """
    properties = cast(Mapping[str, Mapping[str, object]], schema["properties"])
    enum_values = properties[column].get("enum")
    if isinstance(enum_values, list) and value not in enum_values:
        raise ParameterError(
            f"generation.condition value {value!r} for column {column!r} was not seen in training. "
            f"Choose one of the training values for this column."
        )


def build_condition_prefix(
    *,
    columns: Sequence[str],
    schema: Mapping[str, object],
    condition: Mapping[str, object],
) -> str:
    """Build an incomplete first record that fixes the leading condition columns.

    Args:
        columns: Saved JSON schema columns in generation order.
        schema: Saved JSON schema used to validate and coerce condition values.
        condition: Column-to-value mapping; its keys must be the leading
            ``columns``, in order.

    Returns:
        An incomplete JSON record ending with the opening quote of the next
        field name, matching the tokenization of the start of a training record.

    Examples:
        Given columns beginning with ``income`` and ``sex`` and the condition
        ``{"income": ">50K"}``, the returned prefix is::

            {"income":">50K","

        The model completes the next field name and the rest of the record.

    Raises:
        ParameterError: If the condition columns are not the leading schema
            columns, cover every column, or use values unseen in training.
    """
    condition_columns = list(condition)
    if not condition_columns:
        raise ParameterError("generation.condition must name at least one column.")
    if list(columns[: len(condition_columns)]) != condition_columns:
        raise ParameterError(
            f"generation.condition columns {condition_columns} must be the leading training columns, in order. "
            f"The trained schema starts with {list(columns[: len(condition_columns)])}. Move the condition "
            "columns to the front of the training data and retrain."
        )
    if len(condition_columns) == len(columns):
        raise ParameterError("generation.condition must leave at least one column for the model to generate.")

    ordered_values: dict[str, object] = {}
    for column in condition_columns:
        value = _coerce_prefix_value(schema, column, condition[column])
        _check_enum_membership(schema, column, value)
        ordered_values[column] = value

    serialized = records_to_jsonl([ordered_values]).rstrip("\n")
    return f'{serialized[:-1]},"'
