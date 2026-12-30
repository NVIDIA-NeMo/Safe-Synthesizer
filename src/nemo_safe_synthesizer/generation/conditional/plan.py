# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The validated, immutable form of a conditional request that generation executes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from ...llm.metadata import TimeSeriesGroupValue

__all__ = ["ConditionalMode", "ConditionalPlan", "ConditionalRow", "ConditionValue"]

ConditionValue: TypeAlias = str | int | float | bool | None
"""A requested cell value; ``None`` requests a missing value."""


class ConditionalMode(StrEnum):
    """How one conditional request is generated. One mode covers the whole request."""

    TABULAR = "tabular"
    """Each request row is one record of a model trained without time series."""

    STATIC = "static"
    """One row per sequence; its values hold on every generated row while time advances."""

    CONTINUATION = "continuation"
    """Rows with every source column are observed history; generation continues after the last one."""

    TRAJECTORY = "trajectory"
    """Several rows per sequence; each row's values hold at its own step."""

    @property
    def output_rule(self) -> str:
        """How many rows generation returns for this mode."""
        if self in (ConditionalMode.TABULAR, ConditionalMode.TRAJECTORY):
            return "one generated row per request row"
        return "each sequence runs until it ends"


@dataclass(frozen=True)
class ConditionalRow:
    """One request row with its values typed against the saved schema."""

    row: int
    """1-based number of the row in the request, not counting the header."""

    group: TimeSeriesGroupValue | None
    """Original group value, or ``None`` for tabular requests and single-series models."""

    values: Mapping[str, ConditionValue]
    """Requested value per supplied column. Columns that are absent here are generated."""

    step: int | None
    """Zero-based step from the saved sequence start, or ``None`` for tabular rows.

    Deterministic models place a supplied timestamp on their training grid.
    Otherwise a sequence's first row is the saved start and later rows follow
    in input order.
    """


@dataclass(frozen=True)
class ConditionalPlan:
    """A conditional request that passed preflight, ready for generation."""

    mode: ConditionalMode
    """The one mode for the whole request."""

    mode_reason: str
    """Why the request was read as ``mode``, in terms the user can check against their file."""

    condition_columns: tuple[str, ...]
    """Supplied model columns in model column order, including the group and order columns.

    The model generates every other model column.
    """

    group_column: str | None
    """Original group column, or ``None`` for tabular requests and single-series models."""

    order_column: str | None
    """Column that orders rows within a sequence, such as a date or a turn number, when the request supplies it, otherwise ``None``."""

    rows: tuple[ConditionalRow, ...]
    """Request rows in input order."""

    @property
    def groups(self) -> tuple[TimeSeriesGroupValue | None, ...]:
        """Distinct row groups in first-appearance order; ``(None,)`` for ungrouped requests."""
        return tuple(dict.fromkeys(row.group for row in self.rows))
