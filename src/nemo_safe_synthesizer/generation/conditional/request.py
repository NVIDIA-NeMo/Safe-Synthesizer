# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read a conditional request without losing what the user wrote."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...data_processing.csv_source import CsvSource
from .issues import ConditionalRequestIssue
from .plan import ConditionValue

__all__ = ["RequestTable", "condition_value", "read_request"]


@dataclass(frozen=True)
class RequestTable:
    """A request's rows plus the header exactly as written."""

    data: pd.DataFrame
    """Request rows, parsed the way the training data was. Column names are strings."""

    header: tuple[str, ...]
    """Column names as strings. A CSV read renames a repeated name, so a second ``age`` reads as ``age.1``."""


def read_request(source: pd.DataFrame | CsvSource) -> tuple[RequestTable, list[ConditionalRequestIssue]]:
    """Read a request and report problems that make it unusable.

    A ``CsvSource`` is parsed with its own ``load_args``, so the caller decides
    which cells read as missing by passing the training data's CSV options.

    Args:
        source: Request rows as a dataframe, or a CSV read once from a path or URL.

    Returns:
        The request and any issues for an empty request, or for repeated
        column names in a dataframe. A CSV read renames a repeated name, so
        preflight reports it as an unknown column such as ``age.1``.
    """
    if isinstance(source, CsvSource):
        try:
            data = source.read()
        except pd.errors.EmptyDataError:
            data = pd.DataFrame()
    else:
        data = source
    header = tuple(str(column) for column in data.columns)
    table = RequestTable(data=data.set_axis(list(header), axis="columns"), header=header)

    if not header:
        return table, [
            ConditionalRequestIssue(
                code="empty_request",
                message="The request has no columns.",
                remedy="Add a header row naming the columns to hold, and one row per request.",
            )
        ]
    issues = [
        ConditionalRequestIssue(
            code="duplicate_column",
            message=f"The column appears {count} times.",
            remedy="Keep one column per name.",
            column=name,
        )
        for name, count in Counter(header).items()
        if count > 1
    ]
    if data.empty:
        issues.append(
            ConditionalRequestIssue(
                code="empty_request",
                message="The request has a header but no rows.",
                remedy="Add one row per record or sequence step to generate.",
            )
        )
    return table, issues


def condition_value(value: object) -> ConditionValue:
    """Return a cell as a JSON scalar, the form the saved schema describes, with ``None`` for missing."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA or value is pd.NaT or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
